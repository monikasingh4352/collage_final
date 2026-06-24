"""
gallery_scanner.py
──────────────────────────────────────────────────────────────────────────────
JioPics — Gallery Scanner

Reads a folder of photos (Windows path), filters out bad ones,
and returns a clean list ready for the selection pipeline.

No AI used here — pure PIL + file operations.
Fast enough to process 200 photos in under 5 seconds.

WHAT IT FILTERS OUT
───────────────────
  • Files smaller than 50 KB  (thumbnails, icons, cached images)
  • Images smaller than 500×500 px
  • Blurry images  (Laplacian variance < threshold)
  • Too dark       (mean pixel value < 30)
  • Too bright     (mean pixel value > 230)
  • Screenshots    (exact match to common screen widths)
  • Non-image files

WHAT IT RETURNS
───────────────
  List of GalleryPhoto objects, each containing:
    .pil        PIL Image (RGB)
    .path       full file path (string)
    .filename   just the filename
    .timestamp  datetime from EXIF, or file mtime as fallback
    .width      original width
    .height     original height
    .score      basic quality score (sharpness, for pre-sorting)
"""

from __future__ import annotations

import os
import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import numpy as np
from PIL import Image, ExifTags

# GPS extraction lives in geo_clustering (keeps this file's EXIF helpers together)
from geo_clustering import _get_exif_gps

# ── Constants ──────────────────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
MIN_FILE_SIZE_KB     = 50          # skip files smaller than this
MIN_DIMENSION        = 500         # skip images narrower or shorter than this
SHARPNESS_THRESHOLD  = 0.08        # skip blurry images below this
DARK_THRESHOLD       = 30          # mean pixel value — skip if below
BRIGHT_THRESHOLD     = 230         # mean pixel value — skip if above
SCREENSHOT_WIDTHS    = {           # common screen widths — skip if exact match
    360, 375, 390, 412, 414,       # phones
    768, 800, 1024, 1280,          # tablets / small laptops
    1366, 1440, 1536, 1920, 2560,  # desktops
    1080, 1170, 1284,              # iPhone portrait
}
MAX_LOAD_DIMENSION   = 1200        # resize to this before analysis (speed)


# ── Data class ─────────────────────────────────────────────────────────────────
@dataclass
class GalleryPhoto:
    pil:       Image.Image
    path:      str
    filename:  str
    timestamp: datetime
    width:     int
    height:    int
    score:     float = 0.0          # sharpness score 0–1
    gps:       tuple = None         # (lat, lon) from EXIF, or None

    def __repr__(self):
        return (f"GalleryPhoto({self.filename}, "
                f"{self.width}×{self.height}, "
                f"ts={self.timestamp.strftime('%Y-%m-%d %H:%M')}, "
                f"score={self.score:.2f})")


# ── EXIF helpers ───────────────────────────────────────────────────────────────
def _exif_tag_map():
    return {v: k for k, v in ExifTags.TAGS.items()}


_TAG_MAP = _exif_tag_map()


def _get_exif_datetime(pil_img: Image.Image) -> Optional[datetime]:
    """Extract DateTimeOriginal from EXIF. Returns None if not found."""
    try:
        exif_data = pil_img._getexif()
        if exif_data is None:
            return None

        dt_tag = _TAG_MAP.get("DateTimeOriginal")
        if dt_tag and dt_tag in exif_data:
            raw = exif_data[dt_tag]
            return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")

        # Fallback to DateTime tag
        dt_tag2 = _TAG_MAP.get("DateTime")
        if dt_tag2 and dt_tag2 in exif_data:
            raw = exif_data[dt_tag2]
            return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")

    except Exception:
        pass
    return None


def _get_exif_orientation(pil_img: Image.Image) -> int:
    """Return EXIF orientation tag value (1-8), or 1 if not found."""
    try:
        exif_data = pil_img._getexif()
        if exif_data:
            orient_tag = _TAG_MAP.get("Orientation")
            if orient_tag and orient_tag in exif_data:
                return exif_data[orient_tag]
    except Exception:
        pass
    return 1


def _apply_exif_rotation(pil_img: Image.Image) -> Image.Image:
    """Rotate image to match EXIF orientation so portrait photos are upright."""
    orientation = _get_exif_orientation(pil_img)
    rotations = {
        3: Image.ROTATE_180,
        6: Image.ROTATE_270,
        8: Image.ROTATE_90,
    }
    if orientation in rotations:
        return pil_img.transpose(rotations[orientation])
    return pil_img


# ── Quality checks ─────────────────────────────────────────────────────────────
def _sharpness_score(arr: np.ndarray) -> float:
    """
    Laplacian variance sharpness score.
    Works on a grayscale numpy array.
    Returns 0.0 (blurry) to 1.0 (sharp).
    """
    gray = arr.mean(2) if arr.ndim == 3 else arr
    # Downsample for speed
    if gray.shape[0] > 300:
        step = gray.shape[0] // 200
        gray = gray[::step, ::step]
    gy = np.abs(np.diff(gray, axis=0))
    gx = np.abs(np.diff(gray, axis=1))
    var = (gy.var() + gx.var()) * 5
    return min(1.0, float(var) / 800.0)


def _is_screenshot(width: int, height: int) -> bool:
    """Heuristic: if the width exactly matches a common screen resolution, skip it."""
    return width in SCREENSHOT_WIDTHS or height in SCREENSHOT_WIDTHS


def _exposure_ok(arr: np.ndarray) -> bool:
    """Check if image is not too dark or too bright."""
    mean_val = arr.mean()
    return DARK_THRESHOLD <= mean_val <= BRIGHT_THRESHOLD



# ── Main scanner ───────────────────────────────────────────────────────────────
def scan_folder(
    folder_path: str,
    max_images: int = 300,
    progress_callback=None,
) -> List[GalleryPhoto]:
    """
    Scan a folder (and subfolders) for good quality photos.

    Parameters
    ----------
    folder_path       : str  — Windows path like "C:\\Users\\Monika\\Pictures"
    max_images        : int  — stop after this many valid photos found
    progress_callback : callable(current, total, message) — optional UI update

    Returns
    -------
    List[GalleryPhoto] sorted by timestamp (oldest first).
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    print(f"[Scanner] Scanning: {folder_path}")

    # ── Step 1: Collect all image file paths ──────────────────────────────────
    all_paths = []
    for root, dirs, files in os.walk(folder):
        # Skip hidden folders (like .thumbnails, .cache)
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for fname in files:
            ext = Path(fname).suffix.lower()
            if ext in SUPPORTED_EXTENSIONS:
                full_path = os.path.join(root, fname)
                all_paths.append(full_path)

    print(f"[Scanner] Found {len(all_paths)} image files")

    if progress_callback:
        progress_callback(0, len(all_paths), f"Found {len(all_paths)} image files")

    # ── Step 2: Filter and load ───────────────────────────────────────────────
    results     = []
    skipped     = {"size": 0, "dimension": 0, "screenshot": 0,
                   "blurry": 0, "exposure": 0, "error": 0}

    for idx, fpath in enumerate(all_paths):
        if len(results) >= max_images:
            break

        if progress_callback and idx % 10 == 0:
            progress_callback(
                idx, len(all_paths),
                f"Scanning {idx}/{len(all_paths)} — {len(results)} good photos so far"
            )

        # ── File size check (fast — no image load needed) ────────────────────
        try:
            file_size_kb = os.path.getsize(fpath) / 1024
            if file_size_kb < MIN_FILE_SIZE_KB:
                skipped["size"] += 1
                continue
        except OSError:
            skipped["error"] += 1
            continue

        # ── Load image ────────────────────────────────────────────────────────
        try:
            pil_orig = Image.open(fpath)
            pil_orig.load()  # force decode
        except Exception as e:
            print(f"[Scanner] Cannot open {os.path.basename(fpath)}: {e}")
            skipped["error"] += 1
            continue

        # ── Apply EXIF rotation so portrait photos are upright ────────────────
        try:
            pil_orig = _apply_exif_rotation(pil_orig)
        except Exception:
            pass

        orig_w, orig_h = pil_orig.size

        # ── Dimension check ───────────────────────────────────────────────────
        if orig_w < MIN_DIMENSION or orig_h < MIN_DIMENSION:
            skipped["dimension"] += 1
            continue

        # ── Screenshot check ──────────────────────────────────────────────────
        if _is_screenshot(orig_w, orig_h):
            skipped["screenshot"] += 1
            continue

        # ── Extract EXIF timestamp ─────────────────────────────────────────────
        timestamp = _get_exif_datetime(pil_orig)
        if timestamp is None:
            # Fallback: use file modification time
            mtime = os.path.getmtime(fpath)
            timestamp = datetime.fromtimestamp(mtime)

        # ── Extract EXIF GPS location (None if photo has no GPS) ───────────────
        gps = _get_exif_gps(pil_orig)

        # ── Resize for analysis (speed) ───────────────────────────────────────
        scale = min(1.0, MAX_LOAD_DIMENSION / max(orig_w, orig_h))
        if scale < 1.0:
            analysis_img = pil_orig.resize(
                (int(orig_w * scale), int(orig_h * scale)),
                Image.BILINEAR
            )
        else:
            analysis_img = pil_orig

        arr = np.asarray(analysis_img.convert("RGB"), dtype=np.float32)

        # ── Exposure check ────────────────────────────────────────────────────
        if not _exposure_ok(arr):
            skipped["exposure"] += 1
            continue

        # ── Sharpness check ────────────────────────────────────────────────────
        score = _sharpness_score(arr)
        if score < SHARPNESS_THRESHOLD:
            skipped["blurry"] += 1
            continue

        # ── All checks passed — store ─────────────────────────────────────────
        # Convert to RGB for consistency
        pil_rgb = pil_orig.convert("RGB")

        results.append(GalleryPhoto(
            pil       = pil_rgb,
            path      = fpath,
            filename  = os.path.basename(fpath),
            timestamp = timestamp,
            width     = orig_w,
            height    = orig_h,
            score     = score,
            gps       = gps,
        ))

    # ── Step 3: Sort by timestamp ─────────────────────────────────────────────
    results.sort(key=lambda p: p.timestamp)

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"[Scanner] Results: {len(results)} good photos kept")
    print(f"[Scanner] Skipped: "
          f"too small={skipped['size']}, "
          f"low-res={skipped['dimension']}, "
          f"screenshot={skipped['screenshot']}, "
          f"blurry={skipped['blurry']}, "
          f"exposure={skipped['exposure']}, "
          f"error={skipped['error']}")

    if progress_callback:
        progress_callback(
            len(all_paths), len(all_paths),
            f"Done — {len(results)} good photos found"
        )

    return results


# ── Thumbnail helper ───────────────────────────────────────────────────────────
def make_thumbnail_b64(pil_img: Image.Image, size: int = 120) -> str:
    """Convert a PIL image to a small base64 JPEG for UI display."""
    import base64
    thumb = pil_img.copy()
    thumb.thumbnail((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ── Quick test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\Public\Pictures"

    def progress(cur, total, msg):
        pct = int(cur / total * 100) if total > 0 else 0
        print(f"  [{pct:3d}%] {msg}")

    photos = scan_folder(folder, progress_callback=progress)
    print(f"\nFinal: {len(photos)} photos")
    for p in photos[:5]:
        print(f"  {p}")