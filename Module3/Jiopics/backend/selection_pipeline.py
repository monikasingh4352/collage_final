"""
selection_pipeline.py
──────────────────────────────────────────────────────────────────────────────
JioPics — Photo Selection Pipeline  (CLIP-free)

Takes the clean list from gallery_scanner.py and picks the best N photos
for a collage using EXIF time + location clustering and quality ranking.

PIPELINE STAGES
───────────────
  1. Event Clustering  — group by EXIF time gaps AND GPS location jumps
  2. Best Per Cluster  — pick highest quality photo as event thumbnail
  3. Quality Selection — final N photos ranked by quality score

No CLIP. No semantic embeddings. No heavy AI model in this file.
Clustering is pure EXIF metadata; selection is pure quality ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List

import numpy as np
from PIL import Image

from geo_clustering import cluster_by_time_and_location

# ── Constants ──────────────────────────────────────────────────────────────────
MIN_EVENT_PHOTOS = 3       # clusters smaller than this are skipped


# ── Event data structure (for UI) ─────────────────────────────────────────────

@dataclass
class PhotoEvent:
    event_id:   int
    date_str:   str           # e.g. "Jan 15, 2025"
    time_str:   str           # e.g. "3:45 PM"
    n_photos:   int
    thumbnail:  str           # base64 JPEG of best photo in event
    photo_idxs: List[int]     # indices into the full photos list


# ── Public API ─────────────────────────────────────────────────────────────────

def build_events(photos: list) -> List[PhotoEvent]:
    """
    Build the event list shown in the UI grid.
    Called once after gallery scan completes.

    Clusters photos by EXIF time + GPS location (no CLIP).
    Returns list of PhotoEvent objects sorted by date (most recent first).
    """
    if not photos:
        return []

    print(f"[Events] Building events from {len(photos)} photos...")

    # Cluster by EXIF time + location — no embeddings, no CLIP
    clusters = cluster_by_time_and_location(photos)

    # Build event objects
    events = []
    for ci, cluster in enumerate(clusters):
        if not cluster:
            continue

        # Skip events with fewer than MIN_EVENT_PHOTOS — not meaningful for a collage
        if len(cluster) < MIN_EVENT_PHOTOS:
            print(f"[Events] Skipping cluster {ci} — only {len(cluster)} photo(s)")
            continue

        # Representative photo = highest quality in cluster
        best_idx   = max(cluster, key=lambda i: getattr(photos[i], 'score', 0.3))
        best_photo = photos[best_idx]

        # Thumbnail
        from gallery_scanner import make_thumbnail_b64
        thumb = make_thumbnail_b64(best_photo.pil, size=150)

        # Date string
        ts = getattr(best_photo, 'timestamp', datetime.now())
        date_str = ts.strftime("%b %d, %Y")
        time_str = ts.strftime("%I:%M %p")

        events.append(PhotoEvent(
            event_id   = ci,
            date_str   = date_str,
            time_str   = time_str,
            n_photos   = len(cluster),
            thumbnail  = thumb,
            photo_idxs = cluster,
        ))

    # Most recent event first
    events.sort(key=lambda e: e.event_id, reverse=True)

    print(f"[Events] Built {len(events)} events")
    return events


def select_for_collage(
    photos:     list,
    photo_idxs: List[int],
    n_slots:    int,
    lambda_mmr: float = 0.6,   # kept for API compatibility; unused without CLIP
) -> List[Image.Image]:
    """
    From a specific event (photo_idxs), pick the best n_slots photos
    by quality score (highest first). No CLIP, no MMR diversity.

    Parameters
    ----------
    photos      : full list of GalleryPhoto from gallery_scanner
    photo_idxs  : indices of photos in this event (from PhotoEvent.photo_idxs)
    n_slots     : how many photos the template needs
    lambda_mmr  : ignored (kept so existing callers don't break)

    Returns
    -------
    List of up to n_slots PIL images, ready for build_collage()
    """
    event_photos = [photos[i] for i in photo_idxs]

    # Reject events with fewer than MIN_EVENT_PHOTOS
    if len(event_photos) < MIN_EVENT_PHOTOS:
        print(f"[Select] Event has only {len(event_photos)} photos — minimum is {MIN_EVENT_PHOTOS}")
        return []

    if len(event_photos) <= n_slots:
        # Not enough photos for all slots — return all of them
        print(f"[Select] Only {len(event_photos)} photos for {n_slots} slots — using all")
        return [p.pil for p in event_photos]

    # Rank by quality score, highest first, take the top n_slots
    ranked = sorted(
        range(len(event_photos)),
        key=lambda i: getattr(event_photos[i], 'score', 0.3),
        reverse=True,
    )
    selected_idx = ranked[:n_slots]

    print(f"[Select] Picked top {len(selected_idx)} of {len(event_photos)} by quality")
    for rank, i in enumerate(selected_idx, 1):
        p = event_photos[i]
        print(f"  Pick {rank}: {getattr(p,'filename','?')} "
              f"(quality={getattr(p,'score',0):.2f})")

    return [event_photos[i].pil for i in selected_idx]