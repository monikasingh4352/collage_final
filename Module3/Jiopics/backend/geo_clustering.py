"""
geo_clustering.py
═════════════════════════════════════════════════════════════════════════════
JioPics — EXIF Time + Location Clustering  (replaces CLIP semantic clustering)

WHAT THIS GIVES YOU
───────────────────
  1. _get_exif_gps(pil_img)        → (lat, lon) or None   [add to gallery_scanner.py]
  2. _haversine_km(a, b)           → distance between two GPS points in km
  3. cluster_by_time_and_location(photos) → list of clusters (event groups)

THE RULE
────────
  Two consecutive photos belong to the SAME event when they are close in
  BOTH time AND space. A new event starts when EITHER:
      • the time gap is larger than EVENT_GAP_MINUTES, OR
      • the location jumps more than EVENT_GAP_KM

  This handles real life well:
      • Same place, photos 20 min apart   → same event
      • Same place, photos 4 hours apart  → new event (time split)
      • 10 min apart but 50 km away       → new event (you travelled)

NO AI. Pure EXIF metadata + simple geometry.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

from PIL import Image, ExifTags


# ── Constants (tune these) ────────────────────────────────────────────────────
EVENT_GAP_MINUTES = 120     # >2h gap → new event (was 30 — raised to stop day-splitting)
EVENT_GAP_KM      = 2.0     # >2 km jump → new event (you moved to a new place)


# ── GPS tag lookup ────────────────────────────────────────────────────────────
_GPS_IFD_TAG = next(k for k, v in ExifTags.TAGS.items() if v == "GPSInfo")
_GPS_TAGS    = {v: k for k, v in ExifTags.GPSTAGS.items()}   # name → id


def _dms_to_decimal(dms, ref) -> float:
    """
    Convert EXIF GPS (degrees, minutes, seconds) + hemisphere ref to a
    single decimal degree value.
      dms = (degrees, minutes, seconds), each possibly a Rational
      ref = 'N' / 'S' / 'E' / 'W'
    """
    def _to_float(x):
        # EXIF rationals can be a tuple (num, den) or a Rational object
        try:
            return float(x)
        except (TypeError, ValueError):
            return float(x[0]) / float(x[1])

    deg = _to_float(dms[0])
    minute = _to_float(dms[1])
    sec = _to_float(dms[2])
    dec = deg + minute / 60.0 + sec / 3600.0

    if ref in ("S", "W"):          # southern / western hemisphere → negative
        dec = -dec
    return dec


def _get_exif_gps(pil_img: Image.Image) -> Optional[Tuple[float, float]]:
    """
    Extract (latitude, longitude) in decimal degrees from EXIF GPS data.
    Returns None if the photo has no GPS info (very common — not an error).

    ADD THIS to gallery_scanner.py alongside _get_exif_datetime().
    """
    try:
        exif = pil_img._getexif()
        if not exif:
            return None

        gps_info = exif.get(_GPS_IFD_TAG)
        if not gps_info:
            return None

        # Map numeric GPS tag ids → readable names
        def g(name):
            return gps_info.get(_GPS_TAGS.get(name))

        lat     = g("GPSLatitude")
        lat_ref = g("GPSLatitudeRef")
        lon     = g("GPSLongitude")
        lon_ref = g("GPSLongitudeRef")

        if not (lat and lat_ref and lon and lon_ref):
            return None

        latitude  = _dms_to_decimal(lat, lat_ref)
        longitude = _dms_to_decimal(lon, lon_ref)

        # Sanity check — reject impossible coordinates
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            return None

        return (latitude, longitude)

    except Exception:
        return None


# ── Distance between two GPS points ───────────────────────────────────────────
def _haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """
    Great-circle distance between two (lat, lon) points in kilometres.
    Standard haversine formula.
    """
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371.0  # Earth radius in km

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    h = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(h))


# ── The clustering function ───────────────────────────────────────────────────
def cluster_by_time_and_location(
    photos: list,
    gap_minutes: int = EVENT_GAP_MINUTES,
    gap_km: float = EVENT_GAP_KM,
) -> List[List[int]]:
   
    if not photos:
        return []

    clusters: List[List[int]] = []
    current  = [0]
    gap_time = timedelta(minutes=gap_minutes)

    for i in range(1, len(photos)):
        ts_prev = getattr(photos[i - 1], "timestamp", None)
        ts_curr = getattr(photos[i],     "timestamp", None)
        gps_prev = getattr(photos[i - 1], "gps", None)
        gps_curr = getattr(photos[i],     "gps", None)

        # ── Time test ──
        time_split = True
        if ts_prev and ts_curr:
            time_split = abs(ts_curr - ts_prev) > gap_time

        # ── Location test (only if BOTH have GPS) ──
        location_split = False
        if gps_prev and gps_curr:
            dist = _haversine_km(gps_prev, gps_curr)
            location_split = dist > gap_km

        # New event if EITHER condition triggers
        if time_split or location_split:
            clusters.append(current)
            current = [i]
        else:
            current.append(i)

    clusters.append(current)

    # Logging
    print(f"[Cluster] Time+Location → {len(clusters)} events")
    for ci, c in enumerate(clusters):
        ts = getattr(photos[c[0]], "timestamp", None)
        gps = getattr(photos[c[0]], "gps", None)
        date_str = ts.strftime("%Y-%m-%d %H:%M") if ts else "unknown"
        loc_str  = f"({gps[0]:.3f},{gps[1]:.3f})" if gps else "no-gps"
        print(f"  Event {ci+1}: {len(c)} photos — {date_str} {loc_str}")

    return clusters