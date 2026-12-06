"""Two-level grouping from EXIF time + GPS (pilot finding: the 20 min / 300 m rule puts the
whole supermarket into a single session, so split on shelf segments instead).

store   : new when gap > store_gap_min minutes or jump > store_gap_m metres
session : new when gap > seg_gap_s seconds (also on every new store). Indoor GPS is too noisy for this
          level (pilot: 54 m jump within 2 s in one aisle), so distance is only used for stores unless seg_gap_m is set.
Images without a timestamp each get their own session (flagged as 'notime').
"""
import math
from datetime import datetime


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def _f(x):
    return float(x) if x not in ("", None) else None


def assign_sessions(rows, store_gap_min=20, store_gap_m=100, seg_gap_s=90, seg_gap_m=None):
    """rows: dicts with stem, datetime (iso), lat, lon. Adds session, store, dt_prev_s, dist_prev_m in place.
    Returns rows sorted by time."""
    timed = [r for r in rows if r.get("datetime")]
    untimed = [r for r in rows if not r.get("datetime")]
    timed.sort(key=lambda r: (r["datetime"], r["stem"]))
    store = sess = 0
    prev = None
    for r in timed:
        t = datetime.fromisoformat(r["datetime"])
        dt = dist = None
        if prev is not None:
            dt = (t - prev[0]).total_seconds()
            if _f(r.get("lat")) is not None and prev[1] is not None:
                dist = haversine_m(prev[1], prev[2], _f(r["lat"]), _f(r["lon"]))
            if dt > store_gap_min * 60 or (dist is not None and dist > store_gap_m):
                store += 1; sess += 1
            elif dt > seg_gap_s or (seg_gap_m and dist is not None and dist > seg_gap_m):
                sess += 1
        r["store"], r["session"] = f"store{store:02d}", f"s{sess:03d}"
        r["dt_prev_s"] = "" if dt is None else round(dt, 1)
        r["dist_prev_m"] = "" if dist is None else round(dist, 1)
        prev = (t, _f(r.get("lat")), _f(r.get("lon")))
    for i, r in enumerate(untimed):
        r["store"], r["session"], r["dt_prev_s"], r["dist_prev_m"] = "notime", f"notime{i:03d}", "", ""
    return timed + untimed
