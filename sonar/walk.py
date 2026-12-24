"""Path and velocity of a finished live session, for the app's results screen.

ios/Sonar/WalkResult.swift is a port. tests/test_walk.py compares both.

Input, per chirp: the distance shown by the app (NaN if nobody was seen) and whether it moved.
  path      running median of the distance over 2 half_path + 1 chirps (1 s)
  velocity  slope of a straight line fitted to the path over 2 half_fit + 1 chirps (2 s),
            only where motion was seen. Positive: away from the phone. With 1 s, steps in the
            path of recording E gave false peaks of up to 1.6 m/s.
The sonar measures range only, so this is the velocity towards or away from the phone.
"""
import numpy as np

HALF_PATH, HALF_FIT = 12, 25
WALKING = 0.15          # m/s: slower than this does not count as walking


def path(distance, half=HALF_PATH):
    distance = np.asarray(distance, float)
    out = np.full(len(distance), np.nan)
    for i in np.flatnonzero(np.isfinite(distance)):
        near = distance[max(0, i - half):i + half + 1]
        near = np.sort(near[np.isfinite(near)])
        out[i] = near[len(near) // 2]
    return out


def velocity(path, moving, period, half=HALF_FIT):
    out = np.full(len(path), np.nan)
    n = np.arange(-half, half + 1)
    for i in range(half, len(path) - half):
        if moving[i]:
            # NaN if the person was not seen during the whole window.
            out[i] = np.sum(n * path[i - half:i + half + 1]) / np.sum(n**2) / period
    return out


def summary(path, velocity, moving, period):
    """Times in s, distances in m, speed in m/s. NaN if there is nothing to report."""
    seen = path[np.isfinite(path)]
    speed = np.abs(velocity[np.isfinite(velocity)])
    walking = np.sort(speed[speed >= WALKING])
    return {"duration": len(path) * period, "moving": float(np.sum(moving) * period),
            "nearest": float(seen.min()) if len(seen) else np.nan,
            "farthest": float(seen.max()) if len(seen) else np.nan,
            "typical_speed": float(walking[len(walking) // 2]) if len(walking) else np.nan}
