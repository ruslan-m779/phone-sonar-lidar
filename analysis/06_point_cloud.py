"""Step 6d: how good is a 3D point cloud from the sonar, and how must the phone move?

A furnished simulated room is scanned in different ways, with perfect and with realistic tracking.
Two numbers per cloud: `correct`, the share of points within 10 cm of a true surface, and `covered`,
the share of all surfaces that have a point within 25 cm.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.mapping import profiles  # noqa: E402
from sonar.pointcloud import clean, confirmed, detect_points  # noqa: E402
from sonar.room_scan import (BoxRoom, cupboard, painting_scan, scan_recording, surfaces, tracking_error,  # noqa: E402
                             walk_scan)
from sonar.signals import WaveformSpec  # noqa: E402

ROOM = BoxRoom(panels=cupboard(0.6, 2.5, 1.6, 0.6, 2.0) + cupboard(3.2, 0, 1.0, 0.8, 0.75), furniture=20)
STOPS = [(1.4, 1.3, 1.3), (2.8, 1.6, 1.3)]
REALISTIC = dict(jitter=0.002, drift=0.05, heading=2.0, lever=0.01, clock=0.01)
SPOTS = [(1.2, 1.2, 1.2), (2.4, 1.2, 1.2), (2.9, 1.7, 1.2), (1.5, 1.7, 1.2)]
SCANS = {
    "turn at 2 spots, fixed height": lambda s: walk_scan(STOPS, seed=s),
    "turn at 2 spots, hand up and down 1.2 m": lambda s: walk_scan([(x, y, 1.2) for x, y, _ in STOPS], seed=s, wave=0.6,
                                                                   wave_period=4.0),
    "turn at 4 spots, hand up and down 1.2 m": lambda s: walk_scan(SPOTS, seed=s, wave=0.6, wave_period=4.0),
    "walk along the walls, fixed height": lambda s: painting_scan(ROOM.size, low=1.2, high=1.2, seed=s),
    "walk along the walls, up and down 1.4 m": lambda s: painting_scan(ROOM.size, seed=s),
}
# The rules of `clean` were chosen on the furnished room above, first scan. These scans were not used for that.
OTHER_ROOM = BoxRoom(size=(5.0, 3.8, 2.6), panels=cupboard(0, 1.0, 0.6, 1.8, 2.1) + cupboard(2.0, 3.0, 1.8, 0.8, 0.8),
                     furniture=20)
UNSEEN = [("same room", ROOM, 1), ("same room", ROOM, 2), ("other room", OTHER_ROOM, 3), ("other room", OTHER_ROOM, 4)]
CASES = {(scan, tracking): errors for scan in SCANS for tracking, errors in (("perfect", {}), ("realistic", REALISTIC))}


def nearest(a, b):
    """Distance from every point of a to the nearest of b."""
    return np.array([np.sqrt(np.min(np.sum((b - p) ** 2, axis=1))) for p in a]) if len(b) else np.full(len(a), np.inf)


def cloud_of(scan, errors, seed=0, room=ROOM):
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    P, _ = profiles(scan_recording(spec, 1.0, room, scan, seed=seed), spec, 1.0)
    p, u = tracking_error(scan, np.random.default_rng(100 + seed), **errors)
    p, u = p[:len(P)], u[:len(P)]
    return detect_points(P, p, u, spec), p


def score(points, truth):
    return {"points": len(points), "correct": round(float(np.mean(nearest(points, truth) < 0.10)), 3) if len(points) else 0,
            "covered": round(float(np.mean(nearest(truth, points) < 0.25)), 3)}


def run(case):
    scan = SCANS[case[0]](0)
    cloud, p = cloud_of(scan, CASES[case])
    truth = surfaces(ROOM)
    final = clean(cloud, p)
    np.savez(ROOT / "results" / f"cloud_{case[0].replace(' ', '_').replace(',', '')}_{case[1]}.npz", points=final.points,
             normals=final.normals, level=final.level, path=p)
    return case, {"duration_s": round(float(scan.time[-1])), "raw": score(cloud.points, truth),
                  "confirmed": score(cloud.points[confirmed(cloud)], truth), "final": score(final.points, truth)}


def run_unseen(case):
    name, room, seed = case
    cloud, p = cloud_of(painting_scan(room.size, seed=seed), REALISTIC, seed, room)
    final, truth = clean(cloud, p), surfaces(room)
    error = nearest(final.points, truth)
    np.savez(ROOT / "results" / f"cloud_unseen_{seed}.npz", points=final.points, normals=final.normals,
             level=final.level, path=p)
    size = np.array(room.size)
    out = np.any((final.points < -0.1) | (final.points > size + 0.1), axis=1)
    return f"{name}, scan {seed}", {**score(final.points, truth), "median_error_cm": round(100 * float(np.median(error)), 1),
                                    "outside": round(float(np.mean(out & (error > 0.1))), 3),
                                    "inside_wrong_20cm": round(float(np.mean(~out & (error > 0.2))), 3)}


def main():
    out = {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        for case, r in pool.map(run, CASES):
            out[" / ".join(case)] = r
            print(f"{case[0]:36s} {case[1]:10s} {r['duration_s']:4d} s   " + "   ".join(
                f"{k}: {v['points']:4d} points, {100 * v['correct']:3.0f}% correct, {100 * v['covered']:3.0f}% covered"
                for k, v in r.items() if k != "duration_s"), flush=True)
        out["unseen"] = dict(pool.map(run_unseen, UNSEEN))
        print(json.dumps(out["unseen"], indent=1))
    (ROOT / "docs/lab_report/point_cloud.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
