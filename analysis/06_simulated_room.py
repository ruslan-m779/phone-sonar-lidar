"""Step 6a: how well can a hand-held sonar scan find the walls of a simulated room?

Every case changes one thing: tracking errors, the sweep, or the room. Three random scans each.
The noise of the phone's hand, the furniture and the tracking errors differ between scans.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")          # the cases already run side by side

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.mapping import box_truth, map_room, match, profiles  # noqa: E402
from sonar.room_scan import BoxRoom, hand_scan, scan_recording, tracking_error  # noqa: E402
from sonar.signals import WaveformSpec  # noqa: E402

SEEDS = 3
CENTRE = np.array([1.8, 1.4, 1.2])
CASES = {
    "perfect tracking": {},
    "jitter 1 mm": {"jitter": 0.001}, "jitter 2 mm": {"jitter": 0.002}, "jitter 3 mm": {"jitter": 0.003},
    "jitter 5 mm": {"jitter": 0.005}, "jitter 10 mm": {"jitter": 0.010},
    "drift 5 cm": {"drift": 0.05}, "drift 10 cm": {"drift": 0.10}, "drift 20 cm": {"drift": 0.20},
    "heading drift 3 deg": {"heading": 3.0}, "heading drift 10 deg": {"heading": 10.0},
    "speaker offset wrong by 2 cm": {"lever": 0.02},
    "clock offset 20 ms": {"clock": 0.02}, "clock offset 50 ms": {"clock": 0.05},
    "realistic": {"jitter": 0.002, "drift": 0.05, "heading": 2.0, "lever": 0.01, "clock": 0.01},
    "phase destroyed": {"phase": False},
    "held still at the ceiling and floor": {"still": True},
    "level turn only": {"scan": {"elevations": (0.0,), "caps": False}},
    "level turn, up and down": {"scan": {"elevations": (0.0,)}},
    "half a turn": {"scan": {"azimuths": (0.0, 180.0)}},
    "fast turn, 15 s": {"scan": {"seconds_per_turn": 15.0}},
    "arm 25 cm": {"scan": {"arm": 0.25}},
    "soft walls": {"room": {"reflection": 0.4}},
    "much furniture": {"room": {"furniture": 150, "cross_section": 0.05}},
    "large room": {"room": {"size": (6.5, 5.0, 2.6)}},
}


def run(job):
    name, seed = job
    case = dict(CASES[name])
    room = BoxRoom(**case.pop("room", {}))
    scan = hand_scan(CENTRE, seed=seed, **case.pop("scan", {}))
    phase, still = case.pop("phase", True), case.pop("still", False)
    if still:
        for part in (slice(-200, -100), slice(-100, None)):          # the last two times 4 s: up, down
            scan.position[part], scan.direction[part] = scan.position[part][0], scan.direction[part][0]
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    P, _ = profiles(scan_recording(spec, 1.0, room, scan, seed=seed), spec, 1.0)
    p, u = tracking_error(scan, np.random.default_rng(100 + seed), **case)
    if not phase:
        P = P * np.exp(2j * np.pi * np.random.default_rng(seed).random((len(P), 1)))
    walls, _ = map_room(P, p - CENTRE, u, spec)
    truth = box_truth(room.size, CENTRE)
    found = match(walls, truth)
    rest = [w for i, w in enumerate(walls) if i not in {v[0] for v in found.values()}]
    edges = [w for w in rest if w.kind == "edge"]
    return name, {"found": {k: [round(100 * v[1], 2), round(v[2], 2)] for k, v in found.items()},
                  "edges": len(edges), "wrong": len(rest) - len(edges)}


def main():
    jobs = [(name, seed) for name in CASES for seed in range(SEEDS)]
    workers = max(1, (os.cpu_count() or 2) // 2)
    results = {name: [] for name in CASES}
    with ProcessPoolExecutor(workers) as pool:
        for name, r in pool.map(run, jobs):
            results[name].append(r)
    out = {}
    print(f"{'case':30s} walls of 6   RMS error cm   largest   angle   edges  wrong")
    for name, rs in results.items():
        errors = np.array([e for r in rs for e, _ in r["found"].values()])
        angles = np.array([a for r in rs for _, a in r["found"].values()])
        out[name] = {"walls_found": np.mean([len(r["found"]) for r in rs]),
                     "rms_error_cm": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                     "largest_error_cm": float(np.abs(errors).max()) if len(errors) else None,
                     "rms_angle_deg": float(np.sqrt(np.mean(angles**2))) if len(angles) else None,
                     "edges": np.mean([r["edges"] for r in rs]), "wrong": np.mean([r["wrong"] for r in rs]),
                     "scans": rs}
        o = out[name]
        show = lambda k: f"{o[k]:8.1f}" if o[k] is not None else "       -"
        print(f"{name:30s} {o['walls_found']:8.1f}   {show('rms_error_cm')}   {show('largest_error_cm')} "
              f"{show('rms_angle_deg')} {o['edges']:6.1f} {o['wrong']:6.1f}")
    (ROOT / "docs/lab_report/room_simulation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
