"""Step 8: what would show more detail, such as furniture? Other chirps, longer windows or other movement?

The real hand movement of the first room scan (its 248 s without tracking loss) is replayed in a simulated
room of similar size with a TV, a sofa and a cabinet. One thing is changed at a time.
Scores: `correct` as in 06_point_cloud.py. `furniture`: share of the furniture faces with a point within
15 cm. `objects`: share of 20 small objects with a point within 15 cm.
The same cloud is also made from the real recording with a longer window (no truth there, only the
spread of the points on two walls).

The last part scans only the area of the TV, slowly or quickly, with and without the TV in the room.

Usage: python analysis/08_detail.py        (needs data/20261218_152844_pulses.*, about 80 minutes of computing)
       python analysis/08_detail.py tv     only the last part, a few minutes
"""
import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
from sonar.detection import speed_of_sound  # noqa: E402
from sonar.mapping import profiles  # noqa: E402
from sonar.pointcloud import clean, detect_points  # noqa: E402
from sonar.poses import at_chirps, load_poses  # noqa: E402
from sonar.recording import load  # noqa: E402
from sonar.room_scan import BoxRoom, Scan, cupboard, painting_scan, scan_recording, surfaces, tracking_error  # noqa: E402
from sonar.signals import WaveformSpec, chirp  # noqa: E402

study = importlib.import_module("06_point_cloud")
NAME = ROOT / "data/20261218_152844_pulses"
PART = slice(100, 6300)                               # chirps of the real scan without any loss or jump
TURN = np.radians(28.5)                               # the room in the tracking frame, from 07_first_room_scan.py
CORNER = np.array([1.80, 1.74, 1.25])                 # position of the tracking origin in the simulated room
SIZE = (3.77, 5.6, 2.6)
# TV: a flat face 1.2 x 0.7 m, 35 cm in front of the wall. Cabinet and sofa are boxes.
TV = (((3.42, 3.2, 0.8), (0, 1.2, 0), (0, 0, 0.7)),)
FACES = TV + cupboard(0, 0.4, 0.5, 1.2, 1.9) + cupboard(1.0, 0, 1.8, 0.85, 0.8)
BANDS = {r["band"]: r for r in json.loads((ROOT / "docs/lab_report/band_choice.json").read_text())["bands"]}
DIRECT = 0.3


def spec_of(band, period, count):
    f0, f1 = (1000 * float(v) for v in band.split("-"))
    return WaveformSpec(48000, f0, f1, 0.010, period, 0.5, 0.9, count)


def noise_for(band, measured):
    """White noise that gives the measured signal-to-noise ratio of this band (sweep in docs/lab_report).

    The level of 7-12 kHz comes from the direct sound, the other bands relative to it from their echoes.
    measured=False: as strong as 7-12 kHz, an ideal phone."""
    energy = DIRECT**2 * np.sum(chirp(spec_of("7-12", 0.04, 1)) ** 2)
    loss = BANDS["7-12"]["echo_db"] - BANDS[band]["echo_db"] if measured else 0.0
    return float(np.sqrt(energy / 10 ** ((BANDS["7-12"]["direct_db"] - loss) / 10)))


def real_movement(period):
    rec = load(NAME.with_suffix(".json"))
    _, start = profiles(rec.samples[:48000 * 30], rec.spec, rec.lead_in)
    count = PART.stop
    position, direction, _, _ = at_chirps(load_poses(f"{NAME}_poses.csv"), rec.meta, rec.spec, start, count)
    c, s = np.cos(TURN), np.sin(TURN)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    p, u = position[PART] @ turn + CORNER, direction[PART] @ turn
    t = np.arange(len(p)) * rec.spec.period
    new = np.arange(0, t[-1], period)
    p, u = (np.column_stack([np.interp(new, t, v[:, i]) for i in range(3)]) for v in (p, u))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return Scan(new, p, u, p - 0.5 * u * [1, 1, 0])


def painted(period):
    return painting_scan(SIZE, period=period, seed=1)


# name: (movement, band, measured loudness, period s, window s, step of the first search in degrees)
CASES = {
    "as now": (real_movement, "7-12", True, 0.04, 3, 5.0),
    "higher band 14-18 kHz, ideal phone": (real_movement, "14-18", False, 0.04, 3, 3.0),
    "higher band 14-18 kHz, this phone": (real_movement, "14-18", True, 0.04, 3, 3.0),
    "wider band 5-12 kHz": (real_movement, "5-12", True, 0.04, 3, 5.0),
    "twice as many chirps": (real_movement, "7-12", True, 0.02, 3, 5.0),
    "longer window, 9 s": (real_movement, "7-12", True, 0.04, 9, 3.0),
    "wide, steady movement": (painted, "7-12", True, 0.04, 3, 5.0),
    "wide, steady movement, 3 degree search": (painted, "7-12", True, 0.04, 3, 3.0),
    "wide, steady movement, longer window, 9 s": (painted, "7-12", True, 0.04, 9, 3.0),
    "wide movement and 14-18 kHz, this phone": (painted, "14-18", True, 0.04, 3, 3.0),
}


def run(name):
    movement, band, measured, period, seconds, step = CASES[name]
    scan = movement(period)
    spec = spec_of(band, period, len(scan.time))
    room = BoxRoom(size=SIZE, panels=FACES, furniture=20, noise_rms=noise_for(band, measured))
    P, _ = profiles(scan_recording(spec, 1.0, room, scan, seed=1), spec, 1.0)
    p, u = tracking_error(scan, np.random.default_rng(101), **study.REALISTIC)
    p, u = p[:len(P)], u[:len(P)]
    window, hop = int(round(seconds / period)), int(round(1 / period))
    # With half the period only echoes from up to 2.8 m arrive before the next chirp.
    raw = detect_points(P, p, u, spec, window=window, hop=hop, r_max=min(6.0, 171.5 * period - 0.6), step_degrees=step)
    cloud = clean(raw, p, window, hop)
    objects = np.random.default_rng(1).uniform(0.02, 0.98, (20, 3)) * SIZE * [1, 1, 0.5]
    faces = surfaces(room)[len(surfaces(BoxRoom(size=SIZE))):]
    tv = faces[:len(surfaces(BoxRoom(size=SIZE, panels=TV))) - len(surfaces(BoxRoom(size=SIZE)))]
    near = lambda target: round(float(np.mean(study.nearest(target, cloud.points) < 0.15)), 3)
    truth = np.vstack([surfaces(room), objects])
    spread = [np.ptp(p[a:a + window], axis=0) for a in range(0, len(p) - window, window)]
    np.savez(ROOT / "results" / f"detail_{list(CASES).index(name)}.npz", points=cloud.points, path=p)
    return name, {"duration_s": round(float(scan.time[-1])), "noise_rms": round(room.noise_rms, 5),
                  "antenna_m": round(float(np.median(np.linalg.norm(spread, axis=1))), 2),
                  "points": len(cloud), "correct": round(float(np.mean(study.nearest(cloud.points, truth) < 0.10)), 3),
                  "covered": round(float(np.mean(study.nearest(surfaces(room), cloud.points) < 0.25)), 3),
                  "furniture": near(faces), "tv": near(tv), "objects": near(objects)}


def real(seconds):
    """The real recording with another window. Spread: 10 to 90 % of the points of one wall, along its normal."""
    rec = load(NAME.with_suffix(".json"))
    P, start = profiles(rec.samples, rec.spec, rec.lead_in)
    p, u, _, _ = at_chirps(load_poses(f"{NAME}_poses.csv"), rec.meta, rec.spec, start, len(P))
    P, p, u = P[PART].copy(), p[PART], u[PART]
    window = int(seconds * 25)
    raw = detect_points(P, p, u, rec.spec, speed_of_sound(rec.meta["temperatureC"]), window=window,
                        step_degrees=5.0 if seconds <= 3 else 3.0)
    cloud = clean(raw, p, window, 25)
    c, s = np.cos(TURN), np.sin(TURN)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q, n = cloud.points @ turn, cloud.normals @ turn
    np.savez(ROOT / "results" / f"detail_real_{seconds}s.npz", points=q, normals=n, path=p @ turn)
    out = {"points": len(cloud), "raw": len(raw)}
    for wall, axis, sign, low, high in (("left", 0, -1, -2.0, -1.6), ("right", 0, 1, 1.5, 1.85), ("near", 1, -1, -1.95, -1.5)):
        on = (n[:, axis] * sign > 0.94) & (q[:, axis] > low) & (q[:, axis] < high) & (np.abs(q[:, 2]) < 1)
        out[wall] = {"points": int(on.sum()), "spread_cm": round(float(100 * np.ptp(np.percentile(q[on, axis], (10, 90)))), 1) if on.sum() > 9 else None}
    return f"real recording, window {seconds} s", out


def look_at_tv(case):
    """Walks past the TV at 2.4 m and back, the phone going up and down between 0.7 and 1.6 m."""
    speed, band, present, seed = case
    y = np.arange(4.6, 3.0, -speed * 0.04)
    y = np.concatenate([y, y[::-1]])
    t = np.arange(len(y)) * 0.04
    hand = 0.01 * np.column_stack([np.sin(2 * np.pi * f * t + seed) for f in (0.31, 0.53, 0.83)])      # 7 mm RMS
    p = np.column_stack([np.full(len(y), 1.0), y, 1.15 + 0.45 * np.sin(2 * np.pi * t / 4)]) + hand
    u = np.array([1.0, 0, 0]) + 5 * hand[:, ::-1]                                                     # 2 degrees
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    scan = Scan(t, p, u, p - [0.5, 0, 0])
    spec = spec_of(band, 0.04, len(t))
    room = BoxRoom(size=SIZE, panels=FACES if present else FACES[1:], furniture=20, noise_rms=noise_for(band, True))
    P, _ = profiles(scan_recording(spec, 1.0, room, scan, seed=seed), spec, 1.0)
    p, u = tracking_error(scan, np.random.default_rng(100 + seed), **study.REALISTIC)
    p, u = p[:len(P)], u[:len(P)]
    cloud = clean(detect_points(P, p, u, spec, step_degrees=3.0), p)
    q = cloud.points
    on = (np.abs(q[:, 0] - 3.42) < 0.15) & (q[:, 1] > 3.1) & (q[:, 1] < 4.5) & (q[:, 2] > 0.7) & (q[:, 2] < 1.6)
    face = surfaces(BoxRoom(size=SIZE, panels=TV))[len(surfaces(BoxRoom(size=SIZE))):]
    seen = float(np.mean(study.nearest(face, q[on]) < 0.15)) if on.any() else 0.0
    return case, {"duration_s": round(float(t[-1])), "points_on_tv": int(on.sum()), "tv_covered": round(seen, 2)}


def tv():
    cases = [(speed, band, present, seed) for speed in (0.25, 0.1, 0.05) for band in ("7-12", "14-18")
             for present in (True, False) for seed in (1, 2, 3)]
    out = {}
    with ProcessPoolExecutor(5) as pool:
        for (speed, band, present, seed), r in pool.map(look_at_tv, cases):
            key = f"{speed} m/s, {band} kHz, {'TV' if present else 'no TV'}"
            out.setdefault(key, []).append(r)
    for key, rows in out.items():
        print(f"{key:30s} {rows[0]['duration_s']:3d} s  points {[r['points_on_tv'] for r in rows]}  covered {[r['tv_covered'] for r in rows]}")
    return out


def main():
    path = ROOT / "docs/lab_report/detail.json"
    if "tv" in sys.argv[1:]:
        out = json.loads(path.read_text())
        out["tv"] = tv()
        path.write_text(json.dumps(out, indent=1))
        return
    out = {"tv": tv()}
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) // 2))) as pool:
        jobs = [pool.submit(real, s) for s in (3, 9)] + [pool.submit(run, n) for n in CASES]
        for job in jobs:
            name, r = job.result()
            out[name] = r
            print(name, r, flush=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
