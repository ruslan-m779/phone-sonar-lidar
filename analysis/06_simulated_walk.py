"""Step 6b: a simulated walk through two rooms, with realistic tracking errors, as a floor plan.

Writes docs/lab_report/fig/room_walk.pdf and docs/lab_report/room_walk.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.floorplan import draw_plan, floor_plan, heights, inside, map_spots  # noqa: E402
from sonar.mapping import box_truth, match, profiles  # noqa: E402
from sonar.plots import INK, plt  # noqa: E402
from sonar.room_scan import BoxRoom, scan_recording, tracking_error, walk_scan  # noqa: E402
from sonar.signals import WaveformSpec  # noqa: E402

ROOMS = [((0, 0, 0), BoxRoom(size=(4.2, 3.1, 2.5))), ((4.35, 0.2, 0), BoxRoom(size=(3.4, 2.8, 2.5)))]
STOPS = [(1.4, 1.65, 1.2), (3.1, 1.45, 1.2), (6.0, 1.5, 1.2)]
ERRORS = {"perfect tracking": {}, "realistic tracking": dict(jitter=0.002, drift=0.05, heading=2.0, lever=0.01, clock=0.01)}


def run(errors, seed=0):
    scan = walk_scan(STOPS, seed=seed)
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    P, _ = profiles(scan_recording(spec, 1.0, ROOMS, scan, seed=seed), spec, 1.0)
    p, u = tracking_error(scan, np.random.default_rng(100 + seed), **errors)
    plan = floor_plan(map_spots(P, p[:len(P)], u[:len(P)], spec))
    per_spot = []
    for s in plan.spots:
        true = scan.position[s.chirps].mean(axis=0)
        corner, room = min(ROOMS, key=lambda r: np.linalg.norm(true[:2] - r[0][:2] - np.array(r[1].size[:2]) / 2))
        found = match(s.walls, box_truth(room.size, true - corner))
        rest = len([w for i, w in enumerate(s.walls) if w.kind == "wall" and i not in {v[0] for v in found.values()}])
        per_spot.append({"found": {k: round(100 * v[1], 1) for k, v in found.items()}, "other": rest,
                         "height_m": None if None in heights(s) else round(sum(heights(s)), 3)})
    x, y = np.meshgrid(np.arange(-3, 12, 0.02), np.arange(-4, 7, 0.02))
    points = np.column_stack([x.ravel(), y.ravel()])
    truth = np.zeros(len(points), bool)
    for corner, room in ROOMS:
        truth |= np.all((points > corner[:2]) & (points < np.array(corner[:2]) + room.size[:2]), axis=1)
    got = inside(plan, points)
    return plan, p, {"spots": per_spot, "area_m2": round(float(got.sum() * 0.0004), 2),
                     "true_area_m2": round(float(truth.sum() * 0.0004), 2),
                     "overlap": round(float((got & truth).sum() / (got | truth).sum()), 3), "duration_s": float(scan.time[-1])}


def main():
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (name, errors) in zip(axes, ERRORS.items()):
        results = [run(errors, seed) for seed in range(3)]
        out[name] = [r for _, _, r in results]
        print(name)
        for r in out[name]:
            print("  ", json.dumps(r))
        draw_plan(ax, results[0][0], results[0][1])
        for corner, room in ROOMS:
            ax.add_patch(plt.Rectangle(corner[:2], *room.size[:2], fill=False, ec=INK, ls="--", lw=1.2, zorder=5))
        ax.set_title(name.capitalize())
        ax.set(xlim=(-1, 9), ylim=(-1, 4))
    axes[1].set_ylabel("")
    fig.savefig(ROOT / "docs/lab_report/fig/room_walk.pdf")
    fig.savefig(ROOT / "results/room_walk.png", dpi=130)
    (ROOT / "docs/lab_report/room_walk.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
