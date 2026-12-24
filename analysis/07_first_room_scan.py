"""Step 7: the first real room scan. Do surfaces that were scanned more than once stay in place?

Run after: python analysis/06_room_scan.py data/20261218_152844_pulses.json
Writes fig/real_cloud.pdf, docs/lab_report/first_room_scan.json and, again, the 3D page from the saved cloud.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.plots import INK, plt  # noqa: E402
from sonar.pointcloud import Cloud, along_walls  # noqa: E402
from sonar.viewer import colours, save_page, save_ply  # noqa: E402

NAME = "20261218_152844_pulses"
# Surfaces chosen by eye in the cloud: name, axis of the normal and its sign, and the range (m) along x, y and z.
SURFACES = [("Left wall", 0, -1, (-2.0, -1.6), (-1.2, 2.8), (-1, 1)), ("Right wall, near part", 0, 1, (1.5, 1.8), (-1.5, 1.4), (-1, 1)),
            ("Right wall, far part", 0, 1, (1.8, 2.2), (1.5, 3.0), (-1, 1)), ("Near wall", 1, -1, (-1.2, 1.6), (-1.9, -1.5), (-1, 1)),
            ("Ceiling, near part", 2, 1, (-2, 2), (-1.9, 1.2), (1.9, 2.3)), ("Ceiling, far part", 2, 1, (-2, 2), (1.5, 3.5), (1.25, 1.6))]


def main():
    d = np.load(ROOT / f"results/{NAME}_cloud.npz")
    cloud = Cloud(d["points"], d["normals"], d["level"], np.zeros(len(d["points"]), int))
    turn = along_walls(cloud).T
    p, n, path, time = cloud.points @ turn, cloud.normals @ turn, d["path"] @ turn, d["time"]
    rgb = colours(p)
    save_ply(ROOT / f"results/{NAME}_cloud.ply", p, rgb)
    save_page(ROOT / f"results/{NAME}_cloud.html", p, rgb, path, "Sonar scan 2026-12-18", seen=time, times=d["path_time"])

    out = {"points": len(p)}
    for name, axis, sign, *box in SURFACES:
        on = n[:, axis] * sign > 0.94
        for i, (a, b) in enumerate(box):
            on &= (p[:, i] > a) & (p[:, i] < b)
        # A pass ends when the surface was not seen for 40 s.
        t = np.sort(np.unique(time[on]))
        passes = np.split(t, np.flatnonzero(np.diff(t) > 40) + 1)
        rows = []
        for part in passes:
            here = on & (time >= part[0]) & (time <= part[-1])
            if here.sum() >= 10:
                rows.append({"time_s": round(float(part[0])), "points": int(here.sum()), "median_m": round(float(np.median(p[here, axis])), 3)})
        out[name] = {"points": int(on.sum()), "median_m": round(float(np.median(p[on, axis])), 3), "passes": rows}
        print(name, out[name]["median_m"], [(r["time_s"], r["points"], r["median_m"]) for r in rows])
    (ROOT / "docs/lab_report/first_room_scan.json").write_text(json.dumps(out, indent=1))

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), width_ratios=(1, 1.35))
    for ax, (i, j), labels in ((axes[0], (0, 1), ("x (m)", "y (m)")), (axes[1], (1, 2), ("y (m)", "Height above the start z (m)"))):
        dots = ax.scatter(p[:, i], p[:, j], c=time, s=3, cmap="viridis", linewidths=0, rasterized=True)
        ax.set(aspect="equal", xlabel=labels[0], ylabel=labels[1])
    axes[0].plot(path[:, 0], path[:, 1], color=INK, lw=0.4)
    axes[0].set(title="From above", xlim=(-2.8, 4.3), ylim=(-3, 5))
    axes[1].set(title="From the right side", xlim=(-3, 5), ylim=(-2.3, 3.2))
    fig.colorbar(dots, ax=axes[1], label="Time of the measurement (s)", orientation="horizontal", shrink=0.8)
    fig.savefig(ROOT / "docs/lab_report/fig/real_cloud.pdf")
    fig.savefig(ROOT / "results/real_cloud.png", dpi=110)


if __name__ == "__main__":
    main()
