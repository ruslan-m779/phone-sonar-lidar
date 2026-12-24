"""Step 10: how good are the two real iPad scans? Flatness, doubled walls, the position jump, scan against scan.

Run: .venv/bin/python analysis/10_ipad_scans.py      (about 20 s; writes ipad_scans.json and a figure)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from sonar.lidar import align, distance, patches, read_ply, read_poses, turn_z, wall_angle

OUT = ROOT / "docs/lab_report"; A, B = (ROOT / f"data/ipad/room_20261221_{n}" for n in ("114309", "120810"))
p0, n0, _ = read_ply(f"{A}.ply"); p, n, _ = read_ply(f"{B}.ply")
T0, w0 = read_poses(f"{A}_poses.csv"); T, w = read_poses(f"{B}_poses.csv")
W = turn_z(-wall_angle(n0)); p0, n0, w0 = p0 @ W.T, n0 @ W.T, w0 @ W.T              # walls along x and y
R, t = align(p, n, p0, n0); p, n, w = p @ R.T + t, n @ R.T, w @ R.T + t             # scan 2 onto scan 1
low = np.median(p0[(n0[:, 2] > 0.95) & (p0[:, 2] < -1.2), 2])                        # floor = height 0
for q in (p0, p, w0, w): q[:, 2] -= low

# Walls: axis, side they face, and the box they lie in (m).
WALLS = {"left wall": (0, 1, (-1.8, -1.25), (-.8, 1.5), (1.2, 3.0)), "right wall": (0, -1, (1.8, 2.25), (-.8, 1.5), (1.0, 3.0)),
         "dividing wall": (1, -1, (.4, 2), (1.4, 2.0), (.9, 3.0)), "far wall": (1, -1, (-1, .3), (3.8, 4.5), (.1, 2.3)),
         "right wall, far part": (0, -1, (2.1, 2.7), (2.2, 4.1), (.9, 3.0)),
         "low ceiling": (2, -1, (-.8, .3), (1.7, 4.1), (2.0, 2.7)), "high ceiling": (2, -1, (-1.4, 2), (-.9, 1.6), (2.8, 3.6))}


def wall(q, m, name):
    axis, side, *box = WALLS[name]; k = side * m[:, axis] > 0.95
    for i, (lo, hi) in enumerate(box): k &= (q[:, i] > lo) & (q[:, i] < hi)
    return q[k, axis]


def place(h):
    if len(h) < 200: return None
    c, e = np.histogram(h, np.arange(h.min() - .01, h.max() + .02, .01)); g = h[np.abs(h - e[c.argmax()] - .005) < .04]
    return dict(position=float(np.median(g)), spread_mm=float(1482.6 * np.median(np.abs(g - np.median(g)))), points=len(g))


res = {}
for name, q, m, s in (("scan1", p0, n0, A), ("scan2", p, n, B)):
    a = patches(q, m); info = json.loads(Path(f"{s}.json").read_text())
    res[name] = dict(points=len(q), seconds=info["seconds"], images=info["depthImages"], jumps=info["positionJumps"],
                     pieces=len(a), spread_median_mm=1000 * np.median(a[:, 6]), spread_90_mm=1000 * np.percentile(a[:, 6], 90),
                     doubled_percent=100 * np.mean(a[:, 7] > 0), walls={k: place(wall(q, m, k)) for k in WALLS})
i, j = np.searchsorted(T, 192.4), np.searchsorted(T, 192.6)
res["jump"] = dict(time=192.5, shift_m=float(np.linalg.norm(w[j] - w[i])), to_start_m=float(np.linalg.norm(w[i] - w[0])))
k = np.random.default_rng(0).choice(len(p), 200000, replace=False); d = np.abs(distance(p[k], n[k], p0, n0)); ok = np.isfinite(d)
res["between"] = dict(median_mm=1000 * np.median(d[ok]), within_2cm=100 * np.mean(d[ok] < .02), within_5cm=100 * np.mean(d[ok] < .05))
pos = {k: v and v["position"] for k, v in res["scan1"]["walls"].items()}
res["sizes_scan1_m"] = {"width between left and right wall": pos["right wall"] - pos["left wall"],
                        "step in the right wall": pos["right wall, far part"] - pos["right wall"],
                        "step in the ceiling": pos["high ceiling"] - pos["low ceiling"], "height of the low ceiling": pos["low ceiling"]}
(OUT / "ipad_scans.json").write_text(json.dumps(res, indent=1, default=float) + "\n"); print(json.dumps(res, indent=1, default=float))

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C1, C2 = "#2a78d6", "#eb6834"
fig, ax = plt.subplots(1, 3, figsize=(11.5, 5.2), gridspec_kw=dict(width_ratios=[1.12, 1, 1.25]))
o = np.argsort(p0[:, 2]); o = o[p0[o, 2] < 2.2][::2]
s = ax[0].scatter(p0[o, 0], p0[o, 1], c=p0[o, 2], s=.12, cmap="viridis", rasterized=True, linewidths=0)
fig.colorbar(s, ax=ax[0], shrink=.6, label="height above the floor (m)")
ax[0].plot(w0[:, 0], w0[:, 1], "r", lw=.7, label="path of the iPad"); ax[0].legend(loc="upper right", fontsize=7)
ax[0].set_title("a) Scan 1 from above", loc="left")
for q, c, l in ((p, C2, "scan 2"), (p0, C1, "scan 1")):
    m = np.abs(q[:, 2] - 1.75) < .1; ax[1].scatter(q[m, 0], q[m, 1], s=.25, c=c, rasterized=True, linewidths=0); ax[1].scatter([], [], c=c, s=14, label=l)
ax[1].legend(loc="upper right", fontsize=7); ax[1].set_title("b) Both scans, 1.65 to 1.85 m high", loc="left")
for x in ax[:2]: x.set(aspect="equal", xlabel="x (m)", ylabel="y (m)", xlim=(-1.8, 2.6), ylim=(-1.3, 4.6))
bins = np.arange(3.85, 4.4, .01)
for q, m, c, l in ((p0, n0, C1, "scan 1"), (p, n, C2, "scan 2")):
    ax[2].hist(wall(q, m, "far wall"), bins, histtype="step", color=c, lw=2, label=l)
ax[2].set(xlabel="y (m)", ylabel="points per cm"); ax[2].legend(fontsize=8); ax[2].set_title("c) Far wall, seen side-on", loc="left")
fig.tight_layout(); fig.savefig(OUT / "fig/ipad_scans.pdf", dpi=220)
