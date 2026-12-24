"""Lay the sonar room scan over the iPad's LiDAR scan and measure how well they agree.

Usage: python analysis/13_sonar_on_lidar.py
Needs results/20261218_152844_pulses_cloud.npz (06_room_scan.py with 9 s windows) and data/ipad/room_20261221_114309.ply.

The sonar cloud is only turned about the vertical and shifted, never stretched. The four numbers are fitted to the
agreement itself, so the result shows whether the shapes match, not whether either scan is correct in absolute terms.
As a control, the same fit starts from the three wrong turns of the walls (90, 180 and 270 degrees).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.lidar import read_ply, turn_z, wall_angle  # noqa: E402
from sonar.plots import MUTED, ORANGE, plt  # noqa: E402

CELL = 0.03         # m


class Surfaces:
    """Distance from any place to the nearest LiDAR surface, also separately for walls along x, along y, and level ones."""

    def __init__(self, p, n):
        self.low = p.min(0) - 1
        self.shape = np.ceil((np.ptp(p, axis=0) + 2) / CELL).astype(int)
        self.any = self._distance(p)
        self.facing = [self._distance(p[np.abs(n[:, a]) > 0.85]) for a in range(3)]

    def _distance(self, p):
        count = np.zeros(self.shape, np.uint32)
        np.add.at(count, tuple(((p - self.low) / CELL).astype(int).T), 1)
        return distance_transform_edt(count < 5) * CELL

    def look_up(self, field, q):
        i = np.floor((q - self.low) / CELL).astype(int)
        ok = ((i >= 0) & (i < self.shape)).all(1)
        out = np.full(len(q), np.inf)
        out[ok] = field[tuple(i[ok].T)]
        return out


def move(v, p):
    return p @ turn_z(v[0]).T + v[1:]


def fit(surfaces, p, n, quarter):
    """Heading and shift that bring the sonar points onto surfaces with a similar direction."""
    axis = np.abs(n).argmax(1)
    good = np.abs(n).max(1) > 0.9
    p, axis = p[good], axis[good]
    if quarter % 2:
        axis = np.array([1, 0, 2])[axis]

    def cost(v, p, axis, cap):
        q, d = move(v, p), np.empty(len(p))
        for a in range(3):
            d[axis == a] = surfaces.look_up(surfaces.facing[a], q[axis == a])
        return np.mean(np.minimum(d, cap) ** 2) / cap ** 2

    few = np.random.default_rng(0).choice(len(p), 1000, replace=False)
    turn = quarter * np.pi / 2
    starts = sorted((cost([turn, x, y, z], p[few], axis[few], 0.4), x, y, z) for x in np.arange(-3, 4.1, 0.2)
                    for y in np.arange(-3, 6.1, 0.2) for z in (0.6, 0.8, 1.0, 1.2, 1.4))
    results = []
    for start in starts[:4]:
        v = np.array([turn, *start[1:]])
        for cap in (0.4, 0.2, 0.15):
            simplex = v + np.vstack([np.zeros(4), np.diag([0.03, 0.08, 0.08, 0.08])])
            v = minimize(cost, v, args=(p, axis, cap), method="Nelder-Mead", options={"initial_simplex": simplex}).x
        results.append((cost(v, p, axis, 0.2), *v))
    return np.array(min(results)[1:])


def main():
    p, n, _ = read_ply(ROOT / "data/ipad/room_20261221_114309.ply")
    turn = turn_z(-wall_angle(n)).T
    p, n = p @ turn, n @ turn
    level = p[n[:, 2] > 0.95, 2]
    p[:, 2] -= np.median(level[level < np.percentile(level, 5) + 0.1])        # floor at z = 0
    scan = np.load(ROOT / "results/20261218_152844_pulses_cloud.npz")
    turn = turn_z(-wall_angle(scan["normals"])).T
    s, m, path = scan["points"] @ turn, scan["normals"] @ turn, scan["path"] @ turn
    surfaces, report, best = Surfaces(p, n), {"points": len(s), "headings": []}, None
    for quarter in range(4):
        v = fit(surfaces, s, m, quarter)
        d = surfaces.look_up(surfaces.any, move(v, s))
        row = {"start_deg": 90 * quarter, "turn_deg": float(np.degrees(v[0])), "shift_m": v[1:].round(3).tolist(),
               "median_cm": float(100 * np.median(d))}
        row |= {f"within_{r}cm_percent": float(100 * np.mean(d <= r / 100)) for r in (5, 10, 20)}
        facing, axis = np.empty(len(s)), np.abs(m @ turn_z(v[0]).T).argmax(1)
        for a in range(3):
            facing[axis == a] = surfaces.look_up(surfaces.facing[a], move(v, s)[axis == a])
        row["same_direction_within_10cm_percent"] = float(100 * np.mean(facing <= 0.1))
        report["headings"].append(row); print(row)
        if best is None or row["within_10cm_percent"] > best[0]:
            best = row["within_10cm_percent"], v
    q, path = move(best[1], s), move(best[1], path)
    (ROOT / "docs/lab_report/sonar_on_lidar.json").write_text(json.dumps(report, indent=1))

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=[1, 1.35])
    some = np.random.default_rng(0).permutation(len(p))[:250_000]
    p = p[some]
    wall = (p[:, 2] > 0.3) & (p[:, 2] < 2.2)
    upright = np.abs(m[:, 2]) < 0.3
    style = {"linestyle": "none", "marker": ".", "markeredgewidth": 0, "rasterized": True}
    left.plot(*p[wall][:, :2].T, color="#b4b4b4", markersize=1, **style)
    left.plot(*path[:, :2].T, color="#257de0", linewidth=0.6, alpha=0.6)
    left.plot(*q[upright][:, :2].T, color=ORANGE, markersize=3, **style)
    right.plot(p[:, 1], p[:, 2], color="#b4b4b4", markersize=1, **style)
    right.plot(q[:, 1], q[:, 2], color=ORANGE, markersize=3, **style)
    left.set(title="a) From above, walls and furniture", xlabel="x (m)", ylabel="y (m)", xlim=(-2, 3), ylim=(-1.5, 5.5))
    right.set(title="b) From the side", xlabel="y (m)", ylabel="Height above the floor (m)", xlim=(-1.5, 5.5), ylim=(-0.3, 3.6))
    for ax in (left, right):
        ax.set_aspect("equal")
    handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=5, color=c, label=t)
               for c, t in (("#b4b4b4", "iPad LiDAR"), (ORANGE, "iPhone sonar"))]
    handles.append(plt.Line2D([], [], color="#257de0", linewidth=1, label="path of the iPhone (a)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    outside = ((q[:, 1] < -1.5) | (q[:, 1] > 5.5) | (q[:, 2] < -0.3) | (q[:, 2] > 3.6)).mean()
    print(f"{100 * outside:.1f}% of the sonar points lie outside panel b")
    fig.savefig(ROOT / "docs/lab_report/fig/sonar_on_lidar.pdf")
    fig.savefig(ROOT / "results/sonar_on_lidar.png")


if __name__ == "__main__":
    main()
