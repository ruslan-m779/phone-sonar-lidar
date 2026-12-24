"""Step 6d: figures and example page of the point cloud, from the files that 06_point_cloud.py wrote."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from sonar.plots import BLUE, INK, MUTED, ORANGE, plt  # noqa: E402
from sonar.viewer import box_outline, colours, save_page, save_ply  # noqa: E402

study = importlib.import_module("06_point_cloud")


def outline(room):
    """Edges of the room and of the furniture."""
    lines = box_outline(room.size)
    for corner, a, b in room.panels:
        c, a, b = (np.array(v, float) for v in (corner, a, b))
        lines += [(c, c + a), (c, c + b), (c + a, c + a + b), (c + b, c + a + b)]
    return lines


def main():
    room = study.OTHER_ROOM
    data = np.load(ROOT / "results/cloud_unseen_3.npz")
    points, rgb, edges = data["points"], colours(data["points"]), outline(room)
    save_ply(ROOT / "results/simulated_example.ply", points, rgb)
    save_page(ROOT / "results/simulated_example.html", points, rgb, data["path"], "Simulated sonar scan", edges)

    fig = plt.figure(figsize=(10, 4.4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for a, b in edges:
        ax.plot(*np.column_stack([a, b]), color=MUTED, lw=0.7)
    ax.scatter(*points.T, c=rgb / 255, s=2, linewidths=0, rasterized=True)
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="Height z (m)", box_aspect=room.size, title="The cloud in 3D")
    ax.view_init(32, -62)
    top = fig.add_subplot(1, 2, 2)
    # Without floor and ceiling, which would cover everything seen from above.
    middle = (points[:, 2] > 0.2) & (points[:, 2] < room.size[2] - 0.2)
    top.scatter(*points[middle, :2].T, s=2, color=BLUE, linewidths=0, rasterized=True)
    top.plot(*data["path"][:, :2].T, color=ORANGE, lw=0.8)
    for a, b in edges:
        top.plot(*np.column_stack([a[:2], b[:2]]), color=INK, lw=0.8, ls="--")
    top.set(xlabel="x (m)", ylabel="y (m)", aspect="equal", title="From above, heights 0.2 to 2.4 m")
    fig.savefig(ROOT / "docs/lab_report/fig/cloud.pdf")
    fig.savefig(ROOT / "results/cloud.png", dpi=130)

    scores = json.loads((ROOT / "docs/lab_report/point_cloud.json").read_text())
    names = [n for n in scores if n.endswith("/ realistic")][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.5), sharey=True)
    for ax, key, title in ((axes[0], "covered", "Surfaces with a point within 25 cm (%)"),
                           (axes[1], "correct", "Points within 10 cm of a surface (%)")):
        values = [100 * scores[n]["final"][key] for n in names]
        ax.barh(range(len(names)), values, height=0.6, color=BLUE)
        for i, v in enumerate(values):
            ax.text(v + 1.5, i, f"{v:.0f}", va="center", color=INK, fontsize=8)
        ax.set(xlim=(0, 108), xlabel=title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), [n.split(" / ")[0].capitalize() for n in names])
    fig.savefig(ROOT / "docs/lab_report/fig/cloud_movement.pdf")


if __name__ == "__main__":
    main()
