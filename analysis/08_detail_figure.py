"""Step 8: figures for 08_detail.py. Run that script first, and 06_room_scan.py data/20261218_152844_pulses.json 9."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.plots import BLUE, INK, MUTED, ORANGE, plt  # noqa: E402

ROWS = [("as now", "First scan, settings as now"), ("higher band 14-18 kHz, this phone", "14-18 kHz"),
        ("wider band 5-12 kHz", "5-12 kHz"), ("twice as many chirps", "50 chirps per second, range 2.8 m"),
        ("longer window, 9 s", "Analysis window 9 s"), ("wide, steady movement, 3 degree search", "Wide hand movement"),
        ("wide movement and 14-18 kHz, this phone", "Wide hand movement, 14-18 kHz"),
        ("wide, steady movement, longer window, 9 s", "Wide hand movement, window 9 s")]


def main():
    d = json.loads((ROOT / "docs/lab_report/detail.json").read_text())
    rows = [(k, label) for k, label in ROWS if k in d][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3), sharey=True)
    for ax, key, title in zip(axes, ("covered", "furniture", "correct"),
                              ("All surfaces covered (%)", "Furniture covered (%)", "Points correct (%)")):
        for i, (k, _) in enumerate(rows):
            v = 100 * d[k][key]
            ax.barh(i, v, height=0.6, color=ORANGE if k.startswith("wide, ") or k.startswith("wide movement") else BLUE)
            ax.text(v + 2, i, f"{v:.0f}", va="center", color=INK, fontsize=8)
        ax.set(xlim=(0, 110), xlabel=title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [label for _, label in rows])
    fig.savefig(ROOT / "docs/lab_report/fig/detail.pdf")
    fig.savefig(ROOT / "results/detail.png", dpi=110)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.2), sharey=True)
    for ax, s in zip(axes, (3, 9)):
        c = np.load(ROOT / f"results/detail_real_{s}s.npz")
        q = c["points"]
        low = q[:, 2] < 1                                                     # without ceiling
        ax.scatter(q[low, 0], q[low, 1], s=1.5, color=BLUE, linewidths=0, rasterized=True)
        ax.plot(*c["path"][:, :2].T, color=MUTED, lw=0.5)
        ax.set(aspect="equal", xlim=(-2.6, 2.6), ylim=(-2.4, 4.6), xlabel="x (m)", title=f"Window {s} s: {len(q)} points")
    axes[0].set_ylabel("y (m)")
    fig.savefig(ROOT / "docs/lab_report/fig/detail_real.pdf")
    fig.savefig(ROOT / "results/detail_real.png", dpi=110)


if __name__ == "__main__":
    main()
