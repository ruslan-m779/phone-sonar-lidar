"""Step 6: figures of the error study, from docs/lab_report/room_simulation.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.plots import BLUE, INK, MUTED, plt  # noqa: E402


def main():
    data = json.loads((ROOT / "docs/lab_report/room_simulation.json").read_text())
    names = list(data)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
    for a, key, title in ((ax[0], "walls_found", "Walls found, of 6 (mean of 3 scans)"),
                          (ax[1], "largest_error_cm", "Largest distance error (cm)")):
        values = [data[n][key] or 0 for n in names]
        a.barh(range(len(names)), values, height=0.6, color=BLUE)
        for i, v in enumerate(values):
            a.text(v + 0.02 * max(values), i, f"{v:.1f}", va="center", color=INK, fontsize=8)
        a.set_xlabel(title, color=MUTED)
        a.set_xlim(0, 1.15 * max(values))
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(names)), [n.capitalize() for n in names])
    fig.savefig(ROOT / "docs/lab_report/fig/room_errors.pdf")
    fig.savefig(ROOT / "results/room_errors.png", dpi=110)


if __name__ == "__main__":
    main()
