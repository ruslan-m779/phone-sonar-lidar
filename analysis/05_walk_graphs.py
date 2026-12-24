"""Step 5: path and velocity of recording E, as on the app's results screen.

Detection as in the current version of the app. The app's own log of E is from version 8.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.live import LiveSettings  # noqa: E402
from sonar.plots import AXIS, BLUE, INK, ORANGE, plt  # noqa: E402
from sonar.walk import path, summary, velocity  # noqa: E402

spec = importlib.util.spec_from_file_location("first_walk", ROOT / "analysis/05_first_live_walk.py")
first_walk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(first_walk)
OUT = ROOT / "docs/lab_report"


def main():
    out = {}
    for label, name in (("C", first_walk.C), ("E", first_walk.E)):
        run = first_walk.Replay(name, LiveSettings())
        moving, period = run.state == "moving", run.t[1]
        p = path(run.distance)
        v = velocity(p, moving, period)
        short = velocity(p, moving, period, half=12)
        out[label] = {k: round(x, 2) for k, x in summary(p, v, moving, period).items()}
        out[label]["largest_speed_2s"] = round(float(np.nanmax(np.abs(v))), 2)
        out[label]["largest_speed_1s"] = round(float(np.nanmax(np.abs(short))), 2)
    (OUT / "walk_graphs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True)
    held = np.where(moving, np.nan, p)
    ax[0].plot(run.t, run.edge, ".", ms=2, color=AXIS, label="Front edge of a single chirp")
    ax[0].plot(run.t, np.where(moving, p, np.nan), color=ORANGE, label="Path, moving")
    ax[0].plot(run.t, held, color=BLUE, label="Path, last seen")
    for mark in (1, 4):
        ax[0].axhline(mark, color=INK, lw=1, ls="--")
    ax[0].set(ylabel="Range $R$ (m)", ylim=(0, 6.2), xlim=(0, run.t[-1]))
    ax[0].legend(loc="upper center", ncols=3, fontsize=8)
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].plot(run.t, short, color=AXIS, lw=1.2, label="Fitted over 1 s")
    ax[1].plot(run.t, v, color=ORANGE, label="Fitted over 2 s (app)")
    ax[1].set(ylabel="Velocity $v$ (m/s)", xlabel="Time $t$ since the first chirp (s)", ylim=(-1.7, 1.7))
    ax[1].legend(loc="upper center", ncols=2, fontsize=8)
    fig.savefig(OUT / "fig/walk_graphs.pdf")
    fig.savefig(ROOT / "results/05_walk_graphs.png")


if __name__ == "__main__":
    main()
