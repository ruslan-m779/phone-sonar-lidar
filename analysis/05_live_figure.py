"""Step 5: figure and numbers of live version 8 for the lab report (recordings A to D)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import speed_of_sound  # noqa: E402
from sonar.live import CLEAR, LEARNING, MOVING, STILL, VERSION_8, LiveDetector  # noqa: E402
from sonar.plots import AQUA, AXIS, BLUE, INK, MUTED, ORANGE, plt  # noqa: E402
from sonar.recording import load  # noqa: E402

OUT = ROOT / "docs/lab_report"
NAMES = {"first": "20261216_193752", "A": "20261216_201003", "B": "20261216_201158",
         "C": "20261218_115010", "D": "20261218_115301"}
WALK = 9.0      # s, start of the walking in C


class Watched(LiveDetector):
    """Also keeps the level of the direct sound."""

    def _pulse(self, y, direct):
        self.__dict__.setdefault("direct", []).append(direct)
        return super()._pulse(y, direct)


def replay(name):
    rec = load(ROOT / f"data/{name}_pulses.json")
    d = Watched(rec.spec, speed_of_sound(rec.meta["temperatureC"]), silence=rec.lead_in + 0.5, s=VERSION_8)
    live = d.feed(rec.samples)[:rec.spec.repeats]
    direct = np.array(d.direct[:len(live)])
    return live, np.maximum(direct / direct[50:125].mean(), direct[50:125].mean() / direct), rec.spec.period


def main():
    out = {}
    for label, name in NAMES.items():
        live, change, period = replay(name)
        state = np.array([p.state for p in live])
        out[label] = {"chirps": len(live), "largest_direct_change": round(float(change[125:].max()), 3),
                      "seconds": {s: round(float((state == s).sum() * period), 2)
                                  for s in (LEARNING, CLEAR, MOVING, STILL)}}
        if label == "C":
            C, t = live, np.arange(len(live)) * period
    state = np.array([p.state for p in C])
    edge, distance = np.array([p.edge for p in C]), np.array([p.distance for p in C])
    first = int(np.argmax(state == MOVING))
    out["C"]["first_moving_s"] = round(float(t[first]), 2)
    out["C"]["first_edge_s"] = round(float(t[np.argmax(np.isfinite(edge))]), 2)
    out["C"]["clear_after_first_moving_s"] = float((state[first:] == CLEAR).sum() * 0.04)
    jump = lambda x: int((np.abs(np.diff(x[np.isfinite(x)])) > 1.0).sum())
    out["C"]["jumps_over_1m"] = {"front_edge": jump(edge[first:]), "live": jump(distance[first:])}
    (OUT / "live.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True, height_ratios=[6, 1])
    ax[0].plot(t, edge, ".", ms=3, color=BLUE, label="Front edge of a single chirp")
    ax[0].plot(t, distance, color=ORANGE, label="Distance shown by the app")
    for mark in (1, 4):
        ax[0].axhline(mark, color=INK, lw=1, ls="--", label="Floor marks" if mark == 1 else None)
    ax[0].set(ylabel="Range $R$ (m)", ylim=(0.5, 5.6), xlim=(0, t[-1]))
    ax[0].legend(loc="upper center", ncols=3, fontsize=8)
    for value, colour, text in ((LEARNING, AXIS, "Learning"), (CLEAR, AQUA, "Nobody seen"),
                                (MOVING, ORANGE, "Moving"), (STILL, BLUE, "Last seen")):
        ax[1].fill_between(t, 0, 1, where=state == value, step="post", color=colour, lw=0, label=text)
    ax[1].set(yticks=[], ylim=(0, 1), ylabel="State", xlabel="Time $t$ since the first chirp (s)")
    ax[1].grid(False)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.75), ncols=4, fontsize=8)
    fig.savefig(OUT / "fig/live.pdf")
    fig.savefig(ROOT / "results/05_live.png")


if __name__ == "__main__":
    main()
