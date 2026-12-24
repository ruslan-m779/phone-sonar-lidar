"""Step 4: test the frozen front edge on recordings C (floor marks) and D (empty corridor).

Distance at a stop: the median of the single estimates in a 1 s window, at the window where
this median is most extreme (largest at the far mark, smallest at the near one). Windows of
0.5 and 1.5 s show how much this choice matters. It was made after recording.

Usage: python analysis/04_accuracy.py data/C.json data/D.json [--height 0.47]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import (clutter_map_noise, detect, edge_alarm, front_edge,  # noqa: E402
                             pulse_matrix, smooth_path, speed_of_sound)
from sonar.plots import AXIS, BLUE, INK, MUTED, ORANGE, POWER_MAP, plt  # noqa: E402
from sonar.recording import load  # noqa: E402

OUT = ROOT / "docs/lab_report"
# Read from the plot of C: time around every stop at a mark, s.
STOPS = {"far": [(8.0, 11.0), (31.0, 34.6), (35.0, 38.0)], "near": [(14.0, 18.6), (19.9, 23.0), (41.0, 50.0)]}
WALKS = [(9.0, 17.0), (20.3, 34.0), (35.5, 44.0), (46.3, 60.0)]
PAUSES = [(18.6, 19.8), (34.2, 35.2)]       # the person stands still and disappears


class Run:
    def __init__(self, path):
        self.rec = load(path)
        self.r, M = pulse_matrix(self.rec.samples, self.rec.spec, self.rec.lead_in,
                                 speed_of_sound(self.rec.meta["temperatureC"]))
        self.d = detect(self.r, M)
        self.t = np.arange(len(M)) * self.rec.spec.period
        self.edge = front_edge(self.r, self.d.power)
        self.path = smooth_path(self.edge)
        self.alarm = edge_alarm(self.edge)


def at_marks(run, window, stops):
    """Distance at every stop: extreme over time of the median within `window` pulses."""
    result = {}
    for mark, spans in stops.items():
        values = []
        for a, b in spans:
            i = np.flatnonzero((run.t >= a) & (run.t < b))
            medians = [np.nanmedian(run.edge[i[k:k + window]]) for k in range(len(i) - window)
                       if np.isfinite(run.edge[i[k:k + window]]).mean() > 0.6]
            values.append(float(max(medians) if mark == "far" else min(medians)))
        result[mark] = values
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("marks")
    p.add_argument("empty")
    p.add_argument("--height", type=float, default=0.47, help="phone above the floor, m")
    a = p.parse_args()
    C, D = Run(a.marks), Run(a.empty)

    summary = {"height_m": a.height, "toes_m": [float(np.hypot(d, a.height)) for d in (1, 4)]}
    for seconds in (0.5, 1.0, 1.5):
        v = at_marks(C, int(seconds / C.rec.spec.period), STOPS)
        near, far = np.mean(v["near"]), np.mean(v["far"])
        summary[f"window_{seconds}s"] = v | {"near_mean": near, "far_mean": far, "difference": far - near}
    recall = lambda alarm: [float(alarm[(C.t >= x) & (C.t < y)].mean()) for x, y in WALKS]
    walking = np.any([(C.t >= x) & (C.t < y) for x, y in WALKS], axis=0)
    tested = (len(D.t) - 125) * D.rec.spec.period
    summary |= {"edge_found_walking": float(np.isfinite(C.edge[walking]).mean()),
                "alarm_old_by_walk": recall(C.d.motion), "alarm_new_by_walk": recall(C.alarm),
                "alarm_old_walking": float(C.d.motion[walking].mean()),
                "alarm_new_walking": float(C.alarm[walking].mean()),
                "empty_seconds": tested, "empty_chirps": len(D.t) - 125,
                "empty_edges": int(np.isfinite(D.edge).sum()), "empty_alarms": int(D.alarm.sum()),
                "empty_strongest_hits": int(D.d.hit[125:].sum()),
                "false_alarms_per_hour_95_limit": -np.log(0.05) / tested * 3600}
    print(json.dumps(summary, indent=1))
    (OUT / "accuracy.json").write_text(json.dumps(summary, indent=1))

    still = C.d.power[50:125].mean(axis=0)
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    image = ax.pcolormesh(C.t, C.r, 10 * np.log10(C.d.power / still + 1e-12).T, cmap=POWER_MAP, vmin=0,
                          vmax=20, rasterized=True)
    ax.grid(False)
    for d in (1, 4):
        ax.axhline(d, color=INK, ls="--", lw=1)
        ax.text(0.5, d + 0.06, f"mark at {d} m", color=INK, fontsize=8)
    ax.plot(C.t, C.path, color=ORANGE, lw=1.6, label="front edge (running median)")
    for x, y in PAUSES:
        ax.annotate("pause", ((x + y) / 2, 0.62), ha="center", color=INK, fontsize=8)
    ax.set(xlabel="Time $t$ since the first chirp (s)", ylabel="Range $R$ (m)", ylim=(0.5, 5.5))
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13))
    fig.colorbar(image, ax=ax, label="Change compared with\nstanding still (dB)")
    fig.savefig(OUT / "fig/marks.pdf")

    noise, _ = clutter_map_noise(C.d.power[50:])
    cells = (C.r > 3.0) & (C.r < 4.0)
    level = 10 * np.log10((noise[:, cells] / noise[0, cells]).mean(axis=1))
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 4), sharex=True, height_ratios=[2.6, 1, 1])
    ax[0].plot(C.t[50:], level, color=BLUE, lw=1.6, label="old alarm: adapts")
    ax[0].axhline(0, color=ORANGE, lw=1.6, label="new alarm: fixed at the start")
    ax[0].set(title="Reference level between 3 and 4 m", ylabel="Change (dB)")
    ax[0].legend(loc="center right")
    ax[0].set_xlim(0, C.t[-1])
    for x, alarm, color, title in ((ax[1], C.d.motion, BLUE, "Old alarm"), (ax[2], C.alarm, ORANGE, "New alarm, from the front edge")):
        x.fill_between(C.t, alarm, step="mid", color=color, lw=0)
        for u, v in WALKS:
            x.plot([u, v], [1.18, 1.18], color=MUTED, lw=2, clip_on=False)
        x.set(title=title, ylim=(0, 1.25), yticks=[0, 1])
        x.set_yticklabels(["no", "yes"])
    ax[2].set_xlabel("Time $t$ since the first chirp (s). Grey bars: person walking")
    fig.savefig(OUT / "fig/alarms.pdf")


if __name__ == "__main__":
    main()
