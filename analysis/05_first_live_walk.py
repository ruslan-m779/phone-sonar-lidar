"""Step 5: the first live walk (recording E), with the app's version 8 and the corrected version 9.

E is an independent test of the detection and of the pause rules of version 8. Version 9 was
made after seeing E, so its results on E and C are not a test.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import speed_of_sound  # noqa: E402
from sonar.live import VERSION_8, LiveDetector, LiveSettings  # noqa: E402
from sonar.plots import AQUA, AXIS, BLUE, INK, MUTED, ORANGE, plt  # noqa: E402
from sonar.recording import load  # noqa: E402

spec = importlib.util.spec_from_file_location("accuracy", ROOT / "analysis/04_accuracy.py")
accuracy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accuracy)

OUT = ROOT / "docs/lab_report"
C, E = "20261218_115010", "20261218_122009"
# Read from the plot of E, s. Only stops that the person walked up to: at a start from the
# 4 m mark the person leaves the mark within the 1 s window.
WALKS = [(10.1, 18.2), (23.7, 34.6), (40.2, 48.4), (55.3, 66.2), (71.7, 80.0)]
STOPS = {"near": [(15, 18.6), (46, 48.8), (77, 80.1)], "far": [(32, 35), (64, 66.6)]}
# From the moment the person stops until they walk again.
STANDING = {C: {"near": [(18.2, 19.9)], "far": [(34.4, 35.5)]},
            E: {"near": [(18.5, 23.5), (48.8, 55.0), (80.3, 82.8)], "far": [(34.8, 39.9), (66.4, 71.3)]}}


class Replay:
    def __init__(self, name, settings):
        rec = load(ROOT / f"data/{name}_pulses.json")
        d = LiveDetector(rec.spec, speed_of_sound(rec.meta["temperatureC"]), silence=rec.lead_in + 0.5, s=settings)
        live = d.feed(rec.samples)[:rec.spec.repeats]
        self.t = np.arange(len(live)) * rec.spec.period
        self.edge, self.distance = (np.array([getattr(p, k) for p in live]) for k in ("edge", "distance"))
        self.alarm, self.state = np.array([p.alarm for p in live]), np.array([p.state for p in live])
        self.behind = np.array([100 * np.mean(p.ratio[d.ranges >= p.edge] > settings.factor)
                                if np.isfinite(p.edge) else np.nan for p in live])

    def between(self, spans):
        return np.any([(self.t >= a) & (self.t < b) for a, b in spans], axis=0)


def main():
    runs = {(v, n): Replay(n, s) for v, s in ((8, VERSION_8), (9, LiveSettings())) for n in (C, E)}
    old, new = runs[8, E], runs[9, E]
    walking = old.between(WALKS)
    out = {"alarm_walking": float(old.alarm[walking].mean()), "edge_walking": float(np.isfinite(old.edge[walking]).mean()),
           "walking_chirps": int(walking.sum()), "moving_walking": {}, "standing": {}}
    for seconds in (0.5, 1.0, 1.5):
        v = accuracy.at_marks(old, round(seconds / 0.04), STOPS)
        out[f"window_{seconds}s"] = v | {"difference": float(np.mean(v["far"]) - np.mean(v["near"]))}
    for (version, name), run in runs.items():
        label = f"version {version}, {'C' if name == C else 'E'}"
        walks = accuracy.WALKS if name == C else WALKS
        out["moving_walking"][label] = float((run.state[run.between(walks)] == "moving").mean())
        # Largest deviation from the mark's measured position, and the distance shown at the end.
        out["standing"][label] = {
            mark: [{"shown_at_end": round(float(run.distance[run.between([s])][-1]), 2),
                    "range_shown": [round(float(f(run.distance[run.between([s])])), 2) for f in (np.nanmin, np.nanmax)]}
                   for s in spans] for mark, spans in STANDING[name].items()}
    for label, spans in (("behind_walking", WALKS), ("behind_stopping_near", [(48.8, 52.3)])):
        out[label] = [round(float(np.nanpercentile(new.behind[new.between(spans)], q)), 0) for q in (5, 50, 95)]
    (OUT / "first_live_walk.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

    def distances(ax):
        ax.plot(old.t, old.edge, ".", ms=2.5, color=BLUE, label="Front edge of a single chirp")
        ax.plot(old.t, old.distance, color=ORANGE, label="Shown by the app (version 8)")
        for mark in (1, 4):
            ax.axhline(mark, color=INK, lw=1, ls="--", label="Floor marks" if mark == 1 else None)
        ax.set_ylabel("Range $R$ (m)")

    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    distances(ax)
    for a, b in STANDING[E]["near"] + STANDING[E]["far"]:
        ax.axvspan(a, b, color=AXIS, alpha=0.35, lw=0, label="Standing still" if a == 18.5 else None)
    ax.set(xlabel="Time $t$ since the first chirp (s)", xlim=(0, old.t[-1]), ylim=(0.3, 5.8))
    ax.legend(loc="upper center", ncols=2, fontsize=8)
    fig.savefig(OUT / "fig/live_walk.pdf")
    fig.savefig(ROOT / "results/05_live_walk.png")

    fig, ax = plt.subplots(2, 1, figsize=(6.5, 4.4), sharex=True, height_ratios=[3, 2])
    distances(ax[0])
    ax[0].plot(new.t, new.distance, color=AQUA, label="Version 9")
    ax[0].set(ylim=(0.6, 3.6), xlim=(45, 60))
    ax[0].legend(loc="upper left", bbox_to_anchor=(0, 1.28), ncols=2, fontsize=8)
    ax[1].plot(new.t, new.behind, ".", ms=4, color=BLUE)
    ax[1].axhline(80, color=INK, lw=1, ls="--")
    ax[1].text(59.9, 77, "Limit 80%", ha="right", va="top", color=MUTED, fontsize=8)
    ax[1].set(ylabel="Share $q$ (%)", ylim=(0, 104), xlabel="Time $t$ since the first chirp (s)")
    fig.savefig(OUT / "fig/fading.pdf")
    fig.savefig(ROOT / "results/05_fading.png")


if __name__ == "__main__":
    main()
