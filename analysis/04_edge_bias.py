"""Step 4: how far in front of a point-like target does the front edge lie?

A strong echo crosses the threshold with its skirt, before its true position. The error
therefore depends on the echo-to-clutter ratio. Simulates walks with several noise levels
and sorts the errors by the ratio actually present. SIMULATED, not a measurement.

Usage: python analysis/04_edge_bias.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import detect, front_edge, pulse_matrix, smooth_path  # noqa: E402
from sonar.plots import AXIS, BLUE, MUTED, plt  # noqa: E402
from sonar.signals import WaveformSpec  # noqa: E402
from sonar.simulate import Room, pacing, room_recording  # noqa: E402

SPEC = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.5, 900)
REAL = (13.0, 19.0)      # dB, echo over clutter found in recording B


def one(job):
    """Walk 1-4 m; returns true range, echo-to-clutter ratio (dB) and error (m) per pulse."""
    noise, seed = job
    x, truth = room_recording(SPEC, 1.0, Room(drift=0.0, noise_rms=noise),
                              pacing(1.0, 4.0, 0.4, enter=6.0), seed=seed)
    r, M = pulse_matrix(x, SPEC, 1.0)
    power = detect(r, M).power
    ratio = power / power[50:125].mean(axis=0)
    error = smooth_path(front_edge(r, power)) - truth[:len(M)]
    rows = []
    for k in range(180, len(M)):
        near = np.abs(r - truth[k]) < 0.25
        rows.append((truth[k], 10 * np.log10(ratio[k, near].max()), error[k]))
    return np.array(rows)


def main():
    jobs = [(n, s) for n in np.geomspace(1e-4, 3e-2, 9) for s in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        truth, ratio, error = np.concatenate(list(pool.map(one, jobs))).T
    edges = np.arange(10, 41, 3)
    centres, middle, low, high, found = [], [], [], [], []
    print("echo/clutter (dB)   median error (cm)   found")
    for a, b in zip(edges[:-1], edges[1:]):
        inside = (ratio >= a) & (ratio < b)
        e = error[inside]
        if np.isfinite(e).sum() < 50:
            continue
        q = np.nanpercentile(e, [16, 50, 84]) * 100
        centres.append((a + b) / 2); low.append(q[0]); middle.append(q[1]); high.append(q[2])
        found.append(np.isfinite(e).mean())
        print(f"{a:6d} to {b:<3d}  {q[1]:14.1f}   {found[-1]:12.2f}")
    real = (ratio >= REAL[0]) & (ratio < REAL[1])
    summary = {"real_ratio_db": REAL}
    for name, lo, hi in (("near", 1.0, 1.6), ("far", 3.2, 4.0)):
        e = error[real & (truth >= lo) & (truth <= hi)]
        summary[name] = {"median_cm": 100 * np.nanmedian(e), "n": int(np.isfinite(e).sum())}
    print(json.dumps(summary))
    (ROOT / "docs/lab_report/edge_bias.json").write_text(json.dumps(
        summary | {"ratio_db": centres, "median_cm": middle, "found": found}, indent=1, default=float))
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ax.axvspan(*REAL, color=MUTED, alpha=0.12, lw=0)
    ax.text(np.mean(REAL), 0.04, "recording B", transform=ax.get_xaxis_transform(), ha="center",
            color=MUTED, fontsize=8)
    ax.axhline(0, color=AXIS, lw=1)
    ax.fill_between(centres, low, high, color=BLUE, alpha=0.18, lw=0, label="middle 68% of chirps")
    ax.plot(centres, middle, "o-", color=BLUE, ms=5, lw=1.6, label="median")
    ax.set(xlabel="Echo-to-clutter ratio (dB)", ylabel="Range error $e$ (cm)",
           title="Simulated: front edge minus true range of a point")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(ROOT / "docs/lab_report/fig/edge_bias.pdf")


if __name__ == "__main__":
    main()
