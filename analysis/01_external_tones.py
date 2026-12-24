"""Step 2: is a tone made by the sonar, or does it come from outside?

Test 1: look for narrow lines in the silent lead-in, when the phone plays nothing.
Test 2: follow the two ringing lines in time. A sound made by our sweep starts with the
direct sound and fades. A constant outside tone is equally strong before it.

Usage: python analysis/01_external_tones.py data/A_sweep.json data/B_sweep.json ...
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.plots import AQUA, BLUE, MUTED, ORANGE, plt  # noqa: E402
from sonar.processing import direct_path_times, impulse_response  # noqa: E402
from sonar.recording import load  # noqa: E402


def lead_in_lines(rec, n=24000, threshold_db=6.0):
    """Narrow lines in the silent start: (frequency, level, dB above surroundings)."""
    fs = rec.spec.sample_rate
    quiet = rec.samples[int(0.3 * fs):int((rec.lead_in - 0.2) * fs)]
    f, p = welch(quiet, fs, nperseg=n)
    level = 10 * np.log10(p)
    around = np.array([np.median(level[max(0, i - 150):i + 151]) for i in range(len(level))])
    peaks, _ = find_peaks(level - around, height=threshold_db, distance=20)
    keep = (f[peaks] > 1000) & (f[peaks] < 21000)
    return f, level, [(f[i], level[i], level[i] - around[i]) for i in peaks[keep]]


def main():
    recordings = [load(p) for p in sys.argv[1:4]]
    ring = json.loads((ROOT / "docs/lab_report/band_choice.json").read_text())["ringing_hz"]
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 5.4))
    for rec, color in zip(recordings, (BLUE, ORANGE, AQUA)):
        fs, label = rec.spec.sample_rate, rec.meta["speakerChannel"]
        f, level, lines = lead_in_lines(rec)
        keep = (f > 1000) & (f < 21000)
        ax[0].plot(f[keep] / 1e3, level[keep], color=color, lw=0.7, label=label)
        strongest = sorted(lines, key=lambda q: -q[2])[:8]
        print(f"{label:>5} lines in silence:", ", ".join(f"{a:.0f} Hz (+{c:.0f} dB)" for a, _, c in sorted(strongest)))
        near = [level[np.argmin(np.abs(f - r))] - np.median(level[np.abs(f - r) < 150]) for r in ring]
        print(f"      at the ringing frequencies: {near[0]:+.1f} and {near[1]:+.1f} dB against surroundings")

        h, zero = impulse_response(rec.samples, rec.spec,
                                   direct_path_times(rec.samples, rec.spec, rec.lead_in))
        band = butter(4, (ring[0] - 250, ring[1] + 250), "bandpass", fs=fs, output="sos")
        power = sosfiltfilt(band, h) ** 2
        width = int(0.0042 * fs)                        # one beat period
        smooth = np.convolve(power, np.ones(width) / width, "same")
        t = (np.arange(len(h)) - zero) / fs * 1e3
        show = (t > -40) & (t < 90)
        ax[1].plot(t[show], 10 * np.log10(smooth[show]), color=color, lw=1.4, label=label)
        mean = lambda a, b: 10 * np.log10(power[(t > a) & (t < b)].mean())
        fit = (t > 10) & (t < 40)
        slope = np.polyfit(t[fit], 10 * np.log10(smooth[fit]), 1)[0]
        print(f"      13.1-13.9 kHz: before {mean(-35, -10):.0f} dB, 10-20 ms after {mean(10, 20):.0f} dB,"
              f" 70-85 ms after {mean(70, 85):.0f} dB, decay {slope:.2f} dB/ms")
    for r in ring:
        ax[0].axvline(r / 1e3, color=MUTED, ls=":", lw=1)
    ax[0].set(title="Silence before the first sweep (dotted: ringing frequencies)",
              xlabel="Frequency $f$ (kHz)", ylabel="$N$ (dB re full scale²/Hz)")
    ax[1].axvline(0, color=MUTED, ls=":", lw=1)
    ax[1].set(title="Sound at 13.1-13.9 kHz around the direct sound", ylabel="Level (dB)",
              xlabel="Time after the direct sound (ms)")
    ax[0].legend(title="speaker", ncols=3, loc="upper right")
    out = ROOT / "docs/lab_report/fig/external_tones.pdf"
    fig.savefig(out)


if __name__ == "__main__":
    main()
