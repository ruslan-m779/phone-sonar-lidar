"""Step 2: compare several sweep recordings in one plot.

Usage: python analysis/01_compare.py data/A.json data/B.json ... [--band 10000 14000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar.plots import AQUA, BLUE, MUTED, ORANGE, plt  # noqa: E402
from sonar.processing import (direct_path_times, matched_filter_snr, noise_psd,  # noqa: E402
                              transfer_functions)
from sonar.recording import load  # noqa: E402
from sonar.signals import WaveformSpec  # noqa: E402


def measure(path):
    """Frequencies, mean power response and noise density of one sweep recording."""
    rec = load(path)
    arrivals = direct_path_times(rec.samples, rec.spec, rec.lead_in)
    f, H = transfer_functions(rec.samples, rec.spec, arrivals)
    return rec, f, np.mean(np.abs(H) ** 2, axis=0), noise_psd(rec.samples, rec.spec, rec.lead_in)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+", help="at most three sweep JSON files")
    parser.add_argument("--band", type=float, nargs=2, default=None, help="band to shade, Hz")
    parser.add_argument("--out", type=Path, default=Path("results/response_comparison.png"))
    args = parser.parse_args()

    runs = [measure(p) for p in args.recordings[:3]]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    for (rec, f, power, noise), color in zip(runs, (BLUE, ORANGE, AQUA)):
        label = f"speaker: {rec.meta['speakerChannel']}"
        keep = (f >= rec.spec.f0) & (f <= rec.spec.f1)
        axes[0].plot(f[keep] / 1e3, 10 * np.log10(power[keep]), color=color, lw=1.5, label=label)
        axes[1].plot(f[keep] / 1e3, 10 * np.log10(noise[keep]), color=color, lw=1, label=label)
    axes[0].set(title="Speaker-to-microphone response", ylabel="Gain (dB)")
    axes[1].set(title="Noise floor, from the silent start", ylabel="dB full scale² / Hz",
                xlabel="Frequency (kHz)")
    axes[0].legend()
    if args.band:
        for ax in axes:
            ax.axvspan(args.band[0] / 1e3, args.band[1] / 1e3, color=MUTED, alpha=0.12, lw=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)

    print("Predicted direct-sound SNR (dB) for a 10 ms chirp")
    bands = [(8, 14), (9, 14), (9, 15), (10, 14), (10.5, 14.5), (10, 15), (11, 15), (12, 16), (14, 18), (17, 21), (18, 22)]
    print("band (kHz)   c/2B   " + "  ".join(f"{r[0].meta['speakerChannel']:>6s}" for r in runs))
    for lo, hi in bands:
        values = []
        for rec, f, power, noise in runs:
            s = WaveformSpec(rec.spec.sample_rate, lo * 1e3, hi * 1e3, 0.01, 0.01, 0.5, rec.spec.amplitude, 1)
            values.append(10 * np.log10(matched_filter_snr(f, power, noise, s)))
        print(f"{lo:4.1f}-{hi:<4.1f}  {343 / 2 / (hi - lo) / 10:4.1f} cm  " + "  ".join(f"{v:6.1f}" for v in values))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
