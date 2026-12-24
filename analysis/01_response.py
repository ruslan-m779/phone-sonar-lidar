"""Step 2: which frequency band should the sonar use?

Takes a "Sweep" recording and measures the combined speaker + microphone response
and the noise floor. It then predicts, for each candidate band, the matched-filter
SNR of the sonar chirp (10 ms by default).

Usage: python analysis/01_response.py data/<sweep>.json
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar.processing import (direct_path_times, matched_filter_snr, noise_psd,  # noqa: E402
                              transfer_functions)
from sonar.recording import load  # noqa: E402
from sonar.signals import WaveformSpec  # noqa: E402

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"


def band_table(freqs, power, noise, spec, bandwidth, duration, step=1000.0):
    """Predicted SNR and response ripple for each band the sweep covered."""
    rows = []
    for f0 in np.arange(np.ceil(spec.f0 / step) * step, spec.f1 - bandwidth + 1, step):
        f1 = f0 + bandwidth
        pulse = WaveformSpec(spec.sample_rate, f0, f1, duration, duration, 0.5, spec.amplitude, 1)
        level = 10 * np.log10(power[(freqs >= f0) & (freqs <= f1)])
        rows.append({"f0_hz": f0, "f1_hz": f1,
                     "snr_db": 10 * np.log10(matched_filter_snr(freqs, power, noise, pulse)),
                     "ripple_db": level.max() - level.min()})
    return rows


def recommend(rows, max_loss, max_ripple):
    """Highest (least audible) band within `max_loss` dB of the best SNR, and flat enough.

    A judgement rule, not a law: the limits are options so their effect can be checked.
    """
    best = max(r["snr_db"] for r in rows)
    good = [r for r in rows if r["snr_db"] >= best - max_loss and r["ripple_db"] <= max_ripple]
    return max(good, key=lambda r: r["f0_hz"]) if good else None


def plot(freqs, power, spread, noise, spec, choice, path):
    keep = (freqs >= spec.f0) & (freqs <= spec.f1)
    khz = freqs[keep] / 1000
    level = 10 * np.log10(power[keep])
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, layout="constrained")
    axes[0].fill_between(khz, level - spread[keep], level + spread[keep], color=BLUE, alpha=0.2, lw=0)
    axes[0].plot(khz, level, color=BLUE, lw=2)
    axes[0].set_title("Speaker-to-microphone response (band: ±1 SD over sweeps)",
                      loc="left", color=INK, fontsize=11)
    axes[0].set_ylabel("Gain (dB)", color=MUTED)
    axes[1].plot(khz, level - 10 * np.log10(noise[keep]), color=BLUE, lw=2)
    axes[1].set_title("Response relative to the noise floor", loc="left", color=INK, fontsize=11)
    axes[1].set_ylabel("Gain² / noise density (dB·Hz)", color=MUTED)
    axes[1].set_xlabel("Frequency (kHz)", color=MUTED)
    for ax in axes:
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.set_xlim(khz[0], khz[-1])
        if choice:
            ax.axvspan(choice["f0_hz"] / 1000, choice["f1_hz"] / 1000, color=MUTED, alpha=0.12, lw=0)
    if choice:
        axes[0].annotate("suggested", (choice["f0_hz"] / 1000, 0.04), xytext=(4, 0),
                         textcoords="offset points", xycoords=("data", "axes fraction"),
                         color=MUTED, fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="JSON file of a sweep recording")
    parser.add_argument("--bandwidth", type=float, default=4000, help="Hz")
    parser.add_argument("--duration", type=float, default=0.010, help="sonar chirp length, s")
    parser.add_argument("--max-loss", type=float, default=10, help="dB below the best band")
    parser.add_argument("--max-ripple", type=float, default=15, help="dB variation inside the band")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    rec = load(args.recording)
    if rec.meta["mode"] != "sweep":
        sys.exit("This script needs a recording made in Sweep mode.")
    arrivals = direct_path_times(rec.samples, rec.spec, rec.lead_in)
    freqs, H = transfer_functions(rec.samples, rec.spec, arrivals)
    if len(H) == 0:
        sys.exit("No complete sweep found in the recording.")
    _, noise = noise_psd(rec.samples, rec.spec, rec.lead_in)
    power = np.mean(np.abs(H) ** 2, axis=0)
    spread = np.std(20 * np.log10(np.abs(H) + 1e-12), axis=0)

    rows = band_table(freqs, power, noise, rec.spec, args.bandwidth, args.duration)
    choice = recommend(rows, args.max_loss, args.max_ripple)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.out / f"{Path(args.recording).stem}_response"
    with open(f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(freqs, power, spread, noise, rec.spec, choice, f"{stem}.png")

    print(f"{len(H)} sweeps analysed. SNR is for the direct sound, not for echoes.\n")
    print(" band (kHz)    SNR (dB)   ripple (dB)")
    for r in rows:
        mark = "  <- suggested" if r is choice else ""
        print(f" {r['f0_hz']/1000:4.0f}-{r['f1_hz']/1000:<4.0f}   {r['snr_db']:8.1f}   {r['ripple_db']:9.1f}{mark}")
    if choice is None:
        print("\nNo band meets the limits. Look at the plot before relaxing them.")
    print(f"\nSaved {stem}.png and {stem}.csv")


if __name__ == "__main__":
    main()
