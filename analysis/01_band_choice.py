"""Step 2: choose the sonar band from echoes, not from the direct sound.

The direct sound partly travels through the phone's body, and the speaker rings at
fixed frequencies. Both can make a band look better than it is. This script therefore
(1) looks for ringing, (2) scores each band by its echo-to-noise ratio, against the noise
made by a walking person, and (3) measures the width of the compressed pulse. It writes
the figures, a table and the numbers used in docs/lab_report.

Selection rule (a judgement, made after seeing the data):
  a. the band contains no ringing;
  b. pulse width at most 5 cm, about the 4 cm a person walks between two pulses;
  c. of the bands within 1 dB of the best remaining score (the repeatability of the
     measurement), take the highest start frequency, then the best score.

Usage: python analysis/01_band_choice.py --main LEFT.json --repeat BOTH.json \\
           --other RIGHT.json --walking PULSES.json --still 4 14 --walk 15 23
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks, welch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar.detection import speed_of_sound  # noqa: E402
from sonar.plots import AQUA, AXIS, BLUE, INK, MUTED, ORANGE, plt  # noqa: E402
from sonar.processing import (direct_path_times, echo_spectrum, impulse_response,  # noqa: E402
                              matched_filter, matched_filter_snr, noise_psd, transfer_functions)
from sonar.recording import load  # noqa: E402
from sonar.signals import WaveformSpec, chirp  # noqa: E402

BANDS = ([(lo, lo + width) for width in (4, 5, 6, 7) for lo in range(5, 14 - width)]
         + [(10, 14), (11, 15), (12, 16), (14, 18), (16, 20), (18, 22)])      # kHz
SHOWN = [(5, 9), (5, 10), (6, 11), (7, 11), (7, 12), (7, 13), (8, 12), (8, 13), (9, 13),
         (10, 14), (11, 15), (12, 16), (14, 18), (16, 20), (18, 22)]
OLD, TRAP = (18, 22), (11, 15)
MAX_WIDTH_CM, TOLERANCE_DB = 5.0, 1.0
# Above 17.5 kHz the walking recording contains its own chirps, so no score there.
WALK_NOISE_LIMIT = 17.5
DURATION, TAPER = 0.010, 0.5
ECHO_WINDOW = (3e-3, 10e-3)       # s after the direct sound: about 0.5 to 1.7 m


class Sweep:
    def __init__(self, path):
        self.rec = load(path)
        x, spec, lead = self.rec.samples, self.rec.spec, self.rec.lead_in
        self.c = speed_of_sound(self.rec.meta["temperatureC"])
        self.fs = spec.sample_rate
        self.arrivals = direct_path_times(x, spec, lead)
        self.f, self.noise = noise_psd(x, spec, lead, 8192)
        _, H = transfer_functions(x, spec, self.arrivals, 8192)
        self.direct = np.mean(np.abs(H) ** 2, axis=0)
        _, self.echo = echo_spectrum(x, spec, self.arrivals, *ECHO_WINDOW, 8192)
        self.h, self.zero = impulse_response(x, spec, self.arrivals)
        self.label = {"both": "both speakers", "left": "bottom speaker (left)",
                      "right": "earpiece (right)"}[self.rec.meta["speakerChannel"]]

    def pulse(self, band):
        return WaveformSpec(self.fs, band[0] * 1e3, band[1] * 1e3, DURATION, DURATION, TAPER,
                            self.rec.spec.amplitude, 1)

    def snr_db(self, power, band, noise=None):
        noise = self.noise if noise is None else noise
        return 10 * np.log10(max(matched_filter_snr(self.f, power, noise, self.pulse(band)), 1e-3))

    def profile(self, band):
        """Range, and echo power over the noise power of one pulse (dB)."""
        s = chirp(self.pulse(band))
        env = np.abs(matched_filter(np.convolve(self.h, s), s))
        peak = int(np.argmax(env[:self.zero + 300]))
        r = (np.arange(len(env)) - peak) / self.fs * self.c / 2
        S2 = np.abs(np.fft.rfft(s, 8192)) ** 2
        noise = 2 * np.sum(S2 * self.noise) * (self.fs / 8192) / np.sum(s**2) ** 2
        return r, 20 * np.log10(env + 1e-15) - 10 * np.log10(noise)

    def width_cm(self, band):
        """-3 dB width of the compressed direct sound."""
        r, level = self.profile(band)
        i = int(np.argmin(np.abs(r)))
        lo = hi = i
        while level[lo] > level[i] - 3:
            lo -= 1
        while level[hi] > level[i] - 3:
            hi += 1
        return 100 * (r[hi] - r[lo])

    def late_spectrum(self, first=6e-3, last=60e-3):
        """Spectrum (dB) of what is left 6 to 60 ms after the direct sound."""
        a, b = self.zero + int(first * self.fs), self.zero + int(last * self.fs)
        part = self.h[a:b] * np.hanning(b - a)
        n = 1 << 15
        return np.fft.rfftfreq(n, 1 / self.fs), 20 * np.log10(np.abs(np.fft.rfft(part, n)) + 1e-12)


def shade(ax, band, text):
    ax.axvspan(*band, color=MUTED, alpha=0.12, lw=0)
    ax.text(np.mean(band), 0.03, text, transform=ax.get_xaxis_transform(), ha="center",
            color=MUTED, fontsize=8)


def name(band):
    return f"{band[0]}-{band[1]}"


def choose(rows):
    allowed = [r for r in rows if not r["rings"] and r["width_cm"] <= MAX_WIDTH_CM and r["walk_db"] is not None]
    best = max(r["walk_db"] for r in allowed)
    close = [r for r in allowed if r["walk_db"] >= best - TOLERANCE_DB]
    return max(close, key=lambda r: (r["f0"], r["walk_db"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--main", required=True, help="sweep with the speaker to be used")
    p.add_argument("--repeat", required=True, help="second sweep, to see how repeatable the scores are")
    p.add_argument("--other", required=True, help="sweep with the other speaker")
    p.add_argument("--walking", required=True, help="18-22 kHz pulse recording of a walking person")
    p.add_argument("--still", type=float, nargs=2, default=(4, 14), help="s in that file without motion")
    p.add_argument("--walk", type=float, nargs=2, default=(15, 23), help="s in that file with walking")
    p.add_argument("--out", type=Path, default=Path("docs/lab_report"))
    a = p.parse_args()
    main_, repeat, other = Sweep(a.main), Sweep(a.repeat), Sweep(a.other)
    fig_dir = a.out / "fig"
    fig_dir.mkdir(parents=True, exist_ok=True)

    walking = load(a.walking)
    fs = walking.spec.sample_rate
    def density(span):
        return welch(walking.samples[int(span[0] * fs):int(span[1] * fs)], fs, nperseg=8192)
    fw, still_noise = density(a.still)
    _, walk_noise = density(a.walk)
    walk_n = np.interp(main_.f, fw, walk_noise)

    f, level = main_.late_spectrum()
    near = (f > 13000) & (f < 14000)
    peaks, _ = find_peaks(np.where(near, level, -300), prominence=8, distance=60)
    ring = np.sort(f[peaks[np.argsort(-level[peaks])][:2]])

    rows = []
    for band in BANDS:
        walk = None if band[1] > WALK_NOISE_LIMIT else float(np.mean(
            [s.snr_db(s.echo, band, walk_n) for s in (main_, repeat)]))
        quiet = [s.snr_db(s.echo, band) for s in (main_, repeat)]
        rows.append({"band": name(band), "f0": band[0], "f1": band[1],
                     "rings": bool(band[0] * 1e3 < ring[1] and band[1] * 1e3 > ring[0]),
                     "direct_db": main_.snr_db(main_.direct, band), "echo_db": float(np.mean(quiet)),
                     "echo_runs_db": quiet, "walk_db": walk, "width_cm": main_.width_cm(band)})
    chosen = choose(rows)
    NEW = (chosen["f0"], chosen["f1"])

    # --- 1. Response and noise
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
    for s, color in ((repeat, BLUE), (main_, ORANGE), (other, AQUA)):
        keep = (s.f > 1000) & (s.f < 23500)
        ax[0].plot(s.f[keep] / 1e3, 10 * np.log10(s.direct[keep]), color=color, lw=1.4, label=s.label)
    keep = (fw > 1000) & (fw < WALK_NOISE_LIMIT * 1e3)
    ax[1].plot(fw[keep] / 1e3, 10 * np.log10(walk_noise[keep]), color=ORANGE, lw=1, label="person walking")
    ax[1].plot(fw[keep] / 1e3, 10 * np.log10(still_noise[keep]), color=BLUE, lw=1, label="person standing still")
    ax[1].legend(loc="upper right")
    ax[0].set(title="Direct sound: response $|H(f)|^2$ from speaker to microphone", ylabel="$|H|^2$ (dB)")
    ax[1].set(title="Noise density $N(f)$ in the first recording", ylabel="$N$ (dB re full scale²/Hz)",
              xlabel="Frequency $f$ (kHz)")
    ax[0].legend(loc="lower left")
    shade(ax[0], NEW, "chosen")
    shade(ax[0], (18, 22), "first attempt")
    fig.savefig(fig_dir / "response.pdf")

    # --- 2. Ringing
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    keep = (f > 5000) & (f < 21000)
    _, other_level = other.late_spectrum()
    ax.plot(f[keep] / 1e3, other_level[keep], color=AQUA, lw=0.8, label=other.label)
    ax.plot(f[keep] / 1e3, level[keep], color=ORANGE, lw=0.8, label=main_.label)
    ax.annotate(f"ringing at {ring[0]/1e3:.2f} and {ring[1]/1e3:.2f} kHz", (ring[1] / 1e3, level[near].max()),
                xytext=(25, 2), textcoords="offset points", color=INK,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.set(xlabel="Frequency $f$ (kHz)", ylabel="Level (dB)", ylim=(-125, -60),
           title="What remains 6 to 60 ms after the direct sound")
    ax.legend(loc="lower left")
    fig.savefig(fig_dir / "ringing.pdf")

    # --- 3. Echo profiles
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.8), sharex=True, sharey=True)
    for ax, band, note in zip(axes, (OLD, TRAP, NEW), ("first attempt", "looks best, but shows ringing", "chosen")):
        r, level = main_.profile(band)
        ax.plot(r, level, color=BLUE, lw=1.1)
        ax.axhline(0, color=MUTED, ls="--", lw=1)
        ax.set(title=f"{band[0]}-{band[1]} kHz: {note}", ylabel="$\\chi$ (dB)", xlim=(-0.3, 5), ylim=(-25, 75))
    axes[0].text(4.95, 3, "noise of one pulse", ha="right", color=MUTED, fontsize=8)
    axes[-1].set_xlabel("Range $R$ behind the direct sound (m)")
    fig.savefig(fig_dir / "profiles.pdf")

    # --- 4. Score of every band
    table = {r["band"]: r for r in rows}
    shown = [table[name(b)] for b in SHOWN]
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 4.6), sharey=True, width_ratios=(1.5, 1))
    y = np.arange(len(shown))[::-1]
    for i, row in zip(y, shown):
        if row["walk_db"] is not None:
            ax[0].plot([row["walk_db"], row["echo_db"]], [i, i], color=AXIS, lw=1.5, zorder=1)
            ax[0].plot(row["walk_db"], i, "o", color=ORANGE, ms=6.5)
        ax[0].plot(row["echo_db"], i, "o", color=BLUE, ms=6.5)
        ax[1].plot(row["width_cm"], i, "o", color=MUTED, ms=6.5)
    ax[0].plot([], [], "o", color=BLUE, label="quiet room")
    ax[0].plot([], [], "o", color=ORANGE, label="person walking")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    ax[0].set_yticks(y, [r["band"] + ("  rings" if r["rings"] else "") for r in shown])
    for a_ in ax:
        a_.axhspan(*(y[SHOWN.index(NEW)] + np.array([-0.45, 0.45])), color=MUTED, alpha=0.12, lw=0)
    ax[0].set(xlabel="Echo-to-noise ratio $\\chi_{echo}$ (dB)", ylabel="Band $f_0$-$f_1$ (kHz)")
    ax[1].axvline(MAX_WIDTH_CM, color=MUTED, ls="--", lw=1)
    ax[1].text(MAX_WIDTH_CM + 0.15, y[0] + 0.35, "limit", color=MUTED, fontsize=8)
    ax[1].set(xlabel="Pulse width $\\Delta R_{-3dB}$ (cm)", xlim=(0, None))
    fig.savefig(fig_dir / "band_scores.pdf")

    print(f"Ringing at {ring[0]:.0f} and {ring[1]:.0f} Hz, beat period {1e3 / (ring[1] - ring[0]):.1f} ms "
          f"= {100 * main_.c / 2 / (ring[1] - ring[0]):.0f} cm of range")
    print("band (kHz)  direct  echo quiet  echo walking  width(cm)  ringing")
    for r in rows:
        walk = "   -" if r["walk_db"] is None else f"{r['walk_db']:6.1f}"
        print(f"{r['band']:>9}  {r['direct_db']:6.1f} {r['echo_db']:9.1f}  {walk:>10} {r['width_cm']:12.1f}    "
              f"{'yes' if r['rings'] else 'no'}")
    print(f"Chosen: {chosen['band']} kHz")
    (a.out / "band_choice.json").write_text(json.dumps(
        {"ringing_hz": ring.tolist(), "sound_speed": main_.c, "chosen": chosen["band"], "bands": rows}, indent=1))


if __name__ == "__main__":
    main()
