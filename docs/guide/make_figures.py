"""Figures and computed numbers for the guide. Run before compiling guide.tex.

Everything comes from the project code, so the guide cannot drift away from it.
Needs results/simulated_benchmark.json (analysis/03_simulated_benchmark.py).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, f as f_dist, norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sonar.detection import (DetectorSettings, detect, integrate, pulse_matrix,  # noqa: E402
                             speed_of_sound, subtract_background, threshold_factor,
                             two_pulse_canceller)
from sonar.plots import AQUA, AXIS, BLUE, INK, MUTED, ORANGE, plt, range_time  # noqa: E402
from sonar.processing import matched_filter  # noqa: E402
from sonar.signals import WaveformSpec, chirp  # noqa: E402
from sonar.simulate import Room, chirp_at, pacing, room_recording  # noqa: E402

FIG = Path(__file__).parent / "fig"
C, FS = 343.0, 48000
SPEC = WaveformSpec(FS, 18000, 22000, 0.010, 0.040, 0.5, 0.5, 1500)
B, T, FC, PRI = 4000.0, 0.010, 20000.0, 0.040
LAM = C / FC
N = {}        # numbers exported to LaTeX


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", dpi=250)
    plt.close(fig)


def fig_chirp():
    from dataclasses import replace
    s = chirp(replace(SPEC, amplitude=1))
    t = np.arange(len(s)) / FS * 1e3
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    fine = np.linspace(0, T, 8000, endpoint=False)
    a.plot(fine * 1e3, chirp_at(replace(SPEC, amplitude=1), fine), color=BLUE, lw=0.5)
    a.set(title="Waveform", xlabel="Time (ms)", ylabel="Amplitude")
    b.plot(t, 18 + 4 * t / 10, color=BLUE)
    b.set(title="Instantaneous frequency", xlabel="Time (ms)", ylabel="Frequency (kHz)", ylim=(17, 23))
    save(fig, "chirp")


def envelope(spec, fine=16):
    """Compressed pulse against range offset, on a fine grid (oversampled)."""
    from dataclasses import replace
    over = replace(spec, sample_rate=FS * fine)
    s = chirp(over)
    pad = np.zeros(len(s))
    env = np.abs(matched_filter(np.concatenate([pad, s, pad]), s))
    r = (np.arange(len(env)) - len(s)) / (FS * fine) * C / 2
    return r, env / env.max()


def fig_compression():
    from dataclasses import replace
    rng = np.random.default_rng(3)
    spec = replace(SPEC, amplitude=1)
    s = chirp(spec)
    n = int(0.04 * FS)
    x = 0.5 * rng.standard_normal(n) * 1.6
    for r in (2.0, 3.0):
        i = int(2 * r / C * FS)
        x[i:i + len(s)] += 0.45 * s
    r = np.arange(n) / FS * C / 2
    env = np.abs(matched_filter(x, s))[:n]
    fig, (a, b) = plt.subplots(2, 1, figsize=(6.3, 3.3), sharex=True)
    a.plot(r, x, color=BLUE, lw=0.5)
    a.set(title="Received signal: two echoes hidden in noise", ylabel="Amplitude")
    b.plot(r, env, color=BLUE, lw=1.2)
    b.set(title="After the matched filter", ylabel="Envelope", xlabel="Range (m)", xlim=(0, 5))
    for v in (2.0, 3.0):
        b.annotate(f"echo at {v:.0f} m", (v, env[int(2 * v / C * FS)]), xytext=(6, 0),
                   textcoords="offset points", color=MUTED, va="center")
    save(fig, "compression")


def fig_taper():
    from dataclasses import replace
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for taper, color, label in [(0.0, ORANGE, "no taper"), (0.5, BLUE, "50% taper (used)")]:
        r, e = envelope(replace(SPEC, taper=taper))
        db = 20 * np.log10(e + 1e-9)
        ax.plot(r * 100, db, color=color, lw=1.4, label=label)
        width = np.ptp(r[db > -3])
        i = np.argmax(e)
        j = i
        while e[j + 1] < e[j]:
            j += 1
        pslr = 20 * np.log10(e[j:].max())
        key = "Rect" if taper == 0 else "Tap"
        N[f"width{key}"] = f"{100 * width:.1f}"
        N[f"pslr{key}"] = f"{pslr:.0f}"
    ax.set(xlabel="Range offset (cm)", ylabel="Level (dB)", ylim=(-60, 2), xlim=(-40, 40))
    ax.legend()
    save(fig, "taper")


def fig_resolution():
    from dataclasses import replace
    fine = 16
    spec = replace(SPEC, sample_rate=FS * fine, amplitude=1)
    s = chirp(spec)
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1), sharey=True)
    for ax, gap in zip(axes, (0.02, 0.06, 0.12)):
        # Quadrature phase between the echoes: the average case, neither in nor out of phase.
        d = round(gap * 2 / FS / C * FS * FC) / FC + 0.25 / FC
        t = np.arange(-len(s), 3 * len(s)) / spec.sample_rate
        x = chirp_at(spec, t) + chirp_at(spec, t - d)
        e = np.abs(matched_filter(x, s))
        ax.plot(t[:len(e)] * C / 2 * 100, e, color=BLUE, lw=1.5)
        for v in (0, d * C / 2 * 100):
            ax.axvline(v, color=ORANGE, lw=1, ls="--")
        ax.set(title=f"{d * C / 2 * 100:.0f} cm apart", xlabel="Range (cm)", xlim=(-12, 25))
    axes[0].set_ylabel("Envelope")
    save(fig, "resolution")


def mf_noise_power(room):
    """Mean |matched filter output|^2 for white noise (complex output, unit signal peak)."""
    s = chirp(SPEC)
    return 2 * room.noise_rms**2 / np.sum(s**2)


def fig_budget():
    room = Room()
    r = np.linspace(0.5, 6, 200)
    person = 20 * np.log10(room.person_gain(r))
    absorb = -room.absorption_db_per_m * 2 * r
    plate = 20 * np.log10(room.direct_distance / (2 * r)) + absorb
    noise = 10 * np.log10(mf_noise_power(room) / room.direct_level**2)
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.plot(r, plate, color=AQUA)
    ax.plot(r, person, color=BLUE)
    ax.axhline(noise, color=MUTED, ls="--", lw=1.2)
    ax.text(5.95, plate[-1] + 3, "large flat wall", ha="right", color=INK)
    ax.text(2.2, -52, "person, 0.1 m²", color=INK)
    ax.text(0.55, noise + 2, "noise after the matched filter", color=INK)
    ax.set(xlabel="Range (m)", ylabel="Level relative to direct sound (dB)", xlim=(0.5, 6))
    save(fig, "budget")
    for q in (1, 4):
        N["personAt" + {1: "One", 4: "Four"}[q]] = f"{20 * np.log10(room.person_gain(q)):.0f}"
    N["noiseLevel"] = f"{noise:.0f}"


def fig_ambiguity():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    r = np.linspace(1, 10, 200)
    a.plot(r, C * LAM / 8 / r, color=BLUE)
    a.fill_between(r, 0, C * LAM / 8 / r, color=BLUE, alpha=0.12, lw=0)
    ru, vu = C * PRI / 2, LAM / 4 / PRI
    a.plot(ru, vu, "o", color=ORANGE, ms=7)
    a.annotate("our design", (ru, vu), xytext=(4, 8), textcoords="offset points", color=INK)
    a.axhline(1, color=MUTED, ls="--", lw=1.2)
    a.text(9.9, 1.03, "walking", ha="right", color=INK)
    a.text(1.35, 0.1, "unambiguous", color=INK)
    a.set(title="Range or speed, not both", xlabel="Unambiguous range (m)",
          ylabel="Unambiguous speed (m/s)", ylim=(0, 1.2), xlim=(1, 10))
    v = np.linspace(0, 1.0, 2001)
    fold = (v + vu) % (2 * vu) - vu
    fold[np.abs(np.diff(fold, prepend=fold[0])) > vu] = np.nan
    b.plot(v, v, color=MUTED, ls="--", lw=1.2)
    b.plot(v, fold, color=BLUE, lw=1.4)
    b.text(0.42, 0.52, "truth", color=INK, ha="right")
    b.text(0.55, 0.16, "measured from phase", color=INK)
    b.set(title="Aliasing", xlabel="True radial speed (m/s)", ylabel="Apparent speed (m/s)")
    save(fig, "ambiguity")


def fig_coupling():
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    t = np.array([0, 10])
    ax.plot(t, [18, 22], color=BLUE)
    shift = 1.2    # exaggerated, kHz
    ax.plot(t, [18 + shift, 22 + shift], color=ORANGE)
    ax.plot(t - shift / 0.4, [18, 22], color=MUTED, ls="--", lw=1.2)
    ax.text(7.7, 20.6, "echo, target at rest", color=INK)
    ax.text(3.5, 21.7, "echo, approaching target", color=INK, ha="right")
    ax.annotate("", (5 - shift / 0.4, 20), (5, 20), arrowprops=dict(arrowstyle="->", color=INK))
    ax.text(-3.3, 20.1, "looks like an\nearlier echo", color=INK)
    ax.set(xlabel="Time (ms)", ylabel="Frequency (kHz)", xlim=(-3.5, 11), ylim=(17.5, 23.7))
    save(fig, "coupling")


def fig_velocity_response():
    s = chirp(SPEC)
    dt = np.arange(-2.2e-3, 2.2e-3, 1e-6)
    from scipy.signal import hilbert
    h = np.conj(hilbert(s)) / np.sum(s**2)
    n = np.arange(len(s)) / FS
    A = np.array([np.sum(chirp_at(SPEC, n - d) * h) for d in dt])
    cells = np.arange(-400, 60) * 12 / FS
    speeds = np.linspace(0.005, 1.2, 320)
    memory = DetectorSettings().memory
    gains = {"two": [], "bg": []}
    for v in speeds:
        k = np.arange(90)
        tau = -2 * v * k * PRI / C
        d = tau[:, None] - cells[None, :]
        M = np.interp(d, dt, A.real, 0, 0) + 1j * np.interp(d, dt, A.imag, 0, 0)
        ref = np.sum(np.abs(M[40:]) ** 2)
        gains["two"].append(np.sum(np.abs(two_pulse_canceller(M)[40:]) ** 2) / ref)
        gains["bg"].append(np.sum(np.abs(subtract_background(M, memory)[40:]) ** 2) / ref)
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    ax.plot(speeds, 10 * np.log10(gains["two"]), color=ORANGE, lw=1.4, label="two-pulse difference")
    ax.plot(speeds, 10 * np.log10(gains["bg"]), color=BLUE, label=f"background subtraction, memory {memory:.0f} pulses")
    ax.set(xlabel="Radial speed (m/s)", ylabel="Output / input power (dB)", ylim=(-22, 7), xlim=(0, 1.2))
    ax.legend(loc="lower right")
    save(fig, "velocity_response")
    bg = 10 * np.log10(gains["bg"])
    N["mdv"] = f"{100 * speeds[np.argmax(bg > -3)]:.0f}"
    near = np.abs(speeds - LAM / 2 / PRI) < 0.03
    N["blindTwo"] = f"{-(10 * np.log10(gains['two']))[near].min():.0f}"
    N["blindBg"] = f"{-bg[near].min():.0f}"


def fig_hypotheses():
    z = np.linspace(0, 40, 1000)
    snr, pfa = 10 ** 1.3, 1e-2
    thr = -np.log(pfa)
    p0, p1 = np.exp(-z), np.exp(-z / (1 + snr)) / (1 + snr)
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.semilogy(z, p0, color=MUTED)
    ax.semilogy(z, p1, color=BLUE)
    ax.fill_between(z, 1e-5, p0, where=z >= thr, color=MUTED, alpha=0.35, lw=0)
    ax.fill_between(z, 1e-5, p1, where=z >= thr, color=BLUE, alpha=0.15, lw=0)
    ax.axvline(thr, color=ORANGE, lw=1.6)
    ax.text(thr + 0.4, 0.45, "threshold", color=INK)
    ax.text(0.4, 3e-3, "noise\nonly", color=INK)
    ax.text(22, 2.6e-2, "noise + echo", color=INK)
    ax.text(thr + 0.35, 1.4e-4, "false\nalarms", color=INK, fontsize=8)
    ax.text(18, 1e-3, "detections", color=INK)
    ax.set(xlabel="Power / mean noise power", ylabel="Probability density", ylim=(1e-5, 1.2), xlim=(0, 40))
    save(fig, "hypotheses")


def fig_roc_theory():
    pfa = np.logspace(-8, 0, 300)
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    shades = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]
    for snr_db, color in zip((5, 10, 15, 20), shades):
        pd = pfa ** (1 / (1 + 10 ** (snr_db / 10)))
        ax.semilogx(pfa, pd, color=color)
        ax.text(1.3e-8, pd[0] + 0.035, f"{snr_db} dB", color=INK, fontsize=8)
    ax.semilogx(pfa, pfa, color=MUTED, ls="--", lw=1.2)
    ax.text(0.04, 0.12, "guessing", color=INK, ha="right")
    ax.set(xlabel="False alarm probability", ylabel="Detection probability", ylim=(0, 1.02), xlim=(1e-8, 1))
    save(fig, "roc_theory")


def fig_cfar():
    rng = np.random.default_rng(5)
    n, t, g, tr = 60, 30, 5, 10
    p = rng.gamma(4, 0.25, n)
    p[28:33] += [3, 9, 16, 8, 2.5]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for lo, hi, color, alpha in [(t - g - tr, t - g, BLUE, .15), (t + g + 1, t + g + tr + 1, BLUE, .15),
                                 (t - g, t, MUTED, .15), (t + 1, t + g + 1, MUTED, .15)]:
        ax.axvspan(lo - .5, hi - .5, color=color, alpha=alpha, lw=0)
    ax.plot(p, color=BLUE, drawstyle="steps-mid", lw=1.5)
    noise = np.r_[p[t - g - tr:t - g], p[t + g + 1:t + g + tr + 1]].mean()
    level = noise * threshold_factor(1e-5, 4, 20)
    ax.plot([t - g - tr, t + g + tr], [level, level], color=ORANGE, lw=1.6)
    ax.text(t + g + tr + 0.7, level, "threshold", va="center", color=INK)
    for x, label in [(t - g - tr / 2, "training"), (t + g + tr / 2, "training"),
                     (t - g / 2 - .5, "guard"), (t + g / 2 + .5, "guard")]:
        ax.text(x, 18.6, label, ha="center", color=INK, fontsize=8)
    ax.set(xlabel="Range cell", ylabel="Power", ylim=(0, 20), xlim=(0, n - 1))
    save(fig, "cfar")


def fig_kalman():
    x = np.linspace(1.4, 2.8, 500)
    pred, meas = (2.0, 0.18), (2.25, 0.10)
    w = pred[1] ** 2 / (pred[1] ** 2 + meas[1] ** 2)
    post = (pred[0] + w * (meas[0] - pred[0]), np.sqrt((1 - w)) * pred[1])
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for (m, s), color, label, dx, ha in [(pred, MUTED, "prediction", -0.08, "right"),
                                         (meas, ORANGE, "measurement", 0.12, "left"),
                                         (post, BLUE, "combined", -0.09, "right")]:
        y = norm.pdf(x, m, s)
        ax.plot(x, y, color=color)
        ax.text(m + dx, y.max() * 0.95, label, color=INK, ha=ha)
    ax.set(xlabel="Range (m)", ylabel="Probability density", ylim=(0, 5.2))
    N["kalGain"], N["kalMean"], N["kalSd"] = f"{w:.2f}", f"{post[0]:.2f}", f"{post[1]:.3f}"
    save(fig, "kalman")


def fig_simulation():
    x, truth = room_recording(SPEC, 1.0, Room(), pacing(1, 5.5, 1.0, 8.0), seed=9000)
    ranges, M = pulse_matrix(x, SPEC, 1.0)
    s = DetectorSettings()
    d = detect(ranges, M, s)
    t = np.arange(len(M)) * PRI
    floor = np.median(d.power[s.settle:])
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 5.6), sharex=True, height_ratios=[4, 4, 1.1])
    range_time(axes[0], t, ranges, np.abs(M) ** 2, floor)
    axes[0].set_title("Before clutter suppression")
    im = range_time(axes[1], t, ranges, d.power, floor)
    axes[1].plot(t, d.range_estimate, ".", ms=2, color=ORANGE)
    axes[1].set_title("After clutter suppression (orange: detections)")
    fig.colorbar(im, ax=axes[:2], label="Power (dB)")
    axes[2].fill_between(t, d.motion, step="mid", color=ORANGE, lw=0)
    axes[2].set(title="Motion alarm", xlabel="Time (s)", ylim=(0, 1.1), yticks=[0, 1], xlim=(0, t[-1]))
    axes[2].set_yticklabels(["no", "yes"])
    save(fig, "simulation")


def swerling_pd(snr, s, training):
    """Independent fading from pulse to pulse, L looks averaged."""
    factor = threshold_factor(s.pfa, s.looks, training)
    return f_dist.sf(factor / (1 + snr), 2 * s.looks, 2 * s.looks * training)


def fig_benchmark():
    res = json.loads((ROOT / "results/simulated_benchmark.json").read_text())
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for key, color, label in [("map", BLUE, "clutter map"), ("cfar", ORANGE, "cell-averaging CFAR")]:
        ax.semilogx(np.maximum(res[key]["roc_pfa"], 1e-6), res[key]["roc_pd"], color=color, label=label)
        ax.plot(res[key]["pfa_per_pulse"], res[key]["pd"], "o", color=color, ms=7)
    ax.set(xlabel="False alarm probability per pulse", ylabel="Detection probability",
           xlim=(1e-4, 1), ylim=(0.4, 1.02))
    ax.legend(loc="lower right")
    save(fig, "roc_sim")

    room, s = Room(), DetectorSettings()
    r = np.linspace(1, 6, 200)
    snr = (room.direct_level * room.person_gain(r)) ** 2 / mf_noise_power(room)
    training = 75 / s.looks
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    ax.fill_between(r, swerling_pd(0.17 * snr, s, training), swerling_pd(snr, s, training),
                    color=MUTED, alpha=0.25, lw=0, label="theory, noise only")
    edges = np.array(res["map"]["range_bins_m"])
    mid, pd = (edges[1:] + edges[:-1]) / 2, np.array(res["map"]["pd_by_range"])
    ci = np.array(res["map"]["pd_by_range_ci"])
    ax.errorbar(mid, pd, np.abs(ci.T - pd), fmt="o", color=BLUE, ms=6, lw=1.5, label="simulated recordings")
    ax.set(xlabel="Range (m)", ylabel="Detection probability", ylim=(0, 1.05), xlim=(1, 6))
    ax.legend(loc="lower left")
    save(fig, "pd_range")
    for key, tag in [("map", "Map"), ("cfar", "Cfar")]:
        m = res[key]
        N[f"pd{tag}"] = f"{100 * m['pd']:.0f}"
        N[f"pdLo{tag}"], N[f"pdHi{tag}"] = (f"{100 * v:.0f}" for v in m["pd_ci"])
        N[f"pfaPulse{tag}"] = f"{100 * m['pfa_per_pulse']:.1f}"
        N[f"faCount{tag}"] = f"{m['false_motion_episodes']}"
        N[f"faHour{tag}"] = f"{m['false_motion_episodes_per_hour']:.1f}" if tag == "Map" else f"{m['false_motion_episodes_per_hour']:.0f}"
        N[f"cellPfa{tag}"] = f"{m['measured_pfa_per_cell'] * 1e5:.0f}"
        N[f"bias{tag}"], N[f"rmse{tag}"] = f"{100 * m['range_bias_m']:.0f}", f"{100 * m['range_rmse_m']:.0f}"
        N[f"sd{tag}"] = f"{100 * m['range_sd_m']:.0f}"
        N[f"delay{tag}"], N[f"worst{tag}"] = f"{m['median_time_to_detect_s']:.2f}", f"{m['worst_time_to_detect_s']:.2f}"
        n, h = m["false_motion_episodes"], m["empty_hours"]
        N[f"faLo{tag}"], N[f"faHi{tag}"] = f"{chi2.ppf(.025, 2 * n) / 2 / h:.1f}", f"{chi2.ppf(.975, 2 * n + 2) / 2 / h:.1f}"
    N["emptyMinutes"] = f"{60 * res['map']['empty_hours']:.0f}"
    N["nEmpty"], N["nWalks"] = str(res["empty"]), str(res["walks"])
    p = dict(zip(res["map"]["range_bins_m"], res["map"]["pd_by_range"]))
    N["pdFar"] = f"{100 * p[5.0]:.0f}"
    N["pdFourHalf"] = f"{100 * p[4.5]:.0f}"


def constants():
    s = chirp(SPEC)
    f = np.fft.rfftfreq(1 << 16, 1 / FS)
    S2 = np.abs(np.fft.rfft(s, 1 << 16)) ** 2
    mean = np.sum(f * S2) / S2.sum()
    brms = np.sqrt(np.sum((f - mean) ** 2 * S2) / S2.sum())
    N["brms"] = f"{brms / 1000:.2f}"
    for snr_db, tag in [(20, "Twenty"), (30, "Thirty")]:
        # sigma_tau = 1 / (2 pi beta sqrt(2E/N0)), where 2E/N0 is the peak SNR
        N[f"crlb{tag}"] = f"{C / 2 / (2 * np.pi * brms * np.sqrt(10 ** (snr_db / 10))) * 1000:.1f}"
    N["energyFrac"] = f"{np.mean(s**2) / (SPEC.amplitude**2 / 2):.2f}"
    need = np.log(1e-5) / np.log(0.9) - 1
    N["snrNeeded"] = f"{10 * np.log10(need):.0f}"
    N["alphaInf"] = f"{-np.log(1e-5):.1f}"
    N["alphaTwenty"] = f"{float(threshold_factor(1e-5, 1, 20)):.1f}"
    N["alphaFour"] = f"{float(threshold_factor(1e-5, 4, 20)):.1f}"
    N["cTwentyFive"] = f"{speed_of_sound(25):.1f}"


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for name, function in list(globals().items()):
        if name.startswith("fig_"):
            function()
    constants()
    minus = {k: v.replace("-", "\\ensuremath{-}") for k, v in N.items()}      # real minus signs
    lines = [f"\\newcommand{{\\n{k[0].upper() + k[1:]}}}{{{v}}}" for k, v in sorted(minus.items())]
    (Path(__file__).parent / "numbers.tex").write_text("% Made by make_figures.py\n" + "\n".join(lines) + "\n")
    print("\n".join(f"{k} = {v}" for k, v in sorted(N.items())))
