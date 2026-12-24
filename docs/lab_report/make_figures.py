"""Figures of the lab report that are not made by analysis/01_band_choice.py.

Usage: python docs/lab_report/make_figures.py
Needs results/simulated_benchmark.json, docs/lab_report/band_choice.json and the first
recording in data/. Running the settings comparison takes about a minute.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sonar.detection import DetectorSettings, detect, pulse_matrix, speed_of_sound  # noqa: E402
from sonar.plots import AQUA, AXIS, BLUE, INK, MUTED, ORANGE, plt, range_time  # noqa: E402
from sonar.processing import direct_path_times  # noqa: E402
from sonar.recording import load  # noqa: E402
from sonar.simulate import Room, pacing, room_recording  # noqa: E402

FIG = Path(__file__).resolve().parent / "fig"
FIRST = ROOT / "data/20261216_193752_pulses.json"
NEEDED_DB = 13.0          # single-pulse SNR needed for a reliable detection (see the guide)
DIRECT_DB = 39.0          # measured in the first recording, 18-22 kHz


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def fig_detectors():
    """Version 1 against version 2 on the same simulated recordings."""
    b = json.loads((ROOT / "results/simulated_benchmark.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    edges = np.array(b["map"]["range_bins_m"])
    mid = (edges[:-1] + edges[1:]) / 2
    for key, color, label in (("map", BLUE, "clutter map"), ("cfar", ORANGE, "cell-averaging CFAR")):
        pd, ci = np.array(b[key]["pd_by_range"]), np.array(b[key]["pd_by_range_ci"])
        rate = b[key]["false_motion_episodes_per_hour"]
        ax.errorbar(mid, pd, np.abs(ci.T - pd), color=color, marker="o", ms=5, lw=1.6,
                    label=f"{label}: {rate:.0f} false alarms per hour")
    ax.set(xlabel="Range $R$ of the simulated person (m)", ylabel="Detection probability $P_d$",
           ylim=(0, 1.05), title="Simulated: same detection, very different false alarms")
    ax.legend(loc="lower left")
    save(fig, "detectors")


def fig_tuning():
    """Every detector setting tried on the simulated development recordings."""
    tune = module(ROOT / "analysis/03_tune_settings.py")
    bench = tune.bench
    empty = [pulse_matrix(room_recording(bench.SPEC, bench.LEAD, Room(), None, seed=100 + i)[0],
                          bench.SPEC, bench.LEAD) for i in range(tune.RUNS)]
    rng = np.random.default_rng(7)
    walks = []
    for i in range(tune.RUNS):
        walk = pacing(1.0, 5.5, rng.uniform(0.6, 1.4), bench.ENTER)
        x, truth = room_recording(bench.SPEC, bench.LEAD, Room(), walk, seed=i)
        walks.append((*pulse_matrix(x, bench.SPEC, bench.LEAD), truth))
    fig, ax = plt.subplots(figsize=(6.5, 3.1))
    for confirm, color, size in (((12, 20), AQUA, 11), ((8, 12), BLUE, 6.5), ((3, 5), ORANGE, 6.5)):
        for memory, fill in ((6, color), (12, "white")):
            for pfa in (1e-5, 1e-6, 1e-7, 1e-8):
                r = bench.evaluate(empty, walks, DetectorSettings(memory=memory, pfa=pfa, confirm=confirm))
                rate = r["false_motion_episodes_per_hour"]
                ax.plot(rate, r["pd"], "o", ms=size, color=color, mfc=fill, mew=1.5)
                for what, want in (("first settings", (12, 1e-5, (3, 5))), ("chosen", (6, 1e-5, (8, 12)))):
                    if (memory, pfa, confirm) == want:
                        print(what, round(rate), round(r["pd"], 3))
                        ax.annotate(what, (rate, r["pd"]), xytext=(0, 12), textcoords="offset points",
                                    ha="center", color=INK)
        ax.plot([], [], "o", color=color, label=f"alarm if {confirm[0]} of {confirm[1]} pulses detect")
    ax.plot([], [], "o", color=MUTED, label="filled: memory 6 pulses")
    ax.plot([], [], "o", color=MUTED, mfc="white", mew=1.5, label="open: memory 12 pulses")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(-2, None)
    ax.set_xticks([0, 10, 100, 300], ["0", "10", "100", "300"])
    ax.margins(y=0.2)
    ax.set(xlabel="False motion alarms per hour, empty room", ylabel="Detection probability $P_d$")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "tuning")


def fig_first_recording():
    rec = load(FIRST)
    c = speed_of_sound(rec.meta["temperatureC"])
    ranges, M = pulse_matrix(rec.samples, rec.spec, rec.lead_in, c)
    d = detect(ranges, M, DetectorSettings())
    t = np.arange(len(M)) * rec.spec.period
    floor = np.median(d.power[50:])
    fig, ax = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True, height_ratios=[4, 4, 1])
    range_time(ax[0], t, ranges, np.abs(M) ** 2, floor)
    ax[0].set(title="Received echo power", ylabel="Range $R$ (m)")
    image = range_time(ax[1], t, ranges, d.power, floor)
    ax[1].plot(t, d.range_estimate, ".", ms=3, color=ORANGE, label="detection")
    ax[1].set(title="After background subtraction", ylabel="Range $R$ (m)")
    ax[1].legend(loc="upper left")
    fig.colorbar(image, ax=ax[:2], label="Power (dB above the median)")
    ax[2].fill_between(t, d.motion, step="mid", color=ORANGE, lw=0)
    ax[2].set(title="Motion alarm", xlabel="Time $t$ since the first chirp (s)", ylim=(0, 1.1), yticks=[0, 1])
    ax[2].set_yticklabels(["no", "yes"])
    save(fig, "first_recording")

    still, walk = slice(130, 275), slice(285, 499)
    rise = 10 * np.log10(d.power[walk].mean() / d.power[still].mean())
    print(f"residual power rise while walking, 18-22 kHz: {rise:.1f} dB")

    # Clock check: single arrivals against their running median
    arrivals = direct_path_times(rec.samples, rec.spec, rec.lead_in)
    shift = arrivals - np.arange(len(arrivals)) * rec.spec.period_samples
    shift -= np.median(shift)
    window = 9
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(shift, window), axis=1)
    tt = np.arange(len(shift)) * rec.spec.period
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    ax.plot(tt, shift, ".", ms=3, color=AXIS, label="single chirps (first check)")
    ax.plot(tt[window // 2: window // 2 + len(smooth)], smooth, color=BLUE, lw=1.6,
            label="running median over 9 chirps (new check)")
    ax.set(xlabel="Time $t$ since the first chirp (s)", ylabel="Timing shift $\\delta_k$ (samples)", ylim=(-2, 2.6))
    ax.legend(loc="upper left", ncols=2)
    save(fig, "clock")


def fig_progress():
    """Expected single-pulse SNR of a person, version by version."""
    choice = json.loads((Path(__file__).parent / "band_choice.json").read_text())
    bands = {r["band"]: r for r in choice["bands"]}
    new = bands[choice["chosen"]]
    gain = new["echo_db"] - bands["18-22"]["echo_db"]
    walking = new["echo_db"] - new["walk_db"]
    amplitude = 20 * np.log10(0.9 / 0.5)
    r = np.linspace(0.7, 4, 100)
    room = Room()
    old = DIRECT_DB + 20 * np.log10(np.array([room.person_gain(q) for q in r]))
    simulated = old + simulated_excess()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for y, color, style, label in (
            (simulated, MUTED, ":", "what the simulation assumed"),
            (old, ORANGE, "-", "18-22 kHz (first recording), quiet"),
            (old + gain, BLUE, "-", f"band {choice['chosen']} kHz, quiet"),
            (old + gain - walking, BLUE, "--", f"band {choice['chosen']} kHz, with walking noise"),
            (old + gain - walking + amplitude, AQUA, "--", "same, amplitude 0.9")):
        ax.plot(r, y, color=color, ls=style, lw=1.8, label=label)
    ax.axhline(NEEDED_DB, color=INK, lw=1)
    ax.text(3.98, NEEDED_DB + 1, "needed: 13 dB", ha="right", color=INK, fontsize=8)
    ax.set(xlabel="Range $R$ of the person (m)", ylabel="Expected $\\chi_{person}$ (dB)", xlim=(0.7, 4))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "progress")
    print(f"band gain {gain:.1f} dB, walking noise costs {walking:.1f} dB, amplitude {amplitude:.1f} dB")
    for q in (1, 2, 3):
        o = DIRECT_DB + 20 * np.log10(room.person_gain(q))
        print(f"{q} m: first {o:.0f}, new quiet {o+gain:.0f}, new walking {o+gain-walking:.0f}, "
              f"+amplitude {o+gain-walking+amplitude:.0f}, simulated {o+simulated_excess():.0f}")


def simulated_excess():
    """How much the direct-sound SNR in the simulator exceeds the measured one (dB)."""
    from sonar.processing import matched_filter
    from sonar.signals import chirp
    bench = module(ROOT / "analysis/03_simulated_benchmark.py")
    x, _ = room_recording(bench.SPEC, bench.LEAD, Room(), None, seed=1)
    env = np.abs(matched_filter(x, chirp(bench.SPEC)))
    fs = bench.SPEC.sample_rate
    noise = np.mean(env[int(0.3 * fs):int((bench.LEAD - 0.3) * fs)] ** 2)
    peak = np.median(env[np.round(direct_path_times(x, bench.SPEC, bench.LEAD)).astype(int)] ** 2)
    return 10 * np.log10(peak / noise) - DIRECT_DB


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    fig_detectors()
    fig_tuning()
    fig_first_recording()
    fig_progress()
