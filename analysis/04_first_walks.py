"""Step 4: compare recordings A (half volume) and B (full volume) of the same walk.

Traces the front edge of the moving echo in B, measures echo, clutter and noise against
range, and tests whether A contains the same walk too faintly to see. Makes the figures
and numbers of the lab report.

Usage: python analysis/04_first_walks.py data/A.json data/B.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import detect, front_edge, pulse_matrix, smooth_path, speed_of_sound  # noqa: E402
from sonar.plots import AQUA, BLUE, INK, MUTED, ORANGE, POWER_MAP, plt  # noqa: E402
from sonar.processing import direct_path_times, matched_filter  # noqa: E402
from sonar.recording import load  # noqa: E402
from sonar.signals import chirp  # noqa: E402
from sonar.simulate import Room  # noqa: E402

OUT = ROOT / "docs/lab_report"
STILL = slice(75, 350)           # pulses with the person standing still (3 to 14 s)
WALK = slice(385, 1000)          # pulses with the person walking (15.4 to 40 s)


def db(x):
    return 10 * np.log10(x)


class Run:
    def __init__(self, path):
        self.rec = load(path)
        x, spec, lead, fs = self.rec.samples, self.rec.spec, self.rec.lead_in, self.rec.spec.sample_rate
        envelope = np.abs(matched_filter(x, chirp(spec))) ** 2
        self.noise = np.mean(envelope[int(0.3 * fs):int((lead - 0.3) * fs)])
        self.direct = np.median(envelope[np.round(direct_path_times(x, spec, lead)).astype(int)])
        self.r, M = pulse_matrix(x, spec, lead, speed_of_sound(self.rec.meta["temperatureC"]), r_max=5.5)
        self.d = detect(self.r, M)
        self.t = np.arange(len(M)) * spec.period
        self.still = self.d.power[STILL].mean(axis=0)
        self.edge = front_edge(self.r, self.d.power)
        self.path = smooth_path(self.edge)


def fig_walks(A, B):
    fig, ax = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True, sharey=True)
    for a, run, title in ((ax[0], A, "A: half volume"), (ax[1], B, "B: full volume")):
        image = a.pcolormesh(run.t, run.r, db(run.d.power / run.still + 1e-12).T, cmap=POWER_MAP,
                             vmin=0, vmax=20, rasterized=True)
        a.grid(False)
        a.set(title=title, ylabel="Range $R$ (m)", ylim=(0.4, 5))
    ax[1].plot(B.t, B.path, color=ORANGE, lw=1.6, label="front edge")
    ax[1].legend(loc="upper left")
    ax[1].set_xlabel("Time $t$ since the first chirp (s)")
    fig.colorbar(image, ax=ax, label="Change compared with standing still (dB)")
    fig.savefig(OUT / "fig/walks.pdf")


def fig_estimates(B):
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    ax.plot(B.t, B.d.range_estimate, ".", ms=3, color=MUTED, label="strongest cell (until now)")
    ax.plot(B.t, B.edge, ".", ms=3, color=ORANGE, label="front edge, single chirps")
    ax.set(xlabel="Time $t$ since the first chirp (s)", ylabel="Estimated range (m)", ylim=(0.4, 5))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, markerscale=2)
    fig.savefig(OUT / "fig/estimates.pdf")


def levels(B):
    """Echo, clutter and noise against range, relative to the direct sound."""
    path = B.path[WALK]
    echo = np.full(len(path), np.nan)
    for i, (p, r) in enumerate(zip(B.d.power[WALK], path)):
        if np.isfinite(r):
            echo[i] = p[(B.r > r - 0.1) & (B.r < r + 0.5)].max()
    centres, values = [], []
    for lo in np.arange(0.7, 3.0, 0.3):
        inside = (path >= lo) & (path < lo + 0.3)
        if inside.sum() > 10:
            centres.append(float(np.median(path[inside])))
            values.append(float(db(echo[inside].mean() / B.direct)))
    return np.array(centres), np.array(values)


def fig_levels(B, centres, values):
    keep = (B.r > 0.6) & (B.r < 3.6)
    room = Room()
    q = np.linspace(0.7, 3.5, 100)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(q, [20 * np.log10(room.person_gain(v)) for v in q], color=MUTED, ls=":", label="person, as assumed before")
    ax.plot(centres, values, "o-", color=ORANGE, ms=6, lw=1.6, label="person, measured")
    ax.plot(B.r[keep], db(B.still[keep] / B.direct), color=BLUE, lw=1.4, label="residual clutter, standing still")
    ax.axhline(db(B.noise / B.direct), color=INK, lw=1, ls="--", label="noise of one chirp")
    ax.set(xlabel="Range $R$ (m)", ylabel="Level $L$ relative to\nthe direct sound (dB)", xlim=(0.6, 3.6))
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(OUT / "fig/levels.pdf")


def faint_walk(A, B):
    """Mean log power of A along B's path, shifted in time and range.

    Chirps are first divided by their median over range, which removes noise bursts.
    """
    inside = (A.r > 0.6) & (A.r < 5)
    q = A.d.power[:, inside] / A.still[inside]
    q = np.log(np.maximum(q / np.maximum(np.median(q, axis=1, keepdims=True), 1e-12), 1e-6))
    r = A.r[inside]
    i = np.arange(WALK.start, WALK.stop)
    i = i[np.isfinite(B.path[i]) & (B.path[i] < 1.8)]
    dts, drs = np.arange(-125, 126, 5), np.arange(-0.4, 3.0, 0.1)
    score = np.full((len(dts), len(drs)), np.nan)
    for a, dt in enumerate(dts):
        pulse = i + dt
        ok = (pulse >= WALK.start) & (pulse < len(q))
        for b, dr in enumerate(drs):
            cell = np.round((B.path[i[ok]] + 0.15 + dr - r[0]) / (r[1] - r[0])).astype(int)
            good = (cell >= 0) & (cell < len(r))
            if good.sum() > 200:
                score[a, b] = q[pulse[ok][good], cell[good]].mean()
    far = score[:, drs > 1.0]
    a, b = np.unravel_index(np.nanargmax(score), score.shape)
    z = (score - np.nanmean(far)) / np.nanstd(far)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    image = ax.pcolormesh(drs, dts * A.rec.spec.period, z, cmap=POWER_MAP, vmin=0, vmax=5)
    ax.grid(False)
    ax.set(xlabel="Range shift $\\Delta R$ (m)", ylabel="Time shift $\\Delta t$ (s)")
    fig.colorbar(image, ax=ax, label="Agreement with B's path $z$")
    fig.savefig(OUT / "fig/faint_walk.pdf")
    return float(z[a, b]), float(dts[a] * A.rec.spec.period), float(drs[b])


def main():
    A, B = Run(sys.argv[1]), Run(sys.argv[2])
    fig_walks(A, B)
    fig_estimates(B)
    centres, values = levels(B)
    fig_levels(B, centres, values)
    z, dt, dr = faint_walk(A, B)
    walking, path = B.edge[WALK], B.path[WALK]
    still = np.interp(centres + 0.1, B.r, db(B.still / B.direct))
    offset = B.d.range_estimate[WALK] - path
    result = {
        "direct_over_noise_db": {"A": db(A.direct / A.noise), "B": db(B.direct / B.noise)},
        "alarm_still": {"A": A.d.motion[:350].mean(), "B": B.d.motion[:350].mean()},
        "alarm_walking": {"A": A.d.motion[WALK].mean(), "B": B.d.motion[WALK].mean()},
        "alarm_start_s": B.t[np.flatnonzero(B.d.motion)[0]],
        "edge_found_still": {"A": np.isfinite(A.edge[125:350]).mean(), "B": np.isfinite(B.edge[125:350]).mean()},
        "edge_found_walking": {"A": np.isfinite(A.edge[WALK]).mean(), "B": np.isfinite(walking).mean()},
        "edge_deviation_90pct_m": np.nanpercentile(np.abs(walking - path), 90),
        "edge_within_30cm": np.mean(np.abs(walking - path) < 0.3),
        "strongest_offset_m": np.nanpercentile(offset, [10, 50, 90]).tolist(),
        "nearest_m": np.nanmin(path), "person_range_m": centres.tolist(), "person_level_db": values.tolist(),
        "clutter_level_db": still.tolist(), "noise_level_db": db(B.noise / B.direct),
        "slope_db_per_decade": np.polyfit(np.log10(centres), values, 1)[0],
        "faint_walk": {"z": z, "dt_s": dt, "dr_m": dr}}
    text = json.dumps(result, indent=1, default=float)
    (OUT / "first_walks.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
