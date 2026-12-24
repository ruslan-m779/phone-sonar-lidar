"""Benchmark the detector on simulated rooms. These are NOT real measurements.

The detector settings were chosen on seeds below 400. This script uses seeds from 1000,
so it never scores recordings that influenced the design.

Usage: python analysis/03_simulated_benchmark.py [--walks 30] [--empty 90]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar.detection import DetectorSettings, detect, pulse_matrix  # noqa: E402
from sonar.signals import WaveformSpec  # noqa: E402
from sonar.simulate import Room, pacing, room_recording  # noqa: E402

SPEC = WaveformSpec(48000, 18000, 22000, 0.010, 0.040, 0.5, 0.5, 1500)   # 60 s
LEAD = 1.0
GATE = 0.4        # a detection is correct within this distance of the true range, m
ENTER = 8.0       # the person appears after this time, s
FIRST = 130       # pulses before this belong to the learning phase


def bootstrap(values, weights=None, n=2000, seed=0):
    """95% interval for a mean, resampling whole recordings (pulses are correlated)."""
    values = np.asarray(values, float)
    weights = np.ones(len(values)) if weights is None else np.asarray(weights, float)
    pick = np.random.default_rng(seed).integers(0, len(values), (n, len(values)))
    w = weights[pick]
    total = w.sum(axis=1)
    means = (values[pick] * w).sum(axis=1)[total > 0] / total[total > 0]
    return [float(q) for q in np.percentile(means, [2.5, 97.5])]


def episodes(flags):
    """Number of separate runs of True."""
    flags = np.asarray(flags, int)
    return int(flags[0] + np.sum(np.diff(flags) == 1))


def simulate(n_empty, n_walks):
    rng = np.random.default_rng(54321)
    empty, walks = [], []
    for i in range(n_empty):
        x, _ = room_recording(SPEC, LEAD, Room(), None, seed=1000 + i)
        empty.append(pulse_matrix(x, SPEC, LEAD))
    for i in range(n_walks):
        speed = rng.uniform(0.6, 1.4)
        x, truth = room_recording(SPEC, LEAD, Room(), pacing(1.0, 5.5, speed, ENTER), seed=2000 + i)
        walks.append((*pulse_matrix(x, SPEC, LEAD), truth))
    return empty, walks


def evaluate(empty, walks, settings):
    thresholds = np.logspace(-1.5, 2, 200)
    edges = np.arange(1.0, 5.51, 0.5)
    fa_frames, fa_motion, fa_episodes, fa_cells = [], [], [], []
    fa_curve, pd_curve, pd_run, errors, delays = [], [], [], [], []
    by_range = np.full((len(walks), len(edges) - 1, 2), 0.0)
    for ranges, M in empty:
        d = detect(ranges, M, settings)
        best = d.score[FIRST:].max(axis=1)
        fa_cells.append(np.mean(d.score[FIRST:] > 1))
        fa_frames.append(np.mean(best > 1))
        fa_motion.append(np.mean(d.motion[FIRST:]))
        fa_episodes.append(episodes(d.motion[FIRST:]))
        fa_curve.append([(best > h).mean() for h in thresholds])
    for i, (ranges, M, truth) in enumerate(walks):
        d = detect(ranges, M, settings)
        present = truth[:len(M)] < 10
        near = np.abs(ranges[None, :] - truth[:len(M), None]) < GATE
        best_near = np.where(near, d.score, 0).max(axis=1)
        pd_curve.append([(best_near[present] > h).mean() for h in thresholds])
        good = best_near > 1
        pd_run.append(good[present].mean())
        error = (d.range_estimate - truth[:len(M)])[present & d.hit]
        errors.append(error[np.abs(error) < GATE])
        where = np.digitize(truth[:len(M)], edges) - 1
        for b in range(len(edges) - 1):
            use = present & (where == b)
            by_range[i, b] = good[use].sum(), use.sum()
        entered = np.flatnonzero(present)[0]
        alarms = np.flatnonzero(d.motion[entered:])
        delays.append(alarms[0] * SPEC.period if len(alarms) else np.inf)
    hours = len(empty) * (SPEC.repeats - FIRST) * SPEC.period / 3600
    pooled = np.concatenate(errors)
    return {
        "design_pfa_per_cell": settings.pfa,
        "measured_pfa_per_cell": float(np.mean(fa_cells)),
        "pfa_per_pulse": float(np.mean(fa_frames)), "pfa_per_pulse_ci": bootstrap(fa_frames),
        "false_motion_time_fraction": float(np.mean(fa_motion)),
        "false_motion_episodes": int(np.sum(fa_episodes)), "empty_hours": hours,
        "false_motion_episodes_per_hour": float(np.sum(fa_episodes) / hours),
        "pd": float(np.mean(pd_run)), "pd_ci": bootstrap(pd_run),
        "range_bias_m": float(pooled.mean()), "range_sd_m": float(pooled.std()),
        "range_rmse_m": float(np.sqrt(np.mean(pooled**2))),
        "median_time_to_detect_s": float(np.median(delays)),
        "worst_time_to_detect_s": float(np.max(delays)),
        "range_bins_m": edges.tolist(),
        "pd_by_range": (by_range[..., 0].sum(0) / by_range[..., 1].sum(0)).tolist(),
        "pd_by_range_ci": [bootstrap(by_range[:, b, 0] / np.maximum(by_range[:, b, 1], 1), by_range[:, b, 1])
                           for b in range(len(edges) - 1)],
        "roc_pfa": np.mean(fa_curve, axis=0).tolist(), "roc_pd": np.mean(pd_curve, axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--walks", type=int, default=30, help="walking recordings of 60 s")
    parser.add_argument("--empty", type=int, default=90, help="empty-room recordings of 60 s")
    parser.add_argument("--out", type=Path, default=Path("results/simulated_benchmark.json"))
    args = parser.parse_args()
    empty, walks = simulate(args.empty, args.walks)
    result = {"note": "SIMULATED data, not measurements", "walks": args.walks, "empty": args.empty, "gate_m": GATE,
              "room": {k: v for k, v in vars(Room()).items()}}
    for method in ("map", "cfar"):
        result[method] = r = evaluate(empty, walks, DetectorSettings(method=method))
        print(f"\n{method}: ")
        for k, v in r.items():
            if not k.startswith("roc"):
                print(f"  {k}: {np.round(v, 5).tolist() if isinstance(v, list) else v}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
