"""Step 4: find motion in a recording made in "Sonar pulses" mode.

Leave the first 8 seconds empty: the detector uses them to learn the room.

Usage: python analysis/03_detect.py data/<recording>.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar.detection import (DetectorSettings, detect, edge_alarm, front_edge,  # noqa: E402
                             pulse_matrix, smooth_path, speed_of_sound)
from sonar.plots import AXIS, INK, ORANGE, plt, range_time  # noqa: E402
from sonar.recording import load  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", help="JSON file saved by the app")
    parser.add_argument("--method", choices=["map", "cfar"], default="map")
    parser.add_argument("--pfa", type=float, default=1e-5, help="design false alarm rate per cell")
    parser.add_argument("--r-max", type=float, default=6.0, help="m")
    parser.add_argument("--direct-distance", type=float, default=0.10, help="speaker to microphone, m")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    rec = load(args.recording)
    if rec.meta["mode"] != "pulses":
        sys.exit("This script needs a recording made in Sonar pulses mode.")
    ranges, M = pulse_matrix(rec.samples, rec.spec, rec.lead_in,
                             speed_of_sound(rec.meta["temperatureC"]), args.direct_distance,
                             r_max=args.r_max)
    s = DetectorSettings(method=args.method, pfa=args.pfa)
    d = detect(ranges, M, s)
    t = np.arange(len(M)) * rec.spec.period
    raw = np.abs(M) ** 2
    edge = front_edge(ranges, d.power)
    motion = edge_alarm(edge)
    floor = np.median(d.power[s.settle:])

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, height_ratios=[4, 4, 1])
    range_time(axes[0], t, ranges, raw, floor)
    axes[0].set_title("Before clutter suppression")
    image = range_time(axes[1], t, ranges, d.power, floor)
    axes[1].plot(t, d.range_estimate, ".", ms=3, color=ORANGE, label="detection")
    axes[1].plot(t, smooth_path(edge), color=INK, lw=1.2, label="front edge")
    axes[1].set_title("After clutter suppression")
    axes[1].legend(loc="upper right")
    fig.colorbar(image, ax=axes[:2], label="Echo power (dB above median)")
    axes[2].fill_between(t, motion, step="mid", color=ORANGE, lw=0)
    axes[2].set(title="Motion alarm", xlabel="Time (s)", ylim=(0, 1.1), yticks=[0, 1])
    axes[2].set_yticklabels(["no", "yes"])
    axes[2].axvline(s.settle * rec.spec.period, color=AXIS)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{Path(args.recording).stem}_detect.png"
    fig.savefig(path)
    print(f"Motion reported in {100 * motion[s.settle:].mean():.1f}% of pulses. Saved {path}")


if __name__ == "__main__":
    main()
