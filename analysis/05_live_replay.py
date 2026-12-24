"""Step 5: play a recording through the live detector and compare with the offline result,
and with the Swift version used in the app (needs the Swift compiler). If the recording comes
from a live session, the app's own log (NAME.csv) is compared as well.

Usage: python analysis/05_live_replay.py data/NAME.json ...
"""
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from sonar.detection import detect, edge_alarm, front_edge, pulse_matrix, speed_of_sound  # noqa: E402
from sonar.live import VERSION_8, LiveDetector, LiveSettings  # noqa: E402
from sonar.recording import load  # noqa: E402
from test_live import build_swift_live, compare_with_swift  # noqa: E402


def replay(rec, block=4800):
    c = speed_of_sound(rec.meta["temperatureC"])
    live = LiveDetector(rec.spec, c, silence=rec.lead_in + 0.5)
    return live, [p for i in range(0, len(rec.samples), block) for p in live.feed(rec.samples[i:i + block])]


def check_log(rec, path, settings):
    """Compare the app's log with Python, chirp by chirp. Returns the number of chirps and of taps
    on "Learn again", which are the only thing Python cannot know from the recording."""
    rows = list(csv.DictReader(path.open()))
    live = LiveDetector(rec.spec, speed_of_sound(rec.meta["temperatureC"]), silence=rec.lead_in + 0.5, s=settings)
    number = lambda text: float(text) if text else np.nan
    k = taps = 0
    for i in range(0, len(rec.samples), rec.spec.period_samples):
        if k < len(rows) and rows[k]["chirp"] == "0" and live.next is not None and live.index > 0:
            live.learn_again()
            taps += 1
        for p in live.feed(rec.samples[i:i + rec.spec.period_samples]):
            if k == len(rows):
                break                # the app stops its log a moment before the file ends
            row = rows[k]
            same = (int(row["chirp"]), row["state"], row["alarm"]) == (p.index, p.state, str(bool(p.alarm)).lower())
            close = np.allclose([number(row["front_edge_m"]), number(row["distance_m"])],
                                [p.edge, p.distance], atol=1e-3, equal_nan=True)
            if not (same and close):
                raise ValueError(f"App and Python differ at chirp {k}: {row}, Python: {p.state} {p.edge:.4f} {p.distance:.4f}")
            k += 1
    if k < len(rows):
        raise ValueError(f"The app logged {len(rows)} chirps, Python found {k}")
    return k, taps


def main():
    folder = Path(tempfile.mkdtemp())
    program = build_swift_live(ROOT, folder) if shutil.which("swiftc") else None
    for path in sys.argv[1:]:
        rec = load(path)
        _, live = replay(rec)
        if program:
            compare_with_swift(program, rec.samples, rec.spec, speed_of_sound(rec.meta["temperatureC"]),
                               rec.lead_in + 0.5, live, folder)      # raises an error if they differ
            print("Swift and Python agree for every chirp")
        log = Path(path).with_suffix(".csv")
        if log.exists():
            try:
                version, result = "this version", check_log(rec, log, LiveSettings())
            except ValueError:
                version, result = "version 8", check_log(rec, log, VERSION_8)
            print(f"The app's log agrees with {version} for all {result[0]} chirps "
                  f"('Learn again' tapped {result[1]} times)")
        try:
            ranges, M = pulse_matrix(rec.samples, rec.spec, rec.lead_in,
                                     speed_of_sound(rec.meta["temperatureC"]), r_max=5.5)
        except ValueError as problem:
            print(f"{Path(path).stem}: no offline comparison. {problem}")
            continue
        live = live[:len(M)]          # afterwards the chirps have stopped
        edge = front_edge(ranges, detect(ranges, M).power)[:len(live)]
        mine = np.array([p.edge for p in live])
        same = np.isclose(mine, edge, atol=1e-6, equal_nan=True).mean()
        alarm = np.mean(np.array([p.alarm for p in live]) == edge_alarm(edge))
        print(f"{Path(path).stem}: {len(live)} chirps, same front edge {100 * same:.1f}%, same alarm {100 * alarm:.1f}%")
        state, start = live[0].state, 0
        for k in range(1, len(live) + 1):
            if k == len(live) or live[k].state != state:
                d = [p.distance for p in live[start:k] if np.isfinite(p.distance)]
                where = f"  {d[0]:.2f} -> {d[-1]:.2f} m" if d else ""
                print(f"   {start * rec.spec.period:6.1f} to {k * rec.spec.period:6.1f} s  {state}{where}")
                if k < len(live):
                    state, start = live[k].state, k


if __name__ == "__main__":
    main()
