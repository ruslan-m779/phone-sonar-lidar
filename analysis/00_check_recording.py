"""Step 1 check: is a recording technically sound?

Usage: python analysis/00_check_recording.py data/<recording>.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonar.processing import clock_slip, direct_path_times, matched_filter  # noqa: E402
from sonar.recording import load  # noqa: E402
from sonar.signals import chirp  # noqa: E402

CLIP_LEVEL = 0.99


def check(rec):
    """List of (name, passed, detail)."""
    x, spec = rec.samples, rec.spec
    clipped = int(np.sum(np.abs(x) >= CLIP_LEVEL))
    results = [
        ("No clipping", clipped == 0, f"{clipped} samples at or above {CLIP_LEVEL}"),
        ("No gaps seen by the app", rec.meta["gapCount"] == 0, f"{rec.meta['gapCount']} gaps"),
        ("Not interrupted", not rec.meta["stoppedEarly"], ""),
    ]
    arrivals = direct_path_times(x, spec, rec.lead_in)
    found = len(arrivals)
    results.append(("All chirps found", found == spec.repeats, f"{found} of {spec.repeats}"))
    if found > 1:
        slip = clock_slip(arrivals, spec)
        jitter = np.std(np.diff(arrivals) - spec.period_samples)
        results.append(("No lost samples (chirps keep time to 1 sample)", slip <= 1,
                        f"lasting shift {slip:.2f}, noise jitter {jitter:.2f} samples"))
    return results


def direct_snr_db(rec):
    """Direct sound power over noise power after the matched filter.

    Compare with the sonar equation: a person at 1 m is expected about 40 dB
    below the direct sound.
    """
    envelope = np.abs(matched_filter(rec.samples, chirp(rec.spec)))
    fs = rec.spec.sample_rate
    noise = np.mean(envelope[int(0.3 * fs):int((rec.lead_in - 0.3) * fs)] ** 2)
    arrivals = direct_path_times(rec.samples, rec.spec, rec.lead_in)
    return 10 * np.log10(np.median(envelope[np.round(arrivals).astype(int)] ** 2) / noise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", help="JSON file saved by the app")
    rec = load(parser.parse_args().recording)
    print(f"{len(rec.samples) / rec.spec.sample_rate:.1f} s, peak level "
          f"{20 * np.log10(np.max(np.abs(rec.samples)) + 1e-12):.1f} dBFS")
    print(f"Direct sound {direct_snr_db(rec):.0f} dB above the noise")
    results = check(rec)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
