"""Compare detector settings on simulated development recordings (seeds below 400).

The chosen values are the defaults of DetectorSettings. Their performance is then
measured on different recordings by 03_simulated_benchmark.py.

Usage: python analysis/03_tune_settings.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import DetectorSettings, pulse_matrix  # noqa: E402
from sonar.simulate import Room, pacing, room_recording  # noqa: E402

# The file name starts with a digit, so it cannot be imported in the usual way.
_spec = importlib.util.spec_from_file_location("bench", ROOT / "analysis/03_simulated_benchmark.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)
RUNS = 12


def main():
    empty = [pulse_matrix(room_recording(bench.SPEC, bench.LEAD, Room(), None, seed=100 + i)[0],
                          bench.SPEC, bench.LEAD) for i in range(RUNS)]
    rng = np.random.default_rng(7)
    walks = []
    for i in range(RUNS):
        walk = pacing(1.0, 5.5, rng.uniform(0.6, 1.4), bench.ENTER)
        x, truth = room_recording(bench.SPEC, bench.LEAD, Room(), walk, seed=i)
        walks.append((*pulse_matrix(x, bench.SPEC, bench.LEAD), truth))
    print("memory  design Pfa  confirm   false alarms/h    Pd   delay (s)")
    for memory in (6, 12):
        for pfa in (1e-5, 1e-6, 1e-7, 1e-8):
            for confirm in ((3, 5), (8, 12), (12, 20)):
                r = bench.evaluate(empty, walks, DetectorSettings(memory=memory, pfa=pfa, confirm=confirm))
                print(f"{memory:6d}  {pfa:10.0e}  {confirm[0]:2d} of {confirm[1]:<2d}"
                      f"  {r['false_motion_episodes_per_hour']:14.0f}  {r['pd']:.3f}"
                      f"  {r['median_time_to_detect_s']:8.2f}")


if __name__ == "__main__":
    main()
