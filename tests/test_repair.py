"""The repair of drifted iPad scans (Swift), on a simulated room with a known drift and a sudden correction."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = [ROOT / "ipad/RoomScanner" / f"{n}.swift" for n in ("DepthFrame", "VoxelMap", "PLY", "SimulatedRoom", "FrameStore", "Repair")]


@pytest.mark.skipif(shutil.which("swiftc") is None, reason="needs the Swift compiler (macOS)")
def test_drift_is_repaired_and_a_good_scan_left_alone(tmp_path):
    subprocess.run(["swiftc", "-O", "-D", "DEBUG", "-o", tmp_path / "repair", *CODE, ROOT / "tests/swift_repair/main.swift"], check=True)
    out = subprocess.run([tmp_path / "repair"], check=True, capture_output=True, text=True).stdout
    say = {}
    for line in out.splitlines():
        words = line.split()
        say[words[0]] = dict(zip(words[1::2], words[2::2]))
    drift, steady = say["drift"], say["steady"]
    # The true positions are up to 0.19 m away from the reported ones.
    assert drift["applied"] == "true" and float(drift["worst_position_mm"]) < 25
    assert float(drift["own_after_mm"]) < 0.5 * float(drift["own_before_mm"]) and float(drift["after_mm"]) < 6.5
    assert steady["applied"] == "false" and float(steady["worst_position_mm"]) == 0
