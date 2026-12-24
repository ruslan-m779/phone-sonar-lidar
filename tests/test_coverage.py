"""The coverage of the room scan (Swift)."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("swiftc") is None, reason="needs the Swift compiler (macOS)")
def test_coverage_of_a_painted_room(tmp_path):
    subprocess.run(["swiftc", "-O", "-o", tmp_path / "coverage", ROOT / "ios/Sonar/Coverage.swift",
                    ROOT / "tests/swift_coverage/main.swift"], check=True)
    out = subprocess.run([tmp_path / "coverage"], check=True, capture_output=True, text=True).stdout.splitlines()
    say = lambda key: [line.split(" ", 1)[1] for line in out if line.startswith(key + " ")]
    assert say("wall") == ["front", "front", "none", "right", "back", "left", "front", "none"]
    # A phone that moves 3 m along one wall and 2 m along the other: 3 and 2 steps of 1 m.
    assert say("full") == ["true 1.0 3 2"]
    # Without moving up and down only the middle height is covered, and the app asks for the rest
    # (low and high are equally near, it names the lower one).
    complete, part, ceiling, advice = say("flat")[0].split()
    assert (complete, ceiling, advice) == ("false", "0.0", "down") and float(part) == pytest.approx(1 / 3)
    assert say("done") == ["done"]
    assert say("early") == ["ceiling floor"]
    assert say("gap") == ["true walkOnOrTurn"]
    assert say("advice") == ["faceWall", "walkOnOrTurn", "walk(right: true)", "up"]
