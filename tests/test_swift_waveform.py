"""The Swift app and the Python analysis must agree on waveform and file format."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sonar.recording import load
from sonar.signals import chirp

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("swiftc") is None, reason="needs the Swift compiler (macOS)")
def test_python_reads_what_swift_writes(tmp_path):
    subprocess.run(["swiftc", "-o", tmp_path / "dump", ROOT / "ios/Sonar/Waveform.swift",
                    ROOT / "tests/swift_dump/main.swift"], check=True)
    subprocess.run([tmp_path / "dump", tmp_path], check=True)
    rec = load(tmp_path / "swift.json")
    pulse = chirp(rec.spec)
    period = np.concatenate([pulse, np.zeros(rec.spec.period_samples - len(pulse))])
    np.testing.assert_allclose(rec.samples, np.tile(period, rec.spec.repeats), atol=1e-6)
    assert rec.meta["gapCount"] == 0 and rec.meta["stoppedEarly"] is False
