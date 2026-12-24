"""Path and velocity of a finished session, against walks with known answers."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sonar.walk import path, summary, velocity

PERIOD = 0.04
ROOT = Path(__file__).resolve().parents[1]


def walk(speed=0.5, seed=0):
    """Empty for 4 s, in from 4 to 1 m, still for 5 s, out to 4 m. Rounded to the 3.6 cm range
    cells of the sonar, with noise of one cell and some short outliers."""
    rng = np.random.default_rng(seed)
    leg = int(3 / speed / PERIOD)
    truth = np.concatenate([np.full(100, np.nan), np.linspace(4, 1, leg), np.full(125, 1.0), np.linspace(1, 4, leg)])
    moving = np.concatenate([np.zeros(100, bool), np.ones(leg, bool), np.zeros(125, bool), np.ones(leg, bool)])
    shown = np.where(moving, truth + 0.036 * rng.integers(-1, 2, len(truth)), truth)
    shown = np.round(shown / 0.036) * 0.036
    for i in rng.choice(np.flatnonzero(moving), int(0.4 * 2 * leg * PERIOD), replace=False):    # 0.4 per second
        shown[i:i + 5] -= 0.6
    return truth, np.where(np.isnan(truth), np.nan, shown), moving


@pytest.mark.parametrize("speed", [0.3, 0.5, 1.0])
def test_known_walk(speed):
    truth, shown, moving = walk(speed)
    p = path(shown)
    v = velocity(p, moving, PERIOD)
    leg = int(3 / speed / PERIOD)
    inside = lambda a: slice(a + 30, a + leg - 30)        # away from the turns
    assert np.abs(p - truth)[inside(100)].max() < 0.15
    assert np.median(v[inside(100)]) == pytest.approx(-speed, rel=0.05)           # towards the phone
    assert np.median(v[inside(225 + leg)]) == pytest.approx(speed, rel=0.05)      # away
    assert np.nanmax(np.abs(v)) < speed + 0.35
    assert np.isnan(v[100 + leg + 5:200 + leg]).all()     # no velocity while standing still
    s = summary(p, v, moving, PERIOD)
    assert s["typical_speed"] == pytest.approx(speed, rel=0.05)
    assert s["nearest"] == pytest.approx(1, abs=0.1)
    # The walk starts and ends at 4 m at full speed, where the median has only half of its window.
    assert 4 - 0.3 * speed - 0.15 < s["farthest"] < 4.1


def test_empty_session():
    nothing = np.full(200, np.nan)
    v = velocity(path(nothing), np.zeros(200, bool), PERIOD)
    s = summary(path(nothing), v, np.zeros(200, bool), PERIOD)
    assert np.isnan(v).all() and np.isnan(s["typical_speed"]) and np.isnan(s["nearest"])


@pytest.mark.skipif(shutil.which("swiftc") is None, reason="needs the Swift compiler (macOS)")
def test_swift_port_gives_the_same_result(tmp_path):
    program = tmp_path / "walk"
    subprocess.run(["swiftc", "-O", "-o", program, ROOT / "ios/Sonar/Waveform.swift",
                    ROOT / "ios/Sonar/WalkResult.swift", ROOT / "tests/swift_walk/main.swift"], check=True)
    _, shown, moving = walk()
    number = lambda x: "" if np.isnan(x) else f"{x:.4f}"
    rows = [f"{i},{'moving' if m else 'still'},{number(d)},true,{number(d)}" for i, (d, m) in enumerate(zip(shown, moving))]
    (tmp_path / "log.csv").write_text("chirp,state,front_edge_m,alarm,distance_m\n" + "\n".join(rows) + "\n")
    out = subprocess.run([program, tmp_path / "log.csv", str(PERIOD)], check=True, capture_output=True, text=True)
    lines = [[float(x) for x in line.split()] for line in out.stdout.splitlines()]
    p = path(np.round(shown, 4))
    v = velocity(p, moving, PERIOD)
    np.testing.assert_allclose(np.array(lines[:-1]), np.column_stack([p, v]), atol=1e-9)
    np.testing.assert_allclose(lines[-1], list(summary(p, v, moving, PERIOD).values()), atol=1e-9)
