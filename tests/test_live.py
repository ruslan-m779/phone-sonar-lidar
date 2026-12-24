"""The live detector against the offline chain, and the Swift port against Python."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sonar.detection import detect, edge_alarm, front_edge, pulse_matrix
from sonar.live import CLEAR, LEARNING, MOVING, STILL, LiveDetector
from sonar.signals import WaveformSpec
from sonar.simulate import ABSENT, Room, pacing, room_recording

SPEC = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.5, 700)
LEAD = 1.0
ROOM = Room(drift=0.002)


def run(x, block=4800, **kwargs):
    d = LiveDetector(SPEC, 343.0, silence=LEAD + 0.5, **kwargs)
    return d, [p for i in range(0, len(x), block) for p in d.feed(x[i:i + block])]


@pytest.fixture(scope="module")
def walk():
    """Walks in from 4 m, stands still at 1.2 m from 16 to 20 s, and walks away again."""
    def position(t):
        t = np.asarray(t, float)
        inward, outward = 4.0 - 0.35 * (t - 8), 1.2 + 0.35 * (t - 20)
        r = np.where(t < 16, inward, np.where(t < 20, 1.2, outward))
        return np.where(t < 8, ABSENT, r)
    return room_recording(SPEC, LEAD, ROOM, position, seed=6)


@pytest.mark.parametrize("block", [1111, 4800])
def test_live_equals_offline(walk, block):
    """Same edges and alarms, whatever the size of the blocks from the microphone."""
    x, _ = walk
    _, live = run(x, block)
    ranges, M = pulse_matrix(x, SPEC, LEAD, r_max=5.5)
    edge = front_edge(ranges, detect(ranges, M).power)
    n = len(M)                        # the live detector also hears the silence afterwards
    live = live[:n]
    np.testing.assert_allclose([p.edge for p in live], edge[:n], atol=1e-9)
    assert [p.alarm for p in live] == list(edge_alarm(edge)[:n])


def test_states_and_distance_of_a_walk_with_a_stop(walk):
    """The simulated person sways while standing, so they may be seen during the stop."""
    x, truth = walk
    live = run(x)[1][:SPEC.repeats]
    t = np.arange(len(live)) * SPEC.period
    state, distance = np.array([p.state for p in live]), np.array([p.distance for p in live])
    assert (state[t < 4.9] == LEARNING).all() and (state[(t > 5.1) & (t < 8)] == CLEAR).all()
    assert (state[(t > 9) & (t < 15.9)] == MOVING).mean() > 0.95
    pause = (t > 17.5) & (t < 19.9)
    assert np.isin(state[pause], (MOVING, STILL)).all()
    assert np.abs(distance[pause] - 1.2).max() < 0.4
    assert (state[(t > 21) & (t < 27)] == MOVING).mean() > 0.95


def test_far_reflections_do_not_move_a_person_who_stands_still():
    """During a pause in recording C the front edge jumped from 1.1 to 3.7 m for 1 s."""
    from sonar.live import LiveSettings, Tracker
    tracker = Tracker(LiveSettings(), 0.04)
    for r in np.linspace(4.0, 1.1, 200):
        tracker.update(r, True)
    for _ in range(25):
        tracker.update(3.7, True)
    # The remembered value is the median of the last second, so it lags by about 0.5 s of walking.
    assert tracker.distance == pytest.approx(1.1, abs=0.2)
    for _ in range(40):
        assert tracker.update(np.nan, False) in (MOVING, STILL)
    assert tracker.distance == pytest.approx(1.1, abs=0.2)
    for _ in range(60):               # but a lasting change is believed in the end
        tracker.update(3.7, True)
    assert tracker.distance == pytest.approx(3.7)


def test_fading_echo_is_not_a_person_walking_away():
    """In the first live walk the front edge drifted from 1.1 to 2 m when the person stopped."""
    from sonar.live import VERSION_8, LiveSettings, Tracker

    def stop(settings, behind):
        tracker = Tracker(settings, 0.04)
        for r in np.linspace(3.0, 1.1, 150):
            tracker.update(r, True, 0.95)
        for _ in range(25):
            tracker.update(1.1, True, 0.95)
        for r in np.linspace(1.1, 2.0, 60):
            tracker.update(r, True, behind)
        for _ in range(30):
            tracker.update(np.nan, False, 0.0)
        return tracker.distance

    assert stop(LiveSettings(), 0.6) == pytest.approx(1.1, abs=0.05)
    assert stop(VERSION_8, 0.6) > 1.6
    assert stop(LiveSettings(), 0.95) > 1.6       # somebody who really walks away is followed


def test_lasting_distance_is_believed_without_echoes_from_behind():
    """In a room with few reflections the share behind the person could always be small."""
    from sonar.live import LiveSettings, Tracker
    tracker = Tracker(LiveSettings(), 0.04)
    for _ in range(20):
        tracker.update(1.1, True, 0.5)
    for _ in range(140):
        tracker.update(2.0, True, 0.5)
    assert tracker.distance == pytest.approx(2.0)


def test_empty_room_stays_clear():
    x, _ = room_recording(SPEC, LEAD, ROOM, None, seed=7)
    _, live = run(x)
    assert all(p.state in (LEARNING, CLEAR) and not np.isfinite(p.edge) for p in live)


def test_moving_while_learning_starts_the_learning_again():
    x, _ = room_recording(SPEC, LEAD, ROOM, pacing(1.0, 3.0, 0.5, enter=3.5), seed=8)
    _, live = run(x)
    assert live[130].state == LEARNING and live[130].index < 125


def test_recovers_after_lost_samples(walk):
    x, _ = walk
    d, before = run(x[:480000])
    d.restart()
    after = d.feed(x[480700:])
    assert len(after) > 300 and after[-1].state != LEARNING


def test_silence_is_not_mistaken_for_chirps():
    x = 1e-3 * np.random.default_rng(9).standard_normal(480000)
    assert run(x)[1] == []


def test_volume_change_is_not_motion(walk):
    """Doubling the volume changes every echo. The detector must learn again instead."""
    x, _ = room_recording(SPEC, LEAD, ROOM, None, seed=10)
    x = x.copy()
    x[int(12 * 48000):] *= 2
    _, live = run(x)
    assert not any(p.alarm for p in live)
    assert live[-40].state == CLEAR and live[-40].index < 400


@pytest.mark.skipif(shutil.which("swiftc") is None, reason="needs the Swift compiler (macOS)")
def test_swift_port_gives_the_same_result(walk, tmp_path):
    root = Path(__file__).resolve().parents[1]
    program = build_swift_live(root, tmp_path)
    loud = walk[0].copy()
    loud[int(24 * 48000):] *= 2       # also covers learning again
    _, expected = run(loud.astype(np.float32).astype(float))
    compare_with_swift(program, loud, SPEC, 343.0, LEAD + 0.5, expected, tmp_path)


def build_swift_live(root, folder):
    program = folder / "live"
    subprocess.run(["swiftc", "-O", "-o", program, root / "ios/Sonar/Waveform.swift",
                    root / "ios/Sonar/LiveDetector.swift", root / "tests/swift_live/main.swift"], check=True)
    return program


def compare_with_swift(program, x, spec, sound_speed, silence, expected, folder):
    np.asarray(x, np.float32).tofile(folder / "x.f32")
    args = dict(sampleRate=spec.sample_rate, f0=spec.f0, f1=spec.f1, chirpDuration=spec.chirp_duration,
                period=spec.period, taper=spec.taper, amplitude=spec.amplitude, repeats=spec.repeats)
    (folder / "spec.json").write_text(json.dumps(args))
    out = subprocess.run([program, folder / "x.f32", folder / "spec.json", str(sound_speed), str(silence)],
                         check=True, capture_output=True, text=True).stdout.splitlines()
    rows = [line.split() for line in out]
    assert len(rows) == len(expected)
    assert [r[0] for r in rows] == [str(p.index) for p in expected]
    assert [r[1] for r in rows] == [p.state for p in expected]
    assert [r[3] == "true" for r in rows] == [p.alarm for p in expected]
    for column, name in ((2, "edge"), (4, "distance")):
        np.testing.assert_allclose([float(r[column]) for r in rows],
                                   [getattr(p, name) for p in expected], atol=1e-6)
    total = [0.0 if p.ratio is None else p.ratio.sum() for p in expected]
    np.testing.assert_allclose([float(r[5]) for r in rows], total, rtol=1e-4)
