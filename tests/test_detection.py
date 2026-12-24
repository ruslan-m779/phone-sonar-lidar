"""Detection checked against textbook formulas and simulated rooms."""
import numpy as np
import pytest

from sonar.detection import (DetectorSettings, cfar_noise, clutter_map_noise,
                             confirm_alarm, detect, edge_alarm, front_edge, integrate,
                             pulse_matrix, smooth_path, speed_of_sound, subtract_background, threshold_factor,
                             two_pulse_canceller)
from sonar.signals import WaveformSpec
from sonar.simulate import Room, chirp_at, pacing, room_recording
from sonar.signals import chirp

PULSE = WaveformSpec(48000, 18000, 22000, 0.010, 0.040, 0.5, 0.5, 500)


def test_speed_of_sound():
    assert speed_of_sound(20) == pytest.approx(343.2, abs=0.1)


def test_threshold_matches_textbook_for_one_look():
    for n in (8, 20):
        assert threshold_factor(1e-4, 1, n) == pytest.approx(n * (1e-4 ** (-1 / n) - 1), rel=1e-6)


@pytest.mark.parametrize("looks", [1, 4])
def test_false_alarm_rate_in_ideal_noise(looks):
    """Independent noise cells: the measured rate must equal the design rate."""
    rng = np.random.default_rng(0)
    power = rng.gamma(looks, 1 / looks, (20000, 100))
    noise, n = cfar_noise(power)
    rate = np.mean(power > noise * threshold_factor(1e-3, looks, n))
    assert rate == pytest.approx(1e-3, rel=0.15)      # 2000 expected alarms


def test_detection_probability_matches_closed_form():
    """Fluctuating (Swerling 1) target, one look: Pd = (1 + a / (N (1 + SNR)))^-N."""
    rng = np.random.default_rng(1)
    snr, cell = 10 ** 1.5, 50
    power = rng.exponential(size=(40000, 100))
    power[:, cell] *= 1 + snr
    noise, n = cfar_noise(power)
    a = threshold_factor(1e-4, 1, n)[cell]
    measured = np.mean(power[:, cell] > a * noise[:, cell])
    assert measured == pytest.approx((1 + a / (n[cell] * (1 + snr))) ** -n[cell], abs=0.01)


def test_static_echoes_are_removed():
    M = np.ones((200, 5)) * (3 + 4j)
    assert np.abs(subtract_background(M)).max() < 1e-12
    assert np.abs(two_pulse_canceller(M)).max() < 1e-12


def test_blind_speed():
    """A pure phase rotation of one turn per pulse is invisible to both filters;
    half a turn doubles the amplitude in the two-pulse canceller."""
    k = np.arange(100)[:, None]
    assert np.abs(two_pulse_canceller(np.exp(2j * np.pi * k))).max() < 1e-9
    assert np.abs(two_pulse_canceller(np.exp(1j * np.pi * k)))[1:].min() == pytest.approx(2)


def test_integration_is_a_moving_average():
    p = np.arange(10.0)[:, None]
    assert integrate(p, 4)[9, 0] == pytest.approx((6 + 7 + 8 + 9) / 4)
    assert integrate(p, 4)[1, 0] == pytest.approx(0.5)


def test_continuous_chirp_matches_sampled_chirp():
    t = np.arange(480) / 48000
    np.testing.assert_allclose(chirp_at(PULSE, t), chirp(PULSE), atol=0.02)


def run(walk, seed, **kw):
    x, truth = room_recording(PULSE, 1.0, Room(), walk, seed=seed)
    ranges, M = pulse_matrix(x, PULSE, 1.0)
    return detect(ranges, M, DetectorSettings(**kw)), truth


@pytest.mark.parametrize("method", ["cfar", "map"])
def test_walking_person_is_found_at_the_right_range(method):
    result, truth = run(pacing(1, 4, 1.0), 3, method=method)
    valid = slice(130, None)
    assert result.motion[valid].mean() > 0.8
    error = result.range_estimate[valid] - truth[valid]
    assert np.nanmedian(np.abs(error)) < 0.25


def test_empty_room_is_quiet_with_clutter_map():
    result, _ = run(None, 4, method="map")
    assert result.motion.mean() < 0.02


def test_cfar_needs_steady_clutter():
    """Documents a real weakness: cell-averaging CFAR is quiet when echoes are perfectly
    steady, but raises false alarms when a strong static echo slowly fluctuates."""
    rates = []
    for drift in (0.0, 0.02):
        x, _ = room_recording(PULSE, 1.0, Room(drift=drift), None, seed=4)
        rates.append(detect(*pulse_matrix(x, PULSE, 1.0), DetectorSettings(method="cfar")).hit.mean())
    assert rates[0] < 0.01
    assert rates[1] > 0.1


def test_detection_script_end_to_end(tmp_path, monkeypatch, capsys):
    """Save a fake app recording and run the real script on it."""
    import importlib.util
    import json
    from pathlib import Path

    from scipy.io import wavfile

    x, _ = room_recording(PULSE, 3.0, Room(), pacing(1, 4, 1.0, enter=8.0), seed=5)
    wavfile.write(tmp_path / "w.wav", 48000, x.astype(np.float32))
    (tmp_path / "w.json").write_text(json.dumps({
        "mode": "pulses", "audioFile": "w.wav", "leadIn": 3.0, "temperatureC": 20,
        "waveform": {"sampleRate": 48000, "f0": 18000, "f1": 22000, "chirpDuration": 0.010,
                     "period": 0.040, "taper": 0.5, "amplitude": 0.5, "repeats": 500}}))
    path = Path(__file__).resolve().parents[1] / "analysis/03_detect.py"
    spec = importlib.util.spec_from_file_location("detect_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "w.json"), "--out", str(tmp_path)])
    module.main()
    assert "Motion reported in" in capsys.readouterr().out
    assert (tmp_path / "w_detect.png").stat().st_size > 10_000


def test_front_edge_ignores_a_stronger_reflection_behind_the_person():
    """Person, plus a 10 dB stronger copy 1 m behind, as from a path via a wall.

    The strongest cell then follows the copy; the front edge must follow the person.
    """
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.5, 600)
    walk = pacing(1.0, 3.0, 0.4, enter=8.0)
    weak, strong = Room(cross_section=0.05, drift=0.002), Room(cross_section=2.5, drift=0.002)
    person, truth = room_recording(spec, 1.0, weak, walk, seed=3)
    copy, _ = room_recording(spec, 1.0, strong, lambda t: walk(t) + 1.0, seed=3)
    empty, _ = room_recording(spec, 1.0, weak, None, seed=3)
    ranges, M = pulse_matrix(person + copy - empty, spec, 1.0)
    d = detect(ranges, M)
    edge = smooth_path(front_edge(ranges, d.power))
    walking = np.arange(230, len(M))
    error = edge[walking] - truth[walking]
    assert np.isfinite(error).mean() > 0.95
    assert abs(np.nanmedian(error)) < 0.12
    assert np.nanmedian(d.range_estimate[walking] - truth[walking]) > 0.7
    assert not np.isfinite(edge[130:190]).any()          # nobody there yet


def test_front_edge_follows_a_walk_out_to_four_metres():
    """Found at all ranges up to the far mark, and never behind the person.

    It lies in front of them by an amount that grows with the echo strength, because the
    skirt of a strong echo crosses the threshold early. This simulated echo is far stronger
    than a real one; analysis/04_edge_bias.py gives the error at realistic strength.
    """
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.5, 700)
    x, truth = room_recording(spec, 1.0, Room(drift=0.002), pacing(1.0, 4.0, 0.5, enter=8.0), seed=4)
    ranges, M = pulse_matrix(x, spec, 1.0)
    error = smooth_path(front_edge(ranges, detect(ranges, M).power))[230:] - truth[230:len(M)]
    far = truth[230:len(M)] > 3.7
    assert np.isfinite(error).mean() > 0.95 and np.isfinite(error[far]).mean() > 0.95
    assert np.nanpercentile(error, 95) < 0.05
    assert np.nanmedian(error) > -0.40


def test_person_does_not_mask_themselves():
    """A person walking for a minute raises the adapting clutter map, but not the front edge.

    As in recording C, everything behind the person is disturbed as well, 15 dB above normal.
    """
    rng = np.random.default_rng(5)
    ranges = 0.4 + 0.036 * np.arange(140)
    power = rng.gamma(4, 1 / 4, (1800, 140))
    t = np.arange(1800) * 0.04
    person = np.where(t > 8, pacing(1.0, 4.0, 0.4, enter=8.0)(t), np.inf)
    power *= np.where(ranges[None, :] >= person[:, None], 10 ** 1.5, 1.0)
    noise, n = clutter_map_noise(power)
    old = confirm_alarm((power > noise * threshold_factor(1e-5, 4, n / 4)).any(axis=1))
    new = edge_alarm(front_edge(ranges, power))
    late = t > 40
    assert not new[:190].any()
    assert new[late].mean() > 0.99
    assert old[late].mean() < 0.7
