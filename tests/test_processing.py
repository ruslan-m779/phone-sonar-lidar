"""Checks on simulated recordings whose true answers are known."""
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal.windows import tukey as scipy_tukey

from sonar.processing import (clock_slip, direct_path_times, echo_spectrum, matched_filter, matched_filter_snr, noise_psd,
                              transfer_functions)
from sonar.recording import Recording, load
from sonar.signals import WaveformSpec, chirp, tukey
from sonar.simulate import recording

FS = 48000
PULSE = WaveformSpec(FS, 18000, 22000, 0.010, 0.040, 0.5, 0.5, 50)
SWEEP = WaveformSpec(FS, 1000, 23500, 4.0, 5.0, 0.01, 0.5, 3)
C = 343.0


def script(name):
    path = Path(__file__).resolve().parents[1] / "analysis" / name
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_window_matches_scipy():
    for n, a in [(480, 0.5), (481, 0.25), (100, 1.0), (50, 0.0)]:
        np.testing.assert_allclose(tukey(n, a), scipy_tukey(n, a), atol=1e-12)


def test_matched_filter_peak_is_one_at_chirp_start():
    s = chirp(PULSE)
    x = np.concatenate([np.zeros(1000), s, np.zeros(1000)])
    env = np.abs(matched_filter(x, s))
    assert np.argmax(env) == 1000
    assert env[1000] == pytest.approx(1, abs=0.02)


def test_echo_range_is_recovered():
    """A weak echo at 2.000 m must be found to better than 2 mm."""
    delay = 2 * 2.0 / C
    x = recording(PULSE, 1.0, [(0, 1.0), (delay, 0.01)], noise_rms=1e-4)
    t0 = direct_path_times(x, PULSE, 1.0)[0]
    env = np.abs(matched_filter(x, chirp(PULSE)))
    lo, hi = int(t0 + 1.0 * 2 / C * FS), int(t0 + 3.0 * 2 / C * FS)
    peak = lo + np.argmax(env[lo:hi])
    a, b, c = env[peak - 1:peak + 2]
    peak = peak + 0.5 * (a - c) / (a - 2 * b + c)
    assert (peak - t0) / FS * C / 2 == pytest.approx(2.0, abs=0.002)


def test_direct_path_spacing_is_constant():
    x = recording(PULSE, 1.0, [(0.0001, 1.0), (0.005, 0.1)], noise_rms=1e-3)
    times = direct_path_times(x, PULSE, 1.0)
    assert len(times) == PULSE.repeats
    assert np.max(np.abs(np.diff(times) - PULSE.period_samples)) < 0.1


@pytest.mark.parametrize("dropped", [3, 480])
def test_dropped_samples_are_detected(dropped):
    x = recording(PULSE, 1.0, [(0, 1.0)], noise_rms=1e-3)
    cut = int(2.0 * FS)
    x = np.delete(x, slice(cut, cut + dropped))
    meta = {"gapCount": 0, "stoppedEarly": False}
    results = {n: ok for n, ok, _ in script("00_check_recording.py").check(
        Recording(x, PULSE, 1.0, meta))}
    assert not results["No lost samples (chirps keep time to 1 sample)"]
    assert results["No clipping"]


def test_noise_jitter_is_not_mistaken_for_lost_samples():
    """Short noise bursts move single peaks by samples, as in the first real recording."""
    x = recording(PULSE, 1.0, [(0, 1.0)], noise_rms=1e-3)
    rng = np.random.default_rng(2)
    for k in (10, 20, 21, 35):
        i = int(1.02 * FS) + k * PULSE.period_samples
        x[i:i + 480] += 0.9 * rng.standard_normal(480)
    times = direct_path_times(x, PULSE, 1.0)
    assert np.max(np.abs(np.diff(times) - PULSE.period_samples)) > 1
    assert clock_slip(times, PULSE) < 0.5


def speaker(f):
    """Made-up response: flat to 14 kHz, then falling 3 dB per kHz."""
    return 10 ** (-3 * np.clip((f - 14000) / 1000, 0, None) / 20)


def test_frequency_response_ignores_room_echo():
    """Recover the response within 0.5 dB although a strong wall echo is present."""
    x = recording(SWEEP, 3.0, [(0, 0.5), (0.009, 0.3)], speaker, noise_rms=1e-5)
    arrivals = direct_path_times(x, SWEEP, 3.0)
    f, H = transfer_functions(x, SWEEP, arrivals)
    assert len(H) == SWEEP.repeats
    inside = (f > 2000) & (f < 22500)
    error = 20 * np.log10(np.abs(H[:, inside]) / (0.5 * speaker(f[inside])))
    assert np.max(np.abs(error)) < 0.5


def test_predicted_snr_matches_measured_snr():
    """The predicted SNR must match actual matched-filter peaks in white noise."""
    spec = replace(PULSE, amplitude=0.01)
    rms, lead = 0.02, 2.0
    noisy = recording(spec, lead, [(0, 1.0)], noise_rms=rms)
    f, n = noise_psd(noisy, spec, lead)
    predicted = matched_filter_snr(f, np.ones_like(f), n, spec)
    s = chirp(spec)
    noise_only = np.random.default_rng(1).standard_normal(400_000) * rms
    filtered = np.real(matched_filter(noise_only, s))
    measured = 1 / np.var(filtered)     # signal peak is 1 by normalisation
    assert 10 * np.log10(predicted / measured) == pytest.approx(0, abs=0.4)


def test_response_script_end_to_end(tmp_path, monkeypatch):
    """Save a fake app recording and run the real script on it."""
    x = recording(SWEEP, 3.0, [(0, 0.5), (0.009, 0.1)], speaker, noise_rms=1e-4)
    wavfile.write(tmp_path / "a.wav", FS, x.astype(np.float32))
    meta = {"mode": "sweep", "audioFile": "a.wav", "leadIn": 3.0, "gapCount": 0, "stoppedEarly": False,
            "waveform": {"sampleRate": FS, "f0": 1000, "f1": 23500, "chirpDuration": 4.0,
                         "period": 5.0, "taper": 0.01, "amplitude": 0.5, "repeats": 3}}
    (tmp_path / "a.json").write_text(json.dumps(meta))
    assert load(tmp_path / "a.json").spec == SWEEP
    module = script("01_response.py")
    monkeypatch.setattr("sys.argv", ["x", str(tmp_path / "a.json"), "--out", str(tmp_path)])
    module.main()
    assert (tmp_path / "a_response.png").stat().st_size > 10_000
    rows = (tmp_path / "a_response.csv").read_text().splitlines()
    assert len(rows) > 10


def test_recommendation_prefers_high_band_within_limits():
    rows = [{"f0_hz": f, "f1_hz": f + 4000, "snr_db": s, "ripple_db": r}
            for f, s, r in [(12000, 60, 3), (15000, 55, 8), (17000, 51, 20), (18000, 40, 9)]]
    recommend = script("01_response.py").recommend
    assert recommend(rows, 10, 15)["f0_hz"] == 15000
    assert recommend(rows, 1, 1) is None


def test_echo_spectrum_measures_the_echo_not_the_direct_sound():
    """Direct sound 40 dB above the echo, plus noise: recover the echo's level."""
    x = recording(SWEEP, 3.0, [(0, 0.5), (0.006, 0.005)], noise_rms=1e-3)
    f, power = echo_spectrum(x, SWEEP, direct_path_times(x, SWEEP, 3.0))
    inside = (f > 3000) & (f < 21000)
    assert 10 * np.log10(power[inside].mean() / 0.005**2) == pytest.approx(0, abs=0.5)


def test_echo_spectrum_has_no_noise_bias():
    """With noise alone the estimate scatters around zero instead of adding up.

    About 126 independent frequencies give a scatter of the mean near 0.09 of the mean
    size, so 0.35 is about four standard deviations.
    """
    x = recording(SWEEP, 3.0, [(0, 0.0)], noise_rms=1e-3)
    times = 3.0 * FS + np.arange(SWEEP.repeats) * SWEEP.period_samples
    f, power = echo_spectrum(x, SWEEP, times)
    inside = (f > 4000) & (f < 21000)
    assert abs(power[inside].mean()) < 0.35 * np.abs(power[inside]).mean()


def test_echo_spectrum_leaks_little_direct_sound():
    """The direct sound must stay 75 dB down; real echoes are about 40 dB down."""
    x = recording(SWEEP, 3.0, [(0, 0.5)])
    f, power = echo_spectrum(x, SWEEP, direct_path_times(x, SWEEP, 3.0))
    inside = (f > 4000) & (f < 21000)
    assert 10 * np.log10(power[inside].mean() / 0.5**2) < -75
