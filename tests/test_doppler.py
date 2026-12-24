"""What the Doppler effect does to the measured range of somebody who walks.

For a chirp from f0 to f1, the frequency shift 2 v fc / c of an echo looks like a small delay:
the measured range is R + v fc T / B (v > 0: away from the phone), with R the range when the
middle of the chirp meets the person. That is the true range fc T / B = 19 ms later, so a constant velocity is not distorted.
"""
import numpy as np
import pytest
from scipy.signal import hilbert

C, F0, F1, T, TAPER = 347.0, 7000.0, 12000.0, 0.010, 0.5


def pulse(t):
    """The app's chirp at any time t, not only at whole samples."""
    x = np.clip(t / T, 0, 1)
    ramp = np.minimum(1, np.minimum(x, 1 - x) / (TAPER / 2))
    return np.sin(2 * np.pi * (F0 * t + (F1 - F0) * t**2 / (2 * T))) * (0.5 - 0.5 * np.cos(np.pi * ramp)) * ((t > 0) & (t < T))


def measured(v, r0=2.0, rate=480000):
    """Range and height of the matched filter peak for an echo from r0 + v t, sampled finely."""
    t = np.arange(int(0.03 * rate)) / rate
    # Sound that arrives at t was reflected at t1 with t = t1 + R(t1) / c.
    t1 = (t - r0 / C) / (1 + v / C)
    echo = pulse(t - 2 * (r0 + v * t1) / C)
    reference = hilbert(pulse(np.arange(int(T * rate)) / rate))
    y = np.abs(np.correlate(hilbert(echo), reference, "valid"))
    k = int(np.argmax(y))
    a, b, c = y[k - 1:k + 2]
    return (k + (a - c) / (2 * (a - 2 * b + c))) / rate * C / 2, y[k]


@pytest.mark.parametrize("v", [-2.0, -0.5, 0.5, 1.0, 2.0])
def test_range_shift_of_a_walking_person(v):
    still, height = measured(0.0)
    moving, height_moving = measured(v)
    assert still == pytest.approx(2.0, abs=1e-3)
    # The middle of the chirp leaves at T / 2 and meets the person 2 m / c later.
    at_reflection = 2.0 + v * (T / 2 + 2.0 / C)
    assert moving - at_reflection == pytest.approx(v * (F0 + F1) / 2 * T / (F1 - F0), abs=0.003)
    assert height_moving / height > 0.97          # hardly any loss of echo strength
