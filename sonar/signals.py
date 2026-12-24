"""Transmit waveforms.

The same formulas are implemented in Swift (ios/Sonar/Waveform.swift), because the
matched filter needs an exact copy of what the phone played.
tests/test_swift_waveform.py checks that the two versions agree.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaveformSpec:
    """One chirp, repeated. Times in seconds, frequencies in Hz."""

    sample_rate: float
    f0: float              # start frequency
    f1: float              # end frequency
    chirp_duration: float
    period: float          # time from one chirp start to the next
    taper: float           # fraction of the chirp inside the cosine edges (0..1)
    amplitude: float       # peak digital amplitude, full scale = 1
    repeats: int

    @property
    def chirp_samples(self) -> int:
        return int(round(self.chirp_duration * self.sample_rate))

    @property
    def period_samples(self) -> int:
        return int(round(self.period * self.sample_rate))


def tukey(n: int, taper: float) -> np.ndarray:
    """Window that is flat in the middle with cosine edges.

    Smooth edges lower the range sidelobes and avoid audible clicks.
    """
    if taper <= 0:
        return np.ones(n)
    edge = taper * (n - 1) / 2
    distance = np.minimum(np.arange(n), n - 1 - np.arange(n))  # samples to nearest end
    w = np.ones(n)
    inside = distance < edge
    w[inside] = 0.5 * (1 - np.cos(np.pi * distance[inside] / edge))
    return w


def chirp(spec: WaveformSpec) -> np.ndarray:
    """Linear chirp: instantaneous frequency f0 + (f1 - f0) t / T.

    The phase is 2 pi times the integral of that frequency.
    """
    n = spec.chirp_samples
    t = np.arange(n) / spec.sample_rate
    slope = (spec.f1 - spec.f0) / spec.chirp_duration
    phase = 2 * np.pi * (spec.f0 * t + 0.5 * slope * t**2)
    return spec.amplitude * tukey(n, spec.taper) * np.sin(phase)
