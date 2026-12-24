"""Synthetic recordings with known answers, used to test the processing."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve

from .signals import WaveformSpec, chirp


def recording(spec: WaveformSpec, lead_in: float, paths, response=None,
              noise_rms=0.0, latency=0.02, tail=1.0, seed=0) -> np.ndarray:
    """Simulated microphone signal.

    paths:    list of (delay in s, gain); the first is normally the direct sound.
    response: optional function f -> |H(f)|, applied to everything that is played.
    """
    fs = spec.sample_rate
    start = int(round((lead_in + latency) * fs))
    total = start + spec.repeats * spec.period_samples + int(tail * fs)
    played = np.zeros(total)
    pulse = chirp(spec)
    for k in range(spec.repeats):
        i = start + k * spec.period_samples
        played[i:i + len(pulse)] = pulse
    f = np.fft.rfftfreq(total, 1 / fs)
    H = sum(gain * np.exp(-2j * np.pi * f * delay) for delay, gain in paths)
    if response is not None:
        H = H * response(f)
    x = np.fft.irfft(np.fft.rfft(played) * H, total)
    return x + noise_rms * np.random.default_rng(seed).standard_normal(total)


# ---------------------------------------------------------------------------
# A room with a walking person (step 4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Room:
    """Assumed acoustics. These are plausible guesses, NOT measurements.

    Gains are amplitudes relative to the direct speaker-to-microphone sound.
    """

    sound_speed: float = 343.0
    direct_distance: float = 0.10       # speaker to microphone, m
    direct_level: float = 0.5           # received amplitude for a full-scale chirp
    static_echoes: tuple = ((0.8, 0.010), (1.9, 0.004), (3.1, 0.005), (4.6, 0.006))  # range m, gain
    reverb_gain: float = 5e-4           # RMS of the diffuse tail at its start, per sample
    reverb_t60: float = 0.25            # time to decay by 60 dB, s
    drift: float = 0.02                 # part of the static echoes that slowly fluctuates
    drift_time: float = 1.0             # time scale of that fluctuation, s
    cross_section: float = 0.10         # mean sonar cross section of the person, m^2
    absorption_db_per_m: float = 0.5    # air at about 20 kHz, one way
    # White noise, full scale = 1. A phone microphone with about 30 dB SPL self-noise that
    # clips near 120 dB SPL would give 3e-5 (-90 dBFS); 1e-4 leaves 10 dB for the room.
    noise_rms: float = 1e-4

    def person_gain(self, r):
        """Echo amplitude relative to the direct sound (the sonar equation).

        Direct sound ~ 1/d. Echo ~ (1/r) * sqrt(sigma / 4 pi) * (1/r) * absorption.
        """
        loss = 10 ** (-self.absorption_db_per_m * 2 * r / 20)
        return self.direct_distance * np.sqrt(self.cross_section / (4 * np.pi)) / r**2 * loss


def chirp_at(spec: WaveformSpec, t: np.ndarray) -> np.ndarray:
    """The chirp as a continuous function of time, zero outside 0 <= t < T.

    Evaluating it at t - delay(t) gives exact Doppler shift and compression.
    """
    T = spec.chirp_duration
    inside = (t >= 0) & (t < T)
    edge = spec.taper * T / 2
    distance = np.minimum(t, T - t)
    window = np.where(distance < edge, 0.5 * (1 - np.cos(np.pi * distance / max(edge, 1e-12))), 1.0)
    phase = 2 * np.pi * (spec.f0 * t + 0.5 * (spec.f1 - spec.f0) / T * t**2)
    return np.where(inside, spec.amplitude * window * np.sin(phase), 0.0)


ABSENT = 50.0    # range used for "not in the room": the echo is negligible


def pacing(near=1.0, far=5.0, speed=1.0, enter=0.0):
    """Range against time for walking back and forth, with slightly rounded turns.

    The person appears at `far` at time `enter` (s) and walks towards the phone.
    """
    centre, half = (near + far) / 2, (far - near) / 2
    period = 4 * half / speed
    k = 0.98


    def position(t):
        phase = 2 * np.pi * (np.asarray(t) - enter) / period + np.pi / 2
        r = centre + half * np.arcsin(k * np.sin(phase)) / np.arcsin(k)
        return np.where(np.asarray(t) >= enter, r, ABSENT)

    return position


def room_recording(spec: WaveformSpec, lead_in: float, room: Room = Room(), walk=None,
                   latency=0.02, tail=0.5, seed=0):
    """Microphone signal for a static room and, optionally, one moving person.

    walk: function from time (s, zero at the first chirp) to range (m), or None.
    Returns (samples, true range at each pulse or None).

    Left out on purpose: echoes that bounce off both the person and a wall,
    the person's acoustic shadow, and other noise sources.
    """
    rng = np.random.default_rng(seed)
    fs, c = spec.sample_rate, room.sound_speed
    start = int(round((lead_in + latency) * fs))
    total = start + spec.repeats * spec.period_samples + int(tail * fs)

    # 1. Static part: every chirp convolved with the room's impulse response.
    n_tail = int(1.2 * room.reverb_t60 * fs)
    t = np.arange(n_tail) / fs
    diffuse = room.reverb_gain * rng.standard_normal(n_tail) * 10 ** (-3 * t / room.reverb_t60)
    diffuse[:int(0.002 * fs)] = 0
    f = np.fft.rfftfreq(n_tail, 1 / fs)
    discrete = sum(g * np.exp(-2j * np.pi * f * 2 * r / c) for r, g in room.static_echoes)
    echoes = diffuse + np.fft.irfft(discrete, n_tail)
    direct = np.fft.irfft(np.exp(-2j * np.pi * f * room.direct_distance / c), n_tail)

    pulse = chirp(spec)
    played, fluctuating = np.zeros(total), np.zeros(total)
    a = np.exp(-spec.period / room.drift_time)
    drift = 0.0
    for k in range(spec.repeats):
        drift = a * drift + np.sqrt(1 - a * a) * rng.standard_normal()
        i = start + k * spec.period_samples
        played[i:i + len(pulse)] = pulse
        fluctuating[i:i + len(pulse)] = drift * pulse
    # The fluctuating part uses its own random echoes, so it is not a pure gain change.
    other = np.roll(echoes, 1) * rng.choice([-1, 1], n_tail)
    x = fftconvolve(played, direct + echoes)[:total]
    x += room.drift * fftconvolve(fluctuating, other)[:total]

    # 2. The person: several body parts at slightly different, moving ranges.
    truth = None
    if walk is not None:
        n_parts = 8
        weight = rng.exponential(size=n_parts)
        weight = np.sqrt(weight / weight.sum())                 # echo power adds up to sigma
        offset = rng.normal(0, 0.10, n_parts)                   # depth of the body, m
        swing = np.abs(rng.normal(0, 0.10, n_parts))            # arms and legs, m
        swing[:3] = 0.01                                        # torso
        swing_phase = rng.uniform(0, 2 * np.pi, n_parts)
        longest = int(0.045 * fs)
        local = np.arange(longest) / fs                         # time since this chirp started
        truth = np.empty(spec.repeats)
        for k in range(spec.repeats):
            now = k * spec.period + local
            truth[k] = walk(k * spec.period)
            base = walk(now)
            echo = np.zeros(longest)
            for p in range(n_parts):
                r = base + offset[p] + swing[p] * np.sin(2 * np.pi * 0.9 * now + swing_phase[p])
                r = np.maximum(r, 0.2)
                echo += weight[p] * room.person_gain(r) * chirp_at(spec, local - 2 * r / c)
            i = start + k * spec.period_samples
            n = min(longest, total - i)
            x[i:i + n] += echo[:n]

    return room.direct_level * x + room.noise_rms * rng.standard_normal(total), truth
