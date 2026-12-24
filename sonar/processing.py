"""Matched filtering, direct-path timing and frequency response."""
import numpy as np
from scipy.signal import fftconvolve, hilbert, welch

from .signals import WaveformSpec, chirp


def matched_filter(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Complex matched filter output, aligned so a chirp starting at sample n peaks at n.

    Scaled so that an exact copy of the reference gives a peak of magnitude 1.
    Its magnitude is the pulse envelope.
    """
    analytic = hilbert(reference)
    y = fftconvolve(x, np.conj(analytic[::-1]))[len(reference) - 1:]
    return y / np.sum(reference**2)


def refine_peak(envelope: np.ndarray, i: int) -> float:
    """Sub-sample peak position from a parabola through three points."""
    if i <= 0 or i >= len(envelope) - 1:
        return float(i)
    a, b, c = envelope[i - 1:i + 2]
    curvature = a - 2 * b + c
    return float(i) if curvature == 0 else i + 0.5 * (a - c) / curvature


def direct_path_times(x: np.ndarray, spec: WaveformSpec, lead_in: float) -> np.ndarray:
    """Arrival sample of every transmitted chirp.

    The direct speaker-to-microphone sound is the loudest arrival, so it marks
    time zero of each pulse. Each pulse is searched for around the previous
    arrival plus one period, so dropped samples show up as a jump in spacing.
    """
    env = np.abs(matched_filter(x, chirp(spec)))
    period = spec.period_samples
    start = int(0.5 * lead_in * spec.sample_rate)
    above = np.flatnonzero(env[start:] > 0.5 * env[start:].max())
    if len(above) == 0:
        return np.array([])
    half_window = min(period // 3, int(0.1 * spec.sample_rate))
    first = start + above[0]
    centre = first + int(np.argmax(env[first:first + half_window]))
    times = []
    for _ in range(spec.repeats):
        lo, hi = max(centre - half_window, 0), centre + half_window + 1
        # Stop if the chirp would not be completely inside the recording.
        if hi + spec.chirp_samples > len(x):
            break
        peak = lo + int(np.argmax(env[lo:hi]))
        times.append(refine_peak(env, peak))
        centre = peak + period
    return np.array(times)


def clock_slip(arrivals, spec: WaveformSpec, window: int = 9) -> float:
    """Largest lasting shift of the chirps against a perfect clock, in samples.

    Lost samples shift every later chirp. Noise only moves single chirps, so a
    running median over `window` chirps removes it and keeps real shifts.
    """
    deviation = arrivals - np.arange(len(arrivals)) * spec.period_samples
    if len(deviation) < window:
        return float(np.ptp(deviation))
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(deviation, window), axis=1)
    return float(np.ptp(smooth))


def noise_psd(x: np.ndarray, spec: WaveformSpec, lead_in: float, nfft: int = 4096):
    """One-sided noise power density (full scale^2 / Hz) from the lead-in silence."""
    fs = spec.sample_rate
    # Skip the first 0.2 s (start-up transient) and the last 0.2 s before the chirps.
    quiet = x[int(0.2 * fs):int((lead_in - 0.2) * fs)]
    if len(quiet) < nfft:
        raise ValueError("Lead-in silence is too short to measure the noise")
    return welch(quiet, fs, nperseg=nfft)


def transfer_functions(x, spec: WaveformSpec, arrivals, nfft=4096, gate=(1e-3, 3e-3)):
    """Speaker-to-microphone transfer function H(f) for each sweep.

    1. Divide the recorded spectrum by the transmitted one (deconvolution),
       which gives the impulse response.
    2. Keep only `gate` seconds before and after the direct sound. This removes
       room echoes with more than 3 ms extra path delay (about 1 m of path, so
       reflectors beyond about 0.5 m), at the cost of about 250 Hz resolution.

    Returns frequencies and an array of shape (sweeps, frequencies).
    """
    fs = spec.sample_rate
    reference = chirp(spec)
    before, after = (int(round(g * fs)) for g in gate)
    margin = int(0.05 * fs)
    length = margin + len(reference) + int(0.2 * fs)
    X = np.fft.rfft(reference, length)
    power = np.abs(X) ** 2
    regulariser = 1e-4 * np.median(power[power > 0.1 * power.max()])
    taper_len = max(before // 2, 1)
    window = np.ones(before + after)
    ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(taper_len) + 0.5) / taper_len))
    window[:taper_len], window[-taper_len:] = ramp, ramp[::-1]
    out = []
    for arrival in arrivals:
        start = int(round(arrival)) - margin
        segment = x[start:start + length] if start >= 0 else np.array([])
        if len(segment) < length:
            continue
        h = np.fft.irfft(np.fft.rfft(segment) * np.conj(X) / (power + regulariser), length)
        out.append(np.fft.rfft(h[margin - before:margin + after] * window, nfft))
    return np.fft.rfftfreq(nfft, 1 / fs), np.array(out)


def matched_filter_snr(freqs, response_power, noise, spec: WaveformSpec) -> float:
    """Best achievable single-pulse SNR (linear) for `spec`, given |H|^2 and noise.

    SNR = 4 * integral over f > 0 of |S(f) H(f)|^2 / N(f) df, with N one-sided.
    For white noise and H = 1 this is the textbook 2E/N.
    It describes the direct sound. Echo SNRs are much lower, but the ranking of
    bands carries over, apart from extra air absorption at higher frequencies.
    """
    fs = spec.sample_rate
    nfft = 2 * (len(freqs) - 1)
    s = chirp(spec)
    if len(s) > nfft:
        raise ValueError("Chirp is longer than the frequency grid supports")
    S = np.fft.rfft(s, nfft) / fs
    return float(4 * np.sum(np.abs(S) ** 2 * response_power / noise) * (freqs[1] - freqs[0]))


def impulse_response(x, spec: WaveformSpec, arrivals, before=0.05, after=0.10):
    """Average impulse response of all sweeps: (samples, index of the direct sound)."""
    fs = spec.sample_rate
    reference = chirp(spec)
    margin = int(before * fs)
    length = margin + len(reference) + int(0.2 * fs)
    X = np.fft.rfft(reference, length)
    power = np.abs(X) ** 2
    regulariser = 1e-4 * np.median(power[power > 0.1 * power.max()])
    responses = []
    for arrival in arrivals:
        start = int(round(arrival)) - margin
        segment = x[start:start + length] if start >= 0 else np.array([])
        if len(segment) == length:
            spectrum = np.fft.rfft(segment) * np.conj(X) / (power + regulariser)
            responses.append(np.fft.irfft(spectrum, length)[:margin + int(after * fs)])
    if not responses:
        raise ValueError("No complete sweep found")
    return np.mean(responses, axis=0), margin


def echo_spectrum(x, spec: WaveformSpec, arrivals, first=3e-3, last=10e-3, nfft=8192):
    """Power spectrum |H|^2 of the echoes arriving `first` to `last` s after the direct sound.

    The direct sound may partly travel through the phone's body, so it can mislead
    when choosing a band. The echoes have really travelled through the room.

    Averages the cross spectrum of different sweeps: echoes repeat exactly, noise does
    not, so noise cancels instead of adding a bias. Single values can be negative.
    Returns (frequencies, power).
    """
    fs = spec.sample_rate
    reference = chirp(spec)
    margin = int(0.05 * fs)
    length = margin + len(reference) + int(0.2 * fs)
    X = np.fft.rfft(reference, length)
    power = np.abs(X) ** 2
    regulariser = 1e-4 * np.median(power[power > 0.1 * power.max()])
    a, b = int(first * fs), int(last * fs)
    ramp_len = int(0.5e-3 * fs)
    window = np.ones(b - a)
    ramp = 0.5 * (1 - np.cos(np.pi * (np.arange(ramp_len) + 0.5) / ramp_len))
    window[:ramp_len], window[-ramp_len:] = ramp, ramp[::-1]
    spectra = []
    start0 = np.round(arrivals).astype(int) - margin
    for start in start0:
        segment = x[start:start + length]
        if start < 0 or len(segment) < length:
            continue
        h = np.fft.irfft(np.fft.rfft(segment) * np.conj(X) / (power + regulariser), length)
        spectra.append(np.fft.rfft(h[margin + a:margin + b] * window, nfft))
    G = np.array(spectra)
    n = len(G)
    if n < 2:
        raise ValueError("Needs at least two complete sweeps")
    cross = (np.abs(G.sum(axis=0)) ** 2 - np.sum(np.abs(G) ** 2, axis=0)) / (n * (n - 1))
    return np.fft.rfftfreq(nfft, 1 / fs), cross
