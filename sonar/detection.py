"""Finding a moving person: clutter suppression, integration and CFAR detection.

Data layout: rows are pulses (slow time), columns are range cells (fast time).
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_distribution

from .processing import clock_slip, direct_path_times, matched_filter
from .signals import WaveformSpec, chirp


def speed_of_sound(celsius: float) -> float:
    """Speed of sound in dry air, m/s."""
    return 331.3 * np.sqrt(1 + celsius / 273.15)


def pulse_matrix(x, spec: WaveformSpec, lead_in, sound_speed=343.0, direct_distance=0.10,
                 r_min=0.4, r_max=6.0):
    """Matched filter output sorted into pulses and range cells.

    One cell is fs / B samples, i.e. the range resolution c / 2B.
    Echo delay is measured from the direct sound, which itself travelled
    `direct_distance`, so range = (c * delay + direct_distance) / 2.
    Returns (ranges in m, complex matrix).
    """
    arrivals = direct_path_times(x, spec, lead_in)
    if len(arrivals) < 2:
        raise ValueError("No chirps found")
    if clock_slip(arrivals, spec) > 1:
        raise ValueError("The chirps do not keep time: samples were lost")
    y = matched_filter(x, chirp(spec))
    step = int(round(spec.sample_rate / (spec.f1 - spec.f0)))
    first = int(np.ceil((2 * r_min - direct_distance) / sound_speed * spec.sample_rate / step))
    last = int(np.floor((2 * r_max - direct_distance) / sound_speed * spec.sample_rate / step))
    if last * step >= spec.period_samples:
        raise ValueError("r_max is beyond the unambiguous range")
    cells = np.arange(first, last + 1)
    # All chirps share one clock, so one common start is more exact than single arrivals.
    start = int(round(np.median(arrivals - np.arange(len(arrivals)) * spec.period_samples)))
    index = start + np.arange(len(arrivals))[:, None] * spec.period_samples + cells * step
    keep = index[:, -1] < len(y)
    ranges = (sound_speed * cells * step / spec.sample_rate + direct_distance) / 2
    return ranges, y[index[keep]]


def two_pulse_canceller(M):
    """Difference of consecutive pulses. Removes anything static, but has blind speeds."""
    out = np.zeros_like(M)
    out[1:] = M[1:] - M[:-1]
    return out


def subtract_background(M, memory=6.0):
    """Subtract a running average of earlier pulses (`memory` in pulses).

    background <- background + (pulse - background) / memory
    Causal and cheap, so the same code can run live on the phone.
    """
    out = np.zeros_like(M)
    background = M[0].copy()
    for k in range(1, len(M)):
        out[k] = M[k] - background
        background += out[k] / memory
    return out


def integrate(power, looks):
    """Average of the current and previous looks-1 pulses (non-coherent integration)."""
    total = np.cumsum(power, axis=0)
    out = total.copy()
    out[looks:] = total[looks:] - total[:-looks]
    return out / np.minimum(np.arange(1, len(power) + 1), looks)[:, None]


def threshold_factor(pfa, looks, training):
    """Threshold / estimated noise power for a wanted false alarm probability per cell.

    Noise power averaged over L looks, divided by its average over N training
    cells of L looks each, follows an F distribution with (2L, 2NL) degrees of
    freedom. For L = 1 this is the textbook N (Pfa^(-1/N) - 1).
    """
    return f_distribution.isf(pfa, 2 * looks, 2 * looks * np.asarray(training))


def cfar_noise(power, train=10, guard=5):
    """Cell-averaging CFAR: mean power of `train` cells on each side of every cell.

    `guard` cells next to the tested cell are skipped, because a person fills
    several cells. Returns (noise estimate, number of training cells used).
    """
    n = power.shape[1]
    total = np.concatenate([np.zeros((len(power), 1)), np.cumsum(power, axis=1)], axis=1)
    i = np.arange(n)
    left_lo, left_hi = np.clip(i - guard - train, 0, n), np.clip(i - guard, 0, n)
    right_lo, right_hi = np.clip(i + guard + 1, 0, n), np.clip(i + guard + 1 + train, 0, n)
    count = (left_hi - left_lo) + (right_hi - right_lo)
    summed = total[:, left_hi] - total[:, left_lo] + total[:, right_hi] - total[:, right_lo]
    return summed / count, count


def clutter_map_noise(power, memory=500.0, learn=75):
    """Clutter map: each range cell's own average over earlier pulses.

    Starts from the mean of the first `learn` pulses and then updates slowly.
    Returns (noise estimate, equivalent number of independent averages).
    """
    out = np.empty_like(power)
    level = power[:learn].mean(axis=0)
    for k in range(len(power)):
        out[k] = level
        level = level + (power[k] - level) / memory
    return out, np.full(power.shape[1], learn)


def confirm_alarm(hit, m=8, n=12):
    """Alarm for every pulse where at least m of the last n pulses have a detection."""
    return np.convolve(hit, np.ones(n), "full")[:len(hit)] >= m


@dataclass(frozen=True)
class DetectorSettings:
    method: str = "map"           # "map" (best for a fixed sensor indoors) or "cfar"
    memory: float = 6.0           # background subtraction, pulses (about 0.25 s)
    looks: int = 4                # pulses averaged
    pfa: float = 1e-5             # wanted false alarm probability per cell and pulse
    train: int = 10
    guard: int = 5
    # Alarm if M of the last N pulses have a detection. N must be longer than typical
    # fluctuations of the static echoes, or they confirm themselves.
    confirm: tuple = (8, 12)
    settle: int = 50              # pulses ignored at the start


@dataclass
class Detection:
    ranges: np.ndarray
    power: np.ndarray             # after clutter suppression and integration
    score: np.ndarray             # power / threshold; above 1 means "detected"
    hit: np.ndarray               # per pulse: any cell detected
    motion: np.ndarray            # per pulse: confirmed M-of-N alarm
    range_estimate: np.ndarray    # range of the best cell where hit, else NaN


def detect(ranges, M, s: DetectorSettings = DetectorSettings()) -> Detection:
    """The full detection chain for one recording."""
    power = integrate(np.abs(subtract_background(M, s.memory)) ** 2, s.looks)
    if s.method == "cfar":
        noise, training = cfar_noise(power, s.train, s.guard)
    elif s.method == "map":
        # Learn the map only after the background filter has settled.
        noise, training = clutter_map_noise(power[s.settle:])
        noise = np.concatenate([np.repeat(noise[:1], s.settle, axis=0), noise])
        training = training / s.looks        # averaged pulses overlap
    else:
        raise ValueError(f"unknown method {s.method}")
    limit = noise * threshold_factor(s.pfa, s.looks, training)
    score = np.zeros_like(power)
    score[s.settle:] = power[s.settle:] / limit[s.settle:]
    best = score.argmax(axis=1)
    hit = score.max(axis=1) > 1
    return Detection(ranges, power, score, hit, confirm_alarm(hit, *s.confirm), np.where(hit, ranges[best], np.nan))


def edge_alarm(edge, m=8, n=12):
    """Motion alarm from the front edge.

    Its reference level is fixed at the start, so a person cannot raise their own threshold,
    as happens with the slowly adapting clutter map.
    """
    return confirm_alarm(np.isfinite(edge), m, n)


def front_edge(ranges, power, quiet=slice(50, 125), factor=6.0, cells=3, r_min=0.6, r_max=5.0):
    """Nearest range with motion, for every pulse (NaN if there is none).

    A moving person disturbs the sound at their own range and, through reflections via
    walls, at all larger ranges. The strongest cell can be such a reflection; the nearest
    disturbed cell cannot, because no path is shorter than the direct one.

    power:  after background subtraction and integration (Detection.power)
    quiet:  pulses without motion, which give the normal level of every range cell
    factor: how far `cells` neighbouring range cells must all exceed that level
    r_min:  closer cells are dominated by the direct sound
    """
    ratio = power / power[quiet].mean(axis=0)
    first = np.lib.stride_tricks.sliding_window_view(ratio, cells, axis=1).min(axis=2)
    r = ranges[:first.shape[1]]
    above = (first > factor) & (r >= r_min) & (r <= r_max)
    edge = np.where(above.any(axis=1), r[above.argmax(axis=1)], np.nan)
    edge[:quiet.stop] = np.nan
    return edge


def smooth_path(edge, half_width=7, at_least=6):
    """Running median over 2 half_width + 1 pulses. Looks ahead, so for offline use."""
    out = np.full(len(edge), np.nan)
    for i in range(len(edge)):
        near = edge[max(0, i - half_width):i + half_width + 1]
        near = near[np.isfinite(near)]
        if len(near) >= at_least:
            out[i] = np.median(near)
    return out
