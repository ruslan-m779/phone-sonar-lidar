"""Simulated room scan: somebody turns around, or walks through rooms, with the phone at arm's length.

World frame: x and y horizontal, z up, in metres. The room is a box from (0, 0, 0) to `size`.

Walls are mirrors for sound: the wavelength (3.7 cm) is much larger than their roughness. An
echo from a wall is therefore described by the mirror image of the phone behind it, and echoes
with several bounces by mirror images of mirror images.

Assumed, NOT measured: reflection strength, furniture, the body and how strongly the phone
favours the direction of its bottom edge. Left out: doors (each room is closed, except for the phone that walks through), curtains and shadows of furniture.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .signals import WaveformSpec, chirp


@dataclass(frozen=True)
class BoxRoom:
    size: tuple = (4.2, 3.1, 2.5)
    reflection: float = 0.8           # amplitude kept per bounce
    furniture: int = 40               # small objects
    cross_section: float = 0.02       # of each object, m^2
    sound_speed: float = 343.0
    direct_distance: float = 0.10     # speaker to microphone, m
    direct_level: float = 0.3
    back_level: float = 0.2           # amplitude towards the top edge, relative to the bottom edge
    noise_rms: float = 1e-5
    panels: tuple = ()                # flat faces of large furniture: (corner, edge a, edge b), m


def cupboard(x, y, width, depth, height):
    """Front, two sides and top of a box on the floor, as panels. (x, y) is its lowest corner."""
    w, d, h = (width, 0, 0), (0, depth, 0), (0, 0, height)
    return (((x, y, 0), w, h), ((x, y + depth, 0), w, h), ((x, y, 0), d, h), ((x + width, y, 0), d, h),
            ((x, y, height), w, d))


@dataclass
class Scan:
    time: np.ndarray                  # s, one value per chirp
    position: np.ndarray              # (chirps, 3) of the speaker, m
    direction: np.ndarray             # (chirps, 3) unit vector: where the bottom edge points
    body: np.ndarray = None           # (chirps, 3) where the person stands, at shoulder height


def hand_scan(centre, period=0.04, seconds_per_turn=40.0, elevations=(0.0, 45.0), caps=True, arm=0.5,
              tremor=0.01, wobble=3.0, seed=0, azimuths=(0.0, 360.0)) -> Scan:
    """One turn per elevation, then (`caps`) straight up and straight down for 4 s each.

    tremor: RMS deviation of the hand from the ideal path, m. wobble: of the direction, degrees.
    """
    az, el = [], []
    n = int(seconds_per_turn / period * (azimuths[1] - azimuths[0]) / 360)
    for e in elevations:
        az.append(np.linspace(*azimuths, n, endpoint=False))
        el.append(np.full(n, e))
    if caps:
        m = int(4 / period)
        for e in (88.0, -88.0):
            az.append(np.linspace(0, 40, m))
            el.append(np.full(m, e))
    return _scan(np.asarray(centre, float), np.concatenate(az), np.concatenate(el), period, arm, tremor, wobble, seed)


def walk_scan(stops, period=0.04, seconds_per_turn=25.0, speed=0.5, arm=0.5, tremor=0.01, wobble=3.0, seed=0,
              wave=0.0, wave_period=2.5) -> Scan:
    """At every stop one level turn, then up and down with small circles. Walks straight to the next stop.

    wave: the hand also moves up and down by this much (m, amplitude) while turning and walking.
    """
    body, az, el = [], [], []
    stops = [np.asarray(s, float) for s in stops]
    heading = 0.0
    for k, stop in enumerate(stops):
        n, m = int(seconds_per_turn / period), int(3 / period)
        az += [heading + np.linspace(0, 360, n), heading + np.linspace(0, 360, m), heading + np.linspace(0, 360, m)]
        el += [np.zeros(n), np.full(m, 80.0), np.full(m, -80.0)]
        body.append(np.tile(stop, (n + 2 * m, 1)))
        if k + 1 < len(stops):
            way = stops[k + 1] - stop
            steps = int(np.linalg.norm(way) / speed / period)
            heading = np.degrees(np.arctan2(way[1], way[0]))
            body.append(stop + np.linspace(0, 1, steps)[:, None] * way)
            az.append(np.full(steps, heading))
            el.append(np.zeros(steps))
    body, el = np.concatenate(body), np.concatenate(el)
    level = np.abs(el) < 1
    body[level, 2] += wave * np.sin(2 * np.pi * np.arange(len(body))[level] * period / wave_period)
    return _scan(body, np.concatenate(az), el, period, arm, tremor, wobble, seed)


def _scan(body, az, el, period, arm, tremor, wobble, seed):
    az, el = np.radians(az), np.radians(el)
    t = np.arange(len(az)) * period
    rng = np.random.default_rng(seed)

    def slow_noise(rms):
        f, phase = rng.uniform(0.1, 1.5, 12), rng.uniform(0, 2 * np.pi, 12)
        return rms * np.sqrt(2 / 12) * np.sum(np.sin(2 * np.pi * f * t[:, None] + phase), axis=1)

    ideal = np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    position = body + arm * ideal + np.column_stack([slow_noise(tremor) for _ in range(3)])
    direction = ideal + np.radians(1) * np.column_stack([slow_noise(wobble) for _ in range(3)])
    return Scan(t, position, direction / np.linalg.norm(direction, axis=1, keepdims=True),
                np.broadcast_to(body, position.shape))


def images(size, order):
    """Mirror images up to `order` bounces: image = sign * position + shift. Without the phone itself."""
    out = []
    for n in product(range(-order, order + 1), repeat=3):
        for q in product((0, 1), repeat=3):
            bounces = sum(abs(2 * a - b) for a, b in zip(n, q))
            if 0 < bounces <= order:
                out.append((1 - 2 * np.array(q), 2 * np.array(n) * np.array(size), bounces))
    return out


def scan_recording(spec: WaveformSpec, lead_in: float, rooms, scan: Scan, order=3, seed=0):
    """Microphone signal of a scan. Echoes later than one period run into the next chirps.

    rooms: one BoxRoom, or a list of (corner, BoxRoom). Every chirp sounds only in the room it is in.
    """
    rng = np.random.default_rng(seed)
    if isinstance(rooms, BoxRoom):
        rooms = [((0, 0, 0), rooms)]
    n = spec.period_samples
    # Nearest room, so that the thickness of a wall between two rooms does not matter.
    outside = [np.linalg.norm(np.maximum(0, np.abs(scan.position - corner - np.array(room.size) / 2)
                                         - np.array(room.size) / 2), axis=1) for corner, room in rooms]
    which = np.argmin(outside, axis=0)
    chirps = np.zeros((len(scan.time), n))
    body = scan.position.mean(axis=0) if scan.body is None else scan.body
    body = np.broadcast_to(body, scan.position.shape)
    for k, (corner, room) in enumerate(rooms):
        here = which == k
        if here.any():
            chirps[here] = _echoes(spec, room, scan.position[here] - corner, scan.direction[here], body[here] - corner,
                                   order, rng)
    x = np.concatenate([np.zeros(int(lead_in * spec.sample_rate)), rooms[0][1].direct_level * chirps.ravel(), np.zeros(n)])
    return x + rooms[0][1].noise_rms * rng.standard_normal(len(x))


def _echoes(spec, room, p, u, person, order, rng):
    """One period of sound per chirp, direct sound = 1."""
    fs, c, n = spec.sample_rate, room.sound_speed, spec.period_samples
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f > spec.f0 - 1500) & (f < spec.f1 + 1500)
    f = f[band]
    S = np.fft.rfft(chirp(spec), n)[band]

    def towards(v):
        """Amplitude of the phone in direction v: strongest at the bottom edge."""
        return room.back_level + (1 - room.back_level) * ((1 + np.sum(u * v, axis=1)) / 2) ** 2

    paths = [(np.full(len(p), room.direct_distance), np.ones(len(p)))]
    for sign, shift, bounces in images(room.size, order):
        offset = sign * p + shift - p
        length = np.linalg.norm(offset, axis=1)
        arriving = offset / np.maximum(length, 1e-6)[:, None]
        gain = towards(arriving) * towards(-sign * arriving) * room.reflection**bounces
        # Closer than 0.3 m the phone is in a doorway, where there is no wall.
        open_door = length < 0.6
        paths.append((np.maximum(length, 0.6), np.where(open_door, 0, gain * room.direct_distance / np.maximum(length, 0.6))))
    for corner, a, b in room.panels:
        # A panel is a small mirror: it answers only if the phone looks at it at a right angle.
        corner, a, b = np.array(corner, float), np.array(a, float), np.array(b, float)
        normal = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
        height = (p - corner) @ normal
        foot = p - height[:, None] * normal - corner
        on = np.ones(len(p))
        for edge in (a, b):
            size = np.linalg.norm(edge)
            along = foot @ edge / size
            on *= np.clip(np.minimum(along, size - along) / 0.1 + 0.5, 0, 1)         # fades over 10 cm at the rim
        length = np.maximum(2 * np.abs(height), 0.4)
        arriving = -np.sign(height)[:, None] * normal
        paths.append((length, on * towards(arriving) ** 2 * room.reflection * room.direct_distance / length))
    objects = rng.uniform(0.02, 0.98, (room.furniture, 3)) * room.size
    objects[:, 2] *= 0.5                                            # furniture stands low
    for q, sigma in [(q, room.cross_section) for q in objects] + [(person + [0, 0, z], 0.2) for z in (-0.6, -0.2, 0.2)]:
        offset = q - p
        r = np.maximum(np.linalg.norm(offset, axis=1), 0.2)
        gain = towards(offset / r[:, None]) ** 2 * np.sqrt(sigma / (4 * np.pi))
        paths.append((2 * r, gain * room.direct_distance / r**2))
    H = np.zeros((len(p), len(f)), complex)
    for length, gain in paths:
        H += gain[:, None] * np.exp(-2j * np.pi * f * (length / c)[:, None])
    spectrum = np.zeros((len(p), n // 2 + 1), complex)
    spectrum[:, band] = H * S
    return np.fft.irfft(spectrum, n, axis=1)


def tracking_error(scan, rng, jitter=0.0, drift=0.0, heading=0.0, lever=0.0, clock=0.0):
    """What the phone's tracking would report instead of the true position and direction."""
    n, p, u = len(scan.time), scan.position.copy(), scan.direction.copy()
    if clock:
        shifted = scan.time + clock
        p = np.column_stack([np.interp(shifted, scan.time, p[:, i]) for i in range(3)])
        u = np.column_stack([np.interp(shifted, scan.time, u[:, i]) for i in range(3)])
    if lever:
        # The speaker is not where we think: a fixed offset that turns with the phone.
        side = np.cross(u, [0, 0, 1.0])
        p += lever * side / np.linalg.norm(side, axis=1, keepdims=True)
    if drift:
        walk = np.cumsum(rng.standard_normal((n, 3)), axis=0) / np.sqrt(n)      # RMS `drift` at the end
        p += drift * walk / np.sqrt(3)
    if heading:
        a = np.radians(heading) * np.linspace(0, 1, n)
        centre = p.mean(axis=0)
        for v in (p, u):
            o = centre if v is p else 0
            x, y = (v - o)[:, 0].copy(), (v - o)[:, 1].copy()
            v[:, 0], v[:, 1] = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
            v += np.array([o[0], o[1], 0]) if v is p else 0
    return p + jitter * rng.standard_normal((n, 3)), u


def painting_scan(size, margin=0.5, speed=0.25, low=0.5, high=1.9, stroke=4.0, period=0.04, arm=0.5, tremor=0.01,
                  wobble=3.0, seed=0, caps=True) -> Scan:
    """Walks once around the room with the back to the nearest wall, and paints the opposite wall.

    The near wall would be closer than the 0.5 m at which echoes can be used.

    The phone goes up and down between `low` and `high` (m), one full stroke in `stroke` seconds.
    caps: in the end the phone is moved over the floor and the ceiling, 20 s each.
    """
    x0, x1, y0, y1 = margin, size[0] - margin, margin, size[1] - margin
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
    body, az, el = [], [], []
    for k in range(4):
        steps = int(np.linalg.norm(corners[k + 1] - corners[k]) / speed / period)
        body.append(corners[k] + np.linspace(0, 1, steps, endpoint=False)[:, None] * (corners[k + 1] - corners[k]))
        az.append(np.full(steps, 90.0 + 90 * k))
        turn = int(90 / 30 / period)                                         # 30 degrees per second at the corner
        body.append(np.tile(corners[k + 1], (turn, 1)))
        az.append(90 + 90 * k + np.linspace(0, 90, turn, endpoint=False))
    body, az = np.vstack(body), np.concatenate(az)
    t = np.arange(len(az)) * period
    z = (low + high) / 2 + (high - low) / 2 * np.sin(2 * np.pi * t / stroke)
    body, el = np.column_stack([body, z]), np.zeros(len(az))
    if caps:
        n = int(20 / period)
        s = np.linspace(0, 1, n)
        # Wide zigzag across the room.
        zigzag = np.column_stack([x0 + s * (x1 - x0), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(2 * np.pi * 4 * s)])
        for e in (-80.0, 80.0):
            body = np.vstack([body, np.column_stack([zigzag, np.full(n, 1.3)])])
            az, el = np.append(az, np.zeros(n)), np.append(el, np.full(n, e))
    return _scan(body, az, el, period, arm, tremor, wobble, seed)


def surfaces(room, step=0.1):
    """Points on all walls and furniture faces, `step` metres apart, to compare a cloud with. (n, 3)."""
    L = np.array(room.size)
    faces = [(np.zeros(3), L * [1, 0, 0], L * [0, 1, 0]), (L * [0, 0, 1], L * [1, 0, 0], L * [0, 1, 0]),
             (np.zeros(3), L * [1, 0, 0], L * [0, 0, 1]), (L * [0, 1, 0], L * [1, 0, 0], L * [0, 0, 1]),
             (np.zeros(3), L * [0, 1, 0], L * [0, 0, 1]), (L * [1, 0, 0], L * [0, 1, 0], L * [0, 0, 1])] + list(room.panels)
    out = []
    for corner, a, b in faces:
        a, b = np.array(a, float), np.array(b, float)
        m, n = (max(1, int(round(np.linalg.norm(e) / step))) for e in (a, b))
        s, t = np.meshgrid((np.arange(m) + 0.5) / m, (np.arange(n) + 0.5) / n)
        out.append(np.array(corner, float) + s.reshape(-1, 1) * a + t.reshape(-1, 1) * b)
    return np.vstack(out)
