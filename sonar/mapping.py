"""Find the walls of a room from a sonar scan with known phone positions (synthetic aperture).

A flat wall is described by its direction n (unit vector from the origin to the wall, at a right
angle to it) and its distance d from the origin. For a phone at position q the echo of that wall
arrives from distance  d - n . q,  whatever direction the phone points to. So:

  1. For every candidate (n, d), read every chirp's matched filter output at that distance.
  2. Add the chirps of about one second with their phase (coherent sum). The moving phone then acts
     like one large antenna. This needs positions that are exact to a few mm, but only within
     that second.
  3. Add the power of different seconds without the phase. This forgives slow drift. Seconds in
     which the phone hardly moved count less: a phone at rest measures only a distance, so its
     echoes would fit walls in every direction.
  4. Take the strongest wall, erase its echo from every chirp, and search again (CLEAN, as in
     radar imaging). Otherwise the side lobes of strong walls hide weak ones.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .detection import speed_of_sound  # noqa: F401  (used by callers)
from .processing import clock_slip, direct_path_times, matched_filter
from .signals import WaveformSpec, chirp


def profiles(x, spec: WaveformSpec, lead_in):
    """Matched filter output for every chirp at every sample after its direct sound.

    Shifted down by the centre frequency, so it changes slowly and can be interpolated.
    Returns (complex matrix, sample index of the first chirp's direct sound).
    """
    arrivals = direct_path_times(x, spec, lead_in)
    if len(arrivals) < 2:
        raise ValueError("No chirps found")
    if clock_slip(arrivals, spec) > 1:
        raise ValueError("The chirps do not keep time: samples were lost")
    n = spec.period_samples
    start = int(round(np.median(arrivals - np.arange(len(arrivals)) * n)))
    y = matched_filter(x, chirp(spec))
    count = min(len(arrivals), (len(y) - start) // n)
    centre = (spec.f0 + spec.f1) / 2
    P = y[start:start + count * n].reshape(count, n) * np.exp(-2j * np.pi * centre * np.arange(n) / spec.sample_rate)
    return P, start


def sphere(step_degrees=5.0):
    """Roughly even directions over the whole sphere."""
    n = int(round(41253 / step_degrees**2))
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    angle = np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z**2)
    return np.column_stack([r * np.cos(angle), r * np.sin(angle), z])


@dataclass
class Evidence:
    directions: np.ndarray            # (directions, 3)
    distances: np.ndarray             # m from the origin, evenly spaced
    power: np.ndarray                 # (directions, distances)


class WallSearch:
    """Echo power for every candidate wall. `position` is relative to the chosen origin.

    block: chirps that are added with their phase (25 = 1 s).
    view: only chirps whose bottom edge points within this angle of n are used, degrees.
    r_min: closer echoes are ignored, because they come from the phone and the person.
    movement: RMS movement across n within a block at which the block gets half its weight, m.
    few_looks: lowers directions that only a few blocks looked into. In units of one full block.
    """

    def __init__(self, P, position, direction, spec: WaveformSpec, sound_speed, directions, distances, block=25,
                 view=70.0, r_min=0.5, direct_distance=0.10, movement=0.015, few_looks=1.0):
        self.directions, self.distances, self.few_looks = directions, distances, few_looks
        self.per_metre = 2 * spec.sample_rate / sound_speed                  # samples per metre of range
        self.shift = direct_distance / 2                                     # m
        self.turn = 4j * np.pi * (spec.f0 + spec.f1) / 2 / sound_speed       # phase per metre of range
        # The last 160 samples (57 cm) belong to the next chirp: its direct sound starts to rise there.
        self.block, self.last = block, P.shape[1] - 160
        self.parts = []                                                      # (first chirp, directions, n.q, weight)
        for a in range(0, len(P) - block + 1, block):
            q, u = position[a:a + block], direction[a:a + block]
            mean = u.mean(axis=0)
            facing = directions @ (mean / np.linalg.norm(mean))
            use = np.flatnonzero(facing > np.cos(np.radians(view)))
            if len(use) == 0:
                continue
            spread = np.cov(q.T, bias=True)
            across = np.trace(spread) - np.sum((directions[use] @ spread) * directions[use], axis=1)
            along = directions[use] @ q.T                                    # (directions, chirps)
            near, far = distances - along.max(axis=1)[:, None], distances - along.min(axis=1)[:, None]
            inside = (near >= r_min) & ((far - self.shift) * self.per_metre < self.last)
            weight = (facing[use] ** 2 * across / (across + movement**2))[:, None] * inside
            self.parts.append((a, use, along, weight.astype(np.float32)))
        self.weight = np.full((len(directions), len(distances)), few_looks, float)
        for _, use, _, w in self.parts:
            self.weight[use] += w
        every = np.arange(len(distances))[None, None, :]
        self.sums = [self._sum(P, a, along, every)[0].sum(axis=1).astype(np.complex64) for a, _, along, _ in self.parts]

    def _sum(self, P, a, along, j):
        """Matched filter output at the distances with index j, phase corrected: (directions, chirps, j)."""
        r = self.distances[np.clip(j, 0, len(self.distances) - 1)] - along[:, :, None]
        sample = np.clip((r - self.shift) * self.per_metre, 0, self.last - 1)
        i = sample.astype(int)
        part = sample - i
        row = np.arange(a, a + self.block)[None, :, None]
        value = (1 - part) * P[row, i] + part * P[row, i + 1]
        # exp(a - b) = exp(a) exp(-b) saves most of the work. r: echoes fade with distance.
        phase = np.exp(self.turn * (self.distances - self.shift))[np.clip(j, 0, len(self.distances) - 1)]
        return value * r * phase * np.exp(-self.turn * along)[:, :, None], r

    def subtract(self, removed, wall, position, half_width):
        """Takes an erased echo out of the sums. They are linear, so nothing else must be repeated."""
        step = self.distances[1] - self.distances[0]
        reach = (half_width + 2) / self.per_metre
        cells = np.arange(int(np.ceil(2 * reach / step)) + 1)
        for (a, _, along, _), total in zip(self.parts, self.sums):
            r = wall.distance - position[a:a + self.block] @ wall.normal     # of the erased echo, per chirp
            j = np.ceil((r + along - reach - self.distances[0]) / step).astype(int)[:, :, None] + cells
            value, _ = self._sum(removed, a, along, j)
            value[(j < 0) | (j >= len(self.distances))] = 0
            row = np.broadcast_to(np.arange(len(along))[:, None, None], j.shape)
            flat = (row * len(self.distances) + np.clip(j, 0, len(self.distances) - 1)).ravel()
            for out, v in ((total.real, value.real), (total.imag, value.imag)):
                out -= np.bincount(flat, v.ravel(), total.size).reshape(total.shape)

    def evidence(self) -> Evidence:
        power = np.zeros_like(self.weight)
        for (_, use, _, w), total in zip(self.parts, self.sums):
            power[use] += w * (total.real**2 + total.imag**2) / self.block**2
        return Evidence(self.directions, self.distances, power / self.weight)


@dataclass
class Wall:
    normal: np.ndarray
    distance: float                   # m from the origin
    level: float                      # dB relative to the strongest wall
    kind: str = "wall"                # or "edge": where walls meet


def around(normal, spread, step):
    """Directions within `spread` degrees of `normal`, about `step` degrees apart."""
    a = np.cross(normal, [0, 0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    g = np.tan(np.radians(np.arange(-spread, spread + step / 2, step)))
    x, y = np.meshgrid(g, g)
    d = normal + x.ravel()[:, None] * a + y.ravel()[:, None] * b
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def snapped(directions, tolerance=20.0):
    """The directions of exactly upright walls, floors and ceilings close to the given ones."""
    z = directions[:, 2]
    s = np.sin(np.radians(tolerance))
    walls = directions[np.abs(z) < s] * [1, 1, 0]
    flat = np.array([[0, 0, sign] for sign in (-1.0, 1.0) if (sign * z > np.cos(np.radians(tolerance))).any()])
    return np.vstack([walls / np.linalg.norm(walls, axis=1, keepdims=True), flat.reshape(-1, 3)])


def erase(P, position, wall, spec, sound_speed, half_width=12, direct_distance=0.10, block=12):
    """Subtracts the echo of one wall from every chirp and returns what was removed.

    Within half a second (block) the chirps are lined up on this wall, in time and in phase, and
    averaged. Only the echo of the wall survives the average, so echoes of other walls that arrive
    at the same time stay in the data. half_width in samples (3.6 mm each).
    """
    r = wall.distance - position @ wall.normal
    delay = (2 * r - direct_distance) / sound_speed * spec.sample_rate       # samples
    columns = np.rint(delay).astype(int)[:, None] + np.arange(-half_width, half_width + 1)
    inside = (columns >= 0) & (columns < P.shape[1])
    rows = np.repeat(np.arange(len(P))[:, None], columns.shape[1], axis=1)
    turn = np.exp(1j * np.pi * (spec.f0 + spec.f1) * delay / spec.sample_rate)[:, None]
    lined_up = np.where(inside, P[rows, np.clip(columns, 0, P.shape[1] - 1)], 0) * turn
    removed = np.zeros_like(P)
    for a in range(0, len(P), block):
        part = slice(a, a + block)
        echo = lined_up[part].mean(axis=0) * np.conj(turn[part])
        removed[rows[part][inside[part]], columns[part][inside[part]]] = echo[inside[part]]
    P -= removed
    return removed


def is_edge(candidate, walls, tolerance=0.15):
    """Two or three walls at right angles return sound from their common edge or corner as well.

    Seen from the origin, that point is the sum of the walls' nearest points.
    """
    point = candidate.normal * candidate.distance
    for k in (2, 3):
        for group in combinations(walls, k):
            square = all(abs(a.normal @ b.normal) < 0.2 for a, b in combinations(group, 2))
            if square and np.linalg.norm(point - sum(w.normal * w.distance for w in group)) < tolerance:
                return True
    return False


def map_room(P, position, direction, spec, sound_speed=343.0, r_max=6.0, most=16, floor_db=-15.0, separation=25.0,
             half_width=12, **kwargs):
    """Finds walls one after the other, strongest first. Returns (walls, first evidence map)."""
    P = P.copy()
    search = WallSearch(P, position, direction, spec, sound_speed, sphere(6.0), np.arange(0.4, r_max, 0.02), **kwargs)
    walls, first, top = [], None, None
    for _ in range(most):
        coarse = search.evidence()
        first = first or coarse
        k, j = np.unravel_index(np.argmax(coarse.power), coarse.power.shape)
        near = coarse.distances[j] + np.arange(-0.1, 0.1, 0.004)
        tilted = around(coarse.directions[k], 8, 1.0)
        upright = snapped(tilted)
        fine = WallSearch(P, position, direction, spec, sound_speed, np.vstack([tilted, upright]), near,
                          **kwargs).evidence()
        a, b = np.unravel_index(np.argmax(fine.power), fine.power.shape)
        # Rooms have upright walls and level floors. A level sweep hardly measures the tilt of a wall, so
        # an exactly upright one is preferred if it explains the echo almost as well (1 dB).
        if len(upright):
            c, d = np.unravel_index(np.argmax(fine.power[len(tilted):]), (len(upright), len(near)))
            if fine.power[len(tilted) + c, d] > 0.8 * fine.power[a, b]:
                a, b = len(tilted) + c, d
        top = top or fine.power[a, b]
        level = 10 * np.log10(max(fine.power[a, b], 1e-300) / top)
        if level < floor_db:
            break
        wall = Wall(fine.directions[a], float(near[b]), float(level))
        search.subtract(erase(P, position, wall, spec, sound_speed, half_width), wall, position, half_width)
        same = [i for i, w in enumerate(walls) if w.normal @ wall.normal > np.cos(np.radians(separation))]
        if not same:
            walls.append(wall)
        elif all(wall.distance < walls[i].distance - 0.1 and wall.level > walls[i].level - 6 for i in same):
            # What we had in this direction was the edge between the wall and the floor or ceiling.
            # A level sweep hardly tells them apart, but the wall itself is always nearer.
            walls[same[0]] = wall
        # Otherwise a remainder of a wall we already have, or something behind it: not reported.
    for w in walls:
        if is_edge(w, [v for v in walls if v is not w and v.distance < w.distance]):
            w.kind = "edge"
    return walls, first


def box_truth(size, origin):
    """The six walls of a box room as (name, normal, distance from the origin)."""
    out = []
    for axis, names in enumerate((("x = 0", "x = L"), ("y = 0", "y = L"), ("floor", "ceiling"))):
        for side, name in enumerate(names):
            n = np.zeros(3)
            n[axis] = 1 if side else -1
            out.append((name, n, size[axis] - origin[axis] if side else origin[axis]))
    return out


def match(walls, truth, max_angle=15.0, max_error=0.3):
    """Pairs every true wall with a found one: {name: (index, error in m, angle in degrees)}."""
    found, used = {}, set()
    for name, n, d in truth:
        for i, w in enumerate(walls):
            angle = np.degrees(np.arccos(np.clip(w.normal @ n, -1, 1)))
            if i not in used and angle < max_angle and abs(w.distance - d) < max_error:
                found[name] = (i, float(w.distance - d), float(angle))
                used.add(i)
                break
    return found
