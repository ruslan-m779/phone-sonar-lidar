"""3D point cloud of a room from a sonar scan with known phone positions.

Smooth surfaces are mirrors for this sound. At any moment the phone gets an echo only from the
points where a surface faces it squarely, and from edges and corners. Every few seconds of the
scan (a window) therefore give a handful of points. The cloud grows as the phone moves.

Within a window the moving phone acts like one large antenna. It measures range to about 3 cm and
direction to about 10 degrees, but only along the directions in which it moved. A hand that moves
in a flat plane cannot tell up from down.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .mapping import Wall, WallSearch, around, erase, sphere


@dataclass
class Cloud:
    points: np.ndarray                # (n, 3) m
    normals: np.ndarray               # (n, 3) unit vectors from the phone to the point
    level: np.ndarray                 # dB relative to the strongest echo of the same window
    window: np.ndarray                # number of the window

    def select(self, keep):
        return Cloud(self.points[keep], self.normals[keep], self.level[keep], self.window[keep])

    def __len__(self):
        return len(self.points)


def trace(part, q, normal, distance, spec, sound_speed, step=5, length=9, share=0.3, direct_distance=0.10):
    """Where the echo of one surface came from while the phone moved: (chirps, points relative to the window).

    The reflecting point slides along the surface, always squarely in front of the phone. A point is
    kept only if the echo was really there at that moment: the coherent mean over `length` chirps
    must have at least `share` of the power of the whole window.
    """
    r = distance - q @ normal
    delay = (2 * r - direct_distance) / sound_speed * spec.sample_rate
    i = np.clip(delay, 0, part.shape[1] - 2).astype(int)
    k = np.arange(len(q))
    value = (1 - (delay - i)) * part[k, i] + (delay - i) * part[k, i + 1]
    value = value * r * np.exp(1j * np.pi * (spec.f0 + spec.f1) * delay / spec.sample_rate) * (r > 0.5)
    starts = np.arange(0, len(q) - length + 1, step)
    means = np.abs([value[s:s + length].mean() for s in starts]) ** 2
    chirps = starts[means > share * np.abs(value.mean()) ** 2] + length // 2
    return chirps, q[chirps] + r[chirps, None] * normal


def detect_points(P, position, direction, spec, sound_speed=343.0, window=75, hop=25, most=10, floor_db=-22.0,
                  r_max=6.0, piece=None, step_degrees=5.0):
    """The strongest echoes of every window, one after the other (CLEAN, as in mapping.py).

    window, hop: in chirps (3 s and 1 s).
    step_degrees: spacing of the first search. A larger antenna or a shorter wavelength needs a finer one.
    piece: see `poses.at_chirps`. Windows with more than one piece are skipped.
    """
    options = dict(block=window, few_looks=0.02, movement=0.015)
    directions, distances = sphere(step_degrees), np.arange(0.4, r_max, 0.02)
    found = []
    for number, a in enumerate(range(0, len(P) - window + 1, hop)):
        if piece is not None and piece[a] != piece[a + window - 1]:
            continue
        part = P[a:a + window].copy()
        centre = position[a:a + window].mean(axis=0)
        q, u = position[a:a + window] - centre, direction[a:a + window]
        mean = u.mean(axis=0)
        if np.linalg.norm(mean) < 0.7:
            continue                              # the phone swung around, for example from ceiling to floor
        facing = directions[directions @ mean / np.linalg.norm(mean) > 0.3]
        search = WallSearch(part, q, u, spec, sound_speed, facing, distances, **options)
        top = None
        for _ in range(most):
            coarse = search.evidence()
            k, j = np.unravel_index(np.argmax(coarse.power), coarse.power.shape)
            near = distances[j] + np.arange(-0.02, 0.021, 0.005)
            fine = WallSearch(part, q, u, spec, sound_speed, around(facing[k], 4 * step_degrees / 5, step_degrees / 5), near, **options).evidence()
            m, n = np.unravel_index(np.argmax(fine.power), fine.power.shape)
            power = fine.power[m, n]
            top = top or power
            level = 10 * np.log10(max(power, 1e-300) / max(top, 1e-300))
            if level < floor_db:
                break
            normal, distance = fine.directions[m], float(near[n])
            _, places = trace(part, q, normal, distance, spec, sound_speed)
            search.subtract(erase(part, q, Wall(normal, distance, level), spec, sound_speed, block=window),
                            Wall(normal, distance, level), q, 12)
            found += [(*(centre + place), *normal, level, number) for place in places]
    f = np.array(found).reshape(-1, 8)
    return Cloud(f[:, :3], f[:, 3:6], f[:, 6], f[:, 7].astype(int))


def detect_in_parts(P, position, direction, spec, sound_speed, window, hop, piece, workers=5, **options):
    """`detect_points` on several processor cores, with the same result."""
    count = (len(P) - window) // hop + 1
    edges = np.linspace(0, count, 4 * workers + 1).astype(int)                 # in windows
    with ProcessPoolExecutor(workers) as pool:
        jobs = []
        for first, end in zip(edges[:-1], edges[1:]):
            if end > first:
                part = slice(first * hop, (end - 1) * hop + window)
                jobs.append((first, pool.submit(detect_points, P[part], position[part], direction[part], spec, sound_speed,
                                                window=window, hop=hop, piece=piece[part], **options)))
        clouds = [(first, job.result()) for first, job in jobs]
    return Cloud(*(np.concatenate([getattr(c, k) for _, c in clouds]) for k in ("points", "normals", "level")),
                 np.concatenate([c.window + first for first, c in clouds]))


def confirmed(cloud, reach=0.10, angle=25.0, windows=2):
    """Keeps points that other windows (at least `windows`) saw within `reach` metres and from a similar side."""
    keep = np.zeros(len(cloud), bool)
    for i in range(len(cloud)):
        near = (np.linalg.norm(cloud.points - cloud.points[i], axis=1) < reach) & (
            cloud.normals @ cloud.normals[i] > np.cos(np.radians(angle)))
        keep[i] = len(set(cloud.window[near]) - {cloud.window[i]}) >= windows
    return keep


def behind(cloud, position, gap=0.3, reach=0.5, least=3):
    """Points behind a surface that is already in the cloud: echoes that bounced more than once.

    position: (windows, 3), where the phone was. A surface blocks the view if at least `least` points
    within `reach` of the line of sight agree on a plane that crosses it `gap` metres before the point.
    """
    hidden = np.zeros(len(cloud), bool)
    for i in range(len(cloud)):
        start, n = position[cloud.window[i]], cloud.normals[i]
        distance = (cloud.points[i] - start) @ n
        slope = cloud.normals @ n
        # Where the line of sight crosses the plane of every other point.
        along = np.einsum("ij,ij->i", cloud.points - start, cloud.normals) / np.where(slope > 0.5, slope, np.inf)
        crossing = start + along[:, None] * n
        blocks = (slope > 0.5) & (along > 0.3) & (along < distance - gap) & (cloud.level > cloud.level[i] - 6)
        blocks &= np.linalg.norm(crossing - cloud.points, axis=1) < reach
        hidden[i] = len(set(cloud.window[blocks])) >= least
    return hidden


def along_walls(cloud):
    """(3, 3) rotation about the vertical that makes most walls parallel to x or y. Use as points @ R.T."""
    level = np.abs(cloud.normals[:, 2]) < 0.3
    # Directions that differ by 90 degrees count as the same.
    turn = np.angle(np.sum(np.exp(4j * np.arctan2(cloud.normals[level, 1], cloud.normals[level, 0])))) / 4
    c, s = np.cos(turn), np.sin(turn)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def window_positions(position, window=75, hop=25):
    """Mean phone position of every window of `detect_points`."""
    return np.array([position[a:a + window].mean(axis=0) for a in range(0, len(position) - window + 1, hop)])


def clean(cloud, position, window=75, hop=25):
    """Confirmed points that are not behind a surface."""
    kept = cloud.select(confirmed(cloud))
    return kept.select(~behind(kept, window_positions(position, window, hop)))
