"""Joins the walls found at several spots into one floor plan.

A scan through a flat is cut into spots: places at least SPOT_DISTANCE apart. Around every spot
the walls are searched separately, so slow drift of the tracking between the spots does no harm.
Seen from above, the walls around one spot enclose a convex cell. The floor plan is the union of
the cells. Rooms that are not convex (L-shaped) therefore need a spot in each part.
"""
from dataclasses import dataclass, field

import numpy as np

from .mapping import map_room

SPOT_DISTANCE = 1.5                   # m
ARM = 0.4                             # m from the body to the phone
REACH = 5.0                           # m: a cell ends here where no wall was found


@dataclass
class Spot:
    centre: np.ndarray                # (3,) mean phone position, m
    chirps: np.ndarray                # indices of its chirps
    walls: list = field(default_factory=list)


def body_position(position, direction):
    """Where the person stands, seen from above."""
    return position[:, :2] - ARM * direction[:, :2]


def find_spots(position, direction, least=250):
    """Cuts a scan into spots. Spots with fewer than `least` chirps (10 s) were only walked through."""
    body = body_position(position, direction)
    places = [body[0]]
    for b in body:
        if min(np.linalg.norm(b - p) for p in places) > SPOT_DISTANCE:
            places.append(b)
    nearest = np.argmin(np.linalg.norm(body[:, None, :] - np.array(places)[None], axis=2), axis=1)
    groups = [np.flatnonzero(nearest == k) for k in range(len(places))]
    return [Spot(position[g].mean(axis=0), g) for g in groups if len(g) >= least]


def map_spots(P, position, direction, spec, sound_speed=343.0, **kwargs):
    """Finds the spots and the walls around each."""
    spots = find_spots(position, direction)
    for s in spots:
        g = s.chirps
        s.walls, _ = map_room(P[g], position[g] - s.centre, direction[g], spec, sound_speed, **kwargs)
    return spots


def upright(walls):
    return [w for w in walls if w.kind == "wall" and abs(w.normal[2]) < 0.26]


def cell(centre, planes):
    """Convex outline around a spot: corners (n, 2) and for every side the index of its plane or -1.

    planes: list of (normal (2,), offset) in world coordinates, the inside is normal . x < offset.
    """
    c = np.asarray(centre)[:2]
    corners = [c + REACH * np.array(k) for k in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    sides = [-1] * 4
    for k, (n, offset) in enumerate(planes):
        new_corners, new_sides = [], []
        for i, a in enumerate(corners):
            b = corners[(i + 1) % len(corners)]
            fa, fb = n @ a - offset, n @ b - offset
            if fa <= 0:
                new_corners.append(a)
                new_sides.append(sides[i])
            if fa * fb < 0:
                new_corners.append(a + fa / (fa - fb) * (b - a))
                # Leaving the inside: the next side runs along this wall.
                new_sides.append(k if fa < 0 else sides[i])
        corners, sides = new_corners, new_sides
        if not corners:
            break
    return np.array(corners), sides


@dataclass
class Plan:
    spots: list
    cells: list                       # (corners, sides) per spot
    planes: list                      # per spot: list of (normal, offset)


def on_outline(wall, centre, corners, tolerance=0.05):
    """False for echoes that only seem to come from behind the walls (several bounces)."""
    n = wall.normal[:2] / np.linalg.norm(wall.normal[:2])
    d = wall.distance / np.linalg.norm(wall.normal[:2]) + n @ centre[:2]
    return np.sum(corners @ n > d - tolerance) >= 2


def floor_plan(spots) -> Plan:
    planes = []
    for s in spots:
        own = []
        for w in upright(s.walls):
            n = w.normal[:2] / np.linalg.norm(w.normal[:2])
            own.append((n, float(w.distance / np.linalg.norm(w.normal[:2]) + n @ s.centre[:2])))
        planes.append(own)
    # Two spots in the same room complete each other: if B's cell contains A, its walls hold for A too.
    complete = []
    for a, s in enumerate(spots):
        borrowed = [p for b, own in enumerate(planes) if b != a and own
                    and all(n @ s.centre[:2] < d for n, d in own) and _closed(spots[b], own) for p in own]
        # Skip what A saw itself.
        new = [p for p in borrowed if not any(p[0] @ q[0] > 0.95 and abs(p[1] - q[1]) < 0.3 for q in planes[a])]
        complete.append(planes[a] + new)
    return Plan(spots, [cell(s.centre, p) for s, p in zip(spots, complete)], complete)


def _closed(spot, planes):
    """At least three sides of the cell are walls."""
    return len({k for k in cell(spot.centre, planes)[1] if k >= 0}) >= 3


def inside(plan, points):
    """Which points (n, 2) lie in any cell."""
    found = np.zeros(len(points), bool)
    for planes, s in zip(plan.planes, plan.spots):
        here = np.all(np.abs(points - s.centre[:2]) < REACH, axis=1)
        for n, d in planes:
            here &= points @ n < d
        found |= here
    return found


def heights(spot):
    """Floor and ceiling distance from the phone's mean height, or None."""
    out = []
    for sign in (-1, 1):
        flat = [w.distance for w in spot.walls if sign * w.normal[2] > 0.94]
        out.append(min(flat) if flat else None)
    return out


def draw_plan(ax, plan, path=None):
    from .plots import AXIS, BLUE, INK, MUTED, ORANGE

    for corners, _ in plan.cells:
        ax.fill(*corners.T, color=BLUE, alpha=0.12, lw=0)
    for corners, sides in plan.cells:
        for i, side in enumerate(sides):
            a, b = corners[i], corners[(i + 1) % len(corners)]
            if side >= 0:
                ax.plot(*np.column_stack([a, b]), color=BLUE, lw=2.5, solid_capstyle="round")
            else:
                ax.plot(*np.column_stack([a, b]), color=AXIS, lw=1, ls=":")
    if path is not None:
        ax.plot(*path.T[:2], color=MUTED, lw=0.8)
    for k, s in enumerate(plan.spots):
        ax.plot(*s.centre[:2], "o", color=ORANGE, ms=13)
        ax.text(*s.centre[:2], str(k + 1), ha="center", va="center", color=INK, fontsize=8)
    ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
