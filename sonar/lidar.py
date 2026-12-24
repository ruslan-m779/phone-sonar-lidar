"""Check the point clouds of the iPad room scanner: flatness, doubled walls, and two scans against each other.

Frame of a cloud: metres, z up. Normals point to the side from which the surface was seen.
"""
import numpy as np
from scipy.spatial import cKDTree

POINT = np.dtype([("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])


def read_ply(path):
    """Points, normals and colours of a file written by ipad/RoomScanner/PLY.swift."""
    data = open(path, "rb").read()
    start = data.index(b"end_header\n") + 11
    a = np.frombuffer(data[start:], POINT)
    return a["p"].astype(float), a["n"].astype(float), a["c"]


def read_poses(path):
    """Time from the start (s) and position (m, z up) of the iPad."""
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    return a[:, 0] - a[0, 0], np.c_[a[:, 1], -a[:, 3], a[:, 2]]


def turn_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wall_angle(n):
    """Angle (rad, 0 to pi/2) by which the walls are turned against the x axis."""
    n = n[np.abs(n[:, 2]) < 0.2]
    a = np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 90
    count, edge = np.histogram(a, 90, (0, 90))
    best = edge[count.argmax()] + 0.5
    off = (a - best + 45) % 90 - 45
    return np.radians(best + np.median(off[np.abs(off) < 5]))


def thin(p, n, size):
    """One point per cube with this side."""
    _, i = np.unique(np.floor(p / size).astype(int), axis=0, return_index=True)
    return p[i], n[i]


def patches(p, n, size=0.3, reach=0.3, least=150):
    """Flat pieces: groups of points with a similar normal in cubes of side `size`.

    Returns for each piece: centre, normal, spread (robust standard deviation from its own plane, m), and
    `double`: distance (m) to a second, parallel layer seen from the same side, or 0.
    """
    main = np.abs(n).argmax(1)
    kind = main * 2 + (n[np.arange(len(n)), main] > 0)
    key = np.c_[np.floor(p / size).astype(int), kind]
    order = np.lexsort(key.T); key = key[order]
    cut = np.flatnonzero(np.any(np.diff(key, axis=0), axis=1)) + 1
    tree = cKDTree(p); out = []
    for i in np.split(order, cut):
        if len(i) < least: continue
        m = np.median(n[i], axis=0); m /= np.linalg.norm(m)
        i = i[n[i] @ m > 0.9]
        if len(i) < least: continue
        # The strongest layer in this cube, then a plane through it.
        h = p[i] @ m; count, edge = np.histogram(h, np.arange(h.min() - 0.01, h.max() + 0.02, 0.01))
        c = p[i[np.abs(h - edge[count.argmax()] - 0.005) < 0.03]].mean(0)
        # All points around it, also from the next cube: a wall on the border of two cubes would be cut in half.
        k = np.array(tree.query_ball_point(c, size / 2)); r = p[k] - c
        q = p[k[(n[k] @ m > 0.9) & (np.abs(r @ m) < 0.03)]]
        if len(q) < least: continue
        for _ in range(3):
            c = q.mean(0); m2 = np.linalg.svd(q - c, full_matrices=False)[2][2]; m2 *= np.sign(m2 @ m)
            d = (q - c) @ m2; s = 1.4826 * np.median(np.abs(d - np.median(d)))
            q = q[np.abs(d) < 3 * max(s, 1e-3)]
        if np.ptp(q @ np.linalg.svd(q - c, full_matrices=False)[2][1]) < 0.15: continue      # a strip only
        # A second layer: many points with the same normal, 3 cm to `reach` in front or behind, over the same area.
        k = np.array(tree.query_ball_point(c, reach + 0.05)); k = k[n[k] @ m2 > 0.9]
        r = p[k] - c; h = r @ m2; side = np.linalg.norm(r - h[:, None] * m2, axis=1) < 0.12
        count, edge = np.histogram(h[side], np.arange(-reach, reach + 0.005, 0.01))
        mid = edge[:-1] + 0.005; own = count[np.abs(mid) < 0.03].sum(); far = np.convolve(count, np.ones(3), "same")
        far[np.abs(mid) < 0.035] = 0
        double = abs(mid[far.argmax()]) if far.max() > 0.4 * own else 0.0
        out.append(np.r_[c, m2, s, double])
    out = np.array(out)
    drop = {max(i, j) for i, j in cKDTree(out[:, :3]).query_pairs(size / 3) if out[i, 3:6] @ out[j, 3:6] > 0.9}
    return np.delete(out, list(drop), axis=0)          # the same piece found from two cubes


def _plan(p, n, low, shape, cell):
    """Floor plan of the walls in four layers, one for each direction the walls face."""
    out = np.zeros((4, *shape))
    for k, d in enumerate(([1, 0], [-1, 0], [0, 1], [0, -1])):
        i = n[:, :2] @ np.array(d) > 0.9
        ij = np.floor((p[i, :2] - low) / cell).astype(int)
        np.add.at(out[k], (ij[:, 0], ij[:, 1]), 1)
    return np.sqrt(out)


def align(p, n, p0, n0, cell=0.05):
    """Rotation R and shift t so that p @ R.T + t lies on the cloud p0. Starts from any heading.

    First the four possible turns of the walls with the best shift of the floor plan, then point-to-plane ICP.
    """
    p, n = thin(p, n, 0.03); p0, n0 = thin(p0, n0, 0.03)
    a0 = wall_angle(n0); q0, m0 = p0 @ turn_z(-a0).T, n0 @ turn_z(-a0).T
    floor = lambda z, m: np.median(z[m[:, 2] > 0.9][z[m[:, 2] > 0.9] < np.percentile(z, 2) + 0.15])
    best = None
    for k in range(4):
        R = turn_z(k * np.pi / 2 - wall_angle(n)); q, m = p @ R.T, n @ R.T
        low0, low = q0[:, :2].min(0), q[:, :2].min(0)
        shape = tuple((np.ceil((np.ptp(q0[:, :2], axis=0) + np.ptp(q[:, :2], axis=0)) / cell) + 4).astype(int))
        A, B = _plan(q0, m0, low0, shape, cell), _plan(q, m, low, shape, cell)
        f = np.fft.irfft2((np.fft.rfft2(A) * np.conj(np.fft.rfft2(B))).sum(0), s=shape)
        i = np.array(np.unravel_index(f.argmax(), shape)); i = np.where(i > np.array(shape) / 2, i - shape, i)
        if best is None or f.max() > best[0]:
            best = f.max(), R, np.r_[low0 - low + i * cell, floor(q0[:, 2], m0) - floor(q[:, 2], m)]
    R, t = turn_z(a0) @ best[1], turn_z(a0) @ best[2]
    tree = cKDTree(p0)
    for reach in [0.25] * 10 + [0.1] * 15 + [0.05] * 15:
        q, m = p @ R.T + t, n @ R.T
        d, i = tree.query(q, distance_upper_bound=reach)
        ok = np.isfinite(d); ok[ok] = (m[ok] * n0[i[ok]]).sum(1) > 0.9
        a, b, c = q[ok], n0[i[ok]], p0[i[ok]]
        x = np.linalg.lstsq(np.c_[np.cross(a, b), b], ((c - a) * b).sum(1), rcond=None)[0]
        u, _, v = np.linalg.svd(np.eye(3) + np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]]))
        R, t = u @ v @ R, u @ v @ t + x[3:]
    return R, t


def distance(p, n, p0, n0, reach=0.3):
    """Distance along the normal (m) from each point to the nearest similar surface of p0. NaN: nothing within reach."""
    out = np.full(len(p), np.nan)
    d, i = cKDTree(p0).query(p, k=8, distance_upper_bound=reach, workers=-1)
    for k in range(7, -1, -1):                      # the nearest one with a similar normal wins
        ok = np.isfinite(d[:, k]); j = i[ok, k]
        same = (n[ok] * n0[j]).sum(1) > 0.8; r = np.flatnonzero(ok)[same]
        out[r] = ((p[r] - p0[j[same]]) * n0[j[same]]).sum(1)
    return out
