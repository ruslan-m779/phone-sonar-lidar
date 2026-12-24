"""The checks of the iPad scans, on an artificial room with a known answer."""
import numpy as np

from sonar.lidar import align, distance, patches, turn_z


def room(rng, noise, double=0.0):
    p, n = [], []
    def wall(origin, u, v, normal, k=4000):
        k = int(k * np.linalg.norm(u) * np.linalg.norm(v)); a = rng.random((k, 2))
        p.append(np.array(origin) + a[:, :1] * u + a[:, 1:] * v + rng.normal(0, noise, (k, 1)) * normal)
        n.append(np.tile(np.array(normal, float), (k, 1)))
    x, y, z = np.eye(3)
    wall([0, 0, 0], 4 * x, 5 * y, z); wall([0, 0, 0], 5 * y, 2.4 * z, x); wall([4, 0, 0], 5 * y, 2.4 * z, -x)
    wall([0, 0, 0], 4 * x, 2.4 * z, y); wall([0, 5, 0], 4 * x, 2.4 * z, -y)
    wall([1, 0.8, 0.8], 1.5 * x, 0.7 * y, z); wall([3.2, 2, 0], 1.2 * y, 1.9 * z, -x)
    if double: wall([1, 5 - double, 0], 2 * x, 2.4 * z, -y)
    return np.concatenate(p), np.concatenate(n)


def test_two_scans_are_put_together_and_errors_found():
    rng = np.random.default_rng(1)
    p0, n0 = room(rng, 0.004); p, n = room(rng, 0.004, double=0.12)
    R, t = turn_z(np.radians(155)), np.array([1.3, -2.1, 0.33])
    q, m = (p - t) @ R, (n) @ R                      # so that q @ R.T + t = p
    R1, t1 = align(q, m, p0, n0)
    back = q @ R1.T + t1
    assert np.linalg.norm(back - p, axis=1).max() < 0.01
    a, b = patches(p0, n0), patches(p, n)
    assert abs(np.median(a[:, 6]) - 0.004) < 0.0006          # the spread put in
    assert np.mean(a[:, 7] > 0) == 0                         # no doubled walls where there are none
    hit = b[(b[:, 7] > 0)]
    assert len(hit) > 20 and np.all(np.abs(hit[:, 7] - 0.12) < 0.015) and np.all(hit[:, 1] > 4.8)
    d = distance(back, m @ R1.T, p0, n0)
    extra = slice(len(p0), None)                             # the additional layer comes last
    assert abs(np.nanmedian(np.abs(d[extra])) - 0.12) < 0.01
    assert np.nanmedian(np.abs(d[:len(p0)])) < 0.008
