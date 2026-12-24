"""Jumps and losses of the phone tracking, as seen in the first real room scan."""
import numpy as np

from sonar.poses import Poses, jumps, pieces, reliable


def track(loss, jump):
    """60 s at 60 Hz walking 0.25 m/s. Tracking is lost at `loss` s for 0.5 s, and the position jumps at `jump` s."""
    t = np.arange(0, 60, 1 / 60)
    camera = np.column_stack([0.25 * t, 0 * t, 0 * t])
    camera[t >= jump, 2] += 0.4
    good = ~((t >= loss) & (t < loss + 0.5))
    return Poses(t, camera, camera * 0, camera * 0, good)


def test_positions_between_loss_and_jump_are_dropped():
    p = track(loss=10, jump=25)
    keep = reliable(p)
    assert len(jumps(p)) == 1
    assert not keep[(p.time > 10.6) & (p.time < 24.9)].any()
    assert keep[p.time < 9.9].all() and keep[p.time > 25.1].all()
    assert list(pieces(p, [5.0, 24.0, 26.0])) == [0, 0, 1]


def test_late_jump_drops_only_the_loss():
    p = track(loss=10, jump=50)
    keep = reliable(p)
    assert keep[(p.time > 10.6) & (p.time < 49.9)].all() and not keep[(p.time > 10.1) & (p.time < 10.4)].any()
