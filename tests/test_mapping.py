"""Room scan: from sound and tracked positions to walls, in a simulated room."""
import numpy as np
import pytest

from sonar.floorplan import floor_plan, inside, map_spots
from sonar.mapping import box_truth, map_room, match, profiles
from sonar.poses import SPEAKER, at_chirps, load_poses
from sonar.room_scan import BoxRoom, hand_scan, images, scan_recording, walk_scan
from sonar.signals import WaveformSpec

ROOM = BoxRoom()
CENTRE = np.array([1.8, 1.4, 1.2])


def test_mirror_images_of_one_wall():
    """Six first-order images, each behind one wall at twice the distance to it."""
    first = [(s, t) for s, t, bounces in images(ROOM.size, 1)]
    assert len(first) == 6
    paths = sorted(np.linalg.norm(s * CENTRE + t - CENTRE) for s, t in first)
    assert paths == pytest.approx(sorted(2 * d for _, _, d in box_truth(ROOM.size, CENTRE)))


@pytest.fixture(scope="module")
def scanned(tmp_path_factory):
    """A complete scan, stored like the app does: ARKit axes, camera position, system clock."""
    scan = hand_scan(CENTRE, seed=5)
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    x = scan_recording(spec, 1.0, ROOM, scan, seed=5)
    side = np.cross(scan.direction, [0, 0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    camera = scan.position - SPEAKER[0] * scan.direction - SPEAKER[1] * side - CENTRE
    clock = 5000.0
    # 60 poses per second. The chirps start 1 s after the sound, their middle is 5 ms later.
    t = np.arange(0, 1 + scan.time[-1] + 0.1, 1 / 60)
    read = lambda v: np.column_stack([np.interp(t - 1.005, scan.time, v[:, i]) for i in range(3)])
    y_up = lambda v: np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    table = np.column_stack([clock + t, y_up(read(camera)), y_up(read(scan.direction)), y_up(read(side)), np.ones(len(t))])
    path = tmp_path_factory.mktemp("scan") / "poses.csv"
    np.savetxt(path, table, delimiter=",", header="header", fmt="%.6f")
    return x, spec, scan, path, {"clockStart": clock, "clockEnd": clock + len(x) / 48000, "recordedFrames": len(x)}


def test_positions_at_the_chirps(scanned):
    x, spec, scan, path, meta = scanned
    P, start = profiles(x, spec, 1.0)
    position, direction, usable, _ = at_chirps(load_poses(path), meta, spec, start, len(P))
    assert usable.all()
    # The simulated hand jumps between the turns. No pose can be exact at those instants.
    jump = np.linalg.norm(np.diff(scan.position, axis=0), axis=1) > 0.02
    steady = ~(np.append(jump, False) | np.insert(jump, 0, False))[:len(P)]
    assert 1 <= jump.sum() <= 3
    assert np.abs(position + CENTRE - scan.position[:len(P)])[steady].max() < 0.001
    assert np.sum(direction * scan.direction[:len(P)], axis=1)[steady].min() > 0.9999


def test_finds_all_six_walls(scanned):
    x, spec, _, path, meta = scanned
    P, start = profiles(x, spec, 1.0)
    position, direction, _, _ = at_chirps(load_poses(path), meta, spec, start, len(P))
    walls, _ = map_room(P, position, direction, spec)
    found = match(walls, box_truth(ROOM.size, CENTRE))
    assert len(found) == 6
    assert max(abs(error) for _, error, _ in found.values()) < 0.02
    assert max(angle for _, _, angle in found.values()) < 3


def test_a_phone_at_rest_makes_no_false_walls():
    """Held still at the ceiling, the phone measures only a distance. That must not fake walls."""
    scan = hand_scan(CENTRE, seed=2, elevations=(0.0,))
    for part in (slice(-200, -100), slice(-100, None)):
        scan.position[part], scan.direction[part] = scan.position[part][0], scan.direction[part][0]
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    P, _ = profiles(scan_recording(spec, 1.0, ROOM, scan, seed=2), spec, 1.0)
    walls, _ = map_room(P, scan.position[:len(P)] - CENTRE, scan.direction[:len(P)], spec)
    upright = [w for w in walls if w.kind == "wall" and abs(w.normal[2]) < 0.26]
    found = match(upright, box_truth(ROOM.size, CENTRE)[:4])
    assert len(found) == 4 and len(upright) == 4


def test_two_rooms_become_one_floor_plan():
    rooms = [((0, 0, 0), ROOM), ((4.35, 0.2, 0), BoxRoom(size=(3.4, 2.8, 2.5)))]
    scan = walk_scan([(2.0, 1.4, 1.2), (6.0, 1.5, 1.2)], seed=3)
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    P, _ = profiles(scan_recording(spec, 1.0, rooms, scan, seed=3), spec, 1.0)
    plan = floor_plan(map_spots(P, scan.position[:len(P)], scan.direction[:len(P)], spec))
    assert len(plan.spots) == 2
    # Points 10 cm inside and outside of the walls, in both rooms and in the wall between them.
    within = np.array([[0.1, 1.5], [4.1, 1.5], [2, 0.1], [2, 3.0], [4.45, 1.5], [7.65, 1.5], [6, 0.3], [6, 2.9]])
    beyond = np.array([[-0.1, 1.5], [4.275, 1.5], [2, -0.1], [2, 3.2], [7.85, 1.5], [6, 0.1], [6, 3.1]])
    assert inside(plan, within).all() and not inside(plan, beyond).any()
