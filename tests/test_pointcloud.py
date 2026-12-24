"""3D point cloud from a simulated scan along the walls."""
import numpy as np
from scipy.spatial import cKDTree

from sonar.mapping import profiles
from sonar.pointcloud import clean, detect_points
from sonar.room_scan import BoxRoom, cupboard, painting_scan, scan_recording, surfaces
from sonar.signals import WaveformSpec
from sonar.viewer import colours, save_page, save_ply


def test_cloud_lies_on_walls_and_furniture(tmp_path):
    room = BoxRoom(size=(3.6, 3.0, 2.5), panels=cupboard(0.8, 2.5, 1.6, 0.5, 2.2), furniture=10)
    scan = painting_scan(room.size, speed=0.3, seed=7, caps=False)
    spec = WaveformSpec(48000, 7000, 12000, 0.010, 0.040, 0.5, 0.9, len(scan.time))
    P, _ = profiles(scan_recording(spec, 1.0, room, scan, seed=7), spec, 1.0)
    position = scan.position[:len(P)]
    cloud = clean(detect_points(P, position, scan.direction[:len(P)], spec), position)
    assert len(cloud) > 500
    distance, _ = cKDTree(surfaces(room, 0.05)).query(cloud.points)
    assert np.mean(distance < 0.10) > 0.80                 # 0.84 when written
    # The front of the cupboard (y = 2.5) must be there, not only the wall behind it (y = 3.0).
    x, y, z = cloud.points.T
    front = (x > 0.9) & (x < 2.3) & (np.abs(y - 2.5) < 0.05) & (z < 2.1)
    assert front.sum() > 30
    rgb = colours(cloud.points)
    save_ply(tmp_path / "c.ply", cloud.points, rgb)
    save_page(tmp_path / "c.html", cloud.points, rgb, position, "Test")
    lines = (tmp_path / "c.ply").read_text().splitlines()
    assert len(lines) - lines.index("end_header") - 1 == len(cloud)
    assert "DATA" not in (tmp_path / "c.html").read_text()
