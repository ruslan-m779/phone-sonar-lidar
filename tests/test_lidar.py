"""The iPad scanner's point cloud (Swift), on a simulated furnished room with known surfaces."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE = [ROOT / "ipad/RoomScanner" / f"{n}.swift" for n in ("DepthFrame", "VoxelMap", "PLY", "SimulatedRoom")]


@pytest.mark.skipif(shutil.which("swiftc") is None, reason="needs the Swift compiler (macOS)")
def test_cloud_of_a_simulated_room(tmp_path):
    subprocess.run(["swiftc", "-O", "-D", "DEBUG", "-o", tmp_path / "lidar", *CODE, ROOT / "tests/swift_lidar/main.swift"],
                   check=True)
    out = subprocess.run([tmp_path / "lidar", tmp_path / "room.ply", ROOT / "ipad/RoomScanner/CloudRenderer.swift"],
                         check=True, capture_output=True, text=True).stdout
    say = {}
    for line in out.splitlines():
        words = line.split()
        say[words[0]] = words[1:]
    cloud = dict(zip(say["points"][1::2], map(float, say["points"][2::2])))
    # The simulated depth noise is 0.5 %, about 1 to 2 cm at 2 to 4 m.
    assert cloud["median_mm"] < 8 and cloud["within2cm"] > 0.95
    assert float(say["tv"][0]) > 0.95 and float(say["tv"][2]) > 0.95                     # filled completely
    assert float(say["normals"][0]) > 0.9 and float(say["normals"][1]) < -0.9               # table up, TV into the room
    assert np.allclose([float(v) for v in say["colour"]], [185, 140, 95], atol=5)
    assert say["shader"] == ["ok"]
    assert say["ply"] == ["true", "true"]

    # The file as other programs read it: z up, the floor 1.4 m below the start and the ceiling 1.1 m above.
    head, body = (tmp_path / "room.ply").read_bytes().split(b"end_header\n", 1)
    p = np.frombuffer(body, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    assert f"element vertex {len(p)}".encode() in head
    floor, ceiling = np.percentile(p["p"][:, 2], (1, 99))
    assert abs(floor + 1.4) < 0.03 and abs(ceiling - 1.1) < 0.03
