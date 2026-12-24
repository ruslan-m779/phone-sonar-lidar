"""Step 6e: 3D point cloud and floor plan from a real scan made with the app's Room tab.

Usage: python analysis/06_room_scan.py data/NAME.json [SECONDS]
SECONDS: length of the analysis window, 3 if not given. 9 is better if the hand moved little (08_detail.py).
Needs NAME.wav, NAME.json and NAME_poses.csv. Writes to results/:
  NAME_cloud.html   the cloud in 3D, opens in any browser
  NAME_cloud.ply    the same points for CloudCompare, MeshLab or Blender
  NAME_room.png     floor plan from the walls, NAME_room.json all walls
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonar.detection import speed_of_sound  # noqa: E402
from sonar.floorplan import draw_plan, floor_plan, heights, map_spots, on_outline, upright  # noqa: E402
from sonar.mapping import profiles  # noqa: E402
from sonar.plots import plt  # noqa: E402
from sonar.pointcloud import along_walls, clean, detect_in_parts  # noqa: E402
from sonar.poses import at_chirps, load_poses  # noqa: E402
from sonar.recording import load  # noqa: E402
from sonar.viewer import colours, save_page, save_ply  # noqa: E402


def tremble(position):
    """RMS deviation (mm) of the tracked position from a smooth path over about 0.4 s.

    Contains the real tremble of the hand as well, so it is an upper limit for the tracking jitter.
    Jumps in the tracking raise it strongly, so the median over the scan is used.
    """
    n = np.arange(-5, 6)
    weights = np.linalg.pinv(np.vander(n, 3))[2]                 # fits a parabola to 11 chirps
    smooth = np.column_stack([np.convolve(position[:, i], weights[::-1], "valid") for i in range(3)])
    square = np.sum((position[5:-5] - smooth) ** 2, axis=1)
    return float(1000 * np.sqrt(np.median(square)))


def main():
    path = Path(sys.argv[1])
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    rec = load(path)
    c = speed_of_sound(rec.meta["temperatureC"])
    P, start = profiles(rec.samples, rec.spec, rec.lead_in)
    position, direction, usable, piece = at_chirps(load_poses(path.with_name(path.stem + "_poses.csv")), rec.meta,
                                            rec.spec, start, len(P))
    steps = np.linalg.norm(np.diff(position, axis=0), axis=1)
    print(f"{len(P)} chirps, {100 * usable.mean():.0f}% with reliable tracking, speed of sound {c:.1f} m/s")
    print(f"Tremble {tremble(position):.1f} mm, largest step between two chirps {100 * steps.max():.0f} cm")
    chirp = np.flatnonzero(usable)
    P, position, direction = P[usable], position[usable], direction[usable]
    window, hop = int(seconds / rec.spec.period), 25
    raw = detect_in_parts(P, position, direction, rec.spec, c, window, hop, piece[usable],
                          step_degrees=5.0 if seconds <= 3 else 3.0)
    cloud = clean(raw, position, window, hop)
    middle = chirp[np.minimum(cloud.window * hop + window // 2, len(chirp) - 1)] * rec.spec.period           # s
    page = ROOT / "results" / f"{path.stem}_cloud.html"
    np.savez(ROOT / "results" / f"{path.stem}_cloud.npz", points=cloud.points, normals=cloud.normals, level=cloud.level,
             time=middle, path=position, path_time=chirp * rec.spec.period)
    print(f"Point cloud: {len(raw)} raw points, {len(cloud)} after the checks")
    if len(cloud):
        turn = along_walls(cloud).T
        points, rgb = cloud.points @ turn, colours(cloud.points)
        save_ply(page.with_suffix(".ply"), points, rgb)
        save_page(page, points, rgb, position @ turn, f"Sonar scan {path.stem[:8]}", 
                  seen=middle, times=chirp * rec.spec.period)
        print("3D view:", page)
    plan = floor_plan(map_spots(P, position, direction, rec.spec, c))
    report = []
    for k, s in enumerate(plan.spots):
        print(f"\nSpot {k + 1}: {len(s.chirps) * rec.spec.period:.0f} s at x {s.centre[0]:.2f}, y {s.centre[1]:.2f} m")
        for w in sorted(s.walls, key=lambda w: -w.level):
            azimuth, elevation = np.degrees(np.arctan2(w.normal[1], w.normal[0])), np.degrees(np.arcsin(w.normal[2]))
            kind = (w.kind if w.kind == "edge" else "ceiling" if elevation > 70 else "floor" if elevation < -70
                    else "unknown" if abs(elevation) > 15 else "wall" if on_outline(w, s.centre, plan.cells[k][0])
                    else "behind")
            print(f"  {kind:8s} {w.distance:5.2f} m   azimuth {azimuth:6.1f}   elevation {elevation:5.1f}   {w.level:5.1f} dB")
        walls = [w for w in upright(s.walls) if on_outline(w, s.centre, plan.cells[k][0])]
        for i, a in enumerate(walls):
            for b in walls[i + 1:]:
                if a.normal @ b.normal < -0.97:
                    print(f"  opposite walls {a.distance + b.distance:.2f} m apart")
        low, high = heights(s)
        if low and high:
            print(f"  room height {low + high:.2f} m")
        report.append({"centre": s.centre.tolist(), "walls": [
            {"kind": w.kind, "normal": w.normal.tolist(), "distance_m": w.distance, "level_db": w.level} for w in s.walls]})
    out = ROOT / "results" / f"{path.stem}_room"
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    fig, ax = plt.subplots(figsize=(7, 5))
    draw_plan(ax, plan, position)
    ax.set_title("Floor plan from the sonar. Dotted: no wall found")
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print("\nFloor plan:", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
