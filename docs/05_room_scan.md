# Step 6: 3D room scan

**Aim.** A 3D point cloud of one or more rooms from the sonar alone. The phone's camera and motion sensors
(Apple's ARKit) only tell where the phone is and where it points.

**Status.** A first real scan (2026-12-18) shows a recognisable room. It has not been compared with a tape yet.
The dial misled the user in that scan and was corrected afterwards. The corrected dial is untested on the phone.

## How to scan

A wall answers only from the point straight in front of the phone. So the walls have to be "painted".

1. Turn the volume fully up and switch on the lights: the tracking needs to see the room.
2. Open the app, choose **Room**, enter the room temperature and press **Start**. Allow the camera.
3. Stand with your back to a wall. Hold the phone flat in front of you, screen up, **bottom edge pointing straight
   at the opposite wall**. Hold still until the text changes. The screen turns around, so that you can read it.
4. Walk slowly sideways along your wall (1 m in about 4 s). All the time, move the phone **down to your knees and up above
   your head** (down and up once in about 4 s). Keep it level and pointing at the opposite wall.
5. At the end of the wall, turn to the next one and repeat, until all four walls on the dial are green.
6. Point the bottom edge at the ceiling and walk through the room in wide curves. Then the same with the floor.
   You can do this at any time, also before the walls are done. A wall is ticked off at 75%, because furniture blocks the rest.
7. Press **Next room** in the next room, or **Finish**. The scan stops by itself after 10 minutes.

Keep at least 0.5 m between the phone and the wall it points at. Closer echoes cannot be used.

The dial shows the room from above, the phone's direction at the top. Each wall has three rows, from inside to outside: phone
low, middle, high. Green means that the phone was in the right place, not that an echo was found.

## Files

| File | Content |
|---|---|
| `NAME.wav`, `NAME.json` | Sound and settings, as always. New: `clockStart`, `clockEnd`, the system time of the sound |
| `NAME_poses.csv` | About 60 rows per second: time, camera position (m), unit vectors out of the bottom and right edge, tracking good or not |

No camera picture is stored. World frame in the file: y up, origin where the tracking started.

## Analysis on the Mac

    .venv/bin/python analysis/06_room_scan.py data/NAME.json

| Output in `results/` | Content |
|---|---|
| `NAME_cloud.html` | The cloud in 3D, opens in any browser. Turn, zoom, hide the ceiling, replay the scan |
| `NAME_cloud.npz` | The points with direction, level and time, for further analysis |
| `NAME_cloud.ply` | The same points for CloudCompare, MeshLab or Blender |
| `NAME_room.png`, `.json` | Floor plan and list of walls |

`analysis/06_point_cloud.py`, then `analysis/06_cloud_figure.py`, make a simulated example: `results/simulated_example.html`.
Method, settings and the simulated tests are in the [lab report](lab_report/lab_report.pdf).

## Known limits

- The cloud is sparse: a few thousand points where a LiDAR has millions. Small objects and rough shapes are mostly missing.
- In simulation 75 to 94% of the points were within 10 cm of a surface, and about half to 60% of the surfaces were covered.
- The position of the speaker relative to the camera (12.5 cm along, 1.7 cm across) is an estimate.
- Curtains, glass, open doors and surfaces hidden behind furniture are not in the simulation.
