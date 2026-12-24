# Step 7: 3D room scan with the iPad's LiDAR

**Aim.** A dense, coloured point cloud of a room, shown in 3D on the iPad right after the scan. Later it can serve as the
reference for the sonar.

**Status.** Works on the iPad. Two scans were made on 2026-12-21: the first is good, the second is bent, because ARKit
corrected its position by 19 cm during the scan. Not yet compared with a tape measure.

## Install

1. Connect the iPad Pro (11 inch, 3rd generation) with a cable, unlock it and tap **Trust**.
2. Open `ipad/RoomScanner.xcodeproj` in Xcode, choose the iPad at the top and press **Run**.
3. The first time, switch on **Settings > Privacy & Security > Developer Mode** on the iPad. It restarts.
4. If the iPad refuses to open the app: **Settings > General > VPN & Device Management**, trust your developer profile.

## Scan

1. Switch on the lights. Press **Scan a room** and allow the camera. Hold still until the text changes.
2. Hold the iPad at elbow height and walk slowly around the room. **Tilt** it down to the floor and up to the ceiling.
   Moving it up and down is not needed.
3. The coloured mesh over the camera picture shows what the LiDAR has seen. The small picture shows the growing cloud:
   scan again where it has holes.
4. Stay 0.5 to 4 m from the surfaces. Press **Finish**.

## Look at the result

| Control | Effect |
|---|---|
| One finger, two fingers, pinch, double tap | Turn, move, zoom, back to the start |
| 3D, Above, Inside | Fixed views. Inside: drag to look around |
| Camera, Height, Relief | Colour of the points: real colours, height, or shape only |
| Hide near walls | Shows the inside of the room from outside |
| Cut off from above | Removes the ceiling and everything above the chosen height |
| Share button | Sends the files, for example by AirDrop to the Mac |

## How it works

| File in `ipad/RoomScanner/` | Task |
|---|---|
| `Scanner.swift` | ARKit: position of the iPad, depth image (256 x 192 pixels) and colours, 10 images per second |
| `DepthFrame.swift` | Pixel and depth to a point in space |
| `VoxelMap.swift` | Merges all images in cubes of 1 cm and removes wrong measurements |
| `FrameStore.swift`, `Repair.swift` | Keep all depth images until the end and correct the positions after drift |
| `CloudRenderer.swift`, `CloudView.swift` | Draw and turn the points (Metal) |
| `PLY.swift`, `ScanStore.swift` | Files: `NAME.ply` (z up, metres), `NAME.json`, `NAME_poses.csv` (as ARKit reported them, not repaired) |
| `SimulatedRoom.swift` | Room with known surfaces, for the tests and the simulator |

A pixel is used only if ARKit rates it as reliable, it lies between 0.2 and 5 m, not at the edge of an object, and was not
seen at a very flat angle. A cube counts after 3 depth images and with 4 neighbours. Nothing is collected while the
position is lost or the iPad turns faster than 57 degrees per second.

## Known limits

- Glass, mirrors and glossy black surfaces such as a TV may leave holes or false points.
- Thin objects are poor: Apple fills in much of the depth image between a few hundred laser points.
- If the position drifts, walls can appear twice. Since 2026-12-21 the app repairs this after **Finish**, by lining up
  surfaces that were seen at different times. The list then says "positions corrected". Tested with simulated drift only.
  It needs 3 GB of free space. If the screen says **scan again**, the scan cannot be repaired.
- It helps to walk back past places you have already scanned, and to end where you started.
- 3 million points at most, enough for several rooms at 2 cm.

## Check a scan on the Mac

Copy the files to `data/ipad/` (never committed) and run `.venv/bin/python analysis/10_ipad_scans.py`. It compares the two
scans named at the top of the script. Results: section 26 of the lab report.
