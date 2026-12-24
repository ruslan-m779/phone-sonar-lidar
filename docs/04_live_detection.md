# Step 5: Live detection in the app

**Aim:** show motion and distance on the iPhone while the person walks.

## How it works

`sonar/live.py` is the reference, `ios/Sonar/LiveDetector.swift` is its port. Change both together.

1. **Find the chirps.** The average of 10 periods shows the direct sound, which marks time zero.
2. **Learn the room** for 5 s: 50 chirps for the background filter, then 75 for the normal level of
   every range. If something moves during the 75 chirps, learning starts again.
3. **Detect** as in version 7: front edge at 6 times the normal level, alarm at 8 of 12 chirps.
4. **Track.** Show the median of the last 7 front edges, and follow the rules below.

| Rule | Setting |
|---|---|
| Largest believable step towards the phone | 0.4 m plus 2 m/s times the time unseen, at most 1 m |
| The same away from the phone | 0.3 m plus 1.5 m/s times the time unseen, at most 0.5 m, and only if 80% of the cells behind the person are disturbed |
| A larger step is believed after | 12 chirps (0.5 s) towards the phone, 50 chirps (2 s) away from it, 125 (5 s) if fewer than 80% of the cells behind are disturbed |
| Echo lost for more than 12 chirps | show the median distance of the last 25 accepted estimates as "last seen" |
| Echo lost beyond 4.5 m | the person has left: "Nobody seen" |
| Direct sound changes by more than 30% for 12 chirps | volume changed or chirps stopped: learn again |

These are the rules of version 9, chosen after seeing recordings C and E. Version 8, used in the first live
walk, can still be replayed in Python (`VERSION_8` in `sonar/live.py`). Motion and distance are separate:
the app shows "Moving" even while it does not believe the new distance.

| File | Role |
|---|---|
| `LiveDetector.swift` | Detection and tracking, no user interface |
| `LiveModel.swift` | Countdown, session, plot image, log |
| `LiveView.swift` | The screen |

| `WalkResult.swift` | Path and velocity after the session, port of `sonar/walk.py` |
| `ResultView.swift` | The graphs |

A session saves the usual WAV and JSON files plus a CSV with the app's result for every chirp.

## Graphs after a session

After **Stop**, the app shows distance and velocity against time, plus the nearest and farthest distance, the
typical speed and the time spent moving. Touching a graph shows the values at that time. **Show last walk** opens it
again, and the graph button beside a live session in the Record tab opens older ones. These use the
distances that the app logged at the time, so walks made with version 8 keep its errors.

- **Path:** running median of the shown distance over 1 s.
- **Velocity:** slope of a line fitted to the path over 2 s, positive away from the phone. Only movement
  towards or away from the phone is visible.

The Doppler effect shifts the range by 1 cm at 0.5 m/s and does not change a constant velocity
(`tests/test_doppler.py`, entry 17 of the lab report).

## Live walk

1. Phone as for recordings C and D: on the chair, bottom edge free and pointing down the corridor.
   Full volume, headphones disconnected, Do Not Disturb on.
2. Live tab: enter the room temperature, set a start delay that lets you reach the 4 m mark, press Start.
3. Stand still at 4 m until the screen turns green ("No motion").
4. Walk to the 1 m mark, stand still for 5 s, walk back, stand still for 5 s. Repeat once.
5. Press Stop. Copy all three files into `data/` and add a line to `data/LOG.md`. Then run:

       .venv/bin/python analysis/05_live_replay.py data/NAME.json

**Done when** the script reports that the app's log agrees for all chirps.

## Tested so far

- Live and offline detection give the same front edge and alarm for every chirp, in simulation and
  in all five pulse recordings. Swift and Python agree for every chirp as well.
- Recording C played through the app in the iOS 26.5 simulator shows the expected states and distances.
- The path from microphone to saved files works in the simulator, with very quiet chirps. The app's
  log agreed with Python for all 907 chirps, including one tap on "Learn again". The simulator's sound
  slipped in time once, and the detector learned the room again by itself.
- **First live walk (E, 2026-12-18, version 8):** no lost samples, log equal to Python for all 2151
  chirps, alarm during 98.9% of the walking, marks 3.00 m apart measured as 3.02 m. While standing at 1 m
  the app showed up to 2.3 m. Version 9 corrects this on the same recording (1.06 to 1.10 m at the end of every stop).
- Version 9 is installed on the iPhone 14.

## Not tested

- Version 9 on a recording that was not used to design it, or in a room with few reflections.
- Long sessions on the iPhone: heat, battery, interruptions.
- Two people. The app can only show the nearest one.

## Known limits

- The sonar cannot tell standing still from having left: "last seen" stays until the next motion or
  "Learn again". A short false alarm therefore also leaves a "last seen" behind. This happens in the
  first recording (18-22 kHz), where footstep noise triggers several bursts of "Moving".
- Replays use a debug build: launch argument `-replay /path/file.wav`. It is not in the Release build.
