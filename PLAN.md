# iPhone sonar: project plan

**Question:** How well can an unmodified iPhone detect and track a walking person
with active sonar, and how close does it get to what theory predicts?

**Sensor under test:** iPhone 14 (speaker + microphone)
**Ground truth:** iPad Pro 11" 3rd gen (LiDAR), tape measure for static tests
**Processing:** Python on the Mac

Status: steps 1, 2 and 4 are done. Step 5 works on the iPhone; a second live walk must confirm the last correction.
Added on 2026-12-18: 3D reconstruction of rooms as a point cloud (`docs/05_room_scan.md`), simulated and built into the app, no real scan yet.
Background reading: [docs/guide/guide.pdf](docs/guide/guide.pdf).
History of what was tried: [docs/lab_report/lab_report.pdf](docs/lab_report/lab_report.pdf).
Step 2 gave 7-12 kHz and the left speaker. Step 4: a walking person shows as a clear line at
full volume, confirmed with floor marks and an empty corridor. Step 5: the app
gives the same result as Python on all recordings.

---

## 1. Starting design

Assumes c = 343 m/s (20 °C) and 48 kHz sampling. Updated after step 2; the first
design used 18-22 kHz.

| Parameter | Value | Why |
|---|---|---|
| Waveform | Linear chirp, 7-12 kHz, 10 ms, tapered | Strongest usable echoes (audible); taper lowers distant range sidelobes |
| Range resolution c/2B | 3.4 cm (4.7 cm measured) | Set by the 5 kHz bandwidth |
| Pulse compression gain BT | 50 (17 dB) | SNR gain of the matched filter |
| Pulse interval | 40 ms (25 pulses/s) | Unambiguous range 6.9 m |
| Unambiguous velocity | ±0.23 m/s | Walking aliases: see below |

Consequences to design around:

1. **Doppler is ambiguous for walking.** At 1 m/s a target moves 4 cm, about one
   range cell, per pulse. So we use pulse-to-pulse cancellation and get velocity
   from the track, not from a slow-time FFT. A separate continuous-tone mode can
   measure Doppler directly (about 55 Hz at 1 m/s).
2. **Range-Doppler coupling.** With this chirp, 1 m/s shifts the apparent range by
   about 2 cm. This must be modelled or corrected, e.g. with up and down chirps.
3. **Temperature matters.** A 5 °C error gives about 3.4 cm range error at 4 m.
   Record the room temperature for every session.
4. **The direct speaker-to-mic sound** is far louder than any echo. It limits
   close-range detection, but also provides an exact time-zero for every pulse.

## 2. Steps

Each step ends with a short results note in `docs/`, including what failed.
Do not start a step until the previous one meets its "done when" condition.

### Step 0: Setup
- Install Xcode; create the Python environment; put the project under git.
- **Done when:** an empty test app runs on the iPhone.

### Step 1: Recorder app (`ios/`, `analysis/00_check_recording.py`)
- Plays a chosen waveform and records the raw microphone signal at the same time.
- Uses the audio session's `measurement` mode to minimise Apple's processing.
- Start delay (so you can get into position), record button, level meter.
- Saves a WAV plus a JSON file: waveform, sample rate, temperature, notes, time.
- **Done when:** a 60 s recording has no clipping or dropped samples, and the
  direct-path pulse spacing is constant to within one sample.

### Step 2: Frequency response (`analysis/01_response.py`)
- Sweep 1-24 kHz and measure the received level and the noise floor.
- Compare microphones and volume settings.
- **Done when:** the operating band is chosen from data. If 18-22 kHz is weak,
  move down (e.g. 12-18 kHz) and recompute the table above.

### Step 3: Static ranging (`analysis/02_static.py`)
- Matched filter, direct-path alignment, envelope, peak interpolation.
- Flat board at 0.5 m steps from 1 to 4 m, at least 10 repeats each.
- Two boards at decreasing separation, to measure resolution.
- **Results:** bias, spread, measured vs theoretical resolution, SNR vs range.
- Expected SNR loss from 1 to 4 m: about 12 dB for a large flat board (mirror-like),
  about 24 dB for a small target (R^-4 law), plus air absorption.
- **Done when:** the peak follows the board and the errors are explained.

### Step 4: Detect motion offline (`analysis/03_detect.py`)
- Subtract the static room, integrate a few pulses, then threshold.
- Compare two detectors: cell-averaging CFAR (adapts to neighbouring range cells)
  and a clutter map (adapts to each range cell's own history).
- **Results:** detection probability vs false alarm rate, vs distance.
- **Done when:** a walking person shows as a clear line on a range-time plot.

### Step 5: Live motion detection in the app
- Port the chosen detector to Swift. Show "motion / no motion", estimated
  distance, and a scrolling range-time display.
- **Done when:** live output matches the Python result on the same recording.
- **Status:** done. The first live walk matched Python for all chirps. A second one should confirm version 9:
  [docs/04_live_detection.md](docs/04_live_detection.md).

### Step 6: Tracking and ground truth (`analysis/04_track.py`)
- iPad app records LiDAR depth and audio; the iPhone chirps align the two clocks.
- Kalman filter on range and radial velocity.
- **Results:** tracking error against LiDAR, track loss rate, failure cases.

### Step 7: Report
- Short paper-style report, clean repository, demo video.

### Optional extensions
- Bistatic sonar (iPhone transmits, iPad receives): same principle as passive radar.
- Sonar + LiDAR fusion, scored against floor markers.
- The same pipeline on a 60 GHz radar module.

## 3. Doing the experiments alone

Phone on a stand at chest height, facing the open part of the room, not moving.
Start the recording, then use the start delay to get into position.

| Recording | What you do | What it measures |
|---|---|---|
| Empty room | Start, leave, close the door, 10 min | False alarms |
| Standing still | Stand at 2 m | Whether breathing/sway is detected |
| Towards / away | Walk between 1 m and 5 m | Detection, tracking |
| Sideways | Cross at constant distance | Hardest case: little range change |
| Disturbances | Fan, curtain, music | Robustness |

Repeat on several days and, if possible, in several rooms.

## 4. Rules for an honest evaluation

- Tune on some sessions; report results only on **other sessions**, never seen before.
- Neighbouring pulses are correlated. Compute confidence intervals by resampling
  whole recordings, not single pulses.
- Fix the definition of a "correct detection" before looking at test data.
- 10 minutes of empty room is 15,000 pulses. Zero false alarms would only show a
  rate below about 2 in 10,000 pulses (95%), and less strictly if correlated.
- One person in one apartment is a limitation. State it in the report.

## 5. Documentation

| File | Content |
|---|---|
| `README.md` | What it is, headline result, how to reproduce |
| `docs/lab_report/` | Chronological report: tried, saw, changed, why |
| `docs/NN_*.md` | One note per step: aim, method, result, problems |
| `data/LOG.md` | Every recording: date, room, temperature, setup, notes |
| `tests/` | Checks on simulated echoes with known range and velocity |
| Code | Comments with units, equations and the reason for each choice |

Recordings contain room audio, including speech. Keep raw data out of git and
publish only band-filtered recordings.

## 6. Running the app on the iPhone

Full instructions: [docs/01_recorder_app.md](docs/01_recorder_app.md). In short:

1. Update macOS to 26.7.4 and install **Xcode 27.3** from the App Store. (Xcode 26.6
   avoids the update but may not work with iOS 27.) Add the iOS platform if asked.
2. In Xcode > Settings > Accounts, sign in with your Apple ID. Free is enough.
3. Connect the iPhone by USB, unlock it, and tap **Trust**.
4. On the iPhone: Settings > Privacy & Security > **Developer Mode** > on, then restart.
   The option appears once the phone has been connected to Xcode.
5. Open the project in Xcode. Under Signing & Capabilities, choose your personal team.
6. Select your iPhone at the top of the window and press **Run**.
7. If iOS blocks the app: Settings > General > VPN & Device Management > trust your
   developer profile. Then allow microphone access when the app asks.

With a free account the app stops opening after **7 days**; press Run again to renew it.
The simulator cannot replace the phone here, since the acoustics are the experiment.

The chirps at 7-12 kHz are clearly audible: keep recordings short and consider neighbours.

Added on 2026-12-21: the sonar is on hold. An iPad app scans rooms with the LiDAR and shows the point cloud in 3D
(`docs/06_ipad_lidar.md`). It can later give the true surfaces for the sonar.
