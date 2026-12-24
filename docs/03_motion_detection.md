# Step 4: Motion detection

**Aim:** decide from the echoes whether someone is moving, and at what distance.
The theory is in [the guide](guide/guide.pdf), parts III, IV and VI.

## Record

1. Phone on a stand at chest height, facing the open part of the room, not moving.
2. Mode **Sonar pulses**, 60 s, start delay 10 s.
3. **Stay out of view for the first 10 s of the recording**, so the detector can learn
   the room. Then walk back and forth between about 1 and 5 m.
4. Also make empty-room recordings. These measure the false alarms.

## Analyse

    .venv/bin/python analysis/00_check_recording.py data/NAME.json
    .venv/bin/python analysis/03_detect.py data/NAME.json

The script saves a range-time plot before and after clutter suppression, with the alarm.

## Method

Matched filter, background subtraction (memory 6 pulses), power averaged over 4 pulses,
threshold from a clutter map, alarm if 8 of the last 12 pulses contain a detection.

## Simulated results (not measurements)

90 empty and 30 walking recordings of one minute, not used for choosing the settings:

| | Clutter map (default) | Cell-averaging CFAR |
|---|---|---|
| Pulses with the person found | 92% | 92% |
| Empty pulses with a false detection | 0.7% | 24% |
| False motion alarms per hour | 3.6 (95%: 1.2 to 8.5) | 1026 |
| Median time to detect | 0.44 s | 0.36 s |

To reproduce:

    .venv/bin/python analysis/03_tune_settings.py
    .venv/bin/python analysis/03_simulated_benchmark.py

## What went wrong on the way

- **Cell-averaging CFAR** failed because strong furniture echoes fluctuate slightly.
  A clutter map, which compares each range cell with its own past, replaced it.
- **The first settings** (memory 12, 3 of 5 pulses) gave over 200 false alarms per hour:
  the fluctuations lasted longer than the confirmation window.
- **The noise level was changed once** during development, from 3e-4 to 1e-4, after two
  walking tests failed. The new value follows from typical microphone data, but it remains
  a guess, and the simulated range depends on it.

## Limits

The room model, the person's cross section and the noise are plausible guesses. Echoes via
person and wall, shadowing, the phone's uneven response and iOS processing are left out.
Real performance will differ and is probably worse. Settings must be tuned again on real
development recordings, and scored on other ones.

## Real results

**First recording, 2026-12-16: the person's echo was not detected.**

- Static echoes at about 0.8 and 1.5 m are visible, and the room is very steady: with
  nobody moving, the residual after background subtraction is close to the noise floor.
- The detector did report motion while the person walked (16% of all pulses, none in
  the still part). **This does not count as a detection.** The disturbances cover all
  distances at once and show no path from 3 m to 1 m. They are broadband noise, probably
  from footsteps and clothing.
- This agrees with the sonar equation. The direct sound was 39 dB above the noise, and a
  person at 1 m is expected about 42 dB below the direct sound: under the noise.
  About 16 dB more signal is needed for 1 m, 29 dB for 2 m and 37 dB for 3 m
  (for 13 dB SNR, using the assumed cross section).

Done since: the band is now 7-12 kHz (step 2).

**Recordings A and B, 2026-12-16: the person is detected at full volume.**

- B (full volume, amplitude 0.9): clear path from 2.8 to 0.7 m. The alarm covers 96% of the
  walk, with none while the person stood still.
- A (half volume): nothing visible; the walk is only found by adding up along B's path.
- At full volume the limit is residual clutter, not noise, so more volume would not help.
- The strongest cell often is a reflection behind the person. `front_edge` in
  `sonar/detection.py` uses the nearest disturbed cell instead. It was developed on B and
  still has to be confirmed on a new recording. In simulation it reads about 14 cm too short
  at realistic echo strength (`analysis/04_edge_bias.py`).

**Recordings C and D, 2026-12-18: the unchanged front-edge method was tested.**

- Marks 3.00 m apart were measured as 3.02 m (2.93 to 3.10 m, depending on how a stop is
  defined). Both positions read 10 to 12 cm too long.
- Empty corridor: no detection in 2875 chirps. Two minutes only prove fewer than 94 alarms/h.
- The clutter-map alarm masked itself: the person raised their own threshold. The alarm now
  uses the front edge (`edge_alarm`). It passed on the first live walk (98.9% of the walking).
- A person standing still disappears. The [live version](04_live_detection.md) bridges such pauses.

Details and plots: entries 8 to 13 of the [lab report](lab_report/lab_report.pdf).
The clutter map also needs protection against noise that hits all ranges at once.
