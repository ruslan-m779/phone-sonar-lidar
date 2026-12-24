# Active sonar on an iPhone, LiDAR room scans on an iPad

An unmodified iPhone 14 used as a pulse-compression sonar that detects a walking person and follows their distance
live, compared with theory and with floor marks. A second app uses an iPad Pro's LiDAR to build dense 3D point
clouds of rooms, which serve as a reference for a sonar-only room scan.

![Range-time plot of a person walking between floor marks](docs/img/marks.png)

*Recording C: change in echo power against range and time. Orange: estimated distance. Dashed: floor marks at 1 and 4 m.*

## Results

Measured with one person in one corridor, unless stated otherwise.

| Quantity | Result | Conditions |
|---|---|---|
| Distance between two floor marks | 3.02 m measured, 3.00 m true | Uncertainty about 10 cm: 2.93 to 3.10 m depending on the averaging window. Repeated at 3.02 m in a second recording |
| Absolute distance | 10 to 12 cm too long at both marks | First test recording |
| Motion alarm while walking | on for 98.9% of 1158 chirps | New recording, live on the phone, detector unchanged |
| False alarms, empty corridor | none in 2875 chirps (115 s) | Only shows a rate below about 94 per hour (95% confidence) |
| Swift app against Python reference | same result for all 2151 chirps | First live walk |
| LiDAR point cloud | 2.07 million points in 182 s, median local spread 11 mm | One scan. The spread is not the absolute error, which has not been checked with a tape |
| Room width, sonar against LiDAR | 3.48 m and 3.46 m | Sonar value written down before the LiDAR scan. The largest of three such differences was 7 cm (a ceiling step) |

![First live walk](docs/img/live_walk.png)

*First live walk. While the person stood at 1 m, the app drifted by up to 1.3 m. The rule was corrected on this same
recording (1.06 to 1.10 m at the end of each stop) and still needs a test on a new one.*

## Signal processing

1. **Waveform.** Linear chirp, 7 to 12 kHz, 10 ms, repeated every 40 ms. The band was chosen from measured frequency
   sweeps. It gives 14.4 dB more echo-to-noise ratio than the first choice of 18 to 22 kHz.
2. **Pulse compression.** Matched filter. The direct speaker-to-microphone sound marks time zero.
   Ideal range resolution c/2B is 3.4 cm, 4.7 cm measured.
3. **Clutter suppression.** The static room is subtracted with a recursive background estimate.
4. **Detection.** Cell-averaging CFAR and a clutter map were compared on simulated recordings: 1026 against 3.6 false
   alarms per hour at the same 92% detection. In real data the clutter map let a person mask themselves, so the final
   detector uses the front edge of the disturbance and needs 8 detections in 12 chirps.
5. **Tracking.** Median filter with limits on believable steps. Velocity is the slope of the path over 2 s, because the
   Doppler velocity is ambiguous above 0.23 m/s at this pulse rate.
6. **Room scan.** ARKit gives the phone's position. Echoes are added coherently along its path (synthetic aperture), and
   strong walls are removed one by one (CLEAN). The first real scan gave 5851 points with 3 s windows.

## LiDAR scanner

The iPad app turns 256 x 192 depth images into points with ARKit camera poses, merges them in 1 cm voxels and shows
the cloud in 3D (Metal). In a second scan ARKit corrected its position by 19 cm, which left walls doubled. A repair that
aligns scan segments was then added. In a computed scan of the same rooms it reduced the largest position error from 190
to 21 mm. It has not yet been tried on a real scan with drift.

![LiDAR scans](docs/img/ipad_scans.png)

*a) First scan from above. b) Slice through both scans: the second (orange) is bent. c) The far wall appears twice in scan 2.*

## Sonar laid over LiDAR

![Sonar points over the LiDAR cloud](docs/img/sonar_on_lidar.png)

*The iPhone sonar scan (orange, 24,793 points, 9 s windows) over the first iPad scan (grey), made three days later.
The blue line is the path of the iPhone.*

The sonar cloud was only turned and shifted, never stretched. The main walls and both ceiling heights fall into place.
Over the whole cloud the agreement is modest: 39% of the sonar points lie within 10 cm of a LiDAR surface and 50% within
20 cm. The same fit started from the three wrong wall directions reaches 27 to 34% within 10 cm, so part of any such number
is chance in a furnished flat. The rest are likely echoes that bounced more than once, errors of the phone's position, and
things that moved between the scans. The position was fitted to this agreement, so it is a test of shape, not of absolute accuracy.
Details are in entry 28 of the [lab report](docs/lab_report/lab_report.pdf).

## Relation to radar

Matched filtering, CFAR, clutter maps, range-Doppler coupling, velocity ambiguity and synthetic aperture work here as they do
in radar, with sound at a wavelength of 3.7 cm. No radio-frequency hardware or radar data was used.

## Limits

- One person, one corridor, slow walking. No test with several people or sideways movement.
- A person who stands still disappears from the echoes. The app only remembers the last distance.
- Detector settings were tuned in simulation, and the last tracking correction on the recordings it is scored on.
- Room scans have not been compared with a tape measure. LiDAR and sonar were only compared with each other.

## Run it

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python -m pytest tests

The tests use simulated recordings with known answers. Tests of the Swift code need macOS with Xcode. Raw recordings are
not included, because they contain room audio.

| Folder | Content |
|---|---|
| `sonar/` | Signal processing library (Python) |
| `analysis/` | One script per experiment step |
| `tests/` | Checks on simulated signals |
| `ios/`, `ipad/` | The sonar app and the LiDAR scanner (Swift) |
| `docs/` | [Lab report](docs/lab_report/lab_report.pdf), [guide to the theory](docs/guide/guide.pdf), notes per step |

## Who did what

Ruslan Mushkaev set the goals, ran all experiments and recordings, and decided what to test next. The code, analysis and
documentation were developed with Claude, an AI assistant.
