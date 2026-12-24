# Active sonar on an iPhone, LiDAR room scans on an iPad

An unmodified iPhone 14 used as a pulse-compression sonar that detects a walking person and follows their distance
live, compared with theory and with floor marks. A second app uses an iPad Pro's LiDAR to build dense 3D point
clouds of rooms, which serve as a reference for a sonar-only room scan.

![Range-time plot of a person walking between floor marks](docs/img/marks.png)

*Recording C: change in echo power against range and time. Orange: estimated distance. Dashed: floor marks at 1 and 4 m.*

## Background: radar, sonar and LiDAR

All three are **active ranging** methods. They send out a signal, wait for the echo and turn the delay into a distance:

$$R = \frac{c\,\tau}{2}$$

$R$ is the distance, $\tau$ the time between sending and receiving, and $c$ the speed of the wave. The factor 2 is there because the
signal travels to the object and back.

| | Radar | Sonar | LiDAR |
|---|---|---|---|
| Wave | Radio | Sound | Light, usually infrared |
| Speed $c$ | 300,000 km/s | about 347 m/s in air at 27 °C | 300,000 km/s |
| Typical use | Aircraft, ships, weather, in darkness and cloud | Under water, ultrasound, parking sensors | Mapping, robots, cars |
| Strength | Long range, measures speed through the Doppler effect | Cheap and slow enough to time with audio hardware | Narrow beam, very dense 3D points |
| Weakness | Coarse angular detail unless the antenna is large | Short range in air, slow, disturbed by noise | Disturbed by fog, glass and mirrors |
| Here | Not used | iPhone speaker and microphone, 7 to 12 kHz | iPad Pro depth sensor |

**Radar** sends radio pulses from an antenna. The delay gives the distance, the direction of the antenna gives the angle, and the
frequency shift of the echo (Doppler effect) gives the speed towards or away from the radar.

**Sonar** does the same with sound. This project uses audible chirps with a wavelength of about 3.7 cm, similar to that of an X-band
radar (2.5 to 3.75 cm). Walls therefore act like mirrors for it, and only surfaces that face the phone send a strong echo back.

**LiDAR** does the same with laser light. Its wavelength of about 1 µm is smaller than the roughness of a wall, so nearly every
surface scatters some light back, whatever its angle. This gives a dense **point cloud**: a list of measured points in 3D.

### What carries over to radar

| Term | Meaning |
|---|---|
| Chirp | A pulse whose frequency rises steadily. It carries much energy and still allows fine range resolution |
| Matched filter, pulse compression | Compares the recording with the known chirp. Each long echo becomes a short peak that stands out from the noise |
| Clutter | Unwanted echoes, here from walls and furniture |
| CFAR (constant false alarm rate) | Sets the detection threshold from the measured background, so that false alarms stay rare when the background changes |
| Clutter map | A threshold for each distance, learned from the past echoes at that same distance |
| Range-Doppler coupling | A moving object shifts the frequency of a chirp, which looks like a small error in distance |
| Velocity ambiguity | At a low pulse rate, fast objects cannot be told apart from slower ones by their Doppler shift |
| Synthetic aperture | Echoes recorded along a path are combined as if they came from one large antenna |

The signal processing follows the same principles as in radar. **No radio-frequency hardware or radar data was used.**

## How performance is measured

A **chirp** below means one pulse, sent every 40 ms. The **front edge** is the nearest distance at which the echoes differ clearly
from the empty or still room. It is the estimate of the person's distance.

**Detection**

| Metric | Definition | Compared with |
|---|---|---|
| Detection probability $P_d$ | Share of chirps with a detection within 0.4 m of the true distance, while a person is in view | Known positions, simulation only |
| False alarm rate | Number of separate alarms per hour when nobody is there | Empty room or corridor |
| Upper limit of the false alarm rate | With no alarm in a time $T$, the rate is below $3/T$ with 95% confidence | Length of the empty recording |
| Alarm coverage | Share of chirps with the alarm on while the person walks. The alarm needs a front edge in 8 of the last 12 chirps | Walking times read from the plot |

**Distance**

| Metric | Definition | Compared with |
|---|---|---|
| Error between marks | Measured minus true separation of two floor marks. The distance at a stop is the median over 1 s, at its nearest or farthest value | Tape measure, 3.00 m |
| Absolute error (bias) | Measured minus true distance from the phone to one mark | Tape measure, 1 and 4 m |
| Uncertainty | Spread of the result when the median is taken over 0.5, 1.0 or 1.5 s | |
| Range resolution | Smallest separation at which two objects can be told apart. Ideal value $c/2B$ for the bandwidth $B$. Measured as the width of one compressed pulse at half power | Theory |

**3D scans**

| Metric | Definition | Compared with |
|---|---|---|
| Local spread | Typical distance of the points from a plane fitted to a piece of surface of about 30 cm. Shows noise, not absolute error | The scan itself |
| Doubled surfaces | Share of the pieces with a second, parallel layer 3 to 30 cm away. Shows drift, but real furniture also counts | The scan itself |
| Overlap of sonar and LiDAR | Share of the sonar points within 10 cm of a LiDAR surface, after the best turn and shift | LiDAR scan, and the same fit from three wrong orientations |

**Software:** the Swift app is checked chirp by chirp against the Python reference on the same recording.

## Results

The metrics are defined above. Measured with one person in one corridor, unless stated otherwise.

| Metric | Result | Conditions |
|---|---|---|
| Error between marks | **+2 cm** (3.02 m measured, 3.00 m true) | Uncertainty about 10 cm: 2.93 to 3.10 m depending on the averaging window. Repeated at 3.02 m in a second recording |
| Absolute error | +10 cm at 1 m, +12 cm at 4 m | First test recording |
| Alarm coverage | 98.9% of 1158 chirps | New recording, live on the phone, detector unchanged |
| False alarm rate | below about 94 per hour (95% confidence) | No alarm in 115 s of empty corridor. A tighter limit needs a longer recording |
| Range resolution | 4.7 cm measured, 3.4 cm ideal | From the direct sound between speaker and microphone |
| Detection probability, false alarm rate | 92%, 3.6 per hour | **Simulated**, for the earlier 18 to 22 kHz clutter-map detector |
| Swift app against Python reference | same result for all 2151 chirps | First live walk |
| Local spread of the LiDAR scan | 11 mm (median), 2.07 million points in 182 s | One scan. The absolute error has not been checked with a tape |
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
