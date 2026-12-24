# Step 1: Recorder app

**Aim:** play a known waveform and record the raw microphone signal on the same clock.

## Install Xcode

The iPhone runs iOS 27 and the Mac runs macOS 26.5.1 (checked 2026-12-16).

**Recommended: Xcode 27.3.** Its tools match iOS 27. It needs macOS 26.6 or later, so
first install the small update to macOS 26.7.4. This stays on macOS 26 (Tahoe).

1. System Settings > General > Software Update. The Mac is also offered macOS 27.3:
   make sure to pick **macOS Tahoe 26.7.4**, possibly listed under other updates.
2. Install Xcode from the App Store and open it. If asked for platforms, choose iOS.

**Without updating macOS: Xcode 26.6.** It runs on macOS 26.2 or later. Apple's table
lists device support as "iOS 15 or later", but during the iOS 27 beta Apple staff said
that running apps on it from Xcode 26 was not supported. It may therefore fail.

1. Download the `.xip` from https://developer.apple.com/download/all/.
2. Unpack it, move `Xcode.app` to Applications and open it.
3. Install the iOS platform: Xcode > Settings > Components > iOS 26.5 > Get. Without it,
   Xcode refuses to build for an iPhone.

**Chosen on 2026-12-16: Xcode 26.6**, installed together with the iOS 26.5 platform.

## Put the app on the iPhone

1. Open `ios/Sonar.xcodeproj`.
2. Xcode > Settings > Accounts: add your Apple ID. A free account is enough.
3. Click the blue Sonar project, then the Sonar target > Signing & Capabilities, and
   choose your personal team.
4. Connect the iPhone by USB, unlock it and tap Trust.
5. iPhone: Settings > Privacy & Security > Developer Mode > on, then restart.
6. Select the iPhone at the top of the Xcode window and press Run.
7. If iOS blocks the app: Settings > General > VPN & Device Management > trust the profile.

With a free account the app stops opening after 7 days. Press Run again to renew it.

## First recording

1. Turn on Do Not Disturb, disconnect headphones, and take the phone out of its case.
2. Open the Record tab, keep **Sonar pulses** and 60 s, turn the volume fully up, and press Start.
   Since 2026-12-18 the defaults are the chosen settings: 7-12 kHz, left speaker, amplitude 0.9.
3. Tap the finished recording and AirDrop it to the Mac. Put **both** files in `data/`.
4. Add a line to `data/LOG.md`, then run, with the real file name:

       .venv/bin/python analysis/00_check_recording.py data/NAME.json

**Done when** every line says PASS. If clipping fails, lower the volume and repeat.

## How it works

| File | Role |
|---|---|
| `Waveform.swift` | Chirp formula and the saved metadata; mirrors `sonar/signals.py` |
| `SonarRecorder.swift` | Audio: plays, records, counts gaps and clipping |
| `RecorderModel.swift` | Countdown, recording, saving |
| `ContentView.swift` | The Record screen. The Live screen is described in [step 5](04_live_detection.md) |

- **One clock.** Playback and recording share one audio engine, so the pulse spacing does
  not drift. Playback latency is unknown, but the direct speaker-to-microphone sound
  marks time zero for every pulse.
- **`measurement` mode** asks iOS to minimise its own processing. Whether any remains
  is something the recordings must show.
- **Lead-in.** The first 3 s are silent and give the noise floor.
- **Gaps.** Each block of samples has a time stamp. A jump means samples were lost.

## Tested so far

- Compiles with Xcode 26.6 against the iOS 26.5 SDK (Debug and Release, unsigned),
  without code errors or warnings.
- Swift and Python produce the same waveform to within 1e-6, and Python reads the
  app's file format.
- Opens in the iOS 26.5 simulator and shows the recording screen correctly.
- Signed and installed on the iPhone 14 (iOS 27.2.1) with Xcode 26.6 on 2026-12-16. The
  Mac needed a small device support update first; Xcode's support files then loaded.
- First real recording on 2026-12-16, see Results.

## Problems

| Symptom | Try |
|---|---|
| "iOS 26.5 is not installed" | Xcode > Settings > Components > iOS 26.5 > Get |
| "profile has not been explicitly trusted" | Settings > General > VPN & Device Management > trust it |
| Bundle identifier not available | Change its ending under Signing & Capabilities |
| "Developer disk image could not be mounted" | Xcode 26.6 is probably too old for iOS 27: use Xcode 27.3 |
| Sound would go to another device | Disconnect headphones and Bluetooth audio |

## Results

First recording, 2026-12-16 (20 s, 18-22 kHz, volume 0.5, amplitude 0.5):

| Check | Result |
|---|---|
| Gaps, clipping, interruptions | none |
| Chirps found | 500 of 500 |
| Lasting timing shift | 0.56 samples: no lost samples |
| Direct sound above noise, after the matched filter | 39 dB |

- The recording chain works. The "done when" test asks for 60 s, so it is still open.
- The original timing check failed wrongly. It compared single chirps, and noise bursts
  moved a few peaks by up to 3 samples. It now looks for lasting shifts, which is what
  lost samples cause. Tests cover both cases.
- The microphone signal falls steeply above 21 kHz, so the top of the band is wasted.
