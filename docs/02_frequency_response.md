# Step 2: Frequency response

**Aim:** choose the sonar band from measurements rather than from a guess.

## Measure

Put the phone on a stand with at least 0.5 m of free space around the speaker and microphone.
Choose **Sweep**. Each run has 3 s of silence and five 4 s sweeps from 1 to 23.5 kHz,
28 s in total. **The sweeps are clearly audible.** Keep the volume and position fixed, and vary
one setting at a time:

| Run | Speaker channel | Microphone |
|---|---|---|
| 1 | both | Bottom |
| 2 | left | Bottom |
| 3 | right | Bottom |
| 4 | best of 1-3 | Front |
| 5 | best of 1-3 | Back |

The iPhone has two speakers. If both play the chirp, their sound interferes, which
distorts the response, so a single speaker may turn out better.

## Analyse

    .venv/bin/python analysis/00_check_recording.py data/NAME.json
    .venv/bin/python analysis/01_response.py data/NAME.json

## Method

1. Locate each sweep with a matched filter.
2. Divide its spectrum by the transmitted one. The result is the impulse response.
3. Keep 1 ms before to 3 ms after the direct sound. This removes echoes from objects
   beyond about 0.5 m, and limits the frequency resolution to about 250 Hz.
4. Estimate the noise density N(f) from the silent lead-in.
5. For each 4 kHz band, predict the single-pulse SNR of the 10 ms chirp S(f):

       SNR = 4 * integral over f > 0 of |S(f) H(f)|^2 / N(f) df

The script suggests the highest, so least audible, band that is within 10 dB of the best
SNR and varies by less than 15 dB. These limits are a judgement: try `--max-loss` and
`--max-ripple` to see how much the suggestion depends on them.

## Limits

- This is the **direct** sound. It ranks the bands, but does not give the detection range.
  Echoes also lose more to air absorption at higher frequencies.
- It measures speaker and microphone together, at one volume and in one direction.
- Distortion at high volume is not separated out. Compare two volumes to check for it.

## Tested so far

On simulated recordings with a strong wall echo, the response is recovered to within
0.5 dB, and the predicted SNR agrees with a direct simulation to within 0.4 dB.

**Done when** the operating band is chosen and the table in `PLAN.md` is recomputed.

## Results

Measured on 2026-12-16 (runs 1-3). Plots and reasoning: entries 5 and 6 of the
[lab report](lab_report/lab_report.pdf).

- **Band: 7-12 kHz** instead of 18-22 kHz. Echoes are 14.4 dB stronger in a quiet room.
- **Speaker: left**, the bottom one. "Both" is practically the same; right is 24 dB weaker.
- `01_response.py` suggested 10-14 kHz from the direct sound. Not used: bands around
  13.4 and 13.6 kHz ring, which imitates echoes. `01_band_choice.py` scores the echoes instead.
- The ringing is not the faint outside sound heard during the sweeps (`01_external_tones.py`).
- Walking raises the noise by 5 to 13 dB, so bands were scored against that noise.

**Not done:** runs 4 and 5 (other microphones), and a comparison of volumes.
