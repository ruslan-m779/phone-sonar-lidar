"""Load a recording: a WAV file plus the JSON file the app saves beside it."""
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .signals import WaveformSpec


@dataclass
class Recording:
    samples: np.ndarray    # first microphone channel, full scale = 1
    spec: WaveformSpec
    lead_in: float         # silence before the first chirp, s
    meta: dict             # everything else the app stored


def load(json_path) -> Recording:
    json_path = Path(json_path)
    meta = json.loads(json_path.read_text())
    with warnings.catch_warnings():
        # Apple adds padding chunks to WAV files, which scipy reports and skips.
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(json_path.parent / meta["audioFile"])
    if x.ndim == 2:
        x = x[:, 0]
    if np.issubdtype(x.dtype, np.integer):
        x = x / np.iinfo(x.dtype).max
    w = meta["waveform"]
    if rate != w["sampleRate"]:
        raise ValueError(f"WAV is {rate} Hz but the waveform was made at {w['sampleRate']} Hz")
    spec = WaveformSpec(
        sample_rate=w["sampleRate"], f0=w["f0"], f1=w["f1"],
        chirp_duration=w["chirpDuration"], period=w["period"],
        taper=w["taper"], amplitude=w["amplitude"], repeats=w["repeats"],
    )
    return Recording(x.astype(float), spec, meta["leadIn"], meta)
