"""Phone positions that the app saves during a room scan (NAME_poses.csv), matched with the sound.

The app stores ARKit's world frame: y up, origin where tracking started. Here x and y are
horizontal and z is up, as in mapping.py: (x, y, z) = (x, -z, y) of ARKit.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# From the rear camera to the middle of the bottom edge: along the phone, and towards its right
# edge seen from the front. ESTIMATED from the outline of the iPhone 14, not measured: about 1 cm uncertain.
SPEAKER = (0.125, -0.017)


@dataclass
class Poses:
    time: np.ndarray                  # s, system clock of the phone
    camera: np.ndarray                # (n, 3) m
    bottom: np.ndarray                # (n, 3) unit vector: where the sonar points
    side: np.ndarray                  # (n, 3) unit vector out of the right edge
    good: np.ndarray                  # tracking was normal


def load_poses(path) -> Poses:
    table = np.loadtxt(Path(path), delimiter=",", skiprows=1, ndmin=2)
    z_up = lambda v: np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
    return Poses(table[:, 0], z_up(table[:, 1:4]), z_up(table[:, 4:7]), z_up(table[:, 7:10]), table[:, 10] > 0)


FASTEST = 3.0                         # m/s: a hand does not move faster, so a larger step is a correction by ARKit


def jumps(poses: Poses):
    """Index of the first pose after every sudden correction of the position."""
    speed = np.linalg.norm(np.diff(poses.camera, axis=0), axis=1) / np.maximum(np.diff(poses.time), 1e-6)
    return np.flatnonzero(speed > FASTEST) + 1


def reliable(poses: Poses, longest=30.0):
    """False where the position is probably wrong.

    When ARKit loses track it carries on with a guess, and jumps to the right place once it
    recognises the room. The positions between the loss and the jump are wrong. A jump more than
    `longest` seconds after the last loss corrects slow drift instead: nothing is dropped then.
    """
    keep = poses.good.copy()
    lost = np.flatnonzero(~poses.good)
    for j in jumps(poses):
        before = lost[lost < j]
        if len(before) and poses.time[j] - poses.time[before[-1]] < longest:
            keep[before[-1]:j] = False
    return keep


def pieces(poses: Poses, times):
    """Number of the jump-free piece of the track that each time belongs to."""
    return np.searchsorted(poses.time[jumps(poses)], times, side="right")


def at_chirps(poses: Poses, meta, spec, first_chirp, count, speaker=SPEAKER, longest_gap=0.1):
    """Speaker position and direction at the middle of every chirp.

    first_chirp: sample index of the first chirp in the recording.
    Returns (position, direction, usable, piece). Not usable: tracking was poor, has a hole, or is not `reliable`.
    piece: number that changes wherever the position jumps or chirps are missing. Windows must not cross that.
    """
    samples = first_chirp + np.arange(count) * spec.period_samples + spec.chirp_samples / 2
    # The two clock values also correct a small difference in speed between the clocks.
    t = meta["clockStart"] + samples * (meta["clockEnd"] - meta["clockStart"]) / meta["recordedFrames"]
    read = lambda v: np.column_stack([np.interp(t, poses.time, v[:, i]) for i in range(3)])
    camera, bottom, side = read(poses.camera), read(poses.bottom), read(poses.side)
    bottom /= np.linalg.norm(bottom, axis=1, keepdims=True)
    good = reliable(poses)
    after = np.clip(np.searchsorted(poses.time, t), 1, len(poses.time) - 1)
    usable = (poses.time[after] - poses.time[after - 1] < longest_gap) & good[after] & good[after - 1]
    usable &= (t >= poses.time[0]) & (t <= poses.time[-1])
    return camera + speaker[0] * bottom + speaker[1] * side, bottom, usable, pieces(poses, t) + np.cumsum(~usable)
