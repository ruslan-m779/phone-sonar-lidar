"""Live detection: the same chain as detection.py, one block of samples at a time.

ios/Sonar/LiveDetector.swift is a line-by-line port. tests/test_live.py checks this file
against the offline functions, and the Swift version against this file.

Steps for every chirp:
  1. matched filter at the range cells
  2. subtract the background (memory 6 chirps), average the power over 4 chirps
  3. front edge: nearest range where 3 cells all exceed 6 times their learned level
  4. alarm: 8 of the last 12 chirps have a front edge
  5. tracker: smooth the distance, reject impossible jumps, remember it during pauses

The direct sound is watched as well. If its level changes, the chirps stopped or somebody
changed the volume. Every echo then changes too, which must not be mistaken for motion.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert

from .signals import WaveformSpec, chirp

LISTENING, LEARNING, CLEAR, MOVING, STILL = "listening", "learning", "clear", "moving", "still"


@dataclass(frozen=True)
class LiveSettings:
    direct_distance: float = 0.10     # speaker to microphone, m
    r_min: float = 0.4
    r_max: float = 5.5
    memory: float = 6.0
    looks: int = 4
    settle: int = 50                  # chirps until the background filter is steady
    learn: int = 75                   # chirps used to learn the normal level
    factor: float = 6.0               # front edge threshold
    edge_cells: int = 3
    edge_min: float = 0.6
    edge_max: float = 5.0
    confirm: int = 8
    confirm_of: int = 12
    direct_change: float = 1.3        # direct sound stronger or weaker by more than this factor
    direct_chirps: int = 12           # for so many chirps: learn again
    # Tracker
    median: int = 7                   # chirps in the running median of the distance
    gate: float = 0.4                 # m, step towards the phone that is always allowed
    max_speed: float = 2.0            # m/s, widens the gate while the person is not seen
    max_gate: float = 1.0             # m
    far_gate: float = 0.3             # the same for steps away from the phone
    far_speed: float = 1.5
    far_max_gate: float = 0.5
    behind: float = 0.8               # share of disturbed cells behind somebody who walks away
    accept_near: int = 12             # chirps until a jump towards the phone is believed
    accept_far: int = 50              # chirps until a jump away from it is believed
    accept_faint: int = 125           # the same if too little is disturbed behind the person
    hold_over: int = 25               # chirps whose median is remembered when the echo is lost
    leave_at: float = 4.5             # m: lost beyond this range means the person has left
    separate_motion: bool = True      # False: "moving" needs an accepted distance (version 8)


# The tracker of version 8, used in the first live walk. Only Python can still replay it.
VERSION_8 = LiveSettings(far_gate=0.4, far_speed=2.0, far_max_gate=1.0, behind=0.0, separate_motion=False)


@dataclass
class LivePulse:
    index: int                        # chirps since the last (re)synchronisation
    state: str
    edge: float                       # m, NaN if nothing moves
    alarm: bool
    distance: float                   # m, NaN if nobody was seen
    ratio: np.ndarray                 # power over the learned level per cell, None while learning


class Tracker:
    """Turns single front edges into a steady distance.

    When a person stops, their echo fades and its nearest part disappears first. The front
    edge then drifts away from the phone, like a person walking away. The difference is behind
    them: somebody who walks disturbs the echoes of nearly the whole room behind them.
    """

    def __init__(self, s: LiveSettings, period: float):
        self.s, self.period = s, period
        self.edges = deque(maxlen=s.median)
        self.accepted = deque(maxlen=s.hold_over)
        self.distance = np.nan
        self.unseen = 0               # chirps since the last accepted estimate
        self.quiet = 0                # chirps since motion was last seen, at any distance
        self.jump = 0                 # chirps in a row with an estimate outside the gate

    def update(self, edge: float, alarm: bool, behind: float = 1.0) -> str:
        """behind: share of the cells from the edge to r_max that exceed the threshold."""
        s = self.s
        self.edges.append(edge)
        self.unseen += 1
        self.quiet += 1
        seen = sorted(e for e in self.edges if np.isfinite(e))
        # At least half of the chirps in the window must have an edge.
        if alarm and 2 * len(seen) > s.median:
            candidate = seen[len(seen) // 2]
            self.quiet = 0
            if np.isnan(self.distance):
                self._accept(candidate)
            else:
                step, unseen = candidate - self.distance, self.unseen * self.period
                if step > 0:
                    believable = behind >= s.behind
                    inside = believable and step <= min(s.far_gate + s.far_speed * unseen, s.far_max_gate)
                    patience = s.accept_far if believable else s.accept_faint
                else:
                    inside = -step <= min(s.gate + s.max_speed * unseen, s.max_gate)
                    patience = s.accept_near
                if inside:
                    self._accept(candidate)
                else:
                    self.jump += 1
                    if self.jump >= patience:
                        self.accepted.clear()     # do not mix two places
                        self._accept(candidate)
        else:
            self.jump = 0
        if np.isnan(self.distance):
            return CLEAR
        quiet = self.quiet if s.separate_motion else self.unseen
        if quiet <= s.confirm_of:
            return MOVING
        if self.distance >= s.leave_at:
            self.distance = np.nan
            self.accepted.clear()
            return CLEAR
        if quiet == s.confirm_of + 1:
            # The last estimates before the echo is lost often come from reflections.
            values = sorted(self.accepted)
            self.distance = values[len(values) // 2]
        return STILL

    def _accept(self, candidate):
        self.accepted.append(candidate)
        self.distance, self.unseen, self.jump = candidate, 0, 0


class LiveDetector:
    SYNC_CHIRPS = 10

    def __init__(self, spec: WaveformSpec, sound_speed=343.0, silence=3.5, s: LiveSettings = LiveSettings()):
        """silence: s after the start of the microphone during which chirps may be missing."""
        self.spec, self.s = spec, s
        reference = chirp(spec)
        self.reference = np.conj(hilbert(reference)) / np.sum(reference**2)
        self.step = int(round(spec.sample_rate / (spec.f1 - spec.f0)))
        per_metre = spec.sample_rate / sound_speed / self.step
        first = int(np.ceil((2 * s.r_min - s.direct_distance) * per_metre))
        last = int(np.floor((2 * s.r_max - s.direct_distance) * per_metre))
        self.cells = np.arange(first, last + 1)
        self.ranges = (self.cells / per_metre + s.direct_distance) / 2
        self.silence = int(silence * spec.sample_rate)
        self.restart(self.silence)

    def restart(self, skip=0):
        """Forget everything, e.g. after lost samples. `skip`: samples before the search starts."""
        self.buffer = np.zeros(0)
        self.search_from = skip
        self.next = None              # buffer index of the next chirp's direct sound
        self.learn_again()

    def restart_keeping_buffer(self):
        rest = self.buffer
        self.restart()
        self.buffer = rest

    def learn_again(self):
        """Learn the room again, keeping the synchronisation."""
        self.index = 0
        self.background = None
        self.recent = deque(maxlen=self.s.looks)
        self.learning = np.zeros((3, len(self.cells)))
        self.level = None
        self.direct_level = 0.0       # mean amplitude of the direct sound while learning
        self.direct_off = 0           # chirps in a row with a changed direct sound
        self.hits = deque(maxlen=self.s.confirm_of)
        self.tracker = Tracker(self.s, self.spec.period)

    def feed(self, samples) -> list:
        self.buffer = np.concatenate([self.buffer, samples])
        if self.next is None and not self._synchronise():
            return []
        out = []
        n, period = len(self.reference), self.spec.period_samples
        last = self.cells[-1] * self.step
        while self.next + last + n <= len(self.buffer):
            x = np.lib.stride_tricks.sliding_window_view(self.buffer[self.next:self.next + last + n], n)
            pulse = self._pulse(x[self.cells * self.step] @ self.reference, abs(x[0] @ self.reference))
            out.append(pulse)
            self.next += period
            if self.direct_off >= self.s.direct_chirps:
                # Search for the chirps again; that also works if they have stopped.
                self.buffer = self.buffer[self.next:]
                self.restart_keeping_buffer()
                return out
        # Keep only what the next chirp needs.
        drop = min(self.next, len(self.buffer))
        self.buffer, self.next = self.buffer[drop:], self.next - drop
        return out

    def _envelope(self, start, count):
        x = np.lib.stride_tricks.sliding_window_view(self.buffer[start:start + count + len(self.reference) - 1],
                                                     len(self.reference))
        return np.abs(x @ self.reference)

    def _synchronise(self) -> bool:
        """Find the direct sound, the loudest arrival, in the average of 10 periods."""
        period, n = self.spec.period_samples, len(self.reference)
        span = self.SYNC_CHIRPS * period
        if len(self.buffer) < self.search_from + span + n:
            return False
        folded = self._envelope(self.search_from, span).reshape(self.SYNC_CHIRPS, period).mean(axis=0)
        peak = int(np.argmax(folded))
        if folded[peak] < 10 * np.median(folded):
            self.search_from += span  # no chirps heard yet
            return False
        # Go back to the first chirp that is really there.
        start = self.search_from + peak
        while start >= period and self._envelope(start - period, 1)[0] > 0.5 * folded[peak]:
            start -= period
        self.next = start
        return True

    def _pulse(self, y, direct) -> LivePulse:
        s, k = self.s, self.index
        self.index += 1
        if self.background is None:
            self.background = y.copy()
        change = y - self.background
        self.background = self.background + change / s.memory
        self.recent.append(np.abs(change) ** 2)
        power = np.mean(self.recent, axis=0)

        if k < s.settle + s.learn:
            if k >= s.settle:
                self.learning[3 * (k - s.settle) // s.learn] += power
                self.direct_level += direct / s.learn
                if k == s.settle + s.learn - 1:
                    self._finish_learning()
            return LivePulse(k, LEARNING, np.nan, False, np.nan, None)

        ratio = power / self.level
        steady = 1 / s.direct_change < direct / self.direct_level < s.direct_change
        self.direct_off = 0 if steady else self.direct_off + 1
        edge = self._front_edge(ratio) if steady else np.nan
        self.hits.append(np.isfinite(edge))
        alarm = sum(self.hits) >= s.confirm
        behind = float(np.mean(ratio[self.ranges >= edge] > s.factor)) if np.isfinite(edge) else 0.0
        state = self.tracker.update(edge, alarm, behind)
        return LivePulse(k, state, edge, alarm, self.tracker.distance, ratio)

    def _finish_learning(self):
        """Accept the learned level, or start again if something moved meanwhile."""
        thirds = self.learning
        spread = thirds.max(axis=0) / thirds.min(axis=0)
        if np.isfinite(self._front_edge(spread)):
            self.learn_again()
        else:
            self.level = thirds.sum(axis=0) / self.s.learn

    def _front_edge(self, ratio) -> float:
        s, run = self.s, 0
        for i, value in enumerate(ratio):
            run = run + 1 if value > s.factor else 0
            first = i - s.edge_cells + 1
            if run >= s.edge_cells and s.edge_min <= self.ranges[first] <= s.edge_max:
                return float(self.ranges[first])
        return np.nan
