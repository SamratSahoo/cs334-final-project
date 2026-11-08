"""Turn the wand's motion into the things a musician reads from a conductor.

Beat detection uses the ictus: the instant the baton stops falling and rebounds.
Every beat of a conducting pattern has this low point, including the sideways
beats 2 and 3 of a 4/4, so one rule covers all of them.

Roll is deliberately absent. Rotation about the line through two markers leaves
both markers where they are, so wand twist cannot be recovered from this data.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median

import numpy as np

from ..mocap.wand import WandPose

UP = np.array((0.0, 1.0, 0.0))


class OneEuroFilter:
    """Low-pass whose cutoff rises with speed: still when still, fast when fast.

    A fixed filter must trade jitter against lag. Lag here would delay every
    beat, while jitter would fire false ones.
    """

    def __init__(self, min_cutoff: float = 2.5, beta: float = 0.6, d_cutoff: float = 12.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.value: np.ndarray | None = None
        self.derivative: np.ndarray | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.value = None
        self.derivative = None

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        if self.value is None or self.derivative is None or dt <= 0:
            self.value = x.copy()
            self.derivative = np.zeros_like(x)
            return self.value
        raw_derivative = (x - self.value) / dt
        d_alpha = self._alpha(self.d_cutoff, dt)
        self.derivative = d_alpha * raw_derivative + (1 - d_alpha) * self.derivative
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.derivative))
        alpha = self._alpha(cutoff, dt)
        self.value = alpha * x + (1 - alpha) * self.value
        return self.value


@dataclass(slots=True)
class Beat:
    t: float
    depth: float  # How far the baton fell into this beat, in metres.
    number: int  # Position in the bar, 1-based.


@dataclass
class BeatDetector:
    meter: int = 4
    min_depth: float = 0.035
    min_interval: float = 0.26  # 230 BPM.
    max_interval: float = 2.2  # 27 BPM; longer gaps start a new phrase.
    _top: float | None = None
    _bottom: float = 0.0
    _armed: bool = False
    _last_beat: float | None = None
    _intervals: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    _depths: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    _number: int = 0

    def reset(self) -> None:
        self._top = None
        self._armed = False
        self._last_beat = None
        self._intervals.clear()
        self._depths.clear()
        self._number = 0

    def _next_number(self, depth: float) -> int:
        # Conductors make beat 1 the biggest, so a clearly deeper beat re-syncs
        # the count if the pattern was picked up mid-bar.
        recent = list(self._depths)
        if len(recent) >= 3 and depth > 1.35 * median(recent):
            self._number = 1
        else:
            self._number = self._number % self.meter + 1
        self._depths.append(depth)
        return self._number

    def update(self, t: float, y: float, vy: float) -> Beat | None:
        if self._top is None or y > self._top:
            self._top = y
            self._bottom = y
            self._armed = False
        self._bottom = min(self._bottom, y)

        if not self._armed and self._top - y >= self.min_depth and vy < 0:
            self._armed = True

        if not self._armed or vy < 0:
            return None
        if self._last_beat is not None and t - self._last_beat < self.min_interval:
            return None

        depth = self._top - self._bottom
        if self._last_beat is not None:
            interval = t - self._last_beat
            if interval <= self.max_interval:
                self._intervals.append(interval)
            else:
                self._intervals.clear()
                self._number = 0
        self._last_beat = t
        self._top = y
        self._bottom = y
        self._armed = False
        return Beat(t, depth, self._next_number(depth))

    @property
    def bpm(self) -> float | None:
        if len(self._intervals) < 2:
            return None
        return 60.0 / median(self._intervals)

    @property
    def confidence(self) -> float:
        if len(self._intervals) < 2:
            return 0.0
        mid = median(self._intervals)
        spread = median(abs(i - mid) for i in self._intervals)
        return max(0.0, min(1.0, 1.0 - 6.0 * spread / mid))

    @property
    def last_beat(self) -> float | None:
        return self._last_beat


class FlourishDetector:
    """Fires on a deliberate burst of fast up-down shakes, as a trigger.

    It counts sharp vertical direction reversals that each follow a *fast* swing.
    Normal conducting, even brisk, stays below the speed bar, so it does not fire
    by accident; a quick "shake the wand" does. A cooldown stops it repeating.
    """

    MIN_REVERSALS = 5  # ~3 up-down shakes.
    WINDOW = 1.5  # Seconds; the shakes must be bunched together.
    MIN_PEAK_SPEED = 3.0  # m/s vertical — faster than conducting ever is.
    COOLDOWN = 6.0  # Seconds before it can fire again.

    def __init__(self) -> None:
        self._reversals: deque[float] = deque(maxlen=16)
        self._last_sign = 0
        self._peak = 0.0
        self._last_fire = -1e9

    def reset(self) -> None:
        self._reversals.clear()
        self._last_sign = 0
        self._peak = 0.0

    def update(self, t: float, vertical_speed: float) -> bool:
        self._peak = max(self._peak, abs(vertical_speed))
        sign = 1 if vertical_speed > 0.1 else (-1 if vertical_speed < -0.1 else 0)
        if sign != 0 and self._last_sign != 0 and sign != self._last_sign:
            # A direction change; count it only if the swing into it was fast.
            if self._peak >= self.MIN_PEAK_SPEED:
                self._reversals.append(t)
            self._peak = 0.0
        if sign != 0:
            self._last_sign = sign
        while self._reversals and t - self._reversals[0] > self.WINDOW:
            self._reversals.popleft()
        if len(self._reversals) >= self.MIN_REVERSALS and t - self._last_fire > self.COOLDOWN:
            self._last_fire = t
            self._reversals.clear()
            self._peak = 0.0
            return True
        return False


class StabDetector:
    """Notices a fierce stab: the wand thrust through the air along its own
    length, like a spear, fast, far, straight and level.

    Measured on session 20261108-014526, where the conductor stabbed again
    and again: each thrust carried the tip 0.8-1.1 m horizontally, as straight
    as a ruler (0.92-1.0), lined up with the wand itself (0.9-1.0), rising or
    falling under 11 cm, peaking at 2.2-3.5 m/s. Across six other sessions of
    conducting, circling, shaking and flips, nothing passed even looser bars
    than these. Conducting moves the wand across itself, not along it, and up
    and down more than out.

    `update` returns True once, as a stab ends. The pull back that follows
    looks just like a stab the other way, so after one fires the next must
    wait COOLDOWN seconds.
    """

    WINDOW = 1.5  # Seconds of path kept: longer than any one thrust.
    SPEED_SPAN = 0.04  # Seconds over which the speed is measured.
    PEAK = 2.0  # m/s the tip must reach: a fierce stab, not a reach.
    PEAK_GLITCH = 8.0  # Faster than this is the tracker jumping, not a hand.
    EDGE = 0.3  # A thrust starts and ends where it is below this share of its peak...
    TURN = 0.5  # ...or heading more than 60 degrees off its line.
    MIN_REACH = 0.5  # Metres it must carry the tip horizontally...
    MIN_STRAIGHT = 0.9  # ...this straight (distance over path)...
    MIN_ALONG = 0.85  # ...this closely along the wand's own length...
    MAX_RISE = 0.3  # ...rising or falling at most this share of the reach...
    # ...and quickly. Stabs took 0.37-0.66 s; moving the wand back the same way
    # took 0.75-0.84 s, peaking at 1.7-1.95 m/s, which this and PEAK both keep
    # out. (So does a brisk push to steer Gita, as it should.)
    DURATION = (0.15, 0.7)  # Seconds.
    COOLDOWN = 1.5

    def __init__(self) -> None:
        self._path: deque[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = deque()  # t, tip, butt, velocity
        self._done_until = -1e9  # Thrusts peaking before this have been judged.
        self._last = -1e9

    def reset(self) -> None:
        self._path.clear()
        self._done_until = -1e9

    def update(self, t: float, tip: np.ndarray, butt: np.ndarray) -> bool:
        path = self._path
        velocity = np.zeros(2)
        for when, before, _, _ in reversed(path):
            if t - when >= self.SPEED_SPAN:
                velocity = (tip - before)[[0, 2]] / (t - when)
                break
        path.append((t, tip.copy(), butt.copy(), velocity))
        while path and t - path[0][0] > self.WINDOW:
            path.popleft()
        # Judge a thrust once it is over: the fastest moment not yet judged,
        # once the tip has slowed well below it or turned away from its line.
        # (Pulled straight back, the tip never slowed enough, and the stab and
        # its pull back ran together into one crooked move.)
        speeds = [float(np.hypot(*p[3])) for p in path]
        fresh = [i for i in range(len(path)) if path[i][0] > self._done_until]
        if not fresh:
            return False
        # (Among moments not yet judged: a tracker glitch, judged and thrown
        # out, once stayed the fastest thing in view and hid a real stab.)
        peak_at = max(fresh, key=speeds.__getitem__)
        peak = speeds[peak_at]
        if peak < self.PEAK:
            return False
        line = path[peak_at][3] / peak

        def on_line(i: int) -> bool:
            return speeds[i] >= self.EDGE * peak and float(path[i][3] @ line) >= self.TURN * speeds[i]

        if on_line(len(path) - 1):
            return False  # Still going.
        self._done_until = path[peak_at][0]
        start = next((i for i in range(peak_at, -1, -1) if not on_line(i)), None)
        if start is None or peak > self.PEAK_GLITCH or t - self._last < self.COOLDOWN:
            return False  # Began before the window, or a glitch, or the pull back.
        seg = np.array([p[1] for p in list(path)[start:]])
        moved = seg[-1] - seg[0]
        reach = float(np.hypot(moved[0], moved[2]))
        travel = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
        axis = path[peak_at][1] - path[peak_at][2]
        along = abs(float(moved @ axis)) / max(float(np.linalg.norm(moved) * np.linalg.norm(axis)), 1e-9)
        took = t - path[start][0]
        if (reach >= self.MIN_REACH and travel > 0 and np.linalg.norm(moved) / travel >= self.MIN_STRAIGHT
                and along >= self.MIN_ALONG and abs(moved[1]) <= self.MAX_RISE * reach
                and self.DURATION[0] <= took <= self.DURATION[1]):
            self._last = t
            return True
        return False


class CircleDetector:
    """Notices the wand tracing circles: round loops, one after another, all
    the same way round.

    A conducting pattern loops too, but it turns back on itself every beat, so
    its angle around its own centre keeps reversing; a circle keeps winding
    the same way. Over the last WINDOW seconds the tip's path is laid flat on
    its own best plane, whichever way that faces, and must wind round at
    least MIN_TURNS times, keep a steady radius, and be about as wide as tall.

    `circling` holds while that stays true (and RELEASE seconds after), for
    anything that lasts as long as the gesture. `started` fires as it begins
    (at most every COOLDOWN seconds) and again every REPEAT seconds while it
    goes on, for anything that should happen now and then while it lasts.
    """

    WINDOW = 1.6  # Seconds of path looked at.
    MIN_TURNS = 1.25  # Full turns in that window: at least ~0.8 a second.
    # Measured on the Kitchen sessions: real circles turned one way all the
    # time with their radius steady to 10%; conducting, real or simulated,
    # turned one way at most 82% of the time (or lay flat), and its radius
    # varied by 43% or more. These sit between, with room both sides.
    MIN_ONE_WAY = 0.92  # Share of the path's steps turning the same way.
    MIN_ROUND = 0.45  # Narrowest-to-widest spread: a flat line is not a circle.
    RADIUS = (0.06, 0.6)  # Metres.
    MAX_WOBBLE = 0.35  # Spread of the radius, as a share of it.
    RELEASE = 0.6
    COOLDOWN = 4.0
    REPEAT = 4.0  # Circling on and on fires again this often (one burst did 9 s).
    EVERY = 1 / 30  # Seconds between checks; the path changes slowly.

    def __init__(self) -> None:
        self._path: deque[tuple[float, np.ndarray]] = deque()
        self._checked = -1e9
        self._last_seen = -1e9
        self._last_start = -1e9
        self.circling = False
        self.turns = 0.0  # Turns in the window at the last check, signed.

    def reset(self) -> None:
        self._path.clear()
        self.circling = False
        self.turns = 0.0

    def update(self, t: float, tip: np.ndarray) -> bool:
        path = self._path
        path.append((t, tip.copy()))
        while path and t - path[0][0] > self.WINDOW:
            path.popleft()
        started = False
        if t - self._checked >= self.EVERY:
            self._checked = t
            if self._is_circle():
                if (not self.circling and t - self._last_start > self.COOLDOWN) or (
                        self.circling and t - self._last_start > self.REPEAT):
                    self._last_start = t
                    started = True
                self.circling = True
                self._last_seen = t
        if self.circling and t - self._last_seen > self.RELEASE:
            self.circling = False
        return started

    def _is_circle(self) -> bool:
        if len(self._path) < 20 or self._path[-1][0] - self._path[0][0] < 0.8 * self.WINDOW:
            self.turns = 0.0
            return False
        points = np.array([p for _, p in self._path])
        centred = points - points.mean(axis=0)
        # The plane it is drawn in: the two directions it spreads most along.
        values, vectors = np.linalg.eigh(centred.T @ centred / len(centred))
        wide, tall = math.sqrt(max(values[2], 0.0)), math.sqrt(max(values[1], 0.0))
        if wide <= 0 or tall / wide < self.MIN_ROUND:
            self.turns = 0.0
            return False
        flat = centred @ vectors[:, [2, 1]]
        radius = np.hypot(flat[:, 0], flat[:, 1])
        mean = float(radius.mean())
        if not (self.RADIUS[0] <= mean <= self.RADIUS[1]) or float(radius.std()) > self.MAX_WOBBLE * mean:
            self.turns = 0.0
            return False
        steps = np.diff(np.unwrap(np.arctan2(flat[:, 1], flat[:, 0])))
        self.turns = float(steps.sum() / (2 * math.pi))
        moving = steps[np.abs(steps) > 1e-4]
        one_way = float(max(np.mean(moving > 0), np.mean(moving < 0))) if len(moving) else 0.0
        return abs(self.turns) >= self.MIN_TURNS and one_way >= self.MIN_ONE_WAY


@dataclass(slots=True)
class Calibration:
    """Where the conductor stands and which way they face."""

    origin: np.ndarray = field(default_factory=lambda: np.array((0.0, 1.3, 0.0)))
    forward: np.ndarray = field(default_factory=lambda: np.array((0.0, 0.0, 1.0)))

    @property
    def right(self) -> np.ndarray:
        return np.cross(self.forward, UP)

    def from_wand(self, pose: WandPose) -> None:
        """Take the current wand pose as the neutral position and facing."""
        pointing = pose.tip - pose.butt
        horizontal = pointing - UP * float(pointing @ UP)
        norm = float(np.linalg.norm(horizontal))
        if norm > 1e-3:
            self.forward = horizontal / norm
        self.origin = pose.tip.copy()


@dataclass(slots=True)
class WandFeatures:
    t: float
    tracked: bool = False
    visible: int = 0
    tip: tuple[float, float, float] = (0.0, 0.0, 0.0)
    butt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    speed: float = 0.0
    lateral: float = 0.0  # -1 far left .. +1 far right.
    height: float = 0.0  # -1 low .. +1 high.
    reach: float = 0.0  # -1 pulled in .. +1 pushed out.
    azimuth: float = 0.0  # Wand heading, radians, 0 = straight ahead.
    elevation: float = 0.0
    gesture_size: float = 0.0  # Metres of drop per beat.
    energy: float = 0.0  # 0..1 how vigorously the wand is moving.
    intensity: float = 0.0  # 0..1 overall: vigour and stroke size combined.
    smoothness: float = 1.0  # 0 = sharp, angular strokes .. 1 = flowing.
    bpm: float | None = None
    confidence: float = 0.0
    beat: Beat | None = None
    flourish: bool = False  # Fired by a deliberate burst of fast up-down shakes.
    circling: bool = False  # The wand is tracing circles, for as long as it does.
    circle: bool = False  # Fired once as circling begins (at most every 8 s).
    stab: bool = False  # Fired once by a fierce stab of the wand along its length.


def _ease(current: float, target: float, dt: float, tau: float) -> float:
    return current + (target - current) * (1.0 - math.exp(-dt / tau))


class GestureAnalyzer:
    """Stateful per-frame analysis. Feed it every wand pose in time order."""

    # Half-widths of the conducting space, in metres.
    LATERAL_RANGE = 0.55
    HEIGHT_RANGE = 0.45
    REACH_RANGE = 0.45

    # Peak-to-mean speed. A sine stroke is pi/2, or about 1.6.
    CREST_LEGATO = 1.7
    CREST_STACCATO = 3.5
    ARTICULATION_WINDOW = 0.6  # Seconds; spans a beat at conducting tempos.

    def __init__(self, meter: int = 4) -> None:
        self.calibration = Calibration()
        self.detector = BeatDetector(meter=meter)
        self.flourish_detector = FlourishDetector()
        self.circle_detector = CircleDetector()
        self.stab_detector = StabDetector()
        self.tip_filter = OneEuroFilter()
        self.butt_filter = OneEuroFilter()
        self._t: float | None = None
        self._previous_tip: np.ndarray | None = None
        self._velocity = np.zeros(3)
        self._gesture_size = 0.0
        self._energy = 0.0
        self._smoothness = 1.0
        self._peak_speed = 0.0
        self._mean_speed = 0.0

    def set_meter(self, meter: int) -> None:
        self.detector.meter = meter

    def reset(self) -> None:
        self.detector.reset()
        self.flourish_detector.reset()
        self.circle_detector.reset()
        self.stab_detector.reset()
        self.tip_filter.reset()
        self.butt_filter.reset()
        self._t = None
        self._previous_tip = None
        self._velocity = np.zeros(3)
        self._gesture_size = 0.0
        self._energy = 0.0

    def lost(self, t: float) -> WandFeatures:
        self.reset()
        return WandFeatures(t=t)

    def update(self, pose: WandPose) -> WandFeatures:
        dt = 0.0 if self._t is None else pose.t - self._t
        self._t = pose.t
        if dt < 0:
            self.reset()
            dt = 0.0

        tip = self.tip_filter(pose.tip, dt)
        butt = self.butt_filter(pose.butt, dt)

        beat = None
        flourish = False
        circle = self.circle_detector.update(pose.t, tip)
        stab = self.stab_detector.update(pose.t, tip, butt)
        if self._previous_tip is not None and dt > 0:
            velocity = (tip - self._previous_tip) / dt
            self._velocity = velocity
            beat = self.detector.update(pose.t, float(tip[1]), float(velocity[1]))
            flourish = self.flourish_detector.update(pose.t, float(velocity[1]))

            speed = float(np.linalg.norm(velocity))
            self._energy = _ease(self._energy, min(1.0, speed / 2.2), dt, 0.25)
            self._mean_speed = _ease(self._mean_speed, speed, dt, self.ARTICULATION_WINDOW)
            self._peak_speed = max(speed, self._peak_speed * math.exp(-dt / self.ARTICULATION_WINDOW))
            # Flowing motion keeps moving; a staccato stroke darts and then
            # rests. So the peak-to-mean ratio of speed tells them apart, and
            # unlike acceleration it is not dominated by marker noise. Below a
            # crawl the ratio means nothing, so the last reading stands.
            if self._mean_speed > 0.05:
                crest = self._peak_speed / self._mean_speed
                span = self.CREST_STACCATO - self.CREST_LEGATO
                target = max(0.0, min(1.0, (self.CREST_STACCATO - crest) / span))
                self._smoothness = _ease(self._smoothness, target, dt, 0.6)
        self._previous_tip = tip.copy()

        if beat:
            weight = 0.35 if self._gesture_size else 1.0
            self._gesture_size += weight * (beat.depth - self._gesture_size)

        calibration = self.calibration
        offset = tip - calibration.origin
        pointing = tip - butt
        length = max(float(np.linalg.norm(pointing)), 1e-6)
        along = float(pointing @ calibration.forward)
        across = float(pointing @ calibration.right)

        return WandFeatures(
            t=pose.t,
            tracked=True,
            visible=pose.visible,
            tip=(float(tip[0]), float(tip[1]), float(tip[2])),
            butt=(float(butt[0]), float(butt[1]), float(butt[2])),
            speed=float(np.linalg.norm(self._velocity)),
            lateral=_clip(float(offset @ calibration.right) / self.LATERAL_RANGE),
            height=_clip(float(offset @ UP) / self.HEIGHT_RANGE),
            reach=_clip(float(offset @ calibration.forward) / self.REACH_RANGE),
            azimuth=math.atan2(across, along),
            elevation=math.asin(_clip(float(pointing @ UP) / length)),
            gesture_size=self._gesture_size,
            energy=self._energy,
            # Overall expressivity: how vigorous (energy) and how big the strokes
            # are. One dial the robots and the sound scale against.
            intensity=min(1.0, 0.6 * self._energy + 0.4 * min(1.0, self._gesture_size / 0.3)),
            smoothness=self._smoothness,
            bpm=self.detector.bpm,
            confidence=self.detector.confidence,
            beat=beat,
            flourish=flourish,
            circling=self.circle_detector.circling,
            circle=circle,
            stab=stab,
        )


def _clip(value: float) -> float:
    return max(-1.0, min(1.0, value))
