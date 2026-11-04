"""Mocap-guided drone choreography: the conductor's tempo becomes a formation.

    tempo -> pattern (carousel / weave / helix) -> targets -> keep-outs -> pilots

Each drone's place is read from motion capture every frame, and a pilot steers
it toward its target in the formation. Three things make that safe:

1. Heading is measured, not assumed. Position control is only as good as the
   drone's heading: a wrong one sends it the wrong way, which closing the loop
   only makes worse. So once airborne each drone makes a short test nudge
   forward, sideways and up, one drone at a time, and the mocap says which way
   it really went. That also confirms each stick's sign on this hardware.
2. Targets are kept apart before anyone flies to them: out of Gita's and the
   conductor's circles, inside the fence, and at least TARGET_SPACING apart.
3. A safety layer works on where the drones actually are. Drones closer than
   D_SAFE are pushed apart, sideways and vertically (vertical needs no heading,
   so it works even if a heading estimate has gone stale), and the same for
   Gita's and the conductor's keep-outs. Anything that goes wrong in a way that
   cannot be steered out of (lost tracking, out of the fence, too close, or a
   drone that will not reach its target) lands that drone.

Room frame throughout: Y up, horizontal plane x-z, as the rest of the dashboard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from ..conductor.gesture import WandFeatures
from ..conductor.score import Music

# Spacing.
D_SAFE = 0.55  # Drones closer than this, centre to centre, are pushed apart.
D_CRIT = 0.30  # Closer than this for long: the lower one lands.
CRIT_SECONDS = 0.4
TARGET_SPACING = 0.7  # Targets are kept at least this far apart sideways...
# ...unless they are this far apart in height, so drones can cross over one
# another, one high and one low. Never closer than D_SAFE in 3D either way.
VERTICAL_PASS = 0.5
GITA_RADIUS = 0.8  # Horizontal keep-out around Gita...
GITA_CLEARANCE = 0.7  # ...for drones lower than this above Gita's top.
CONDUCTOR_RADIUS = 1.0  # Horizontal keep-out around the wand.
# The air above a parked drone stays clear, so it can always take off straight
# up into the dance without meeting anyone.
COLUMN_RADIUS = 0.5
HOME_REACHED = 0.15  # A drone sent home lands once this close over its spot.

# Where they may be.
HOME_ALTITUDE = 1.0
TARGET_ALTITUDE = (0.6, 1.6)
# The drones ride at the wand tip's height, one to one: tip at 1.2 m, drones
# at 1.2 m. Kept inside TARGET_ALTITUDE, whatever the wand does.
HEIGHT_SMOOTHING = 0.25  # Seconds: follow the gesture's motion, not its jitter.
VERTICAL_SPEED = 0.7  # m/s the target height may move, up or down.
FENCE_MARGIN = 1.5  # Horizontal, around where the drones took off.
FENCE_ALTITUDE = (0.0, 1.9)
FENCE_OVERSHOOT = 0.3  # Beyond the fence by this much: land.

# Steering. Sticks command velocity in the drone's Position mode, so these are
# stick-fraction per metre of error, and per metre per second of speed.
KP = 1.2
KD = 0.6
KZ = 1.5
KDZ = 0.5
AVOID_GAIN = 2.0
MAX_HORIZONTAL = 1.0
# Targets never move faster than a drone at a low power limit can follow. A
# drone falling behind a fast target cuts corners, and cut corners cross.
# How fast the patterns move, m/s. Measured per drone in the heading test and
# set at a share of the slowest drone's top speed, so the dance is as lively as
# the drones can follow at the power limit in force; this until it is known.
DEFAULT_SPEED = 0.25
SPEED_SHARE = 0.6
SPEED_RANGE = (0.15, 0.6)
TARGET_SPEED = DEFAULT_SPEED  # Kept for older callers; Formation.speed is live.
TARGET_JUMP_SPEED = 0.35  # m/s, a backstop for sudden jumps such as keep-outs.
ORBIT_RADIUS = 0.6
# How far beyond an obstacle's edge a drone starts sliding round it. Kept
# small for other drones: a wide margin made each drone on the ring treat the
# one ahead as in its way, and the whole ring stalled like a jammed train.
SLIDE_MARGIN_DRONE = 0.1
SLIDE_MARGIN_FIXED = 0.25
# Avoidance this strong (stick fraction) fully overrides chasing the target.
AVOID_OVERRIDE = 0.5

# Watchdogs.
LOST_HOVER = 0.4  # No mocap for this long: hold still.
LOST_LAND = 2.5  # And for this long: land.
DIVERGE_DISTANCE = 0.7
DIVERGE_SECONDS = 2.5

# The heading test.
ID_STICK = 0.6
# The test pauses only for something clearly inside a drone's space, and
# resumes only once there is real room, so hovering on an edge cannot flicker.
ID_PAUSE_STRENGTH = 0.15
ID_RESUME_STRENGTH = 0.02
ID_CONDUCTOR_RADIUS = 0.6  # The conductor only pauses the test this close.
ID_PAUSE_LIMIT = 12.0  # Seconds without room before giving up and landing.
ID_ROOM_CLIMB = 0.6  # Stick to climb clear of Gita when the test needs room.
ID_MIN_MOVE = 0.04
ID_STEPS = (
    ("settle", 0.8),
    ("pitch", 0.6),
    ("settle", 0.8),
    ("roll", 0.6),
    ("settle", 0.8),
    ("throttle", 0.5),
    ("settle", 0.6),
)
# Drones this far apart take their heading tests at the same time: a nudge
# moves a drone about 15 cm, so two nudging at once cannot meet.
PARALLEL_ID_SPACING = 0.75

# Patterns.
SLOW_BPM = 85.0
FAST_BPM = 125.0
HYSTERESIS = 5.0
BLEND_SECONDS = 2.5
POP_HEIGHT = 0.3
POP_SECONDS = 1.2
POP_STAGGER = 0.25

PATTERNS = ("hover", "carousel", "weave", "helix")


@dataclass(slots=True)
class Sticks4:
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    throttle: float = 0.0


def _horizontal(v: np.ndarray) -> np.ndarray:
    return np.array((v[0], 0.0, v[2]))


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else fallback


def forward_of(heading: float) -> np.ndarray:
    """+pitch direction for a heading, as SimulatedDrone defines it."""
    return np.array((math.sin(heading), 0.0, math.cos(heading)))


def right_of(heading: float) -> np.ndarray:
    return np.array((-math.cos(heading), 0.0, math.sin(heading)))


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def beat_count(music: Music, now: float) -> float:
    if music.last_beat is None:
        return 0.0
    return music.beats_heard + min(1.0, (now - music.last_beat) * music.bpm / 60.0)


@dataclass
class Layout:
    """The formation's frame, from where the drones took off."""

    centre: np.ndarray
    along: np.ndarray  # Along the row of drones.
    across: np.ndarray
    slots: list[np.ndarray]  # Horizontal offsets from the centre, per drone.
    ring: list[float]  # Each drone's starting angle on the orbit.

    @classmethod
    def from_homes(cls, homes: list[np.ndarray]) -> "Layout":
        flat = [_horizontal(h) for h in homes]
        centre = np.mean(flat, axis=0)
        along = np.array((1.0, 0.0, 0.0))
        if len(flat) > 1:
            # The row's own direction: the main axis of where they stand.
            spread = np.array([(f - centre)[[0, 2]] for f in flat])
            axis = np.linalg.svd(spread, full_matrices=False)[2][0]
            along = _unit(np.array((axis[0], 0.0, axis[1])), along)
        across = np.array((-along[2], 0.0, along[0]))
        slots = [f - centre for f in flat]
        if len(slots) > 1:
            closest = min(
                float(np.linalg.norm(a - b)) for i, a in enumerate(slots) for b in slots[i + 1:]
            )
            if closest < TARGET_SPACING:
                scale = TARGET_SPACING / max(closest, 1e-3)
                slots = [s * scale for s in slots]
        # Each drone joins the ring on its own side of the centre, in order
        # around it, so moving from the row to the ring crosses no paths.
        n = len(slots)
        angles = [math.atan2(float(np.dot(s, across)), float(np.dot(s, along))) for s in slots]
        order = sorted(range(n), key=lambda i: angles[i])
        ring = [0.0] * n
        for k, i in enumerate(order):
            ring[i] = angles[order[0]] + k * 2 * math.pi / max(n, 1)
        return cls(centre, along, across, slots, ring)


def orbit_radius(n: int) -> float:
    if n >= 2:
        return max(ORBIT_RADIUS, TARGET_SPACING / (2 * math.sin(math.pi / n)))
    return 0.4


def weave_size(layout: Layout) -> tuple[float, float]:
    """(half-length along the row, half-width across) of the figure-eight."""
    spread = max((float(np.linalg.norm(s)) for s in layout.slots), default=0.0)
    return max(0.9, spread + 0.3), 0.4


def pattern_scale(name: str, layout: Layout) -> float:
    """How far a point on the pattern moves per radian of phase, at most, so
    the phase can be turned no faster than the drones can follow."""
    n = len(layout.slots)
    if name == "carousel":
        return orbit_radius(n)
    if name == "weave":
        along, across = weave_size(layout)
        return math.hypot(along, 2 * across, 0.3)
    if name == "helix":
        return math.hypot(orbit_radius(n) * 1.15, 0.6)
    return 1.0


def pattern_rate(name: str, music: Music, wand: WandFeatures) -> float:
    """Radians of phase per second the tempo asks for, before any speed cap."""
    beats_per_second = music.bpm / 60.0
    intensity = wand.intensity if wand.tracked else 0.0
    turn = {"carousel": 16, "weave": 8, "helix": 8}.get(name)
    if turn is None:
        return 0.0
    return 2 * math.pi * beats_per_second / turn * (1.0 + 0.5 * intensity)


def orbit_centre(layout: Layout, gita: tuple[np.ndarray, float] | None, radius: float | None = None) -> np.ndarray:
    """The pattern's centre, moved clear of Gita rather than bending the shape round it."""
    centre = layout.centre
    if gita is None:
        return centre
    need = (orbit_radius(len(layout.slots)) if radius is None else radius) + GITA_RADIUS + 0.1
    gap = _horizontal(centre - gita[0])
    if float(np.linalg.norm(gap)) < need:
        centre = _horizontal(gita[0]) + _unit(gap, layout.across) * need
    return centre


def pattern_targets(
    name: str,
    layout: Layout,
    music: Music,
    wand: WandFeatures,
    now: float,
    phase: float = 0.0,
    gita: tuple[np.ndarray, float] | None = None,
    ride: float | None = None,
) -> list[np.ndarray]:
    """Where each drone should be, for a pattern at a phase. ``ride`` is the
    height to fly at, metres: the wand tip's own height if not given.

    carousel (slow)   the drones circle round their middle, evenly spaced,
                      rising and falling gently in turn
    weave (medium)    they chase each other round a figure-eight laid along
                      the row; where the eight crosses itself, one passes high
                      and the other low, so they overlap without meeting
    helix (fast)      a quicker ring that pulses on the beat, the drones
                      climbing and dropping past each other as they go
    """
    n = len(layout.slots)
    up = np.array((0.0, 1.0, 0.0))
    if ride is None:
        ride = float(wand.tip[1]) if wand.tracked else HOME_ALTITUDE
    # Every drone rides at the wand tip's height; the patterns' own rises and
    # dips sit on top, so the gaps between them are kept.
    base = max(0.2, min(1.8, ride))  # The band itself is kept by the fleet.
    beats = beat_count(music, now)
    out = []
    for i, slot in enumerate(layout.slots):
        place = layout.centre + slot
        height = base
        if name == "carousel":
            radius = orbit_radius(n)
            angle = phase + layout.ring[i]
            centre = orbit_centre(layout, gita, radius)
            place = centre + radius * (math.cos(angle) * layout.along + math.sin(angle) * layout.across)
            height += 0.15 * math.sin(2 * phase + 2 * math.pi * i / max(n, 1))
        elif name == "weave":
            along, across = weave_size(layout)
            angle = phase + 2 * math.pi * i / max(n, 1)
            centre = orbit_centre(layout, gita, along)
            place = centre + along * math.sin(angle) * layout.along + across * math.sin(2 * angle) * layout.across
            # The eight crosses itself where sin(angle) is zero: at angle 0 a
            # drone is high, at pi low, so two passing there are well apart.
            height += 0.3 * math.cos(angle)
        elif name == "helix":
            radius = orbit_radius(n) * (1.0 + 0.12 * math.sin(math.pi * beats))
            angle = phase + layout.ring[i]
            centre = orbit_centre(layout, gita, radius)
            place = centre + radius * (math.cos(angle) * layout.along + math.sin(angle) * layout.across)
            height += 0.15 + 0.3 * math.sin(2 * angle)
        out.append(_horizontal(place) + height * up)
    return out


def keep_targets_safe(
    targets: list[np.ndarray],
    fence: tuple[np.ndarray, np.ndarray] | None,
    gita: tuple[np.ndarray, float] | None,
    conductor: np.ndarray | None,
    columns: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Move targets out of every keep-out and apart from each other."""
    low, high = TARGET_ALTITUDE
    result = [t.copy() for t in targets]
    for _ in range(8):
        for t in result:
            t[1] = max(low, min(high, t[1]))
            if fence is not None:
                lo, hi = fence
                t[0] = max(lo[0], min(hi[0], t[0]))
                t[2] = max(lo[2], min(hi[2], t[2]))
            if gita is not None:
                centre, top = gita
                gap = _horizontal(t - centre)
                if np.linalg.norm(gap) < GITA_RADIUS and t[1] < top + GITA_CLEARANCE:
                    t[:] = _horizontal(centre) + _unit(gap, np.array((1.0, 0.0, 0.0))) * GITA_RADIUS + np.array((0.0, t[1], 0.0))
            if conductor is not None:
                gap = _horizontal(t - conductor)
                if np.linalg.norm(gap) < CONDUCTOR_RADIUS:
                    t[:] = _horizontal(conductor) + _unit(gap, np.array((1.0, 0.0, 0.0))) * CONDUCTOR_RADIUS + np.array((0.0, t[1], 0.0))
            for column in columns or ():
                gap = _horizontal(t - column)
                if np.linalg.norm(gap) < COLUMN_RADIUS:
                    t[:] = _horizontal(column) + _unit(gap, np.array((0.0, 0.0, 1.0))) * COLUMN_RADIUS + np.array((0.0, t[1], 0.0))
        for i in range(len(result)):
            for j in range(i + 1, len(result)):
                gap = _horizontal(result[i] - result[j])
                d = float(np.linalg.norm(gap))
                # One well above the other may pass over; otherwise keep apart.
                if d < TARGET_SPACING and abs(float(result[i][1] - result[j][1])) < VERTICAL_PASS:
                    push = _unit(gap, np.array((1.0, 0.0, 0.0)) if i < j else np.array((-1.0, 0.0, 0.0)))
                    move = (TARGET_SPACING - d) / 2 * push
                    result[i] += move
                    result[j] -= move
    return result


@dataclass
class Fix:
    """Where a drone is, as far as anyone knows."""

    pos: np.ndarray | None
    vel: np.ndarray
    age: float  # Seconds since it was last seen.
    yaw: float | None = None  # Turn about the vertical, radians, where known.


@dataclass
class Pilot:
    """One drone's state in the formation."""

    index: int
    home: np.ndarray | None = None
    heading: float | None = None
    roll_sign: float = 1.0
    throttle_sign: float = 1.0
    phase: str = "waiting"  # waiting, identifying, flying, grounded
    status: str = "Waiting for takeoff"
    id_step: int = 0
    id_started: float = 0.0
    id_marks: list = field(default_factory=list)
    id_tries: int = 0
    note: str = ""  # Something learned in the heading test, kept on show.
    off_target_since: float | None = None
    paused_since: float | None = None
    last_height: float | None = None
    # Metres per second per unit of stick, measured in the heading test, for
    # feeding forward a moving target's speed.
    speed_gain: float | None = None
    climb_gain: float | None = None  # The same, up and down.
    last_target: np.ndarray | None = None
    target_at: float | None = None
    target_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    too_close_since: float | None = None
    target: np.ndarray | None = None

    def reset_id(self) -> None:
        self.id_step = 0
        self.id_started = 0.0
        self.id_marks = []


class Formation:
    def __init__(self) -> None:
        self.pilots: dict[int, Pilot] = {}
        self.pattern = "hover"
        self.previous = "hover"
        self.switched = -math.inf
        self.layout: Layout | None = None
        self.fence: tuple[np.ndarray, np.ndarray] | None = None
        self.pops: dict[int, float] = {}
        self.message = ""
        self._reassign = False
        self._active: list[int] = []  # The drones in the air, which the shape is made for.
        self._columns: list[np.ndarray] = []  # The spots of parked drones, kept clear above.
        self.parked: list[np.ndarray] = []  # Set by the fleet: every drone on the ground.
        self._limited: dict[int, np.ndarray] = {}
        self._limited_at: float | None = None
        self._orbit_angle = 0.0
        self._orbit_at: float | None = None
        self.ride = HOME_ALTITUDE  # The height to fly at: set by the fleet from the wand.
        self.choreography = "height"  # Or "dances": set by the fleet.
        # Which slot of the pattern each drone (in index order) flies to. The
        # slots are interchangeable, so on every change of pattern each drone
        # takes the nearest free one: shortest total flight, and paths that do
        # not cross. Without this, leaving the orbit sent drones across the
        # middle to their "own" slot on the far side.
        self._slots: list[int] = []
        self._previous_slots: list[int] = []

    def pilot(self, index: int) -> Pilot:
        return self.pilots.setdefault(index, Pilot(index))

    def reset(self) -> None:
        self.pilots.clear()
        self._active = []
        self._slots = []
        self._previous_slots = []
        self._limited.clear()
        self._limited_at = None
        self.layout = None
        self.fence = None
        self.pattern = self.previous = "hover"

    def set_home(self, index: int, position: np.ndarray) -> None:
        pilot = self.pilot(index)
        pilot.home = position.copy()
        pilot.phase = "waiting"
        pilot.heading = None
        pilot.reset_id()
        homes = [p.home for p in sorted(self.pilots.values(), key=lambda p: p.index) if p.home is not None]
        self.layout = Layout.from_homes(homes)
        self._active = []  # Rebuilt for whoever is flying on the next step.
        flat = np.array([_horizontal(h) for h in homes])
        self.fence = (flat.min(axis=0) - FENCE_MARGIN, flat.max(axis=0) + FENCE_MARGIN)

    def send_home(self, index: int) -> bool:
        """Fly a drone back over its own spot to land there, out of the dance."""
        pilot = self.pilots.get(index)
        if pilot is None or pilot.home is None or pilot.phase not in ("flying", "identifying", "queued"):
            return False
        pilot.phase = "returning"
        pilot.status = "Leaving: flying back to its spot"
        return True

    def column_clear(self, spot: np.ndarray, fixes: dict[int, Fix]) -> bool:
        """Nobody flying over a spot: safe for the drone there to take off."""
        return all(
            f.pos is None or float(np.linalg.norm(_horizontal(f.pos - spot))) > COLUMN_RADIUS + 0.1
            for f in fixes.values()
        )

    @property
    def speed(self) -> float:
        """How fast the patterns may move: a share of the slowest drone's
        measured top speed at the power limit in force."""
        gains = [p.speed_gain for p in self.pilots.values() if p.speed_gain and p.phase == "flying"]
        if not gains:
            return DEFAULT_SPEED
        low, high = SPEED_RANGE
        return max(low, min(high, SPEED_SHARE * min(gains)))

    def pop(self, now: float) -> bool:
        flying = [p for p in self.pilots.values() if p.phase == "flying"]
        for order, pilot in enumerate(sorted(flying, key=lambda p: p.index)):
            self.pops[pilot.index] = now + order * POP_STAGGER
        return bool(flying)

    # Patterns.

    def choose_pattern(self, music: Music, now: float) -> None:
        if not music.playing or self.choreography == "height":
            wanted = "hover"  # Holding their spots; the height still follows the tip.
        else:
            # A pattern holds until the tempo is clearly past its edge, so a
            # tempo hovering on a boundary does not flip back and forth.
            current = self.pattern
            slow = SLOW_BPM + (HYSTERESIS if current == "carousel" else -HYSTERESIS if current in ("weave", "helix") else 0.0)
            fast = FAST_BPM + (-HYSTERESIS if current == "helix" else HYSTERESIS if current in ("weave", "carousel") else 0.0)
            wanted = "carousel" if music.bpm < slow else "helix" if music.bpm > fast else "weave"
        if wanted != self.pattern:
            self.previous, self.pattern, self.switched = self.pattern, wanted, now
            self._reassign = True

    def targets(
        self,
        music: Music,
        wand: WandFeatures,
        now: float,
        gita: tuple[np.ndarray, float] | None,
        conductor: np.ndarray | None,
        positions: dict[int, np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        positions = positions or {}
        assert self.layout is not None
        # The pattern turns with the tempo, but never faster than the drones
        # can follow it.
        dt = 0.0 if self._orbit_at is None else max(0.0, min(0.1, now - self._orbit_at))
        self._orbit_at = now
        if self.pattern != "hover":
            rate = pattern_rate(self.pattern, music, wand)
            cap = self.speed / pattern_scale(self.pattern, self.layout)
            self._orbit_angle += min(rate, cap) * dt
        # The height to fly at is set by the fleet, from the wand's place in its
        # up-and-down range mapped onto the conductor's height band.
        args = (self.layout, music, wand, now, self._orbit_angle, gita, self.ride)
        indexes = list(self._active)
        n = len(indexes)
        if len(self._slots) != n:
            self._slots = self._previous_slots = list(range(n))
        raw = pattern_targets(self.pattern, *args)
        if self._reassign:
            self._reassign = False
            self._previous_slots = self._slots
            self._slots = self._nearest_slots(raw, indexes, positions)
        new = [raw[slot] for slot in self._slots]
        blend = smoothstep((now - self.switched) / BLEND_SECONDS)
        if blend < 1.0:
            old_raw = pattern_targets(self.previous, *args)
            old = [old_raw[slot] for slot in self._previous_slots]
            new = [(1 - blend) * o + blend * t for o, t in zip(old, new)]
        for k, index in enumerate(indexes):
            start = self.pops.get(index)
            if start is not None and start <= now < start + POP_SECONDS:
                new[k] = new[k] + np.array((0.0, POP_HEIGHT * math.sin(math.pi * (now - start) / POP_SECONDS), 0.0))
        new = self._rate_limit(new, indexes, now)
        return keep_targets_safe(new, self.fence, gita, conductor, self._columns)

    def _nearest_slots(self, raw: list[np.ndarray], indexes: list[int], positions: dict[int, np.ndarray]) -> list[int]:
        """The slot for each drone that minimises the total distance flown."""
        n = len(indexes)
        here = [positions.get(index, self._limited.get(index)) for index in indexes]
        if any(p is None for p in here):
            return self._slots
        best = min(
            permutations(range(n)),
            key=lambda perm: sum(float(np.linalg.norm(_horizontal(raw[perm[k]] - here[k]))) for k in range(n)),
        )
        return list(best)

    def _rate_limit(self, targets: list[np.ndarray], indexes: list[int], now: float) -> list[np.ndarray]:
        dt = max(0.0, min(0.1, now - self._limited_at)) if self._limited_at is not None else None
        self._limited_at = now
        out = []
        for index, target in zip(indexes, targets):
            last = self._limited.get(index)
            if last is not None and dt is not None:
                # Sideways and up-down are limited separately: height follows
                # the wand briskly, while sideways keeps to the pattern's pace.
                step = target - last
                flat = _horizontal(step)
                length = float(np.linalg.norm(flat))
                jump = max(TARGET_JUMP_SPEED, 1.5 * self.speed)
                if length > jump * dt:
                    flat *= jump * dt / length
                rise = max(-VERTICAL_SPEED * dt, min(VERTICAL_SPEED * dt, float(step[1])))
                target = last + flat + np.array((0.0, rise, 0.0))
            elif last is None:
                # Start from where the drone is meant to rest, not mid-pattern.
                home = self.pilots[index].home
                target = np.array((home[0], HOME_ALTITUDE, home[2])) if home is not None else target
            self._limited[index] = target
            out.append(target)
        return out

    # The heading test.

    def _identify(self, pilot: Pilot, fix: Fix, now: float) -> tuple[Sticks4 | None, str | None]:
        """Advance one drone's test nudge. Returns (sticks, reason to land)."""
        if pilot.id_started == 0.0:
            pilot.id_started = now
            pilot.id_marks = []
        step, length = ID_STEPS[pilot.id_step]
        if now - pilot.id_started >= length:
            # Where it is at the end of every step. A nudge is measured from
            # the start to the end of its own step, in case the drone's own
            # position hold drifts it back during the pause that follows.
            pilot.id_marks.append(fix.pos.copy())
            pilot.id_step += 1
            pilot.id_started = now
            if pilot.id_step == len(ID_STEPS):
                return self._finish_id(pilot)
            step, _ = ID_STEPS[pilot.id_step]
        push = ID_STICK * (1.5 if pilot.id_tries else 1.0)
        pilot.status = {"settle": "Heading test: holding", "pitch": "Heading test: forward nudge",
                        "roll": "Heading test: sideways nudge", "throttle": "Heading test: climb nudge"}[step]
        return {
            "settle": Sticks4(),
            "pitch": Sticks4(pitch=push),
            "roll": Sticks4(roll=push),
            "throttle": Sticks4(throttle=push),
        }[step], None

    def _finish_id(self, pilot: Pilot) -> tuple[Sticks4 | None, str | None]:
        marks = pilot.id_marks  # End of: settle, pitch, settle, roll, settle, climb, settle.
        forward = _horizontal(marks[1] - marks[0])
        sideways = _horizontal(marks[3] - marks[2])
        climb = float(marks[5][1] - marks[4][1])
        pilot.reset_id()
        if np.linalg.norm(forward) < ID_MIN_MOVE or np.linalg.norm(sideways) < ID_MIN_MOVE:
            if pilot.id_tries == 0:
                pilot.id_tries = 1
                pilot.status = "Heading test: barely moved, trying a firmer nudge"
                return Sticks4(), None
            return None, "it barely moved during the heading test"
        heading = math.atan2(forward[0], forward[2])
        # The nudge's speed: an underestimate, since it includes speeding up,
        # which only makes the feed-forward gentler.
        pitch_seconds = dict(ID_STEPS)["pitch"]
        push = ID_STICK * (1.5 if pilot.id_tries else 1.0)
        pilot.speed_gain = max(0.1, min(3.0, float(np.linalg.norm(forward)) / pitch_seconds / push))
        along = float(np.dot(_unit(sideways, forward), right_of(heading)))
        if along > 0.5:
            roll_sign = 1.0
        elif along < -0.5:
            roll_sign = -1.0
        else:
            return None, "the sideways nudge went neither left nor right of forward"
        if abs(climb) < 0.03:
            return None, "the climb nudge did not change its height"
        pilot.heading = heading
        pilot.roll_sign = roll_sign
        pilot.throttle_sign = 1.0 if climb > 0 else -1.0
        throttle_seconds = dict(ID_STEPS)["throttle"]
        pilot.climb_gain = max(0.1, min(3.0, abs(climb) / throttle_seconds / push))
        pilot.phase = "flying"
        flips = [name for name, sign in (("roll", roll_sign), ("throttle", pilot.throttle_sign)) if sign < 0]
        pilot.note = f"{' and '.join(flips)} stick reversed on this drone, corrected" if flips else ""
        pilot.status = f"Heading {math.degrees(heading):.0f}°" + (f"; {pilot.note}" if pilot.note else "")
        return Sticks4(), None

    # Every tick.

    def step(
        self,
        now: float,
        fixes: dict[int, Fix],
        flying: dict[int, bool],
        music: Music,
        wand: WandFeatures,
        gita: tuple[np.ndarray, float] | None,
    ) -> tuple[dict[int, Sticks4], dict[int, str]]:
        """Sticks for every drone in the formation, and any that must land."""
        sticks: dict[int, Sticks4] = {}
        land: dict[int, str] = {}
        pilots = sorted((p for p in self.pilots.values() if p.home is not None), key=lambda p: p.index)
        if not pilots or self.layout is None:
            return sticks, land
        # The shape is made for the drones in the air: when one joins or
        # leaves, the formation reforms round the new number.
        active = [p for p in pilots if flying.get(p.index) and p.phase != "returning"]
        # Every parked drone's spot, whether or not it has flown in the
        # formation yet: one never flown has no home here, but its air must
        # stay just as clear for when it joins.
        self._columns = [p.home for p in pilots if not flying.get(p.index)] + list(self.parked)
        if [p.index for p in active] != self._active:
            self._active = [p.index for p in active]
            if active:
                self.layout = Layout.from_homes([p.home for p in active])
                self._slots = []
                self._reassign = True
                self.switched = now  # Blend into the new shape.
                self.previous = self.pattern
        self.choose_pattern(music, now)
        conductor = np.array(wand.tip) if wand.tracked else None
        positions = {i: f.pos for i, f in fixes.items() if f.pos is not None}
        targets = self.targets(music, wand, now, gita, conductor, positions) if active else []
        for pilot, target in zip(active, targets):
            if pilot.last_target is not None and pilot.target_at is not None and now > pilot.target_at:
                rate = (target - pilot.last_target) / (now - pilot.target_at)
                pilot.target_vel = 0.8 * pilot.target_vel + 0.2 * rate
            pilot.last_target, pilot.target_at = target.copy(), now
            pilot.target = target

        # Spread-out drones take their heading tests together; crowded ones one
        # at a time, so a nudge never meets another drone's nudge.
        spread = all(
            float(np.linalg.norm(_horizontal(fixes[a.index].pos - fixes[b.index].pos))) >= PARALLEL_ID_SPACING
            for k, a in enumerate(pilots) for b in pilots[k + 1:]
            if a.index in fixes and b.index in fixes and fixes[a.index].pos is not None and fixes[b.index].pos is not None
        )
        testing = None if spread else next((p for p in pilots if p.phase == "identifying"), None)
        for pilot in pilots:
            fix = fixes.get(pilot.index)
            if not flying.get(pilot.index):
                if pilot.phase in ("identifying", "flying"):
                    pilot.phase = "waiting"
                    pilot.status = "Landed"
                    pilot.reset_id()
                continue
            if fix is None or fix.pos is None or fix.age > LOST_LAND:
                land[pilot.index] = "lost in the mocap for too long"
                continue
            pilot.last_height = float(fix.pos[1])
            if fix.age > LOST_HOVER:
                pilot.status = "Lost in the mocap: holding"
                sticks[pilot.index] = Sticks4()
                continue
            reason = self._hazard_land(pilot, fix, fixes, pilots, now)
            if reason:
                land[pilot.index] = reason
                continue
            if pilot.phase == "returning":
                home = np.array((pilot.home[0], HOME_ALTITUDE, pilot.home[2]))
                if float(np.linalg.norm(_horizontal(fix.pos - home))) < HOME_REACHED:
                    land[pilot.index] = "back over its spot"
                    pilot.phase = "waiting"
                    continue
                pilot.target = home
                pilot.target_vel = np.zeros(3)
                sticks[pilot.index] = self._steer(pilot, fix, fixes, pilots, gita, conductor, now, land)
                pilot.status = "Leaving: flying back to its spot"
                continue
            if pilot.phase == "waiting":
                pilot.phase = "identifying" if testing is None else "queued"
                if pilot.phase == "identifying":
                    testing = pilot
            if pilot.phase == "queued" and testing is None:
                pilot.phase, testing = "identifying", pilot
            if pilot.phase == "queued":
                pilot.status = "Waiting for its heading test"
                sticks[pilot.index] = self._hold_apart(pilot, fix, fixes, pilots, gita, conductor)
                continue
            if pilot.phase == "identifying":
                crowding = self._crowding(pilot, fix, fixes, pilots, gita, conductor)
                paused = pilot.paused_since is not None
                if crowding > (ID_RESUME_STRENGTH if paused else ID_PAUSE_STRENGTH):
                    # Something is close: abandon this attempt and make room.
                    # Without a heading only height can be steered, so climb
                    # (clear of Gita, and apart from a neighbour vertically).
                    pilot.reset_id()
                    pilot.paused_since = pilot.paused_since or now
                    if now - pilot.paused_since > ID_PAUSE_LIMIT:
                        land[pilot.index] = "it found no clear space for its heading test"
                        continue
                    pilot.status = "Heading test paused: making room"
                    velocity = self._avoidance(pilot, fix, fixes, pilots, gita, None)
                    if gita is not None and fix.pos[1] < gita[1] + GITA_CLEARANCE and float(
                        np.linalg.norm(_horizontal(fix.pos - gita[0]))
                    ) < GITA_RADIUS:
                        # Over Gita's height is the one way out that needs no
                        # heading; go there briskly rather than by the margin.
                        velocity[1] = max(velocity[1], ID_ROOM_CLIMB)
                    sticks[pilot.index] = self._to_sticks(pilot, velocity)
                    continue
                pilot.paused_since = None
                command, reason = self._identify(pilot, fix, now)
                if reason:
                    land[pilot.index] = reason
                    continue
                sticks[pilot.index] = command
                if pilot.phase == "flying" and not spread:
                    testing = None
                continue
            sticks[pilot.index] = self._steer(pilot, fix, fixes, pilots, gita, conductor, now, land)
        return sticks, land

    # Steering and the safety layer.

    def _avoidance(
        self, pilot: Pilot, fix: Fix, fixes: dict[int, Fix], pilots: list[Pilot],
        gita: tuple[np.ndarray, float] | None, conductor: np.ndarray | None,
    ) -> np.ndarray:
        """A velocity, room frame, away from whatever is too close."""
        push = np.zeros(3)
        p = fix.pos
        for other in pilots:
            if other.index == pilot.index:
                continue
            o = fixes.get(other.index)
            if o is None or o.pos is None or o.age > LOST_HOVER:
                continue
            gap = p - o.pos
            d = float(np.linalg.norm(gap))
            if d < D_SAFE:
                strength = AVOID_GAIN * (D_SAFE - d) / D_SAFE
                tie = np.array((1.0, 0.0, 0.0)) if pilot.index < other.index else np.array((-1.0, 0.0, 0.0))
                push += strength * _unit(_horizontal(gap), tie)
                # Vertical split: needs no heading, so it works regardless.
                higher = gap[1] > 0 or (abs(gap[1]) < 0.02 and pilot.index > other.index)
                push[1] += strength * (1.0 if higher else -1.0)
        if gita is not None:
            centre, top = gita
            gap = _horizontal(p - centre)
            d = float(np.linalg.norm(gap))
            if d < GITA_RADIUS and p[1] < top + GITA_CLEARANCE:
                strength = AVOID_GAIN * (GITA_RADIUS - d) / GITA_RADIUS
                push += strength * _unit(gap, np.array((1.0, 0.0, 0.0)))
                push[1] += strength
        if conductor is not None:
            gap = _horizontal(p - conductor)
            d = float(np.linalg.norm(gap))
            if d < CONDUCTOR_RADIUS:
                push += AVOID_GAIN * (CONDUCTOR_RADIUS - d) / CONDUCTOR_RADIUS * _unit(gap, np.array((1.0, 0.0, 0.0)))
        for column in self._columns:
            if pilot.phase == "returning" and pilot.home is not None and np.allclose(column, pilot.home):
                continue
            gap = _horizontal(p - column)
            d = float(np.linalg.norm(gap))
            if d < COLUMN_RADIUS:
                push += AVOID_GAIN * (COLUMN_RADIUS - d) / COLUMN_RADIUS * _unit(gap, np.array((0.0, 0.0, 1.0)))
        return push

    def _crowding(self, pilot, fix, fixes, pilots, gita, conductor) -> float:
        """How hard the keep-outs push on a drone in its heading test."""
        near = conductor
        if conductor is not None and float(np.linalg.norm(_horizontal(fix.pos - conductor))) > ID_CONDUCTOR_RADIUS:
            near = None
        return float(np.linalg.norm(self._avoidance(pilot, fix, fixes, pilots, gita, near)))

    def _to_sticks(self, pilot: Pilot, velocity: np.ndarray) -> Sticks4:
        horizontal = _horizontal(velocity)
        speed = float(np.linalg.norm(horizontal))
        if speed > MAX_HORIZONTAL:
            horizontal *= MAX_HORIZONTAL / speed
        vertical = max(-1.0, min(1.0, float(velocity[1])))
        # Nothing, avoidance included, may take a drone above the flight
        # ceiling: above it, it can only be told to come back down.
        if pilot.last_height is not None:
            vertical = min(vertical, KZ * (TARGET_ALTITUDE[1] - pilot.last_height))
        if pilot.heading is None:
            # Sideways cannot be steered without a heading; height can.
            return Sticks4(throttle=pilot.throttle_sign * vertical)
        return Sticks4(
            roll=pilot.roll_sign * float(np.dot(horizontal, right_of(pilot.heading))),
            pitch=float(np.dot(horizontal, forward_of(pilot.heading))),
            throttle=pilot.throttle_sign * vertical,
        )

    def _hold_apart(self, pilot, fix, fixes, pilots, gita, conductor) -> Sticks4:
        return self._to_sticks(pilot, self._avoidance(pilot, fix, fixes, pilots, gita, conductor))

    def _obstacles(self, pilot, fix, fixes, pilots, gita, conductor) -> list[tuple[np.ndarray, float]]:
        """Horizontal circles (centre, radius) this drone slides round."""
        circles = []
        for other in pilots:
            o = fixes.get(other.index)
            if other.index != pilot.index and o is not None and o.pos is not None and o.age <= LOST_HOVER:
                if abs(float(fix.pos[1] - o.pos[1])) < VERTICAL_PASS:  # Passing over is allowed.
                    circles.append((o.pos, D_SAFE + SLIDE_MARGIN_DRONE))
        if gita is not None and fix.pos[1] < gita[1] + GITA_CLEARANCE:
            circles.append((gita[0], GITA_RADIUS + SLIDE_MARGIN_FIXED))
        if conductor is not None:
            circles.append((conductor, CONDUCTOR_RADIUS + SLIDE_MARGIN_FIXED))
        for column in self._columns:
            circles.append((column, COLUMN_RADIUS + SLIDE_MARGIN_DRONE))
        return circles

    def _steer(self, pilot, fix, fixes, pilots, gita, conductor, now, land) -> Sticks4:
        error = pilot.target - fix.pos
        # Damp against the target's motion, not against all motion, and feed its
        # speed forward, so a drone keeps pace with a moving target instead of
        # trailing it by a fixed lag.
        relative = _horizontal(pilot.target_vel - fix.vel)
        velocity = KP * _horizontal(error) + KD * relative
        if pilot.speed_gain:
            velocity += _horizontal(pilot.target_vel) / pilot.speed_gain
        # Near anything in the way, drop the part of the steering that heads
        # into it, so the drone slides round the edge instead of pressing on it.
        blocked = False
        for centre, radius in self._obstacles(pilot, fix, fixes, pilots, gita, conductor):
            gap = _horizontal(fix.pos - centre)
            d = float(np.linalg.norm(gap))
            if d < radius:
                outward = _unit(gap, np.array((1.0, 0.0, 0.0)))
                inward_speed = float(np.dot(velocity, outward))
                if inward_speed < 0:
                    velocity -= inward_speed * outward
                    blocked = True
        velocity[1] = KZ * error[1] + KDZ * (pilot.target_vel[1] - fix.vel[1])
        if pilot.climb_gain:
            # Feed the target's climb forward, so height keeps pace with the wand.
            velocity[1] += pilot.target_vel[1] / pilot.climb_gain
        avoid = self._avoidance(pilot, fix, fixes, pilots, gita, conductor)
        # Keeping apart comes first: the closer the call, the less the target counts.
        priority = min(1.0, float(np.linalg.norm(avoid)) / AVOID_OVERRIDE)
        velocity = (1.0 - priority) * velocity + avoid
        blocked = blocked or priority > 0.0
        # A drone that keeps missing its target with nothing in its way is
        # most likely steering on a wrong heading. Stop before it goes further.
        # One held back by an obstacle is doing its job, so it is not counted.
        if blocked:
            pilot.off_target_since = None
        elif float(np.linalg.norm(_horizontal(error))) > DIVERGE_DISTANCE:
            pilot.off_target_since = pilot.off_target_since or now
            if now - pilot.off_target_since > DIVERGE_SECONDS:
                land[pilot.index] = "it kept missing its place in the formation"
        else:
            pilot.off_target_since = None
        pilot.status = f"In formation: {self.pattern}" + (f" ({pilot.note})" if pilot.note else "")
        return self._to_sticks(pilot, velocity)

    def _hazard_land(self, pilot: Pilot, fix: Fix, fixes, pilots, now: float) -> str | None:
        if self.fence is not None:
            lo, hi = self.fence
            p = fix.pos
            out = max(lo[0] - p[0], p[0] - hi[0], lo[2] - p[2], p[2] - hi[2],
                      FENCE_ALTITUDE[0] - p[1], p[1] - FENCE_ALTITUDE[1])
            if out > FENCE_OVERSHOOT:
                return "it left the fenced area"
        closest = None
        for other in pilots:
            o = fixes.get(other.index)
            if other.index == pilot.index or o is None or o.pos is None or o.age > LOST_HOVER:
                continue
            d = float(np.linalg.norm(fix.pos - o.pos))
            if d < D_CRIT and (closest is None or d < closest[0]):
                closest = (d, o)
        if closest is None:
            pilot.too_close_since = None
            return None
        pilot.too_close_since = pilot.too_close_since or now
        lower = fix.pos[1] <= closest[1].pos[1]
        if now - pilot.too_close_since > CRIT_SECONDS and lower:
            return "it came too close to another drone"
        return None

    def snapshot(self) -> dict:
        return {
            "pattern": self.pattern,
            "pilots": {
                str(p.index): {
                    "phase": p.phase,
                    "status": p.status,
                    "heading": None if p.heading is None else math.degrees(p.heading),
                    "target": None if p.target is None else [float(v) for v in p.target],
                }
                for p in self.pilots.values()
            },
        }
