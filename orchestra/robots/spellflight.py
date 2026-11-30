"""What the drone does for each spell (the Spells page; frontend/src/spells/spellbook.ts).

Each motion is a path for the drone's spot, in the casters' own frame:
right, up, and forward (away from the casters, toward the drone), in metres
from where the drone hovers. The flight controller (control.py) flies the
drone along it from the mocap, the path's own speed and acceleration fed
forward, as it follows Gita. Flips are marked on the path; the fleet does
them only when it is safe (high enough, steady, clear where it will come down).

Two casters' spells together make one of the ten pairs in the spellbook. A
spell cast alone makes its own, smaller motion. With one player, a spell makes
the pair of two of it (the table's diagonal): one caster's line is the Grand
Sway, not the small sway.

Sizes and speeds stay inside what the real drones were seen to follow well:
up to about 0.7 m/s sideways (they top out near 1 m/s) and 0.5 m/s up and
down (they climb at most about 0.7 m/s). Every move eases in and out (a
minimum-jerk curve), so the speed fed forward never jumps.

Spinning the drone round would spoil the heading the controller has learnt
(the formation avoids twirls for the same reason), so the Triangle Spin turns
the triangle instead: a second lap rotated a sixth of a turn.

The circle spells loop the loop (a vertical circle facing the casters) rather
than flip. The CoDrone's own flip was refused in every flight on 2026-11-28:
the drone needed half its throttle just to hover, its battery read under 40%
within seconds of takeoff, and each refused flip only sagged it 25 cm while it
was left to it. A loop is flown by the controller like any other path. (Flips
still work on the path, with Path.flip, for a drone with lift to spare.)
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SPELL_HEIGHT = 1.2  # Metres: where the drone hovers between spells (flips need 1.1).
RISE_SPEED = 0.35  # m/s it climbs to that height after its takeoff.
PERFORM = ("hline", "vline", "triangle", "circle")
DIFF_STEP = 0.02  # Seconds, for the path's speed and acceleration.

# Flips: hover still a moment first (it must be steady), and after one give it
# time to come back to the path (a flip carries it about half a metre).
FLIP_SETTLE = 0.7
FLIP_RECOVER = 2.4
# Where a flip is not to be had (a CoDrone will not flip on a low battery), a
# hop up and down instead, in the time the flip's recovery takes.
HOP_HEIGHT = 0.25
HOP_SECONDS = 1.6

Point = tuple[float, float, float]  # (right, up, forward)

# Every shape faces the casters: it stands upright, square to the line from
# them to the drone (the hoop is beyond it, on that line). The spellbook calls
# this the XZ plane, as the casters do (Z up). Nothing is flown flat: a level
# shape at the casters' eye height looks to them like sliding about (the
# Slalom, 2026-11-29), and nothing side-on, which they would see edge on.
FACING = (0.0, 0.0, 1.0)

# A flip, as measured in the Kitchen (2026-11-04): from a steady hover it
# carried the drone about this far and dropped it this much.
FLIP_CARRY = 0.48
FLIP_DROP = 0.14
# The hoop: after it, a flip onward (away from the casters, beyond the hoop),
# then home; or a flip through the hoop itself. A flip needs height.
HOOP_FLIPS = ("off", "after", "through")
HOOP_FLIP_HEIGHT = 1.25  # Metres: a flip after the hoop climbs to at least this first.


def minimum_jerk(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * s * (10 - 15 * s + 6 * s * s)


@dataclass(slots=True)
class Piece:
    start: float
    end: float
    at: Callable[[float], np.ndarray]  # s in 0..1 -> point


@dataclass
class Motion:
    key: str
    name: str
    pieces: list[Piece]
    flips: list[tuple[float, np.ndarray]] = field(default_factory=list)  # (time, direction carried)
    # For each flip: where the motion goes on from once it is flown (a flip
    # that carries the drone along the path, through a hoop), else None.
    skips: list[float | None] = field(default_factory=list)
    peak_side: float = 0.0  # The fastest it moves, m/s: sideways...
    peak_up: float = 0.0  # ...and up or down.

    def __post_init__(self) -> None:
        for t in np.arange(0.0, self.seconds, 0.02):
            _, vel, _ = self.moving(float(t))
            self.peak_side = max(self.peak_side, float(np.hypot(vel[0], vel[2])))
            self.peak_up = max(self.peak_up, abs(float(vel[1])))

    @property
    def seconds(self) -> float:
        return self.pieces[-1].end if self.pieces else 0.0

    def at(self, t: float) -> np.ndarray:
        """Where the spot is at t seconds (right, up, forward)."""
        if not self.pieces or t <= 0:
            return self.pieces[0].at(0.0) if self.pieces else np.zeros(3)
        for piece in self.pieces:
            if t <= piece.end:
                span = piece.end - piece.start
                return piece.at((t - piece.start) / span if span > 0 else 1.0)
        return self.pieces[-1].at(1.0)

    def moving(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the spot is, its velocity and its acceleration, at t."""
        h = DIFF_STEP
        before, here, after = self.at(t - h), self.at(t), self.at(t + h)
        return here, (after - before) / (2 * h), (after - 2 * here + before) / (h * h)


class Path:
    """Builds a motion piece by piece, each from where the last one ended."""

    def __init__(self, key: str, name: str) -> None:
        self.key, self.name = key, name
        self.t = 0.0
        self.point = np.zeros(3)
        self.pieces: list[Piece] = []
        self.flips: list[tuple[float, np.ndarray]] = []
        self.skips: list[float | None] = []

    def to(self, seconds: float, point: Point) -> "Path":
        a, b = self.point.copy(), np.asarray(point, float)
        self.pieces.append(Piece(self.t, self.t + seconds, lambda s, a=a, b=b: a + (b - a) * minimum_jerk(s)))
        self.t += seconds
        self.point = b
        return self

    def hold(self, seconds: float) -> "Path":
        return self.to(seconds, tuple(self.point))

    def curve(self, seconds: float, at: Callable[[float], Point]) -> "Path":
        """A path of its own, s from 0 to 1; it must start where this one is."""
        self.pieces.append(Piece(self.t, self.t + seconds, lambda s: np.asarray(at(s), float)))
        self.t += seconds
        self.point = np.asarray(at(1.0), float)
        return self

    def loop(self, seconds: float, width: float, height: float, turns: float = 1.0,
             travel: Point = (0.0, 0.0, 0.0)) -> "Path":
        """Loop the loop: round a vertical circle (an ellipse, width x height
        radii) facing the casters, from its left-hand point, down first and
        round to the right, `turns` times; drifting by `travel` as it goes
        (a roll), easing in and out."""
        start, shift = self.point.copy(), np.asarray(travel, float)

        def at(s, start=start, shift=shift):
            e = minimum_jerk(s)
            theta = math.pi + 2 * math.pi * turns * e
            return start + shift * e + np.array((width * (1 + math.cos(theta)), height * math.sin(theta), 0.0))
        return self.curve(seconds, at)

    def flip(self, carry: Point = (0.0, 0.0, 1.0), onto: Point | None = None, seconds: float = 0.0) -> "Path":
        """Hover still, flip (carried toward `carry`), then come back to the path.
        With `onto`: the flip carries the drone along the path, and it goes on
        from there, where the flip lands it; if no flip is flown (it may not be
        safe), it flies there instead, over `seconds`."""
        self.hold(FLIP_SETTLE)
        at = self.t
        if onto is not None:
            self.to(seconds, onto)
        self.flips.append((at, np.asarray(carry, float)))
        self.skips.append(None if onto is None else self.t)
        return self.hold(FLIP_RECOVER)

    def polygon(self, corners: list[Point], seconds_per_side: float,
                weave: float = 0.0, loop_at: int | None = None,
                normal: Point = FACING) -> "Path":
        """Straight sides from corner to corner (stopping at each, for crisp
        corners). With weave, each side swings once to either side of itself,
        in the polygon's own plane (the one square to `normal`)."""
        for k, corner in enumerate(corners):
            a, b = self.point.copy(), np.asarray(corner, float)
            if weave:
                across = np.cross(b - a, np.asarray(normal, float))
                across /= max(1e-9, float(np.linalg.norm(across)))

                def along(s, a=a, b=b, across=across):
                    e = minimum_jerk(s)
                    return a + (b - a) * e + across * weave * math.sin(2 * math.pi * e)
                self.curve(seconds_per_side, along)
            else:
                self.to(seconds_per_side, tuple(b))
            if loop_at == k:
                self.loop(4.5, 0.22, 0.16)
        return self

    def build(self) -> Motion:
        return Motion(self.key, self.name, self.pieces, self.flips, self.skips)


def triangle(side: float, turn: float = 0.0, box: bool = False, lift: float = 0.0) -> list[Point]:
    """A triangle standing upright and facing the casters (right and up),
    point at the top: the top corner first, then round to it again. Centred
    on the spot by its middle, or with `box` by the middle of its height (so a
    big one reaches no higher than it reaches lower), then raised by `lift`.
    Turned by `turn`, anticlockwise as the casters see it (a sixth of a turn
    puts the point at the bottom)."""
    radius = side / math.sqrt(3)
    lift += -radius / 4 if box else 0.0
    corners = []
    for k in range(4):
        angle = math.pi / 2 + turn + 2 * math.pi * k / 3
        corners.append((radius * math.cos(angle), radius * math.sin(angle) + lift, 0.0))
    return corners


def _sideways_eight(width: float, height: float):
    """A figure eight on its side (∞), facing the casters, from the middle."""
    def at(s):
        theta = 2 * math.pi * minimum_jerk(s)
        return (width * math.sin(theta), height * math.sin(2 * theta), 0.0)
    return at


def _build() -> dict[str, Motion]:
    m: dict[str, Path] = {}

    # A spell cast alone (two players).
    m["hline"] = Path("hline", "Moves left and right").to(1.4, (0.4, 0, 0)).to(2.2, (-0.4, 0, 0)).to(1.4, (0, 0, 0))
    m["vline"] = Path("vline", "Moves up and down").to(1.3, (0, 0.3, 0)).to(2.2, (0, -0.3, 0)).to(1.3, (0, 0, 0))
    # The triangles face the casters, about a metre across so they read from
    # where the casters stand. Their slanted sides are paced by how fast the
    # drone climbs (0.5 m/s at most), not by how fast it slides.
    small = triangle(0.9, box=True)
    m["triangle"] = Path("triangle", "Flies a triangle").to(1.6, small[0]).polygon(small[1:], 3.0).to(1.6, (0, 0, 0))
    m["circle"] = Path("circle", "Loops the loop").loop(5.0, 0.3, 0.2)

    # Two of the same (and one player's spells): bigger and bolder.
    sway = Path("hline+hline", "Grand Sway").to(1.7, (0.6, 0, 0))
    for side in (-0.6, 0.6, -0.6):
        sway.to(3.2, (side, 0, 0))
    m["hline+hline"] = sway.to(1.7, (0, 0, 0))
    bob = Path("vline+vline", "Grand Bob").to(1.7, (0, 0.45, 0))
    for level in (-0.45, 0.45):
        bob.to(3.4, (0, level, 0))
    m["vline+vline"] = bob.to(1.7, (0, 0, 0))
    # Point up, then turned a sixth of a turn to point down: a star, drawn in the air.
    big, turned = triangle(0.95), triangle(0.95, turn=math.pi / 3)
    m["triangle+triangle"] = (Path("triangle+triangle", "Triangle Spin").to(2.1, big[0]).polygon(big[1:], 3.1)
                              .to(1.6, turned[0]).polygon(turned[1:], 3.1).to(1.6, (0, 0, 0)))
    m["circle+circle"] = Path("circle+circle", "Double Loop").loop(12.0, 0.35, 0.25, turns=2)

    # Two different spells.
    m["hline+vline"] = Path("hline+vline", "Figure Eight").curve(10.0, _sideways_eight(0.5, 0.22))
    weave = triangle(0.9, box=True)
    m["hline+triangle"] = (Path("hline+triangle", "Slalom").to(1.6, weave[0])
                           .polygon(weave[1:], 4.6, weave=0.1).to(1.6, (0, 0, 0)))
    m["circle+hline"] = (Path("circle+hline", "Barrel Roll").to(1.4, (-0.3, 0, 0))
                         .loop(6.0, 0.25, 0.2, travel=(0.4, 0, 0)).to(2.0, (0, 0, 0)))
    # A triangle, then the same again higher up.
    low, high = triangle(0.8, box=True, lift=-0.16), triangle(0.8, box=True, lift=0.16)
    m["triangle+vline"] = (Path("triangle+vline", "Rising Triangle").to(1.6, low[0]).polygon(low[1:], 2.8)
                           .to(1.4, high[0]).polygon(high[1:], 2.8).to(1.8, (0, 0, 0)))
    m["circle+vline"] = (Path("circle+vline", "Pop Loop").to(1.1, (0, 0.3, 0)).loop(5.0, 0.3, 0.2)
                         .to(1.4, (0, 0, 0)))
    trick = triangle(0.9, box=True)
    m["circle+triangle"] = (Path("circle+triangle", "Trick Triangle").to(1.6, trick[0])
                            .polygon(trick[1:], 3.0, loop_at=1).to(1.6, (0, 0, 0)))

    built = {key: path.build() for key, path in m.items()}
    built["hoop"] = straight_pass("Flies through the hoop")
    return built


def straight_pass(name: str, flip: str = "off") -> Motion:
    """A hoop with no rigid body to fly through: out, away from the casters,
    and back; with a flip, onward, at the far end."""
    path = Path("hoop", name).to(3.2, (0, 0, 1.2))
    if flip in ("after", "through"):
        path.flip((0.0, 0.0, 1.0))
    else:
        path.hold(0.6)
    return path.to(3.2, (0, 0, 0)).build()


MOTIONS: dict[str, Motion] = _build()

# Through a hoop that is a rigid body in Motive: from where the drone hovers to
# a point this far in front of the hoop (on the drone's side), straight through
# its centre to as far beyond, and back the same way.
HOOP_APPROACH = 0.6
HOOP_SPEED = 0.7  # m/s at most, getting there and back (as fast as the other motions).
HOOP_THROUGH_SPEED = 0.5  # ...and through the hoop itself.


def _seconds_for(distance: float, speed: float) -> float:
    """How long a minimum-jerk move of this length takes to peak at speed."""
    return max(1.0, 1.875 * distance / speed)


def through_hoop(name: str, origin: np.ndarray, right: np.ndarray, forward: np.ndarray,
                 centre: np.ndarray, normal: np.ndarray, flip: str = "off") -> Motion:
    """The path through a hoop at centre, square to normal (room, Y up),
    for a drone hovering at origin, in the stage frame Performance flies.

    With flip "after": beyond the hoop, a flip onward (away from it), then
    back through and home. With "through": it hovers just before the hoop,
    a little high, and flips through it, aimed so that a flip's measured carry
    and drop take it through the middle; then on beyond, and back as ever."""
    normal = np.asarray(normal, float) / max(1e-9, float(np.linalg.norm(normal)))
    centre = np.asarray(centre, float)
    if float(normal @ (origin - centre)) < 0:
        normal = -normal  # Approach from the drone's side.
    near, far = centre + normal * HOOP_APPROACH, centre - normal * HOOP_APPROACH
    up = np.array((0.0, 1.0, 0.0))

    def stage_of(point: np.ndarray) -> tuple[float, float, float]:
        d = point - origin
        return (float(d @ right), float(d[1]), float(d @ forward))

    def way(direction: np.ndarray) -> tuple[float, float, float]:
        return (float(direction @ right), float(direction[1]), float(direction @ forward))

    a, b = stage_of(near), stage_of(far)
    reach = float(np.linalg.norm(near - origin))
    path = Path("hoop", name)
    path.to(_seconds_for(reach, HOOP_SPEED), a)
    if flip == "through":
        before = centre + normal * FLIP_CARRY / 2 + up * FLIP_DROP / 2
        lands = centre - normal * FLIP_CARRY / 2 - up * FLIP_DROP / 2
        path.to(_seconds_for(float(np.linalg.norm(before - near)), HOOP_THROUGH_SPEED), stage_of(before))
        path.flip(way(-normal), onto=stage_of(lands),
                  seconds=_seconds_for(float(np.linalg.norm(lands - before)), HOOP_THROUGH_SPEED))
        path.to(_seconds_for(float(np.linalg.norm(far - lands)), HOOP_THROUGH_SPEED), b).hold(0.5)
    else:
        path.to(_seconds_for(2 * HOOP_APPROACH, HOOP_THROUGH_SPEED), b).hold(0.5)
        if flip == "after":
            rise = max(0.0, HOOP_FLIP_HEIGHT - float(far[1]))  # A low hoop: up to flip height first.
            climb = _seconds_for(rise, HOOP_THROUGH_SPEED)
            if rise > 0.01:
                path.to(climb, stage_of(far + up * rise))
            path.flip(way(-normal))  # Onward, away from the hoop.
            if rise > 0.01:
                path.to(climb, b)
    path.to(_seconds_for(2 * HOOP_APPROACH, HOOP_THROUGH_SPEED), a)
    path.to(_seconds_for(reach, HOOP_SPEED), (0.0, 0.0, 0.0))
    return path.build()


# How fast a drone can be asked to go: sideways, this share of its stick
# limit times how far a full stick moves it (learnt in flight, about 1 m/s),
# leaving the rest for the hold's corrections; up and down, the throttle past
# its dead band (about +0.25), at about 1 m/s per unit of stick.
PACE_STICK = 0.75
CLIMB_DEAD_BAND = 0.25
SLOWEST_PACE = 0.3


def pace_for(motion: Motion, stick_cap: float, throttle_cap: float, gain: float = 1.0) -> float:
    """How fast to fly a motion (1: as written) within the drone's limits."""
    pace = 1.0
    if motion.peak_side > 0:
        pace = min(pace, PACE_STICK * stick_cap * gain / motion.peak_side)
    if motion.peak_up > 0:
        pace = min(pace, PACE_STICK * max(0.05, throttle_cap - CLIMB_DEAD_BAND) / motion.peak_up)
    return max(SLOWEST_PACE, pace)


def motion_for(shapes: list[str], players: int) -> str | None:
    """The motion for a cast: one spell or two at once. None for a spell that
    moves nothing (Leviosa, the goal spells: those are takeoff and hoops)."""
    shapes = [s for s in shapes if s in PERFORM]
    if len(shapes) == 1:
        return f"{shapes[0]}+{shapes[0]}" if players == 1 else shapes[0]
    if len(shapes) == 2:
        return "+".join(sorted(shapes))
    return None


@dataclass
class Performance:
    """One motion being flown: from where, which way the casters face, and
    how far along (its clock stops while a flip waits or happens)."""

    motion: Motion
    origin: np.ndarray  # Room: the spot it hovers over, at its hover height.
    right: np.ndarray  # Room, unit, level: the casters' right...
    forward: np.ndarray  # ...and away from them.
    scale: float = 1.0
    pace: float = 1.0  # Under 1: flown slower (the power limit allows no more), the same shape.
    clock: float = 0.0
    flips_done: int = 0
    waiting_since: float | None = None  # A flip is due but not yet safe.
    hop_at: float | None = None  # Motion time a hop (in place of a flip) began.

    def to_room(self, offset: np.ndarray) -> np.ndarray:
        """A stage offset (right, up, forward) as a room vector."""
        return self.right * offset[0] + np.array((0.0, offset[1], 0.0)) + self.forward * offset[2]

    def advance(self, dt: float) -> None:
        self.clock += dt * self.pace

    def target(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The spot now, in the room: position, velocity and acceleration."""
        here, vel, acc = self.motion.moving(self.clock)
        if self.hop_at is not None and 0.0 <= self.clock - self.hop_at <= HOP_SECONDS:
            w = math.pi / HOP_SECONDS
            u = (self.clock - self.hop_at) * w
            here = here + np.array((0.0, HOP_HEIGHT * math.sin(u), 0.0))
            vel = vel + np.array((0.0, HOP_HEIGHT * w * math.cos(u), 0.0))
            acc = acc + np.array((0.0, -HOP_HEIGHT * w * w * math.sin(u), 0.0))
        k, pace = self.scale, self.pace
        return (self.origin + self.to_room(here * k), self.to_room(vel * k * pace),
                self.to_room(acc * k * pace * pace))

    def flip_due(self) -> np.ndarray | None:
        """The room direction of a flip that is due now, if one is."""
        flips = self.motion.flips
        if self.flips_done < len(flips) and self.clock >= flips[self.flips_done][0] - 1e-9:
            carry = self.to_room(flips[self.flips_done][1])
            carry[1] = 0.0
            return carry / max(1e-9, float(np.linalg.norm(carry)))
        return None

    def flip_flown(self) -> None:
        """The flip due was flown: where it carries the drone along the path
        (through a hoop), the path goes on from where it lands."""
        skips = self.motion.skips
        skip = skips[self.flips_done] if self.flips_done < len(skips) else None
        self.flips_done += 1
        self.waiting_since = None
        if skip is not None:
            self.clock = max(self.clock, skip)

    def flip_skipped(self) -> None:
        """The flip due was not flown: the path goes on without it."""
        self.flips_done += 1
        self.waiting_since = None

    @property
    def carries_along(self) -> bool:
        """The flip due carries the drone along the path (through a hoop)."""
        skips = self.motion.skips
        return self.flips_done < len(skips) and skips[self.flips_done] is not None

    @property
    def done(self) -> bool:
        return self.clock >= self.motion.seconds and self.flips_done >= len(self.motion.flips)

    def path_points(self, step: float = 0.1) -> list[np.ndarray]:
        """The whole path in the room, for checking it is clear."""
        count = max(1, int(self.motion.seconds / step))
        return [self.origin + self.to_room(self.motion.at(i * step) * self.scale) for i in range(count + 1)]


def stage(drone: np.ndarray, casters: list[np.ndarray], fallback: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The casters' right, and forward (from them toward the drone), level and
    unit. With no casters seen, `fallback` is the way they face."""
    forward = None
    if casters:
        middle = np.mean(np.asarray(casters, float), axis=0)
        away = np.asarray(drone, float) - middle
        away[1] = 0.0
        if float(np.linalg.norm(away)) > 0.3:
            forward = away / float(np.linalg.norm(away))
    if forward is None:
        forward = np.asarray(fallback, float).copy()
        forward[1] = 0.0
        size = float(np.linalg.norm(forward))
        forward = forward / size if size > 1e-6 else np.array((0.0, 0.0, 1.0))
    # Right, seen from behind the casters: forward x up.
    return np.array((-forward[2], 0.0, forward[0])), forward


# ---------------------------------------------------------------- A turning hoop

# Through a hoop that turns: it rides on Gita, which turns in place while the
# Spells page is open (2026-11-29). The drone waits beside it, outside the
# ring's sweep, until the hoop is about to face it; flies straight through its
# centre (following the centre as it moves), timed so the hoop faces it as it
# crosses; waits on the far side, outside the sweep, until the hoop faces it
# again (half a turn later: a ring has two faces); flies back through it the
# same way; and home.
HOOP_STILL = math.radians(3.0)  # rad/s: a hoop turning slower than this counts as still.
HOOP_SWEEP_CLEAR = 0.4  # Metres the drone keeps outside the ring's sweep, waiting and going round.
HOOP_RADIUS = 0.35  # Metres: a ring's radius when it is not known (hoop 58 measured 0.32).
HOOP_GO_WITHIN = math.radians(8.0)  # It goes when the hoop will face it, at the crossing, to within this...
HOOP_ABORT = math.radians(25.0)  # ...and turns back, before the sweep, if it will be further off than this.
HOOP_WAIT_EXTRA = 4.0  # Seconds beyond half a turn it waits before giving up.
# The pass is timed as it goes: until the drone reaches the ring's sweep, the
# path speeds up or slows down (within these) so that the drone itself, not
# its target, crosses as the hoop faces it. On 2026-11-29 the drone ran ahead
# of its target and crossed 0.4-0.7 s early, the hoop 32-37 degrees off square.
HOOP_RETIME = (0.6, 1.6)


def _level_yaw(v) -> float:
    """Which way a direction points, about the vertical (0 along +z, + toward +x)."""
    return math.atan2(float(v[0]), float(v[2]))


def _half_turn(a: float) -> float:
    """An angle as the nearer of a ring's two faces sees it: within -90..90 degrees."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


class TurnTracker:
    """Where a hoop is and how fast it turns about the vertical, from its
    centre and normal over the last moment or two."""

    WINDOW = 1.5  # Seconds of history the rate is fitted to.

    def __init__(self) -> None:
        self.samples: deque[tuple[float, float]] = deque()
        self.centre: np.ndarray | None = None
        self.normal: np.ndarray | None = None
        self.radius = HOOP_RADIUS
        self.seen_at = -math.inf

    def add(self, t: float, centre, normal, radius: float | None = None) -> None:
        n = np.asarray(normal, float)
        self.centre, self.normal, self.seen_at = np.asarray(centre, float), n, t
        if radius:
            self.radius = float(radius)
        if math.hypot(n[0], n[2]) < 0.3:
            return  # Lying nearly flat: its turn about the vertical is not seen.
        doubled = 2.0 * _level_yaw(n)  # Doubled, so that its two faces count alike.
        if self.samples:
            last = self.samples[-1][1]
            doubled = last + (doubled - last + math.pi) % (2 * math.pi) - math.pi
        self.samples.append((t, doubled))
        while self.samples and t - self.samples[0][0] > self.WINDOW:
            self.samples.popleft()

    @property
    def rate(self) -> float:
        """rad/s about the vertical (+: as a yaw increases), 0 until known."""
        if len(self.samples) < 5 or self.samples[-1][0] - self.samples[0][0] < 0.5:
            return 0.0
        t, a = np.array(self.samples).T
        return float(np.polyfit(t - t[0], a, 1)[0]) / 2.0

    def facing(self, away: np.ndarray) -> float:
        """How far (rad) the hoop's face is turned from square to `away`."""
        if self.normal is None:
            return math.pi / 2
        return _half_turn(_level_yaw(self.normal) - _level_yaw(away))


@dataclass
class TurningHoop(Performance):
    """The pass through a turning hoop and back: approach, wait, through,
    beyond (a flip, if wanted), wait, back through, home. Its places follow
    the hoop's centre live, and each crossing is timed to the hoop's turn."""

    tracker: TurnTracker = field(default_factory=TurnTracker)
    away: np.ndarray = field(default_factory=lambda: np.array((0.0, 0.0, -1.0)))  # From the hoop to the drone's side.
    reach: float = 0.75  # Metres from the hoop's centre where it waits (outside the ring's sweep).
    flip: str = "off"
    phase: str = "approach"
    t_phase: float = 0.0  # Motion seconds into the phase.
    side: int = 1  # Which side of the hoop it is on: +1 its own (where it started), -1 beyond.
    passes: int = 0  # Times through the hoop.
    waited: float = 0.0
    flip_state: str = "none"  # none, flown or skipped.
    news: str | None = None  # Something for the page to say.
    drone: np.ndarray | None = None  # Where the drone is (the fleet keeps this up to date).
    pace_now: float = 1.0  # The pass's own retiming, while it closes on the hoop.
    _from: np.ndarray | None = None  # Where a retreat began.
    _last_pred: float | None = None

    @classmethod
    def make(cls, name: str, origin: np.ndarray, right: np.ndarray, forward: np.ndarray,
             tracker: TurnTracker, flip: str = "off") -> "TurningHoop":
        away = np.asarray(origin, float) - tracker.centre
        away[1] = 0.0
        size = float(np.linalg.norm(away))
        away = away / size if size > 1e-6 else -np.asarray(forward, float)
        motion = Motion("hoop", name, [])
        return cls(motion, np.asarray(origin, float), right, forward, tracker=tracker, away=away,
                   reach=max(HOOP_APPROACH, tracker.radius + HOOP_SWEEP_CLEAR),
                   flip="after" if flip in ("after", "through") else "off")

    # Where it goes.

    def _height(self) -> float:
        return float(min(1.6, max(0.7, self.tracker.centre[1])))

    def _point(self, s: float) -> np.ndarray:
        """On the line through the hoop's centre along `away`: + on the drone's own side."""
        c = self.tracker.centre
        return np.array((c[0] + self.away[0] * s, self._height(), c[2] + self.away[2] * s))

    def _round(self, angle: float) -> np.ndarray:
        c = self.tracker.centre
        return np.array((c[0] + self.reach * math.sin(angle), self._height(), c[2] + self.reach * math.cos(angle)))

    def _seconds(self, phase: str) -> float:
        if phase in ("approach", "home"):
            return _seconds_for(float(np.linalg.norm(self._point(self.reach) - self.origin)), HOOP_SPEED)
        if phase == "through":
            return _seconds_for(2 * self.reach, HOOP_THROUGH_SPEED)
        if phase == "retreat":
            return _seconds_for(float(np.linalg.norm(self._point(self.side * self.reach) - self._from)), HOOP_SPEED)
        if phase == "beyond":
            return FLIP_SETTLE + FLIP_RECOVER if self.flip == "after" else 0.5
        if phase == "round":
            return _seconds_for(math.pi * self.reach, HOOP_SPEED)
        return math.inf  # Waiting: until the hoop is about to face it.

    def _along(self, t: float) -> float:
        """Where on the line a pass is, t into it: from this side to the other."""
        span = self._seconds("through")
        return self.side * self.reach * (1.0 - 2.0 * minimum_jerk(t / span))

    def _at(self, phase: str, t: float) -> np.ndarray:
        span = self._seconds(phase)
        e = minimum_jerk(t / span) if math.isfinite(span) and span > 0 else 1.0
        wait_at = self._point(self.side * self.reach)
        if phase == "approach":
            return self.origin + (self._point(self.reach) - self.origin) * e
        if phase == "home":
            return self._point(self.reach) + (self.origin - self._point(self.reach)) * e
        if phase == "retreat":
            return self._from + (wait_at - self._from) * e
        if phase == "through":
            return self._point(self._along(t))
        if phase == "round":  # Only if the hoop would not face it again: round it, from beyond.
            start = _level_yaw(-self.away)
            way = 1.0 if self.tracker.rate >= 0 else -1.0
            return self._round(start + way * math.pi * e)
        if phase == "done":
            return self.origin.copy()
        return wait_at  # Waiting, or beyond.

    # As a Performance.

    def advance(self, dt: float) -> None:
        rate, facing = self.tracker.rate, self.tracker.facing(self.away)
        span = self._seconds(self.phase)
        if self.phase == "through" and self.t_phase < span / 2:
            self.pace_now = self._retime(rate, facing, span)
        else:
            self.pace_now = 1.0
        step = dt * self.pace * self.pace_now
        self.t_phase += step
        self.clock += step
        if self.phase == "wait":
            self.waited += dt
            if self._decide(rate, facing):
                self._enter("through")
            elif self.waited > (math.pi / max(abs(rate), HOOP_STILL) + HOOP_WAIT_EXTRA):
                if self.side > 0:
                    self.news = f"{self.motion.name}: the hoop never turned to face the drone, so it came home"
                    self._enter("home")
                else:
                    self.news = f"{self.motion.name}: the hoop never turned to face it again, so it came round it"
                    self._enter("round")
            return
        if self.phase == "through" and self.t_phase < span / 2:
            # Before it reaches the ring's sweep, it turns back if the hoop will not face it.
            if abs(self._along(self.t_phase)) > self.tracker.radius + 0.1 and abs(rate) >= HOOP_STILL:
                pred = _half_turn(facing + rate * self._to_crossing(span))
                if abs(pred) > HOOP_ABORT:
                    self._from = self._at("through", self.t_phase)
                    self.news = f"{self.motion.name}: the hoop turned off line, so it backed off to try again"
                    self._enter("retreat")
                    return
        if self.phase == "beyond" and self.flip == "after" and self.flip_state == "none":
            return  # The flip (or its skipping) comes first: see flip_due.
        if self.t_phase >= span:
            if self.phase == "through":
                self.passes += 1
                self.side = -self.side
                self._enter("beyond" if self.passes == 1 else "home")
            else:
                following = {"approach": "wait", "retreat": "wait", "beyond": "wait", "round": "home",
                             "home": "done"}.get(self.phase)
                if following:
                    if self.phase == "round":
                        self.side = 1
                    self._enter(following)

    def _enter(self, phase: str) -> None:
        self.phase, self.t_phase = phase, 0.0
        if phase == "wait":
            self.waited, self._last_pred = 0.0, None

    def _to_crossing(self, span: float) -> float:
        """Seconds until the drone itself crosses the hoop: its target's time
        to the crossing, and how far behind (or ahead of) its target it is."""
        left = max(0.0, span / 2 - self.t_phase) / max(self.pace, 1e-6)
        if self.drone is None or not self.phase == "through":
            return left
        target = self._along(self.t_phase)
        speed = abs(self._along(self.t_phase + DIFF_STEP) - self._along(self.t_phase - DIFF_STEP)) / (2 * DIFF_STEP)
        here = float((np.asarray(self.drone, float) - self.tracker.centre) @ self.away)
        behind = (here - target) * self.side  # Metres it trails its target (negative: ahead of it).
        return max(0.0, left + behind / max(speed * self.pace, 0.15))

    def _retime(self, rate: float, facing: float, span: float) -> float:
        """How fast to run the pass now, so the drone crosses as the hoop faces it."""
        if abs(rate) < HOOP_STILL:
            return 1.0
        square_in = -facing / rate  # Seconds until the hoop is square to the line...
        if square_in < 0:
            square_in += math.pi / abs(rate)  # ...its next face, if that one has gone by.
        to_cross = self._to_crossing(span)
        if square_in < 1e-3:
            return HOOP_RETIME[1]
        return float(min(HOOP_RETIME[1], max(HOOP_RETIME[0], to_cross / square_in)))

    def _decide(self, rate: float, facing: float) -> bool:
        """Whether to go now: the hoop will face it as it crosses."""
        if abs(rate) < HOOP_STILL:
            return abs(facing) < HOOP_ABORT  # A still hoop (Gita stopped): go if it faces it.
        crossing = self._seconds("through") / 2 / max(self.pace, 1e-6)
        pred = _half_turn(facing + rate * crossing)
        last, self._last_pred = self._last_pred, pred
        crossed = last is not None and last * pred < 0 and abs(pred - last) < math.pi / 2
        return abs(pred) <= HOOP_GO_WITHIN or (crossed and abs(pred) < HOOP_ABORT)

    def target(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, phase = DIFF_STEP, self.phase
        span = self._seconds(phase)
        t = self.t_phase
        if not math.isfinite(span):
            return self._at(phase, t), np.zeros(3), np.zeros(3)
        before, here, after = (self._at(phase, min(span, max(0.0, x))) for x in (t - h, t, t + h))
        k = self.pace * self.pace_now
        return here, (after - before) / (2 * h) * k, (after - 2 * here + before) / (h * h) * k * k

    def flip_due(self) -> np.ndarray | None:
        if self.phase == "beyond" and self.flip == "after" and self.flip_state == "none" and self.t_phase >= FLIP_SETTLE:
            return self.side * self.away  # Onward, away from the hoop (it is beyond it now).
        return None

    def flip_flown(self) -> None:
        self.flip_state, self.flips_done, self.waiting_since = "flown", self.flips_done + 1, None

    def flip_skipped(self) -> None:
        self.flip_state, self.flips_done, self.waiting_since = "skipped", self.flips_done + 1, None

    @property
    def carries_along(self) -> bool:
        return False

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def debug(self) -> dict:
        """For flight recordings: where in the pass it is, and the hoop as it sees it."""
        return {"phase": self.phase, "t": round(self.t_phase, 3), "side": self.side, "passes": self.passes,
                "paceNow": round(self.pace_now, 3), "rate": round(math.degrees(self.tracker.rate), 2),
                "facing": round(math.degrees(self.tracker.facing(self.away)), 2),
                "centre": [round(float(v), 4) for v in self.tracker.centre]}

    def path_points(self, step: float = 0.1) -> list[np.ndarray]:
        """Out, through, back through, home (the way round, too, should the
        hoop not face it again)."""
        points = []
        for phase, side in (("approach", 1), ("through", 1), ("through", -1), ("round", -1), ("home", 1)):
            self.side = side
            span = self._seconds(phase)
            count = max(1, int(span / step))
            points += [self._at(phase, span * i / count) for i in range(count + 1)]
        self.side = 1
        return points
