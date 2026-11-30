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

# The two upright planes a shape can stand in, each named by the way it faces
# (its normal). The spellbook names them as the casters do, Z up: the XZ plane
# faces the casters (right and up), the YZ plane is side-on to them (forward
# and up). Nothing is flown flat: a level shape at the casters' eye height
# looks to them like sliding about (the Slalom, 2026-11-29).
FACING = (0.0, 0.0, 1.0)
SIDE_ON = (1.0, 0.0, 0.0)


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

    def flip(self, carry: Point = (0.0, 0.0, 1.0)) -> "Path":
        """Hover still, flip (carried toward `carry`), then come back to the path."""
        self.hold(FLIP_SETTLE)
        self.flips.append((self.t, np.asarray(carry, float)))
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
        return Motion(self.key, self.name, self.pieces, self.flips)


def triangle(side: float, turn: float = 0.0, plane: Point = FACING, shift: float = 0.0) -> list[Point]:
    """A triangle standing upright, point at the top, centred on the spot:
    the top corner first, then round to it again. In the plane facing the
    casters (`FACING`: right and up), or side-on to them (`SIDE_ON`: forward
    and up, moved `shift` metres away from them). Turned by `turn`, anticlockwise
    as the casters see it (a sixth of a turn puts the point at the bottom)."""
    radius = side / math.sqrt(3)
    corners = []
    for k in range(4):
        angle = math.pi / 2 + turn + 2 * math.pi * k / 3
        across, up = radius * math.cos(angle), radius * math.sin(angle)
        corners.append((across, up, 0.0) if plane == FACING else (0.0, up, across + shift))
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
    # The triangles stand upright: their slanted sides are paced by how fast
    # the drone climbs (0.5 m/s at most), not by how fast it slides.
    small = triangle(0.6)
    m["triangle"] = Path("triangle", "Flies a triangle").to(1.4, small[0]).polygon(small[1:], 2.0).to(1.4, (0, 0, 0))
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
    big, turned = triangle(0.8), triangle(0.8, turn=math.pi / 3)
    m["triangle+triangle"] = (Path("triangle+triangle", "Triangle Spin").to(1.8, big[0]).polygon(big[1:], 2.6)
                              .to(1.5, turned[0]).polygon(turned[1:], 2.6).to(1.5, (0, 0, 0)))
    m["circle+circle"] = Path("circle+circle", "Double Loop").loop(12.0, 0.35, 0.25, turns=2)

    # Two different spells.
    m["hline+vline"] = Path("hline+vline", "Figure Eight").curve(10.0, _sideways_eight(0.5, 0.22))
    weave = triangle(0.7)
    m["hline+triangle"] = (Path("hline+triangle", "Slalom").to(1.6, weave[0])
                           .polygon(weave[1:], 3.8, weave=0.1).to(1.6, (0, 0, 0)))
    m["circle+hline"] = (Path("circle+hline", "Barrel Roll").to(1.4, (-0.3, 0, 0))
                         .loop(6.0, 0.25, 0.2, travel=(0.4, 0, 0)).to(2.0, (0, 0, 0)))
    # Side-on to the casters, its near corner straight below the spot, so
    # it never comes nearer them: up and away to its peak, down, out, and up.
    climb = triangle(0.7, plane=SIDE_ON, shift=0.35)
    m["triangle+vline"] = (Path("triangle+vline", "Rising Triangle").to(1.6, climb[0])
                           .polygon(climb[1:], 2.3).to(1.6, (0, 0, 0)))
    m["circle+vline"] = (Path("circle+vline", "Pop Loop").to(1.1, (0, 0.3, 0)).loop(5.0, 0.3, 0.2)
                         .to(1.4, (0, 0, 0)))
    trick = triangle(0.7)
    m["circle+triangle"] = (Path("circle+triangle", "Trick Triangle").to(1.6, trick[0])
                            .polygon(trick[1:], 2.3, loop_at=1).to(1.6, (0, 0, 0)))

    # A hoop: out through it, away from the casters, and back.
    m["hoop"] = Path("hoop", "Flies through the hoop").to(3.2, (0, 0, 1.2)).hold(0.6).to(3.2, (0, 0, 0))
    return {key: path.build() for key, path in m.items()}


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
                 centre: np.ndarray, normal: np.ndarray) -> Motion:
    """The path through a hoop at centre, square to normal (room, Y up),
    for a drone hovering at origin, in the stage frame Performance flies."""
    normal = np.asarray(normal, float) / max(1e-9, float(np.linalg.norm(normal)))
    centre = np.asarray(centre, float)
    if float(normal @ (origin - centre)) < 0:
        normal = -normal  # Approach from the drone's side.
    near, far = centre + normal * HOOP_APPROACH, centre - normal * HOOP_APPROACH

    def stage_of(point: np.ndarray) -> tuple[float, float, float]:
        d = point - origin
        return (float(d @ right), float(d[1]), float(d @ forward))

    a, b = stage_of(near), stage_of(far)
    reach = float(np.linalg.norm(near - origin))
    path = Path("hoop", name)
    path.to(_seconds_for(reach, HOOP_SPEED), a)
    path.to(_seconds_for(2 * HOOP_APPROACH, HOOP_THROUGH_SPEED), b).hold(0.5)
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
