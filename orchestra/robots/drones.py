"""CoDrone EDU fleet: up to three drones, flown together from the dashboard.

Each drone is reached through its own controller, plugged into this laptop over
USB (the red cable), using the ``codrone_edu`` library. The library's Swarm class
is built for scripts: it pauses for Enter, runs a fresh event loop per call, and
blocks for seconds on takeoff. So each drone gets a plain ``Drone`` object and a
thread of its own, and only that thread ever touches its serial port.

Sticks are fractions, -1..1, and become the library's -100..100 powers only at
the wire, after the power cap. Signs follow the library: +roll moves right,
+pitch moves forward, +yaw turns left, +throttle climbs.

The drones fly in Position mode, which the library sets on connect. With every
stick at zero they hold their place using the optical-flow sensor, so "no
command" means hover, the way it means "stand still" for Gita.

This is a software stop. It depends on this laptop, the USB link and the radio
link all working, so it does not replace staying ready to catch, or to switch a
drone off by hand.
"""

from __future__ import annotations

import asyncio
import importlib
import itertools
import logging
import math
import threading
from collections import deque
import time
from dataclasses import asdict, dataclass
from typing import Callable, Protocol

import numpy as np

from ..conductor.gesture import WandFeatures
from ..conductor.score import Music
from ..config import Settings
from .control import FlightController
from .formation import (CRIT_SECONDS, D_CRIT, D_SAFE, GITA_CLEARANCE, GITA_RADIUS, Fix, Formation, Pilot, forward_of,
                        right_of)
from .spellflight import (HOOP_FLIPS, HOOP_STILL, MOTIONS, RISE_SPEED, SPELL_HEIGHT, Performance, TurningHoop,
                          TurnTracker, pace_for, stage, straight_pass, through_hoop)

log = logging.getLogger(__name__)

MODES = ("off", "teleop", "wand", "spells")
WAND_STYLES = ("dance", "follow", "formation")
MAX_DRONES = 3

# The Swarm library's colour order, so each drone and its controller light up
# to match the colour the dashboard shows for it.
COLORS = [
    {"name": "Red", "rgb": (255, 0, 0)},
    {"name": "Blue", "rgb": (25, 116, 210)},
    {"name": "Orange", "rgb": (255, 140, 0)},
]

SIM_ROW_Z = 3.2

# USB vendor ids the library recognises as a CoDrone EDU controller.
CONTROLLER_VIDS = (1155, 6790)
# Reachy Mini Lite's motor board (1a86:55d3) shares vendor 6790. Opened as a
# controller, it was held by the dashboard, so Reachy's daemon could not reach
# its motors (2026-11-29: "Invalid argument").
NOT_CONTROLLERS = ((0x1A86, 0x55D3),)

# Power is the share of full stick the dashboard may ever send. The ceiling is
# enforced here, not only on the slider.
MIN_POWER = 0.1
MAX_POWER = 1.0  # Full stick. Above HIGH_POWER the page warns: the drones get fast.
HIGH_POWER = 0.6

COMMAND_TIMEOUT = 0.3  # Seconds a stick command stays valid, as for Gita.
STICK_RISE = 3.0  # Fraction of full stick per second when speeding up.
STICK_FALL = 8.0  # And when easing off, which should be quicker.
# Height mode's controller asks for what the drone should do now, and its model
# counts on it arriving: easing a throttle reversal in at the rate above added
# 0.4 s of lag (in simulation, height error 23 cm against 18 at these).
CONTROL_RISE = 15.0
CONTROL_FALL = 20.0
DEAD_ZONE = 0.22  # Fraction of the conducting space that commands nothing.

FLOURISH_SECONDS = 1.8  # How long each drone twirls when a flourish fires.
FLOURISH_STAGGER = 0.3  # Seconds between drones, so the twirl ripples across.
FLOURISH_YAW = 0.9
# Backflips, when the conductor draws circles. A flip drops the drone and
# carries it back, so each needs height, charge and clear air behind it.
# Measured in the Kitchen: a clean flip from a steady hover dropped 0.14 m and
# carried the drone 0.48 m. One started while still climbing fast rose, fell
# 0.9 m to just off the floor and ended 1.4 m away. So: steady first, and high.
FLIP_MIN_HEIGHT = 1.1  # Metres up before it may flip.
FLIP_CLIMB_TO = 1.3  # A drone lower than that climbs to here first...
FLIP_CLIMB_SECONDS = 4.0  # ...and settles, for this long at most.
# Below this the drone's own firmware seems to refuse flips (one at 46% did
# nothing). The dashboard tries anyway and says so; it costs only a moment.
FLIP_LOW_BATTERY = 50
FLIP_TRAVEL = 0.6  # Metres back it may land from where it started.
FLIP_STEADY = 0.25  # m/s: it must be this still (any direction) to flip.
FLIP_CLEARANCE = 0.6  # Metres from that landing spot to any other drone...
FLIP_CONDUCTOR = 1.0  # ...and to the conductor's wand.
FLIP_SECONDS = 1.2  # A flip itself: no steering meanwhile. Not longer, or a bad
# landing goes uncorrected (the hold and height pick it up straight after).
FLIP_STAGGER = 0.5  # Seconds between drones, so they go one after another.
FLIP_COOLDOWN = 5.0  # Per drone: circling on and on flips each this often at most.
# Which way a flip carries the drone, in its own frame, by the library's flight event.
FLIP_EVENTS = {"rear": "FlipRear", "front": "FlipFront", "left": "FlipLeft", "right": "FlipRight"}
# Spells (the Spells page): one drone flies the casters' spells. Its flips are
# spaced by the motions themselves (a Double Flip's two come 3 s apart)...
SPELL_FLIP_COOLDOWN = 2.0
SPELL_FLIP_WAIT = 1.5  # ...and one not yet steady may wait this long before it is skipped.
# Under this battery (percent, as last reported) a spell's flip is not sent: a
# CoDrone will not flip much under 50% (on 2026-11-28 every flip at 28-30% was
# refused, and only sagged it 25 cm while it was left to its flip). It hops
# instead. Between this and 50% it still tries.
SPELL_FLIP_BATTERY = 40
# A flip at the hoop (after it, or through it) is only tried from this much
# battery (percent, as last reported); under it the drone flies on without.
HOOP_FLIP_BATTERY = 50
# A flip through a hoop goes only as the drone faces: front, back, left or
# right. It is flown only when one of those is this close to the way through
# (degrees); else the drone flies through instead.
HOOP_FLIP_AIM = 20.0
# Metres a spell's path keeps from each caster's wand; or, from a caster who
# stands closer than that to where the drone hovers, no nearer than they are.
# (0.9 refused everything on 2026-11-28: the caster stood 0.89 m off.)
SPELL_PEOPLE = 0.6
# And from other drones: a flying one D_SAFE; one parked on the floor only this
# (not straight over it), since the spells' drone passes a metre above it.
SPELL_PARKED = 0.35
SPELL_NOTE_SECONDS = 8.0  # How long the Spells page shows why a spell was not flown as cast.

LOW_BATTERY = 20  # Percent. Takeoff is refused below this.
SEND_HZ = 20.0
STATUS_INTERVAL = 0.5
# After a takeoff command the drone runs its own takeoff for a few seconds.
# Flight commands sent meanwhile cut the drone's replies off (seen in a real
# session: every drone went silent while they were streamed, and spoke again
# only when they stopped), so nothing is sent until it is done, as the
# codrone_edu library's own takeoff does.
TAKEOFF_QUIET_SECONDS = 4.0
# A drone that has not answered a state request for this long is not reachable,
# and its last known state must not be shown as if it were current.
NO_REPLY_SECONDS = 1.5
# Stop and land are repeated until a fresh reply shows they took, because a
# single radio packet can be lost. These bound how long each is repeated for.
KILL_REPEAT_SECONDS = 5.0
LAND_REPEAT_SECONDS = 4.0
LAND_RESEND_INTERVAL = 0.2

FLYING_STATES = ("takeoff", "flight", "flip", "reverse")

# In wand mode, starting to conduct launches every landed drone, and a piece
# that has gone quiet this long lands the ones it launched.
AUTO_LAND_SECONDS = 8.0
# A drone conducting would launch but cannot yet (too near Gita, say) is tried
# again this often while the music plays, and takes off once it can. (It was
# tried only as the music started: once refused, it stayed down however long
# the conductor went on.)
AUTO_RETRY_SECONDS = 1.0
# How near Gita a drone may take off, centre to centre: closer than the 0.8 m
# kept clear in flight, at the user's word (0.5-0.6 m is fine). A takeoff can
# slide 20-50 cm before any stick reaches it, so watch the first ones.
GITA_TAKEOFF_RADIUS = 0.5
# What the wand does to the drones in the mocap formation:
#   height  they hold their spots and ride at the wand tip's height
#   dances  the tempo's dances (carousel, weave, helix), at the tip's height
CHOREOGRAPHIES = ("height", "dances")
# Height mode: altitude steered straight from the mocap.
# The wand's up-and-down range maps onto a band of heights the conductor sets:
# the bottom of their recent motion to the band's lowest, the top to its
# highest, so even a small wave sweeps the drones through the whole band.
# Metres: the band may be set anywhere inside this. Not lower than 0.3: near
# the floor the drones' own downwash pushes them about (one sank to 7 cm with
# the band at 0.2) and the position hold cannot keep them in place.
HEIGHT_LIMITS = (0.3, 1.8)
HEIGHT_WINDOW = 6.0  # Seconds of tip history that set "bottom" and "top".
HEIGHT_MIN_SPAN = 0.15  # Metres: a narrower range is a held wand, read as the middle.
HEIGHT_SMOOTHING = 0.12  # Seconds: follow the gesture's motion, not its jitter.
HEIGHT_SPEED = 1.0  # m/s the height being flown to may move.
HEIGHT_TAKEOFF_SPACING = 0.4  # Metres between drones to take off in Height mode.
HEIGHT_POWER = 0.6  # Throttle cap in Height mode; the power limit still caps the rest.
# Holding each drone over its spot, and its height, is control.py's work: a
# model of each drone, learnt as it flies, steers it from the mocap.
# Following Gita (switched on and off by a stab of the wand). Each flying drone
# rides a spot on a small ring above Gita, matched to the drones so their paths
# in do not cross, high enough to be over Gita safely and each a little higher
# than the last. It climbs to that height on the spot before moving in over
# Gita, and when following ends it flies home at that height, coming down only
# once it is clear of Gita.
RIDE_SPOTS = {1: ((0.0, 0.0),), 2: ((-0.3, 0.0), (0.3, 0.0)),
              3: tuple((0.35 * math.cos(a), 0.35 * math.sin(a)) for a in (math.pi / 2, math.pi * 7 / 6, math.pi * 11 / 6))}
RIDE_STEP = 0.1  # Metres between the drones' heights above Gita.
RIDE_CLIMBED = 0.1  # Within this of its riding height, a drone may move in over Gita.
RIDE_HOME = 0.15  # Metres from its own spot that count as home again.
GITA_SMOOTHING = 0.1  # Seconds: Gita's speed is smoothed over this before the drones match it...
GITA_TURN_SMOOTHING = 0.25  # ...and its acceleration over this.
LOST_HOVER_SECONDS = 0.4
LOST_LAND_SECONDS = 2.5
DANCE_FADE_BEATS = 8  # Open-loop dances grow in over this, spiralling out from the spot.
OPEN_LOOP_CLIMB = 0.5  # m/s of wand rise that asks an open-loop drone for full climb.

# Real drones with a mocap scene take off one at a time, so the cluster of
# markers that rises can be matched to the drone that was told to.
TAKEOFF_STAGGER = 2.5
BIND_RISE = 0.12  # Metres a cluster must climb to count as taking off.
# A drone's rigid body that Motive was not tracking at its takeoff, first seen
# this high up (metres) while the drone waits to be found, is taken for it.
BIND_IN_AIR = 0.3
# A mocap scene cluster this near (metres) a drone followed by its rigid body
# is that drone, not another: the scene can capture a rigid body's own labeled
# markers (it did on 2026-11-28, and every spell was then refused as "a parked
# drone is in the way", the drone being in its own way).
SAME_DRONE = 0.25
# When Motive loses a drone's rigid body (too few of its markers in view to
# solve it), the drone is followed by its markers that are still seen, loose:
# those near where it was heading (within FOLLOW_GATE, growing FOLLOW_GROW a
# second while it is unseen, to FOLLOW_GATE_MAX), at least 2 of them close
# together (FOLLOW_CLUSTER), or 1 right where it was expected (FOLLOW_ONE).
# On 2026-11-28 Motive lost Red's rigid body for 90 s while 2-3 of its markers
# went on being seen, and nothing steered it all that time.
FOLLOW_GATE = 0.15
FOLLOW_GROW = 0.3
FOLLOW_GATE_MAX = 0.5
FOLLOW_CLUSTER = 0.08
FOLLOW_ONE = 0.06
# A spell under way while the drone has been unseen this long is dropped: when
# it is seen again it flies the latest spell cast, not one left half-flown.
SPELL_UNSEEN_DROP = 3.0
BIND_TIMEOUT = 5.0


@dataclass(slots=True)
class Sticks:
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    throttle: float = 0.0

    def clamped(self, limit: float = 1.0) -> "Sticks":
        return Sticks(*(_limit(value, limit) for value in self.values()))

    def values(self) -> tuple[float, float, float, float]:
        return self.roll, self.pitch, self.yaw, self.throttle

    def powers(self, cap: float, throttle_cap: float | None = None) -> tuple[int, int, int, int]:
        """What goes on the wire: whole-number percent, inside the power cap.
        Throttle may have a cap of its own (Height mode climbs harder than it
        may move sideways)."""
        caps = (cap, cap, cap, cap if throttle_cap is None else throttle_cap)
        return tuple(int(round(_limit(v, 1.0) * c * 100)) for v, c in zip(self.values(), caps))  # type: ignore[return-value]

    def capped(self, cap: float, throttle_cap: float) -> "Sticks":
        """Each stick clipped to its limit, not scaled by it."""
        return Sticks(_limit(self.roll, cap), _limit(self.pitch, cap), _limit(self.yaw, cap),
                      _limit(self.throttle, throttle_cap))


def _limit(value: float, bound: float) -> float:
    if not math.isfinite(value):
        return 0.0  # NaN passes every comparison, so it would pass the clamp.
    return max(-bound, min(bound, value))


def _approach(current: float, target: float, dt: float, rise: float = STICK_RISE, fall: float = STICK_FALL) -> float:
    slowing = abs(target) < abs(current) or current * target < 0
    step = (fall if slowing else rise) * dt
    if target > current:
        return min(target, current + step)
    return max(target, current - step)


class StickGate:
    """Every stick command for one drone passes through here.

    Like Gita's DriveGate it fails toward stopped: if nothing fresh arrives the
    sticks ease back to centre, and a centred drone hovers.
    """

    def __init__(self) -> None:
        self._target = Sticks()
        self._stamp = -math.inf
        self.output = Sticks()
        self.stale = True

    def command(self, sticks: Sticks, now: float) -> None:
        self._target = sticks.clamped()
        self._stamp = now

    def centre(self) -> None:
        self._target = Sticks()
        self._stamp = -math.inf
        self.output = Sticks()

    def step(self, dt: float, now: float, rise: float = STICK_RISE, fall: float = STICK_FALL) -> Sticks:
        self.stale = now - self._stamp > COMMAND_TIMEOUT
        target = Sticks() if self.stale else self._target
        self.output = Sticks(
            *(_approach(c, t, dt, rise, fall) for c, t in zip(self.output.values(), target.values()))
        )
        return self.output


def _outside_dead_zone(value: float) -> float:
    magnitude = max(0.0, abs(value) - DEAD_ZONE) / (1.0 - DEAD_ZONE)
    return math.copysign(magnitude, value)


def wand_sticks(
    wand: WandFeatures, music: Music, style: str, index: int, count: int, now: float
) -> Sticks | None:
    """What the wand asks of one drone. None means no valid command: it hovers.

    The drones are set out in a row facing away from the conductor, so the
    conductor's right is each drone's right.

    dance:  the drones bob up and down in time and sway side to side, each a
            little behind the one before, so the motion ripples along the row.
            Up and down cancel over two beats, so they stay roughly at height.
            This is the safer default near people.
    follow: the whole formation moves with the wand: raise it to climb, lower it
            to descend, move it right or left to slide, push it out or pull it in
            to fly forward or back.
    """
    if not wand.tracked:
        return None

    if style == "follow":
        return Sticks(
            roll=_outside_dead_zone(wand.lateral),
            pitch=_outside_dead_zone(wand.reach),
            throttle=_outside_dead_zone(wand.height),
        )

    if not music.playing or music.last_beat is None:
        return Sticks()
    return dance_sticks(dance_for(music.bpm), wand, music, index, count, now)


# How fast the conductor beats picks the dance, with the same edges and names
# as the mocap formation's patterns, so the two read alike.
DANCES = ("carousel", "weave", "helix")
SLOW_BPM = 85.0
FAST_BPM = 125.0
DANCE_HYSTERESIS = 5.0
DANCE_BLEND_SECONDS = 1.5
# Dances use most of the power limit. Small stick inputs fall inside the
# drone's own dead band and do nothing, which is how a dance at a quiet
# dynamic looked like no dance at all.
DANCE_FLOOR = 0.6


def dance_for(bpm: float, current: str | None = None) -> str:
    """The dance for a tempo. A dance holds until the tempo is clearly past its edge."""
    slow = SLOW_BPM + (DANCE_HYSTERESIS if current == "carousel" else -DANCE_HYSTERESIS if current in ("weave", "helix") else 0.0)
    fast = FAST_BPM + (-DANCE_HYSTERESIS if current == "helix" else DANCE_HYSTERESIS if current in ("weave", "carousel") else 0.0)
    return "carousel" if bpm < slow else "helix" if bpm > fast else "weave"


def dance_sticks(name: str, wand: WandFeatures, music: Music, index: int, count: int, now: float) -> Sticks:
    """One drone's sticks in an open-loop dance: what a drone does with no
    mocap to steer by. The moves are velocities, so each traces its shape by
    turning the sticks round, and every one cancels itself out over its cycle
    (as far forward as back, as far up as down), keeping the drone roughly
    where it started.

    carousel (slow)  big, slow circles, a breath up and down on top
    weave (medium)   a figure-eight, climbing over one crossing and dipping
                     under the other
    helix (fast)     quick circles with a climb and drop twice round each
    """
    # A running beat count. last_beat moves on every beat, so time since it only
    # spans one beat; without the count the moves would never swing back.
    beats = music.beats_heard + min(1.0, (now - music.last_beat) * music.bpm / 60.0)
    phase = 2 * math.pi * index / max(1, count)  # Neighbours a share of a turn apart.
    size = DANCE_FLOOR + (1.0 - DANCE_FLOOR) * max(wand.intensity, music.dynamics)
    yaw = max(0.0, (wand.intensity - 0.85) / 0.15) * 0.4  # Wild conducting: they turn too.

    if name == "carousel":
        angle = 2 * math.pi * beats / 8 + phase
        return Sticks(roll=size * math.cos(angle), pitch=size * math.sin(angle),
                      throttle=0.5 * size * math.sin(angle / 2 + phase))
    if name == "helix":
        angle = 2 * math.pi * beats / 4 + phase
        return Sticks(roll=size * math.cos(angle), pitch=size * math.sin(angle),
                      throttle=0.6 * size * math.cos(2 * angle), yaw=yaw)
    # weave: the velocity of a figure-eight (x = sin a, y = sin 2a), with
    # height following cos a, so it is high at one crossing and low at the other.
    angle = 2 * math.pi * beats / 8 + phase
    return Sticks(roll=size * math.cos(angle), pitch=size * math.cos(2 * angle),
                  throttle=-0.6 * size * math.sin(angle))


class DroneLink(Protocol):
    kind: str

    def send(self, powers: tuple[int, int, int, int], dt: float) -> None: ...

    def takeoff(self) -> None: ...

    def land(self) -> None: ...

    def kill(self) -> None: ...

    def identify(self) -> None: ...

    def flip(self, direction: str = "rear") -> None: ...

    def status(self) -> dict: ...

    def close(self) -> None: ...


def flip_carry(heading: float, direction: str) -> np.ndarray:
    """Which way (room, level, unit) a flip in this direction carries a
    drone facing heading. A backflip was measured carrying one about half a
    metre back; the others are taken to carry it the same way toward their side."""
    front, right = forward_of(heading), right_of(heading)
    return {"rear": -front, "front": front, "left": -right, "right": right}.get(direction, -front)


class SimulatedDrone:
    """A virtual drone, so the routine can be rehearsed with nothing plugged in."""

    kind = "sim"
    CLIMB = 0.8  # m/s at full throttle.
    SPEED = 1.0  # m/s at full roll or pitch.
    TURN = 3.0  # rad/s at full yaw.
    TAKEOFF_HEIGHT = 0.8
    CEILING = 2.2

    def __init__(self, index: int, count: int) -> None:
        # In a row 0.8 m apart, facing away from the conductor, far enough back
        # (1.2 m) that none starts inside the simulated Gita's keep-out.
        self.x = (index - (count - 1) / 2.0) * -0.8
        self.y = 0.0
        self.z = SIM_ROW_Z
        self.heading = 0.0  # Facing +z, the way the conductor faces.
        self.state = "ready"
        self.battery = 100
        self._flip_left = 0.0
        self._flip_carry = (0.0, -1.0)  # Which way (x, z) a flip carries it.
        # Tests set these to rehearse a drone whose stick works the other way.
        self.roll_sign = 1.0
        self.throttle_sign = 1.0

    def send(self, powers: tuple[int, int, int, int], dt: float) -> None:
        if self.state == "takeoff":
            self.y = min(self.TAKEOFF_HEIGHT, self.y + self.CLIMB * dt)
            if self.y >= self.TAKEOFF_HEIGHT:
                self.state = "flight"
            return
        if self.state == "landing":
            self.y = max(0.0, self.y - 0.5 * dt)
            if self.y == 0.0:
                self.state = "ready"
            return
        if self.state == "flip":
            # Over and back: it dips, then climbs back, carried backwards.
            whole = 1.0
            done = whole - self._flip_left
            step = min(dt, self._flip_left)
            self._flip_left -= step
            self.y += -0.3 * math.pi / whole * math.sin(2 * math.pi * done / whole) * step
            carried = 0.35 / whole * step
            self.x += self._flip_carry[0] * carried
            self.z += self._flip_carry[1] * carried
            if self._flip_left <= 0.0:
                self.state = "flight"
            return
        if self.state != "flight":
            return
        roll, pitch, yaw, throttle = (p / 100.0 for p in powers)
        roll *= self.roll_sign
        throttle *= self.throttle_sign
        self.heading += yaw * self.TURN * dt
        # Facing +z with y up, the drone's right is -x.
        forward = (math.sin(self.heading), math.cos(self.heading))
        right = (-forward[1], forward[0])
        self.x += (pitch * forward[0] + roll * right[0]) * self.SPEED * dt
        self.z += (pitch * forward[1] + roll * right[1]) * self.SPEED * dt
        self.y = max(0.2, min(self.CEILING, self.y + throttle * self.CLIMB * dt))

    def takeoff(self) -> None:
        if self.state == "ready":
            self.state = "takeoff"

    def land(self) -> None:
        if self.state in FLYING_STATES:
            self.state = "landing"

    def kill(self) -> None:
        self.state = "ready"
        self.y = 0.0

    def identify(self) -> None:
        pass

    def flip(self, direction: str = "rear") -> None:
        if self.state == "flight":
            self.state = "flip"
            self._flip_left = 1.0
            carry = flip_carry(self.heading, direction)
            self._flip_carry = (float(carry[0]), float(carry[2]))

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "ok": True,
            "detail": "Simulated drone",
            "state": self.state,
            "battery": self.battery,
            "height": self.y,
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "heading": self.heading,
            "port": None,
        }

    def close(self) -> None:
        pass


_library_lock = threading.Lock()


def load_library() -> tuple[type, type]:
    """Import codrone_edu without letting it break this server.

    On import, codrone_edu.drone replaces asyncio.sleep for the whole process
    with a version that calls checkInterrupt(), a function that only exists in
    Robolink's in-browser Python. Everywhere else it raises NameError, and the
    dashboard runs on asyncio, so the first sleep after the import crashed the
    server. Put the real sleep back straight away.

    Call this first from the event-loop thread (DroneFleet.connect does), so no
    coroutine can run during the moment the broken sleep is in place.
    """
    with _library_lock:
        real_sleep = asyncio.sleep
        try:
            drone = importlib.import_module("codrone_edu.drone")
            system = importlib.import_module("codrone_edu.system")
        finally:
            asyncio.sleep = real_sleep
    return drone.Drone, system.ModeFlight


def safe_receive(drone, on_error) -> None:
    """The library's serial receive loop, made to survive a bad packet.

    The library's own loop has no error handling, so one exception while
    decoding a packet ends the thread silently. The drone then never answers
    again and every later command, Kill included, looks as if it did nothing.
    This does the same work but reports the error and carries on.
    """
    from codrone_edu.protocol import DataType

    while drone._flagThreadRun:
        try:
            drone._bufferQueue.put(drone._serialport.read())
            if drone._flagCheckBackground:
                while drone.check() != DataType.None_:
                    pass
        except Exception as exc:
            on_error(exc)
            time.sleep(0.05)  # A gone port raises at once; don't spin.


def find_controllers() -> list[str]:
    """Serial ports with a CoDrone EDU controller on them, in a stable order."""
    from serial.tools import list_ports

    ports = [p.device for p in list_ports.comports()
             if p.vid in CONTROLLER_VIDS and (p.vid, p.pid) not in NOT_CONTROLLERS]
    return sorted(ports)


class UsbDrone:
    """A real drone, through its controller on one USB serial port.

    Commands from the engine only set fields here. The worker thread is the one
    place that talks to the serial port, so a slow call to one drone never holds
    up the engine or the other drones.
    """

    kind = "usb"

    def __init__(self, port: str, index: int) -> None:
        self.port = port
        self.index = index
        self.state = "connecting"
        self.battery: int | None = None
        self.height: float | None = None
        self.error: str | None = None
        self.replying = False
        self.reply_age: float | None = None  # Seconds since the drone last answered.
        self.receive_errors = 0
        self._powers = (0, 0, 0, 0)
        self._killing_until = -math.inf
        self._landing_until = -math.inf
        self._landing_sent = -math.inf
        self._quiet_until = -math.inf
        self.mocap_alive = False  # Set by the fleet: the mocap sees this drone right now.
        self._requests: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._drone = None
        self._thread = threading.Thread(target=self._run, name=f"drone-{index}", daemon=True)
        self._thread.start()

    @property
    def quiet_until(self) -> float:
        """time.monotonic() until which its takeoff is left alone: sticks
        asked for before then are never sent."""
        return self._quiet_until

    # From the engine thread. Each only records what is wanted.

    def send(self, powers: tuple[int, int, int, int], dt: float) -> None:
        self._powers = powers

    def _request(self, name: str) -> None:
        with self._lock:
            self._requests.add(name)

    def takeoff(self) -> None:
        self._request("takeoff")

    def land(self) -> None:
        self._request("land")

    def kill(self) -> None:
        self._request("kill")

    def identify(self) -> None:
        self._request("identify")

    def flip(self, direction: str = "rear") -> None:
        self._flip_direction = direction if direction in FLIP_EVENTS else "rear"
        self._request("flip")

    def close(self) -> None:
        """Land if flying, then let go of the port. Does not wait."""
        self._request("land")
        self._stop.set()

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    def status(self) -> dict:
        if self.error:
            ok, detail = False, self.error
        elif self.state == "connecting":
            ok, detail = False, f"Connecting on {self.port}"
        elif self.state == "unpaired":
            ok, detail = False, "Controller found, but no drone answers. Turn the drone on, or re-pair it."
        elif not self.replying and self.mocap_alive:
            ok = True
            detail = f"Radio quiet for {self.reply_age:.0f} s, but the mocap sees it, so it is still steered"
        elif not self.replying:
            ok = False
            detail = (
                f"No reply for {self.reply_age:.0f} s, so commands may not reach it. "
                "If it is still running, switch it off by hand."
            )
        else:
            ok, detail = True, f"Connected on {self.port}"
        return {
            "kind": self.kind,
            "ok": ok,
            "detail": detail,
            "state": self.state,
            "battery": self.battery,
            "height": self.height,
            "port": self.port,
            "replying": self.replying,
        }

    # The worker thread.

    def _receive_error(self, exc: Exception) -> None:
        self.receive_errors += 1
        if self.receive_errors <= 3:  # Enough to diagnose, without flooding the log.
            log.warning("Drone %d: bad packet from %s: %r", self.index, self.port, exc,
                        exc_info=exc)

    def _open(self) -> bool:
        try:
            Drone, _ = load_library()
            drone = Drone(flagShowDepLibraryVersion=False)
            # open() starts its receive thread on this attribute, so this swaps
            # in the loop that survives a bad packet. See safe_receive.
            drone._receiving = lambda: safe_receive(drone, self._receive_error)
            # The library calls exit() when a port cannot be opened, so
            # SystemExit has to be caught as well as ordinary errors.
            drone.open(self.port)
        except (Exception, SystemExit) as exc:
            self.error = f"Could not open {self.port}: {exc or 'the port did not open'}"
            self.state = "error"
            return False
        self._drone = drone
        r, g, b = COLORS[self.index]["rgb"]
        try:
            drone.set_drone_LED(r, g, b, 255)
            drone.set_controller_LED(r, g, b, 255)
        except Exception:  # A colour is a nicety; never fail the link over it.
            log.debug("Could not set drone %d LEDs", self.index, exc_info=True)
        return True

    def _poll(self) -> None:
        _, ModeFlight = load_library()
        drone = self._drone
        state = drone.get_state_data(delay=0.02)
        # The library keeps the last state it received and stamps it with
        # seconds since it started, so a stale copy has to be spotted here.
        received = float(state[0])
        self.reply_age = (time.time() - drone.timeStartProgram) - received if received else None
        self.replying = self.reply_age is not None and self.reply_age < NO_REPLY_SECONDS
        flight = state[2]
        if self.reply_age is None or not (isinstance(flight, ModeFlight) and flight is not ModeFlight.None_):
            self.state = "unpaired"
            return
        self.state = flight.name.lower()
        self.battery = int(state[6])
        if not self.replying or self.mocap_alive:
            return  # The mocap knows its height better; one request fewer.
        try:
            self.height = float(drone.get_height("m"))
        except Exception:
            self.height = None

    @property
    def _confirmed_down(self) -> bool:
        """A fresh reply says the drone is not flying."""
        return self.replying and self.state not in FLYING_STATES

    def _handle(self, requests: set[str], now: float) -> None:
        drone = self._drone
        # A kill wins over everything else asked for in the same moment, and
        # over a landing already under way.
        if "kill" in requests:
            self._powers = (0, 0, 0, 0)
            self._killing_until = now + KILL_REPEAT_SECONDS
            self._landing_until = -math.inf
            drone.sendControl(0, 0, 0, 0)
            for _ in range(5):
                drone.sendStop()
                time.sleep(0.01)
            return
        if self._killing_until > now:
            return  # No takeoff, landing or beep while the motors are being cut.
        if "land" in requests:
            self._powers = (0, 0, 0, 0)
            self._landing_until = now + LAND_REPEAT_SECONDS
            self._landing_sent = -math.inf
            return
        if "takeoff" in requests:
            drone.sendControl(0, 0, 0, 0)
            # Volatile radio: repeat it, as the library's own takeoff does.
            for _ in range(5):
                drone.sendTakeOff()
                time.sleep(0.02)
            self._quiet_until = now + TAKEOFF_QUIET_SECONDS
        if "flip" in requests and self.state == "flight":
            load_library()  # Imported here, on this thread, the safe way; see load_library.
            from codrone_edu.system import FlightEvent
            drone.sendControl(0, 0, 0, 0)
            event = getattr(FlightEvent, FLIP_EVENTS[getattr(self, "_flip_direction", "rear")])
            for _ in range(3):  # Volatile radio, as for takeoff.
                drone.sendFlip(event)
                time.sleep(0.02)
            # Leave it to its flip: sticks sent mid-flip would fight it.
            self._quiet_until = now + FLIP_SECONDS
        if "identify" in requests:
            drone.drone_buzzer(880, 300)

    def _step(self, now: float) -> None:
        """What goes out this cycle: a stop, a landing, or the sticks."""
        drone = self._drone
        if self._killing_until > now:
            if self._confirmed_down:
                self._killing_until = -math.inf
            else:
                drone.sendStop()
            return
        if self._landing_until > now:
            if self._confirmed_down:
                self._landing_until = -math.inf
            elif now - self._landing_sent >= LAND_RESEND_INTERVAL:
                self._landing_sent = now
                drone.sendControl(0, 0, 0, 0)
                drone.sendLanding()
            return
        if now < self._quiet_until:
            return  # Its own takeoff is under way: leave it to it.
        if self.state in FLYING_STATES:
            # Never steer a drone that cannot be seen: if neither its radio
            # replies nor the mocap shows it, centre the sticks so it holds
            # its place. The mocap counts: it sees a flying drone even when
            # the radio's replies are drowned out.
            alive = self.replying or self.mocap_alive
            drone.sendControl(*(self._powers if alive else (0, 0, 0, 0)))

    def _still_stopping(self, now: float) -> bool:
        """When closing: a kill, or a landing the drone is still carrying out."""
        if self._killing_until > now:
            return True
        return self._landing_until > now and self.replying and self.state in FLYING_STATES

    def _run(self) -> None:
        if not self._open():
            return
        period = 1.0 / SEND_HZ
        polled = 0.0
        try:
            while True:
                stopping = self._stop.is_set()
                with self._lock:
                    requests, self._requests = self._requests, set()
                try:
                    now = time.monotonic()
                    if requests:
                        self._handle(requests, now)
                    self._step(now)
                    if now - polled >= STATUS_INTERVAL:
                        polled = now
                        self._poll()
                    if not self._drone._thread or not self._drone._thread.is_alive():
                        raise RuntimeError("the drone library stopped reading from the controller")
                    self.error = None
                except Exception as exc:  # A pulled cable raises from pyserial.
                    log.warning("Drone %d link error: %s", self.index, exc)
                    self.error = f"Link error on {self.port}: {exc}"
                if stopping and not self._still_stopping(now):
                    break
                time.sleep(period)
        finally:
            try:
                self._drone.close()
            except Exception:
                log.debug("Drone %d close failed", self.index, exc_info=True)


class DroneUnit:
    """One drone in the fleet: its link, its gate, and any flourish under way."""

    def __init__(self, index: int, link: DroneLink) -> None:
        self.index = index
        self.link = link
        self.gate = StickGate()
        self.twirl_from = math.inf
        self.twirl_until = -math.inf
        self.flip_until = -math.inf  # Mid-backflip until then: hands off.
        self.sent = (0, 0, 0, 0)  # The powers last sent, as the drone got them.

    def send(self, powers: tuple[int, int, int, int], dt: float) -> None:
        self.sent = powers
        self.link.send(powers, dt)

    def snapshot(self) -> dict:
        return {
            "index": self.index,
            "color": COLORS[self.index]["name"],
            "sticks": asdict(self.gate.output),
            "sent": list(self.sent),
            "twirling": math.isfinite(self.twirl_from),
            **self.link.status(),
        }


class DroneFleet:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.kind = "sim"
        self.units: list[DroneUnit] = []
        self.mode = "off"
        self.style = settings.drone_wand_style if settings.drone_wand_style in WAND_STYLES else "dance"
        self.power = max(MIN_POWER, min(MAX_POWER, float(settings.drone_power)))
        self.stopped = False
        self.message = ""
        self.link_error: str | None = None
        self.formation = Formation()
        self.scene = None  # SceneTracker, given by the engine.
        self.gita_place: Callable[[], tuple[np.ndarray, float] | None] = lambda: None
        self.bindings: dict[int, int] = {}  # Drone index -> scene drone track.
        self._binding: dict[int, float] = {}  # Drone index -> when it was told to take off.
        # Drones that are rigid bodies in Motive are found by that instead: the
        # one (not a wand) that rose when the drone was told to take off.
        # The engine hands in every rigid body each tick (Y up, as the scene).
        self.rigid_bodies: dict[int, dict] = {}
        self.body_bindings: dict[int, int] = {}  # Drone index -> rigid body ID, found as it rose.
        # Or set by hand (the page's picker), per drone index: always that body.
        pins = list(getattr(settings, "drone_bodies", None) or [])
        self.body_pins: list[int | None] = [(int(p) if isinstance(p, (int, float)) else None) for p in pins][:MAX_DRONES]
        self.body_pins += [None] * (MAX_DRONES - len(self.body_pins))
        self._rise_from: dict[int, dict[int, np.ndarray]] = {}  # Drone -> each body's place at its takeoff.
        self._body_seen: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}  # Body -> (t, pos, vel), last tracked.
        # The latest frame's markers (its time, and each marker's owning rigid
        # body, 0 for none, and place, Y up): the engine hands them over.
        self.markers: tuple[float, list[tuple[int, np.ndarray]]] = (-math.inf, [])
        self._by_markers: set[int] = set()  # Bodies followed by their loose markers just now.
        self._unseen_warned: set[int] = set()  # Spells: drones already said to be hovering unseen.
        self._takeoffs: list[tuple[float, int]] = []
        self._last_launch = -math.inf
        self._scene_version = -1
        self._flips: list[tuple[float, int]] = []
        self._flip_climb: dict[int, float] = {}  # Drone -> until when it climbs to flip height.
        self._flipped: dict[int, float] = {}  # Drone -> when it last flipped.
        self._last_flip = -math.inf
        self._conductor: np.ndarray | None = None
        self._last_now = 0.0
        self._sim_last: dict[int, tuple[float, np.ndarray]] = {}
        self.auto_fly = bool(settings.drone_auto_fly)
        self.crew = 0  # How many drones are up.
        self.choreography = settings.drone_choreography if settings.drone_choreography in CHOREOGRAPHIES else "height"
        self.formation.choreography = self.choreography
        self._held_down: set[int] = set()  # Landed by hand: stay down this piece.
        self._dance_from: dict[int, float] = {}  # When each began its open-loop dance.
        self._seeded = -1  # The scene version the simulated drones were placed from.
        self._wand_rise = 0.0  # The wand tip's vertical speed, smoothed, m/s.
        self._wand_last: tuple[float, float] | None = None
        bottom, top = HEIGHT_LIMITS
        low = max(bottom, min(top - 0.1, float(settings.drone_height_min)))
        self.height_range = (low, max(low + 0.1, min(top, float(settings.drone_height_max))))
        self._ride = sum(self.height_range) / 2  # The height flown to, smoothed.
        # Height mode, per drone: its spot and what is known of it, for the
        # page and the flips (Pilot), and the controller that flies it.
        self._holds: dict[int, Pilot] = {}
        self._pilots: dict[int, FlightController] = {}
        self._id_height: dict[int, float] = {}  # Height held while it learns its sticks.
        # Following Gita: each drone's leg ("rise", "ride" or "leave"; none at
        # its own spot), where it rose from, and its spot and height rank on the ring.
        self.following = False
        self._legs: dict[int, str] = {}
        self._rise_from: dict[int, np.ndarray] = {}
        self._ride_spot: dict[int, np.ndarray] = {}
        self._ride_rank: dict[int, int] = {}
        self._ride_height: dict[int, float] = {}
        self._gita_motion: tuple | None = None  # t, pos, top, velocity, acceleration
        self._tip_history: deque[tuple[float, float]] = deque()
        self.level: float | None = None  # The wand's place in its range, 0..1.
        self._ride_rate = 0.0
        self._too_close: dict[tuple[int, int], float] = {}
        self._was_playing = False
        self._quiet_since: float | None = None
        self._auto_launched: set[int] = set()
        self._to_launch: set[int] = set()  # Conducting would fly these, once they can.
        self._launch_retry = -math.inf
        self._refused = ""  # The last reason one could not, as told to the page.
        self.notices: list[str] = []  # For the page's banner; the engine passes them on.
        self.dance = "weave"
        self._previous_dance = "weave"
        self._dance_switched = -math.inf
        # Spells: the drone flying them, the motion under way and the one cast
        # next (the latest cast wins), its hover height as it climbs to it,
        # whether to land once the motion is done, and where the casters'
        # wands are (the engine sets these each tick, from the mocap).
        self.spell_index: int | None = None
        self._spell_now: Performance | None = None
        # (motion, name to show, hoop's rigid body, flip at the hoop: off, after or through)
        self._spell_next: tuple[str, str, int | None, str] | None = None
        self._casters_seen: list[np.ndarray] = []  # Where the casters' wands were last seen.
        self._turns: dict[int, TurnTracker] = {}  # Each hoop-like rigid body: where it is, how fast it turns.
        self._spell_base: dict[int, float] = {}
        self._spell_land_after = False
        self._spell_note: tuple[float, str] = (-math.inf, "")
        self.spells_done: list[str] = []  # Motions flown to the end (the engine takes them each tick).
        self.casters: list[np.ndarray] = []
        # The Spells page flies real drones only, never the simulator. (The
        # tests rehearse its motions on simulated drones by turning this off.)
        self.spells_real_only = True
        self._build_sim(settings.drone_count)

    def world(self, scene, gita_place) -> None:
        """Where the robots are: the mocap scene, and a way to find Gita."""
        self.scene = scene
        self.gita_place = gita_place

    def scene_changed(self) -> None:
        """A new capture: old matches between drones and clusters no longer hold."""
        self.bindings.clear()
        self._binding.clear()
        self.formation.reset()

    def frame_changed(self) -> None:
        """The mocap now reads the other way up. Heights from before mean
        something else: mixed with the new ones, a still wand read as sitting at
        the bottom of its range and sent the drones to the band's floor."""
        self.scene_changed()
        self._tip_history.clear()
    # Links.

    def _build_sim(self, count: int) -> None:
        count = max(1, min(MAX_DRONES, int(count)))
        self.units = [DroneUnit(i, SimulatedDrone(i, count)) for i in range(count)]
        self.formation.reset()
        self.bindings.clear()
        self._binding.clear()
        self._takeoffs.clear()

    def _close_links(self) -> None:
        for unit in self.units:
            unit.link.land()
            unit.link.close()

    def connect(self, kind: str) -> None:
        """Swap between simulated and real drones, always landing first."""
        if kind not in ("sim", "usb"):
            raise ValueError(f"unknown drone link {kind!r}")
        self.mode = "off"
        self._close_links()
        self.link_error = None
        self.kind = "sim"
        if kind == "usb":
            try:
                load_library()  # Here, on the loop thread; see load_library.
                ports = find_controllers()
            except Exception as exc:  # Library or pyserial missing, or no permission.
                log.exception("Could not load the drone library or list serial ports")
                ports = []
                self.link_error = f"Could not look for controllers: {exc}"
            if ports:
                if len(ports) > MAX_DRONES:
                    self.message = f"Found {len(ports)} controllers; using the first {MAX_DRONES}"
                self.units = [
                    DroneUnit(i, UsbDrone(port, i)) for i, port in enumerate(ports[:MAX_DRONES])
                ]
                self.kind = "usb"
                self.formation.reset()
                self.bindings.clear()
                self._binding.clear()
                self._takeoffs.clear()
                return
            self.link_error = self.link_error or (
                "No CoDrone controller found. Plug each one in with its USB cable and turn it on."
            )
        self._build_sim(self.settings.drone_count)

    def set_count(self, count: int) -> None:
        """How many simulated drones to rehearse with. Real drones are counted."""
        self.settings.drone_count = max(1, min(MAX_DRONES, int(count)))
        if self.kind == "sim":
            self.mode = "off"
            self._build_sim(self.settings.drone_count)

    # Commands, from the engine thread.

    def _targets(self, index: int | None) -> list[DroneUnit]:
        if index is None:
            return self.units
        return [u for u in self.units if u.index == index]

    def set_mode(self, mode: str) -> bool:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if mode != "off" and self.stopped:
            self.message = "Clear the stop before flying"
            return False
        self.mode = mode
        for unit in self.units:
            unit.gate.centre()
        return True

    def set_style(self, style: str) -> None:
        if style not in WAND_STYLES:
            raise ValueError(f"unknown wand style {style!r}")
        self.style = self.settings.drone_wand_style = style

    @property
    def _height_mode(self) -> bool:
        return self.choreography == "height" and self.style != "follow"

    def set_choreography(self, name: str) -> None:
        if name not in CHOREOGRAPHIES:
            raise ValueError(f"unknown choreography {name!r}")
        self.choreography = self.settings.drone_choreography = name
        self.formation.choreography = name

    def set_auto_fly(self, on: bool) -> None:
        self.auto_fly = self.settings.drone_auto_fly = bool(on)

    def set_power(self, power: float) -> None:
        self.power = self.settings.drone_power = max(MIN_POWER, min(MAX_POWER, float(power)))

    def teleop(self, sticks: Sticks, index: int | None, now: float) -> None:
        """A deadman hold: the UI must keep sending this for motion to continue."""
        if self.mode != "teleop":
            return
        for unit in self._targets(index):
            unit.gate.command(sticks, now)

    def takeoff(self, index: int | None = None) -> None:
        if self.stopped:
            self.message = "Clear the stop before taking off"
            return
        crowded = self._crowded_start()
        if crowded:
            self.message = f"Not taking off: {crowded}"
            return
        taken = []
        stagger = self.kind == "usb" and self.scene is not None and self.scene.captured
        # After any takeoff already queued or just begun, so drones launched by
        # separate calls (conducting launches them one call each) still go one
        # at a time, and each can be told apart in the mocap as it rises.
        when = max([self._last_now, self._last_launch + TAKEOFF_STAGGER] + [t + TAKEOFF_STAGGER for t, _ in self._takeoffs])
        for unit in self._targets(index):
            status = unit.link.status()
            battery = status.get("battery")
            if status.get("state") != "ready" or any(i == unit.index for _, i in self._takeoffs):
                continue  # Already up, on the way up, or busy landing.
            if not status["ok"]:
                self.message = f"{COLORS[unit.index]['name']} is not answering; not taking off"
                continue
            if battery is not None and battery < LOW_BATTERY and unit.link.kind == "usb":
                self.message = f"{COLORS[unit.index]['name']} battery is {battery}%; swap it before flying"
                continue
            unit.gate.centre()
            if stagger:
                self._takeoffs.append((when, unit.index))
                when += TAKEOFF_STAGGER
            else:
                self._launch(unit)
            taken.append(COLORS[unit.index]["name"])
        if taken:
            self.message = f"Taking off{' one at a time' if stagger and len(taken) > 1 else ''}: {', '.join(taken)}"

    def _crowded_start(self) -> str | None:
        """Why the drones' starting spots are unsafe to take off from, if they are.

        A drone with no measured heading can only be steered up and down, so
        one that starts inside a keep-out can get stuck there. Better to say so
        on the ground.
        """
        if self.kind == "usb" and self.mode == "spells":
            # The spells are flown from the mocap: a drone it cannot see cannot fly them.
            bodies = any(b.get("tracked") and not b.get("line") for b in self.rigid_bodies.values())
            if not bodies and (self.scene is None or not self.scene.captured or not self.scene.drones):
                return ("the mocap has not found the drone on the floor. Make it a rigid body in Motive, or "
                        "check it is in view and press Capture scene on Setup")
        if self.kind == "usb" and self.mode == "wand" and self._height_mode:
            # Following the wand needs the mocap: without it nothing steers the
            # height or stops the drift (one session flew a minute like that).
            found = len(self.scene.drones) if self.scene is not None and self.scene.captured else 0
            ready = sum(1 for u in self.units if u.link.status().get("state") == "ready")
            if found < ready:
                return (f"the mocap has found {found} of the {ready} drones on the floor. Check they are "
                        "in view and press Capture scene")
        if self.kind == "sim":
            spots = [(COLORS[u.index]["name"], np.array((u.link.x, 0.0, u.link.z)))
                     for u in self.units if u.link.state == "ready"]
        elif self.scene is not None and self.scene.captured:
            # By its colour where the cluster is matched to a drone, else by place.
            names = {k: COLORS[i]["name"] for i, k in self.bindings.items()}
            spots = [(names.get(k, f"the drone at ({t.pos[0]:.2f}, {t.pos[2]:.2f})"), t.pos)
                     for k, t in enumerate(self.scene.drones) if t.pos[1] - t.floor < BIND_RISE]
        else:
            return None
        gita = self.gita_place()
        for name, spot in spots:
            if gita is not None:
                gap = float(np.hypot(spot[0] - gita[0][0], spot[2] - gita[0][2]))
                if gap < GITA_TAKEOFF_RADIUS:
                    return f"{name} is {gap:.2f} m from Gita; move it at least {GITA_TAKEOFF_RADIUS} m away"
        # Spacing only matters between drones that will both fly. The mocap
        # also sees drones with no controller plugged in: the Dance Studio had
        # two parked side by side while one other drone flew.
        if sum(1 for u in self.units if u.link.status().get("state") == "ready") < 2:
            return None
        # Height mode only flies each drone straight up and down over its own
        # spot, so neighbours may start closer than drones that dance about.
        spacing = HEIGHT_TAKEOFF_SPACING if self._height_mode else D_SAFE
        for i, (a, pa) in enumerate(spots):
            for b, pb in spots[i + 1:]:
                gap = float(np.hypot(pa[0] - pb[0], pa[2] - pb[2]))
                if gap < spacing:
                    return f"{a} and {b} are {gap:.2f} m apart; move them to at least {spacing:.2f} m"
        return None

    def _launch(self, unit: DroneUnit) -> None:
        if unit.link.kind == "sim":
            link = unit.link
            self.formation.set_home(unit.index, np.array((link.x, 0.0, link.z)))
        elif self.body_pins[unit.index] is not None:
            # Its rigid body is set by hand: nothing to match. Its spot is where that is.
            pinned = self._body_seen.get(self.body_pins[unit.index])
            if pinned is not None:
                spot = pinned[1].copy()
                self.formation.set_home(unit.index, spot)
                self._holds.setdefault(unit.index, Pilot(unit.index)).home = spot
            self._binding.pop(unit.index, None)
            self._last_launch = self._last_now
        else:
            self.body_bindings.pop(unit.index, None)
            self._rise_from[unit.index] = {bid: np.asarray(b["p"], float) for bid, b in self.rigid_bodies.items()
                                           if b.get("tracked") and not b.get("line")}
            if (self.scene is not None and self.scene.captured) or self._rise_from[unit.index]:
                self._binding[unit.index] = self._last_now
                self.bindings.pop(unit.index, None)
                self._last_launch = self._last_now
        self._unseen_warned.discard(unit.index)
        unit.link.takeoff()

    def land(self, index: int | None = None, by_hand: bool = True) -> None:
        targets = {u.index for u in self._targets(index)}
        if by_hand:
            self._to_launch -= targets  # Landing one by hand keeps it down this piece.
        if by_hand and self._was_playing:
            self._held_down.update(targets)
        self._takeoffs = [(t, i) for t, i in self._takeoffs if i not in targets]
        for unit in self._targets(index):
            unit.gate.centre()
            unit.twirl_from, unit.twirl_until = math.inf, -math.inf
            unit.link.land()
        self.message = "Landing" if index is None else f"Landing {COLORS[index]['name']}"

    def kill(self) -> None:
        """Motors off at once. The drones drop, so this is for emergencies only."""
        self.mode = "off"
        self.stopped = True
        self._takeoffs.clear()
        for unit in self.units:
            unit.gate.centre()
            unit.twirl_from, unit.twirl_until = math.inf, -math.inf
            unit.link.kill()
        self.message = "Motors cut"

    def identify(self, index: int) -> None:
        for unit in self._targets(index):
            unit.link.identify()

    def emergency_stop(self) -> None:
        """STOP ALL lands the drones rather than cutting them out of the air.

        A drone with its motors cut falls on whatever is below it. Landing is
        the controlled stop; Kill motors is there for when that is not enough.
        """
        self.mode = "off"
        self.stopped = True
        self.land()
        self.message = "Stopped: landing"

    def release(self) -> None:
        self.stopped = False

    def backflip(self, now: float, conductor: np.ndarray | None = None) -> list[str]:
        """Backflips, one drone after another, for the conductor's circles.

        Only in Height mode, where each drone's heading is known from its test
        (so which way is back), and only for drones with clear air behind
        them. One a little below flip height climbs to it first. Returns the
        names of those that will flip; why the others will not is in the
        message.
        """
        if self.mode != "wand" or self.stopped or not self._height_mode:
            return []
        chosen, reasons = [], []
        when = now
        for unit in self.units:
            name = COLORS[unit.index]["name"]
            why = self._why_not_flip(unit, now, conductor, climbing=True)
            if why is None:
                self._flips.append((when, unit.index))
                self._flip_climb[unit.index] = now + FLIP_CLIMB_SECONDS
                when += FLIP_STAGGER
                chosen.append(name)
                battery = unit.link.status().get("battery")
                if battery is not None and battery < FLIP_LOW_BATTERY:
                    reasons.append(f"{name}'s battery is {battery}%, so it may refuse")
            elif unit.link.status().get("state") in FLYING_STATES:
                reasons.append(f"{name}: {why}")
        if chosen or reasons:
            head = f"Circles: backflip{'s' if len(chosen) > 1 else ''} for {', '.join(chosen)}" if chosen else "Circles, but no backflips"
            self.message = head + ("; " + "; ".join(reasons) if reasons else "")
        return chosen

    def _why_not_flip(self, unit: DroneUnit, now: float, conductor: np.ndarray | None,
                      climbing: bool = False, carry: np.ndarray | None = None,
                      people: list[np.ndarray] = (), cooldown: float = FLIP_COOLDOWN) -> str | None:
        """Why this drone may not flip now, or None if it may. With climbing, a
        drone that is merely a little low counts, since it will climb first.
        A flip carries it back, or toward `carry` (room, level, unit); `people`
        are more spots (the casters' wands) it must not come down near."""
        status = unit.link.status()
        hold = self._holds.get(unit.index)
        fix = self.fix(unit, now)
        if status.get("state") != "flight":
            return "not in steady flight"
        if now - self._flipped.get(unit.index, -math.inf) < cooldown:
            return "it flipped a moment ago"
        if hold is None or hold.phase != "flying" or hold.heading is None:
            return "its heading is not known yet, so which way is back is not either"
        if fix is None or fix.pos is None or fix.age > LOST_HOVER_SECONDS:
            return "the mocap cannot see it"
        lowest = FLIP_MIN_HEIGHT - (FLIP_CLIMB_TO - FLIP_MIN_HEIGHT + 0.5 if climbing else 0.0)
        if float(fix.pos[1]) < lowest:
            return f"only {fix.pos[1]:.2f} m up (it needs {FLIP_MIN_HEIGHT:.1f} m)"
        speed = float(np.linalg.norm(self._velocity(unit, now, fix)))
        if not climbing and speed > FLIP_STEADY:
            return f"still moving ({speed:.2f} m/s)"
        lands = fix.pos + (-forward_of(hold.heading) if carry is None else carry) * FLIP_TRAVEL
        for other in self.units:
            if other is unit:
                continue
            o = self.fix(other, now)
            if o is not None and o.pos is not None and other.link.status().get("state") in FLYING_STATES:
                if np.hypot(*(o.pos - lands)[[0, 2]]) < FLIP_CLEARANCE or np.hypot(*(o.pos - fix.pos)[[0, 2]]) < FLIP_CLEARANCE:
                    return f"{COLORS[other.index]['name']} is in the way behind it"
        gita = self.gita_place()
        if gita is not None and np.hypot(*(gita[0] - lands)[[0, 2]]) < GITA_RADIUS:
            return "Gita is behind it"
        if conductor is not None and np.hypot(*(conductor - lands)[[0, 2]]) < FLIP_CONDUCTOR:
            return "you are standing behind it"
        for person in people:
            if np.hypot(*(np.asarray(person) - lands)[[0, 2]]) < FLIP_CONDUCTOR:
                return "a caster is standing where it would come down"
        return None

    def _velocity(self, unit: DroneUnit, now: float, fix: Fix) -> np.ndarray:
        """How fast it is going: the flight controller's filtered estimate
        once it has one, else the mocap's."""
        pilot = self._pilots.get(unit.index)
        if pilot is not None and pilot.filter.ready:
            return pilot.filter.state(now)[1]
        return fix.vel

    def _run_flips(self, now: float) -> None:
        waiting = []
        while self._flips and self._flips[0][0] <= now:
            _, index = self._flips.pop(0)
            unit = next((u for u in self.units if u.index == index), None)
            if unit is None or self.stopped:
                self._flip_climb.pop(index, None)
                continue
            # Checked again: things move between one drone's flip and the next.
            why = self._why_not_flip(unit, now, self._conductor)
            if why is None:
                unit.link.flip()
                unit.flip_until = now + FLIP_SECONDS
                self._flipped[index] = now
                self._flip_climb.pop(index, None)
                # Nothing to learn from a flip, and the filter starts afresh after.
                self._pilots.setdefault(index, FlightController()).pause(unit.flip_until)
            elif (why.startswith("only") or why.startswith("still moving")) and now < self._flip_climb.get(index, -math.inf):
                waiting.append((now + 0.1, index))  # Still climbing to flip height, or settling.
            else:
                self._flip_climb.pop(index, None)
                self.message = f"No backflip for {COLORS[index]['name']}: {why}"
        self._flips = sorted(self._flips + waiting)

    def flourish(self, now: float) -> bool:
        """Twirl each flying drone in turn. Only while following the wand."""
        if self.mode != "wand" or self.stopped:
            return False
        if self.style == "formation":
            # A twirl would spoil the measured heading, so the formation
            # celebrates by popping up instead.
            return self.formation.pop(now)
        flying = [u for u in self.units if u.link.status().get("state") in FLYING_STATES]
        for order, unit in enumerate(flying):
            unit.twirl_from = now + order * FLOURISH_STAGGER
            unit.twirl_until = unit.twirl_from + FLOURISH_SECONDS
        return bool(flying)

    # From the engine's tick.

    # Positions.

    def fix(self, unit: DroneUnit, now: float) -> Fix | None:
        link = unit.link
        if link.kind == "sim":
            pos = np.array((link.x, link.y, link.z))
            last = self._sim_last.get(unit.index)
            vel = np.zeros(3) if last is None or now <= last[0] else (pos - last[1]) / (now - last[0])
            self._sim_last[unit.index] = (now, pos)
            return Fix(pos, vel, 0.0, float(link.heading))
        body = self.body_of(unit.index)
        if body is not None:
            seen = self._body_seen.get(body)
            if seen is None:
                return None
            return Fix(seen[1].copy(), seen[2].copy(), max(0.0, now - seen[0]), None)
        track_index = self.bindings.get(unit.index)
        if self.scene is None or track_index is None or track_index >= len(self.scene.drones):
            return None
        track = self.scene.drones[track_index]
        return Fix(track.pos.copy(), track.vel.copy(), max(0.0, now - track.seen), float(track.yaw))

    def _bind(self, now: float) -> None:
        """Match each drone told to take off with the cluster that rose."""
        for index, started in sorted(self._binding.items(), key=lambda item: item[1]):
            # A rigid body of its own that rose (not a wand: those are lines).
            claimed = set(self.body_bindings.values()) | {p for p in self.body_pins if p is not None}
            known = self._rise_from.get(index, {})
            rose = [bid for bid, before in known.items()
                    if bid not in claimed and (b := self.rigid_bodies.get(bid)) is not None and b.get("tracked")
                    and not b.get("line") and float(b["p"][1]) - float(before[1]) > BIND_RISE]
            # Or one Motive was not tracking then, seen now up in the air.
            rose += [bid for bid, b in self.rigid_bodies.items()
                     if bid not in known and bid not in claimed and b.get("tracked") and not b.get("line")
                     and float(b["p"][1]) > BIND_IN_AIR]
            if len(rose) == 1:
                bid = rose[0]
                self.body_bindings[index] = bid
                before = known.get(bid)
                if before is None:  # Its spot: under where it is found.
                    here = np.asarray(self.rigid_bodies[bid]["p"], float)
                    before = np.array((here[0], 0.0, here[2]))
                spot = np.array((before[0], before[1], before[2]))
                self.formation.set_home(index, spot)
                self._holds.setdefault(index, Pilot(index)).home = spot
                del self._binding[index]
                continue
            if self.scene is None:
                risen = []
            else:
                taken = set(self.bindings.values())
                risen = [
                    k for k, track in enumerate(self.scene.drones)
                    if k not in taken and track.pos[1] - track.floor > BIND_RISE
                ]
            # Two waiting and two risen could be either way round (a mix-up
            # once flew Blue on Orange's track): wait until it is clear.
            if len(risen) == 1 or (risen and len(self._binding) == 1):
                k = risen[0]
                self.bindings[index] = k
                track = self.scene.drones[k]
                spot = np.array((track.pos[0], track.floor, track.pos[2]))
                self.formation.set_home(index, spot)
                self._holds.setdefault(index, Pilot(index)).home = spot
                del self._binding[index]
            elif now - started > BIND_TIMEOUT and self.mode == "spells":
                # The spells keep it up until the game ends: it hovers on its
                # own (sticks centred), and is matched the moment it is seen.
                if index not in self._unseen_warned:
                    self._unseen_warned.add(index)
                    self.message = (f"{COLORS[index]['name']} is up, but the mocap has not seen it rise: it hovers "
                                    "on its own, and the spells wait until the mocap finds it")
                    self._note(self.message)
                    self.notices.append(self.message)
            elif now - started > BIND_TIMEOUT:
                del self._binding[index]
                # Landing sets its own message; the reason goes after it, or
                # all anyone sees is "Landing Red" with no why.
                self.land(index, by_hand=False)
                self.message = (
                    f"Landing {COLORS[index]['name']}: it took off but the mocap never saw it rise, "
                    "so nothing could steer it. Check Motive's up axis and the drone's markers on Setup"
                )

    def _seed_from_scene(self) -> None:
        """Rehearsing with simulated drones in the real room: start each one on
        a real drone's spot from the mocap, so the simulation shows what the
        real ones would do. Only while every simulated drone is on the ground."""
        scene = self.scene
        if self.kind != "sim" or scene is None or not scene.captured or scene.version == self._seeded:
            return
        if any(u.link.state != "ready" for u in self.units) or not scene.drones:
            return
        self._seeded = scene.version
        for unit, track in zip(self.units, sorted(scene.drones, key=lambda t: float(t.pos[0]))):
            unit.link.x, unit.link.y, unit.link.z = float(track.pos[0]), 0.0, float(track.pos[2])
        self.formation.reset()
        placed = min(len(self.units), len(scene.drones))
        self.message = f"Simulated drones placed on the {placed} real drone spot{'s' if placed != 1 else ''} from the mocap"

    def _track_wand_rise(self, now: float, wand: WandFeatures) -> None:
        if not wand.tracked:
            self._wand_last = None
            self._wand_rise *= 0.9
            return
        y = float(wand.tip[1])
        if self._wand_last is not None and now > self._wand_last[0]:
            rise = (y - self._wand_last[1]) / (now - self._wand_last[0])
            mix = 1.0 - math.exp(-(now - self._wand_last[0]) / 0.15)
            self._wand_rise += (max(-3.0, min(3.0, rise)) - self._wand_rise) * mix
        self._wand_last = (now, y)

    def _follow_bodies(self, now: float) -> None:
        """Where each rigid body was last tracked, and how fast it was going."""
        for bid, body in self.rigid_bodies.items():
            if not body.get("tracked"):
                continue
            t, pos = float(body["t"]), np.asarray(body["p"], float)
            last = self._body_seen.get(bid)
            vel = np.zeros(3)
            if last is not None:
                if t <= last[0]:
                    continue
                step = t - last[0]
                vel = last[2] + ((pos - last[1]) / step - last[2]) * (1 - math.exp(-step / 0.05)) if step < 0.5 else vel
            self._body_seen[bid] = (t, pos, vel)
            self._by_markers.discard(bid)
        for unit in self.units:
            body = self.body_of(unit.index)
            if body is not None and unit.link.kind == "usb" and not (self.rigid_bodies.get(body) or {}).get("tracked"):
                self._follow_markers(unit, body)
        for unit in self.units:  # Seen again: say so if it goes missing again.
            fix = self.fix(unit, now) if unit.index in self._unseen_warned else None
            if fix is not None and fix.age < LOST_HOVER_SECONDS:
                self._unseen_warned.discard(unit.index)

    def _follow_markers(self, unit: DroneUnit, body: int) -> None:
        """A drone whose rigid body Motive has lost, followed by the markers of
        it still seen: near where it was heading, close together."""
        last = self._body_seen.get(body)
        t, markers = self.markers
        if last is None or t <= last[0]:
            return
        unseen = t - last[0]
        expected = last[1] + last[2] * min(unseen, 0.3)
        gate = min(FOLLOW_GATE_MAX, FOLLOW_GATE + FOLLOW_GROW * unseen)
        # Not a marker of anything else Motive is tracking now (a wand, the
        # hoop, another drone), nor of a wand at all.
        others = {bid for bid, b in self.rigid_bodies.items()
                  if bid != body and (b.get("tracked") or b.get("line"))}
        near = [p for owner, p in markers if owner not in others and float(np.linalg.norm(p - expected)) < gate]
        if not near:
            return
        first = min(near, key=lambda p: float(np.linalg.norm(p - expected)))
        cluster = [p for p in near if float(np.linalg.norm(p - first)) <= FOLLOW_CLUSTER]
        if len(cluster) < 2 and float(np.linalg.norm(first - expected)) > FOLLOW_ONE:
            return
        pos = np.mean(cluster, axis=0)
        vel = last[2] + ((pos - last[1]) / unseen - last[2]) * (1 - math.exp(-unseen / 0.05)) if unseen < 0.5 else np.zeros(3)
        self._body_seen[body] = (t, pos, vel)
        if body not in self._by_markers:
            self._by_markers.add(body)
            if self.mode == "spells" and unit.index == self.spell_index:
                self._note(f"Motive lost {COLORS[unit.index]['name']}'s rigid body ({body}): following its "
                           f"{len(cluster)} marker{'s' if len(cluster) != 1 else ''} still in view")

    def update(self, dt: float, now: float, wand: WandFeatures, music: Music) -> None:
        self._last_now = now
        self._follow_bodies(now)
        for unit in self.units:
            if isinstance(unit.link, UsbDrone):
                fix = self.fix(unit, now)
                unit.link.mocap_alive = fix is not None and fix.age < LOST_HOVER_SECONDS
        if self.scene is not None and self.scene.version != self._scene_version:
            # A new capture renumbers the clusters: matches made before it
            # hold only for drones still in the air (captures happen on the ground).
            self._scene_version = self.scene.version
            for unit in self.units:
                if unit.link.status().get("state") not in FLYING_STATES:
                    self.bindings.pop(unit.index, None)
        self._seed_from_scene()
        self._track_wand_rise(now, wand)
        while self._takeoffs and self._takeoffs[0][0] <= now:
            _, index = self._takeoffs.pop(0)
            unit = next((u for u in self.units if u.index == index), None)
            if unit is not None and not self.stopped:
                self._launch(unit)
        self._bind(now)
        self._conductor = np.array(wand.tip) if wand.tracked else None
        self._run_flips(now)
        self._auto(now, wand, music)

        if self.mode == "spells" and not self.stopped:
            self._fly_spells(dt, now)
            return
        if self.mode == "wand" and self._height_mode and not self.stopped:
            self._fly_height(dt, now, wand)
            return
        if self.mode == "wand" and self.style == "formation" and not self.stopped:
            self._fly_formation(dt, now, wand, music)
            return

        count = len(self.units)
        if music.playing:
            wanted = dance_for(music.bpm, self.dance)
            if wanted != self.dance:
                self._previous_dance, self.dance, self._dance_switched = self.dance, wanted, now
        blend = min(1.0, max(0.0, (now - self._dance_switched) / DANCE_BLEND_SECONDS))
        for unit in self.units:
            if self.mode == "wand" and not self.stopped:
                sticks = wand_sticks(wand, music, self.style, unit.index, count, now)
                if sticks is not None and self.style == "dance" and self.choreography == "height":
                    sticks = self._faded(unit, Sticks(), music, now)  # Only up and down, with the wand.
                elif sticks is not None and self.style == "dance":
                    sticks = self._faded(unit, sticks, music, now)
                if sticks is not None and self.style == "dance" and self.choreography != "height" and music.playing and blend < 1.0:
                    # Ease from the last dance into the new one.
                    new = dance_sticks(self.dance, wand, music, unit.index, count, now)
                    old = dance_sticks(self._previous_dance, wand, music, unit.index, count, now)
                    sticks = self._faded(unit, Sticks(*((1 - blend) * o + blend * n for o, n in zip(old.values(), new.values()))), music, now)
                if sticks is not None:
                    if unit.twirl_from <= now < unit.twirl_until:
                        sticks = Sticks(yaw=FLOURISH_YAW)
                    unit.gate.command(sticks, now)
            if now >= unit.twirl_until:
                unit.twirl_from, unit.twirl_until = math.inf, -math.inf
            sticks = unit.gate.step(dt, now)
            if self.stopped:
                sticks = Sticks()
            unit.send(sticks.powers(self.power), dt)

    def _clear_above(self, index: int) -> bool:
        """Nobody is flying over this drone's spot, so it can go straight up."""
        unit = next((u for u in self.units if u.index == index), None)
        if unit is None:
            return False
        if unit.link.kind == "sim":
            spot = np.array((unit.link.x, 0.0, unit.link.z))
        else:
            pilot = self.formation.pilots.get(index)
            if pilot is None or pilot.home is None:
                return True  # Not yet matched to its markers: nothing to check against.
            spot = pilot.home
        fixes = {u.index: f for u in self.units if u.index != index
                 and u.link.status().get("state") in FLYING_STATES and (f := self.fix(u, self._last_now)) is not None}
        return self.formation.column_clear(spot, fixes)

    def _state(self, index: int) -> str | None:
        unit = next((u for u in self.units if u.index == index), None)
        return None if unit is None else unit.link.status().get("state")

    def _airborne(self, index: int) -> bool:
        return self._state(index) in FLYING_STATES or any(i == index for _, i in self._takeoffs)

    def _auto(self, now: float, wand: WandFeatures, music: Music) -> None:
        """Starting to conduct flies every landed drone; a piece gone quiet
        lands them. Both act on the moment things change, so a drone landed by
        hand mid-piece stays down until the next entrance."""
        playing = music.playing
        if not (self.mode == "wand" and self.auto_fly and not self.stopped):
            self._quiet_since = None
            self._was_playing = playing
            return
        if playing and not self._was_playing:
            self._to_launch = {u.index for u in self.units if self._state(u.index) == "ready"}
            self._launch_retry = -math.inf
            self._refused = ""
        if not playing:
            self._to_launch.clear()
        elif self._to_launch and now >= self._launch_retry:
            self._launch_retry = now + AUTO_RETRY_SECONDS
            launched = []
            for index in sorted(self._to_launch):
                if self._state(index) != "ready":
                    continue
                self.takeoff(index)
                if self._airborne(index):
                    launched.append(index)
            self._to_launch -= set(launched) | {i for i in self._to_launch if self._state(i) != "ready"}
            self._auto_launched.update(launched)
            if launched:
                self.message = "You started conducting: " + self.message[0].lower() + self.message[1:]
                self._refused = ""
            elif self._to_launch and self.message != self._refused:
                # Said once (and again if the reason changes): it is easy to
                # miss on the drone panel while conducting.
                self._refused = self.message
                self.notices.append(f"{self.message}. It will take off once it can, while you conduct.")
        if playing or self.following:
            # (Riding on Gita, the wand steers Gita and may make no music: that
            # is no reason to land.)
            self._quiet_since = None
        elif self._auto_launched:
            self._quiet_since = self._quiet_since or now
            if now - self._quiet_since > AUTO_LAND_SECONDS:
                flying = [i for i in sorted(self._auto_launched) if self._airborne(i)]
                for index in flying:
                    self.land(index, by_hand=False)
                self._auto_launched.clear()
                if flying:
                    self.message = f"The music stopped {AUTO_LAND_SECONDS:.0f} s ago: landing"
        self.crew = sum(1 for u in self.units if self._airborne(u.index))
        self._was_playing = playing

    def _faded(self, unit: DroneUnit, sticks: Sticks, music: Music, now: float) -> Sticks:
        """Grow an open-loop dance in from nothing over its first cycle.

        Turning a velocity round traces a circle that starts on its edge, so a
        dance begun at full size would circle a point to one side of the
        drone. Growing it in spirals the drone out round its own spot instead.
        """
        flying = unit.link.status().get("state") == "flight"
        if not (music.playing and flying):
            self._dance_from.pop(unit.index, None)
            return sticks
        start = self._dance_from.setdefault(unit.index, now)
        grow = min(1.0, (now - start) * music.bpm / 60.0 / DANCE_FADE_BEATS)
        # With no mocap to set a height by, follow the wand's rise and fall:
        # the wand going up makes the drone climb, going down descend.
        climb = max(-1.0, min(1.0, self._wand_rise / OPEN_LOOP_CLIMB))
        roll, pitch, yaw, throttle = (grow * v for v in sticks.values())
        return Sticks(roll, pitch, yaw, max(-1.0, min(1.0, 0.4 * throttle + climb)))

    def _fly_height(self, dt: float, now: float, wand: WandFeatures) -> None:
        """Height mode: every flying drone holds its spot and flies at the
        height the wand asks for.

        Each drone is flown by its own FlightController (control.py): a model
        of how its sticks move it, learnt as it flies, steers it back over its
        spot and to the height wanted, from the mocap. A drone with no mocap
        position follows the wand's rise and fall instead.
        """
        self._follow_tip(dt, now, wand)
        fixes = {u.index: self.fix(u, now) for u in self.units}
        flying = [u for u in self.units if u.link.status().get("state") in FLYING_STATES]
        landing = self._height_hazards(now, flying, fixes)
        self._track_spots(now, flying, fixes)
        gita = self._gita_now(now)
        if self.following:
            self._assign_rides(fixes, gita)
        for unit in self.units:
            sticks = Sticks()
            fix = fixes.get(unit.index)
            pilot = self._pilots.setdefault(unit.index, FlightController()) if unit in flying else None
            hold = self._holds.setdefault(unit.index, Pilot(unit.index))
            seen = fix is not None and fix.pos is not None and fix.age <= LOST_HOVER_SECONDS
            if pilot is not None and seen:
                pilot.observe(now - fix.age, fix.pos)
            # Not while its own takeoff runs (it ignores sticks then, and a real
            # one is not even sent them), nor mid-flip, nor while landing.
            steerable = (pilot is not None and unit.index not in landing and unit.flip_until <= now
                         and unit.link.status().get("state") != "takeoff"
                         and getattr(unit.link, "quiet_until", -math.inf) <= now)
            if steerable and seen:
                if hold.home is None:
                    hold.home = fix.pos.copy()
                pilot.learn(now)
                spot, moving, height = self._leg_target(unit.index, pilot, fix, hold, gita)
                roll, pitch = pilot.sideways(now, spot, *(moving or ()))
                target, rate = self._ride, self._ride_rate
                if height is not None:
                    target, rate = height, 0.0  # Riding with Gita: the wand steers Gita, not this.
                elif pilot.phase == "identifying":
                    # Steady while it learns its sticks: a full-throttle climb
                    # once swamped what the sticks were doing.
                    target, rate = self._id_height.setdefault(unit.index, float(fix.pos[1])), 0.0
                else:
                    self._id_height.pop(unit.index, None)
                    if self._flip_climb.get(unit.index, -math.inf) > now:
                        target, rate = max(target, FLIP_CLIMB_TO), 0.0  # Up to flip height first.
                sticks = Sticks(roll=roll, pitch=pitch, throttle=pilot.climb(now, target, rate, dt))
            elif steerable and (fix is None or fix.pos is None) and wand.tracked:
                sticks = Sticks(throttle=max(-1.0, min(1.0, self._wand_rise / OPEN_LOOP_CLIMB)))
            # (Seen once but lost in the mocap now: sticks centred, it holds still.)
            if pilot is not None:
                self._show(hold, pilot)
            unit.gate.command(sticks, now)
            # The power limit clips here rather than scales: the controller's
            # model is in the drone's own stick units. Climbing gets its own,
            # higher limit, to clear the throttle's dead band.
            out = unit.gate.step(dt, now, CONTROL_RISE, CONTROL_FALL)
            unit.send(out.capped(self.power, max(self.power, HEIGHT_POWER)).powers(1.0), dt)
            if pilot is not None:
                roll, pitch, _, throttle = (v / 100.0 for v in unit.sent)
                pilot.record(now, roll, pitch, throttle)

    @staticmethod
    def _show(hold: Pilot, pilot: FlightController) -> None:
        """What the controller knows, where the page and the flips look."""
        hold.phase, hold.status, hold.note = pilot.phase, pilot.status, pilot.note
        hold.heading = pilot.model.heading if pilot.phase == "flying" else None
        hold.roll_sign = float(pilot.model.roll_sign)

    # Which rigid body is which drone.

    def body_of(self, index: int) -> int | None:
        """The rigid body this drone is followed by: set by hand, else the one
        found as it rose (None: followed by marker clusters, or not at all)."""
        pin = self.body_pins[index] if 0 <= index < len(self.body_pins) else None
        return pin if pin is not None else self.body_bindings.get(index)

    def set_body(self, index: int, body: int | float | str | None) -> None:
        """Set (or, with None, unset) which rigid body a drone is, by its
        Streaming ID. One body is one drone."""
        if not 0 <= index < MAX_DRONES:
            raise ValueError(f"no drone {index}")
        if body is not None:
            # Typed on the page: a whole number, never rounded into another drone's ID.
            number = float(body)
            if isinstance(body, bool) or not number.is_integer() or number < 0:
                raise ValueError(f"a Streaming ID is a whole number, 0 or more, not {body!r}")
            body = int(number)
            self.body_pins = [None if p == body else p for p in self.body_pins]
            for other, bound in list(self.body_bindings.items()):
                if bound == body and other != index:
                    del self.body_bindings[other]
        self.body_pins[index] = body
        self.body_bindings.pop(index, None)
        self._binding.pop(index, None)
        self.settings.drone_bodies = list(self.body_pins)
        name = COLORS[index]["name"]
        self.message = f"{name} is rigid body {body}" if body is not None else f"{name}: found as it rises"

    # Spells: one drone flies the casters' spells (the Spells page).

    def spells_leviosa(self) -> str:
        """Leviosa: a drone takes off to fly the spells. Returns what happened."""
        if self.stopped:
            self.message = "Clear the stop before flying"
            return self.message
        if self.spells_real_only and self.kind != "usb":
            self.message = ("Leviosa, but no real drone is connected: plug its controller in by USB and turn "
                            "the drone on")
            self._note(self.message)
            return self.message
        if self.mode != "spells":
            self.set_mode("spells")
        if self.spell_index is not None and self._airborne(self.spell_index):
            return f"{COLORS[self.spell_index]['name']} is already up"
        ready = [u.index for u in self.units if u.link.status().get("state") == "ready" and u.link.status().get("ok")]
        if not ready:
            self.message = "Leviosa, but no drone is ready to take off"
            self._note(self.message)
            return self.message
        index = self.spell_index if self.spell_index in ready else ready[0]
        pin = self.body_pins[index]
        if pin is not None and self.kind == "usb":
            body = self.rigid_bodies.get(pin)
            if body is None or not body.get("tracked"):
                self.message = (f"Leviosa, but {COLORS[index]['name']}'s rigid body ({pin}) is not tracked by Motive: "
                                "is the drone in view, and is that its ID?")
                self._note(self.message)
                return self.message
        # One drone flies the spells: any others still up from before come down.
        for unit in self.units:
            if unit.index != index and self._airborne(unit.index):
                self.land(unit.index, by_hand=False)
        self.spell_index = index
        self._spell_now, self._spell_next, self._spell_land_after = None, None, False
        self._spell_base.pop(index, None)
        self.takeoff(index)
        if not self._airborne(index):
            self._note(self.message)  # Refused: the reason is in it.
            return self.message
        self.message = f"Leviosa: {COLORS[index]['name']} takes off"
        return self.message

    def spells_cast(self, key: str, name: str | None = None, hoop: int | None = None, flip: str = "off") -> str:
        """A spell for the drone to fly next (the latest cast replaces one waiting).
        A hoop pass goes through the rigid body `hoop`, where one is given, and
        flips after it or through it (`flip`), battery and room allowing."""
        if key not in MOTIONS:
            raise ValueError(f"unknown spell motion {key!r}")
        if self.mode != "spells" or self.stopped or self.spell_index is None or not self._airborne(self.spell_index):
            return "No drone is up for spells: cast Leviosa first"
        name = name or MOTIONS[key].name
        replaced = self._spell_next
        self._spell_next = (key, name, hoop, flip if flip in HOOP_FLIPS else "off")
        self._spell_land_after = False
        if self._spell_now is not None:
            return f"Next: {name}" + (f" (instead of {replaced[1]})" if replaced else "")
        return name

    def spells_land(self, after: bool = False) -> None:
        """Land the spells' drone: now, or once the motion under way is done."""
        index = self.spell_index
        self._spell_next = None
        if index is None or not self._airborne(index):
            self._spell_now = None
            return
        if after and self._spell_now is not None:
            self._spell_land_after = True
            return
        self._spell_now, self._spell_land_after = None, False
        self.land(index, by_hand=False)
        self.message = f"Landing {COLORS[index]['name']}: the spells are over"

    def _fly_spells(self, dt: float, now: float) -> None:
        """Spells mode: the spells' drone flies its motions, and any other
        flying drone holds its spot, each by its flight controller, from the
        mocap (as in Height mode, with the spell's path for the wand)."""
        if self.casters:
            self._casters_seen = [np.array(c, float) for c in self.casters]
        for body_id, body in self.rigid_bodies.items():
            # Hoops (and anything else that is not a wand): where each is and how fast it turns.
            if body.get("tracked") and body.get("line") is False and body.get("centre") is not None \
                    and body.get("normal") is not None:
                self._turns.setdefault(body_id, TurnTracker()).add(now, body["centre"], body["normal"], body.get("radius"))
        fixes = {u.index: self.fix(u, now) for u in self.units}
        flying = [u for u in self.units if u.link.status().get("state") in FLYING_STATES]
        landing = self._height_hazards(now, flying, fixes)
        self._track_spots(now, flying, fixes)
        for unit in self.units:
            if unit not in flying:
                self._spell_base.pop(unit.index, None)
                if unit.index == self.spell_index and unit.link.status().get("state") != "takeoff" \
                        and not any(i == unit.index for _, i in self._takeoffs):
                    self._spell_now, self._spell_land_after = None, False
                    self._spell_next = None
        for unit in self.units:
            sticks = Sticks()
            fix = fixes.get(unit.index)
            pilot = self._pilots.setdefault(unit.index, FlightController()) if unit in flying else None
            hold = self._holds.setdefault(unit.index, Pilot(unit.index))
            seen = fix is not None and fix.pos is not None and fix.age <= LOST_HOVER_SECONDS
            if (unit.index == self.spell_index and self._spell_now is not None and unit in flying
                    and (fix is None or fix.age > SPELL_UNSEEN_DROP)):
                # Out of the mocap's sight too long to carry on with it: the
                # next spell cast is flown once it is seen again.
                self._note(f"{self._spell_now.motion.name} stopped: the mocap lost {COLORS[unit.index]['name']}")
                self._spell_now = None
            if pilot is not None and seen:
                pilot.observe(now - fix.age, fix.pos)
            steerable = (pilot is not None and unit.index not in landing and unit.flip_until <= now
                         and unit.link.status().get("state") != "takeoff"
                         and getattr(unit.link, "quiet_until", -math.inf) <= now)
            if steerable and seen:
                if hold.home is None:
                    hold.home = fix.pos.copy()
                pilot.learn(now)
                if pilot.phase == "flying":
                    self._id_height.pop(unit.index, None)
                    spot, moving, height, rate = self._spell_target(unit, pilot, fix, hold, now, dt)
                else:
                    # Steady where it is while it learns its sticks.
                    spot, moving, rate = hold.home, None, 0.0
                    height = self._id_height.setdefault(unit.index, float(fix.pos[1]))
                roll, pitch = pilot.sideways(now, spot, *(moving or ()))
                sticks = Sticks(roll=roll, pitch=pitch, throttle=pilot.climb(now, height, rate, dt))
            if pilot is not None:
                self._show(hold, pilot)
            unit.gate.command(sticks, now)
            out = unit.gate.step(dt, now, CONTROL_RISE, CONTROL_FALL)
            unit.send(out.capped(self.power, max(self.power, HEIGHT_POWER)).powers(1.0), dt)
            if pilot is not None:
                roll, pitch, _, throttle = (v / 100.0 for v in unit.sent)
                pilot.record(now, roll, pitch, throttle)

    def _spell_target(self, unit: DroneUnit, pilot: FlightController, fix: Fix, hold: Pilot, now: float,
                      dt: float) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None, float, float]:
        """Where a drone flies in Spells mode: its spot, how that spot moves
        (velocity, acceleration along x and z), its height and climb rate."""
        index = unit.index
        # Up to the hover height, gently, after its takeoff.
        base = self._spell_base.get(index, float(fix.pos[1]))
        step = max(-RISE_SPEED * dt, min(RISE_SPEED * dt, SPELL_HEIGHT - base))
        base += step
        self._spell_base[index] = base
        rate = step / dt if dt > 0 else 0.0
        if index != self.spell_index:
            return hold.home, None, base, rate
        if self._spell_now is None and abs(SPELL_HEIGHT - base) < 1e-6:
            if self._spell_next is not None:
                key, name, hoop, flip = self._spell_next
                self._spell_next = None
                self._spell_now = self._begin_spell(unit, fix, hold, key, name, hoop, flip)
            elif self._spell_land_after:
                self.spells_land()
                return hold.home, None, base, rate
        perf = self._spell_now
        if perf is None:
            return hold.home, None, base, rate
        due = perf.flip_due()
        if due is not None:
            self._spell_flip(unit, pilot, perf, due, now)
        if isinstance(perf, TurningHoop):
            perf.drone = None if fix.pos is None else np.asarray(fix.pos, float)  # It times its crossings by it.
        if perf.waiting_since is None and unit.flip_until <= now:
            perf.advance(dt)
        news = getattr(perf, "news", None)
        if news:
            perf.news = None
            self.message = news
            self._note(news)
        pos, vel, acc = perf.target()
        if perf.done:
            self._spell_now = None
            self.spells_done.append(perf.motion.key)  # Flown to the end, back where it began.
        return pos, (vel[[0, 2]], acc[[0, 2]]), float(pos[1]), float(vel[1])

    def _begin_spell(self, unit: DroneUnit, fix: Fix, hold: Pilot, key: str, name: str,
                     hoop: int | None = None, flip: str = "off") -> Performance | None:
        """Start a motion where the drone hovers, laid out the way the casters
        face, smaller if it would not fit, or not at all; and slower if the
        power limit will not let the drone keep up with it."""
        # Laid out as the casters see it: from where they are, or were last seen
        # (a wand lowered between spells still means the caster is there).
        right, forward = stage(fix.pos, self.casters or self._casters_seen, np.asarray(self.settings.forward, float))
        origin = np.array((hold.home[0], SPELL_HEIGHT, hold.home[2]))
        pilot = self._pilots.get(unit.index)
        gain = pilot.model.gain if pilot is not None and pilot.phase == "flying" else 1.0
        motion = MOTIONS[key]
        sizes = (1.0, 0.6)
        if key == "hoop":
            body = self.rigid_bodies.get(hoop) if hoop is not None else None
            if body is None or not body.get("tracked") or body.get("centre") is None or body.get("normal") is None:
                if hoop is not None:
                    self._note(f"{name}: hoop {hoop} is not in the mocap's view, so it flew the straight pass instead")
                motion = straight_pass(name, flip)
            else:
                turning = self._turns.get(hoop)
                if turning is not None and turning.centre is not None and abs(turning.rate) >= HOOP_STILL:
                    # It rides on Gita, turning: wait beside it, through as it faces the drone, round, home.
                    perf = TurningHoop.make(name, origin, right, forward, turning, flip)
                    why = self._spell_blocked(unit, perf)
                    if why is not None:
                        self.message = f"{name}: not flown, {why}"
                        self._note(self.message)
                        self.notices.append(self.message)
                        return None
                    if flip == "through":
                        self._note(f"{name}: the hoop is turning, so the flip comes after it, not through it")
                    self.message = f"{COLORS[unit.index]['name']}: {name} (the hoop is turning: it waits for it)"
                    return perf
                # Through the hoop itself: only at full size (smaller would miss it).
                motion = through_hoop(name, origin, right, forward, np.asarray(body["centre"], float),
                                      np.asarray(body["normal"], float), flip)
                sizes = (1.0,)
        reasons = []  # Why each size would not do.
        for scale in sizes:
            pace = pace_for(motion, self.power, max(self.power, HEIGHT_POWER), gain / scale)
            perf = Performance(motion, origin, right, forward, scale=scale, pace=pace)
            why = self._spell_blocked(unit, perf)
            if why is None:
                notes = ([] if scale == 1.0 else ["smaller, to keep clear"]) + (
                    [] if pace > 0.99 else [f"slower: the power limit is {self.power:.0%}"])
                self.message = f"{COLORS[unit.index]['name']}: {name}" + (f" ({'; '.join(notes)})" if notes else "")
                if reasons:
                    self._note(f"{name}, smaller: full size, {reasons[0]}")
                return perf
            reasons.append(why)
        self.message = f"{name}: not flown, {reasons[-1]}"
        self._note(self.message)
        self.notices.append(self.message)
        return None

    def _note(self, text: str) -> None:
        """Something the Spells page should show for a while."""
        self._spell_note = (self._last_now, text)

    def _spell_blocked(self, unit: DroneUnit, perf: Performance) -> str | None:
        """Why a motion's path is not clear, or None if it is."""
        others = []  # (name, where, how far to keep)
        for other in self.units:
            if other is unit:
                continue
            o = self.fix(other, self._last_now)
            if o is not None and o.pos is not None:
                up = other.link.status().get("state") in FLYING_STATES
                others.append((COLORS[other.index]["name"], o.pos, D_SAFE if up else SPELL_PARKED))
        others += [("a parked drone", t.pos, SPELL_PARKED) for t in self._other_scene_drones()]
        gita = self.gita_place()
        bottom, top = HEIGHT_LIMITS
        clearances = [min(SPELL_PEOPLE, float(np.hypot(*(perf.origin - person)[[0, 2]])) - 0.05)
                      for person in self.casters]
        for point in perf.path_points():
            if not bottom <= point[1] <= top:
                return f"it would fly at {point[1]:.2f} m, outside {bottom}-{top} m"
            for name, where, keep in others:
                if float(np.hypot(*(point - where)[[0, 2]])) < keep:
                    return f"{name} is in the way"
            if gita is not None and float(np.hypot(*(point - gita[0])[[0, 2]])) < GITA_RADIUS \
                    and point[1] < gita[1] + GITA_CLEARANCE:
                return "Gita is in the way"
            for person, clear in zip(self.casters, clearances):
                if float(np.hypot(*(point - person)[[0, 2]])) < clear:
                    return f"it would come within {max(0.0, clear):.2f} m of a caster"
        return None

    def _spell_flip(self, unit: DroneUnit, pilot: FlightController, perf: Performance, due: np.ndarray,
                    now: float) -> None:
        """A flip the motion calls for: the way its flip carries the drone
        nearest the way wanted, if it is safe now; else it waits a moment for
        the drone to settle, then goes without."""
        if unit.flip_until > now:
            return
        name = COLORS[unit.index]["name"]
        battery = unit.link.status().get("battery")
        at_hoop = perf.motion.key == "hoop"
        if at_hoop and unit.link.kind == "usb" and battery is not None and battery < HOOP_FLIP_BATTERY:
            perf.flip_skipped()
            self._note(f"{name}'s battery is {battery}%: no flip at the hoop (it needs {HOOP_FLIP_BATTERY}%)")
            return
        if unit.link.kind == "usb" and battery is not None and battery < SPELL_FLIP_BATTERY:
            perf.flip_skipped()
            perf.hop_at = perf.clock
            self._note(f"{COLORS[unit.index]['name']}'s battery is {battery}%: CoDrones will not flip that low, so "
                       "it hops instead. Charge or swap the battery to see flips")
            return
        hold = self._holds.get(unit.index)
        direction, carry = "rear", None
        if hold is not None and hold.heading is not None:
            direction = max(FLIP_EVENTS, key=lambda d: float(flip_carry(hold.heading, d) @ due))
            carry = flip_carry(hold.heading, direction)
        why = self._why_not_flip(unit, now, self._conductor, carry=carry, people=self.casters,
                                 cooldown=SPELL_FLIP_COOLDOWN)
        if why is None and perf.carries_along:
            # Through a hoop: only straight along the way through, or not at all.
            off = math.degrees(math.acos(max(-1.0, min(1.0, float(carry @ due))))) if carry is not None else 180.0
            if off > HOOP_FLIP_AIM:
                why = f"it faces {off:.0f}° off the way through the hoop, so it flies through instead"
        if why is None:
            if unit.link.kind == "usb" and battery is not None and battery < FLIP_LOW_BATTERY:
                self._note(f"{name}'s battery is {battery}%: it may refuse to flip")
            unit.link.flip(direction)
            unit.flip_until = now + FLIP_SECONDS
            self._flipped[unit.index] = now
            pilot.pause(unit.flip_until)
            perf.flip_flown()
            return
        settling = why.startswith("still moving") or why.startswith("it flipped a moment ago")
        if settling and now - (perf.waiting_since if perf.waiting_since is not None else now) < SPELL_FLIP_WAIT:
            if perf.waiting_since is None:
                perf.waiting_since = now
            return
        perf.flip_skipped()
        self.message = f"{perf.motion.name}: no flip, {why}"
        self._note(self.message)

    def _spell_debug(self) -> dict:
        """Everything about the motion under way, for flight recordings."""
        perf = self._spell_now
        out: dict = {
            "base": {COLORS[i]["name"]: round(h, 4) for i, h in self._spell_base.items()},
            "landAfter": self._spell_land_after,
            "waitingToBeFound": [COLORS[i]["name"] for i in self._binding],
            "bodies": {COLORS[u.index]["name"]: self.body_of(u.index) for u in self.units},
            "casters": [[round(float(v), 3) for v in c] for c in self.casters],
        }
        if perf is not None:
            pos, vel, acc = perf.target()
            plain = lambda v: [round(float(x), 4) for x in v]  # (Sent to the page as JSON: no numpy.)
            out["motion"] = {
                "key": perf.motion.key, "clock": round(float(perf.clock), 3), "seconds": float(perf.motion.seconds),
                "pace": round(float(perf.pace), 3), "scale": float(perf.scale), "origin": plain(perf.origin),
                "right": plain(perf.right), "forward": plain(perf.forward), "target": plain(pos),
                "targetVel": plain(vel), "targetAcc": plain(acc), "flipsDone": perf.flips_done,
                "flips": len(perf.motion.flips), "waitingSince": perf.waiting_since,
            }
            if isinstance(perf, TurningHoop):
                out["motion"]["hoop"] = perf.debug()  # Its phase, and the hoop as it sees it.
        return out

    def spells_status(self) -> dict:
        """What the spells' drone is doing, for the Spells page."""
        index = self.spell_index
        if index is None or self.mode != "spells":
            note = self._spell_note[1] if self._last_now - self._spell_note[0] < SPELL_NOTE_SECONDS else ""
            return {"drone": None, "battery": None, "seen": False, "state": None, "doing": "", "next": "", "status": "",
                    "note": note}
        unit = next((u for u in self.units if u.index == index), None)
        hold = self._holds.get(index)
        fix = None if unit is None else self.fix(unit, self._last_now)
        return {
            "drone": COLORS[index]["name"],
            "battery": None if unit is None else unit.link.status().get("battery"),
            "seen": fix is not None and fix.pos is not None and fix.age <= LOST_HOVER_SECONDS,
            # How the mocap follows it: its rigid body, its loose markers (the body lost), or a marker cluster.
            "by": ("markers" if self.body_of(index) in self._by_markers else "body") if self.body_of(index) is not None
                  else "cluster",
            "state": None if unit is None else unit.link.status().get("state"),
            "doing": self._spell_now.motion.name if self._spell_now is not None else "",
            "next": self._spell_next[1] if self._spell_next is not None else "",
            "status": "" if hold is None else hold.status,
            "note": self._spell_note[1] if self._last_now - self._spell_note[0] < SPELL_NOTE_SECONDS else "",
            "debug": self._spell_debug(),
        }

    # Following Gita.

    def follow_gita(self, on: bool) -> str:
        """Ride above Gita, or go back to their own spots. Returns what the
        drones will do, for the page."""
        if on == self.following:
            return ""
        self.following = on
        if on:
            self._ride_spot.clear()
            if self._gita_now(self._last_now) is None:
                return "The drones will ride on Gita once the mocap can see it"
            return "The drones are climbing to ride on Gita"
        for index, leg in list(self._legs.items()):
            if leg == "rise":
                del self._legs[index]  # Never left its spot: just come back down.
            else:
                self._legs[index] = "leave"
        self._ride_spot.clear()
        return "The drones are going back to their own spots"

    def _gita_now(self, now: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
        """Where Gita is, how tall, and its velocity and acceleration
        (smoothed), worked out once per tick."""
        if self._gita_motion is not None and self._gita_motion[0] == now:
            return self._gita_motion[1:]
        place = self.gita_place()
        if place is None:
            self._gita_motion = None
            return None
        pos, top = np.asarray(place[0], float), float(place[1])
        vel, acc = np.zeros(3), np.zeros(3)
        if self._gita_motion is not None and 0 < now - self._gita_motion[0] < 0.5:
            t0, p0, _, v0, a0 = self._gita_motion
            step = now - t0
            vel = v0 + ((pos - p0) / step - v0) * (1 - math.exp(-step / GITA_SMOOTHING))
            acc = a0 + ((vel - v0) / step - a0) * (1 - math.exp(-step / GITA_TURN_SMOOTHING))
        self._gita_motion = (now, pos, top, vel, acc)
        return pos, top, vel, acc

    def _assign_rides(self, fixes: dict[int, Fix | None], gita) -> None:
        """Give each drone riding (or about to) a spot on the ring, matched so
        the paths in are shortest overall, which keeps them from crossing."""
        riders = sorted(u.index for u in self.units
                        if (p := self._pilots.get(u.index)) is not None and p.phase == "flying"
                        and fixes.get(u.index) is not None and fixes[u.index].pos is not None)
        if not riders or gita is None or set(riders) == set(self._ride_spot):
            return
        spots = [np.array(s) for s in RIDE_SPOTS[min(len(riders), max(RIDE_SPOTS))]]
        here = {i: fixes[i].pos[[0, 2]] - gita[0][[0, 2]] for i in riders}
        best = min(itertools.permutations(range(len(spots)), len(riders)),
                   key=lambda order: sum(float(np.hypot(*(spots[k] - here[i]))) for i, k in zip(riders, order)))
        self._ride_spot = {i: spots[k] for i, k in zip(riders, best)}
        self._ride_rank = {i: rank for rank, i in enumerate(riders)}

    def _leg_target(self, index: int, pilot: FlightController, fix: Fix, hold: Pilot, gita
                    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None, float | None]:
        """Where this drone flies to, how that spot is moving (velocity and
        acceleration), and at what height (None: the wand's), for its leg of
        following Gita."""
        leg = self._legs.get(index)
        if self.following and leg is None and pilot.phase == "flying" and index in self._ride_spot:
            leg = self._legs[index] = "rise"
            self._rise_from[index] = fix.pos.copy()
        if leg is None:
            return hold.home, None, None
        if gita is not None:
            bottom, top = HEIGHT_LIMITS
            self._ride_height[index] = min(top, gita[1] + GITA_CLEARANCE + RIDE_STEP * self._ride_rank.get(index, 0))
        height = self._ride_height.get(index, float(fix.pos[1]))
        if leg == "rise":
            if gita is not None and index in self._ride_spot and fix.pos[1] >= height - RIDE_CLIMBED:
                leg = self._legs[index] = "ride"
            else:
                return self._rise_from[index], None, height
        if leg == "ride":
            if gita is None or index not in self._ride_spot:
                return fix.pos.copy(), None, height  # Gita out of sight: wait where it is.
            spot = gita[0].copy()
            spot[[0, 2]] += self._ride_spot[index]
            return spot, (gita[2][[0, 2]], gita[3][[0, 2]]), height
        # Leaving: home at riding height, down once clear of Gita.
        clear = gita is None or float(np.hypot(*(fix.pos - gita[0])[[0, 2]])) >= GITA_RADIUS + 0.1
        if clear or float(np.hypot(*(fix.pos - hold.home)[[0, 2]])) < RIDE_HOME:
            del self._legs[index]
            return hold.home, None, None
        return hold.home, None, height

    # Height mode's spots.

    def _track_spots(self, now: float, flying: list[DroneUnit], fixes: dict[int, Fix | None]) -> None:
        """Each flight learns its drone afresh (it may have been picked up and
        turned). A real drone's spot comes from the cluster matched to it as it
        rose, never from an older match that a re-capture may have moved."""
        for unit in self.units:
            if unit in flying:
                continue
            hold = self._holds.setdefault(unit.index, Pilot(unit.index))
            hold.phase, hold.heading, hold.status = "waiting", None, "Waiting for takeoff"
            self._pilots.pop(unit.index, None)
            self._id_height.pop(unit.index, None)
            self._legs.pop(unit.index, None)
            fix = fixes.get(unit.index)
            if unit.link.kind == "sim" and fix is not None:
                hold.home = fix.pos.copy()
            elif unit.index not in self._binding:
                hold.home = None  # Set again when it is matched at takeoff.

    def wand_level(self, now: float, wand: WandFeatures) -> float | None:
        """Where the tip is in its recent up-and-down range: 0 bottom, 1 top."""
        if not wand.tracked:
            return None
        y = float(wand.tip[1])
        history = self._tip_history
        history.append((now, y))
        while history and now - history[0][0] > HEIGHT_WINDOW:
            history.popleft()
        heights = np.array([h for _, h in history])
        lo, hi = float(np.percentile(heights, 5)), float(np.percentile(heights, 95))
        if hi - lo < HEIGHT_MIN_SPAN:
            mid = (hi + lo) / 2  # A held wand: centred, so the drones sit mid-band.
            lo, hi = mid - HEIGHT_MIN_SPAN / 2, mid + HEIGHT_MIN_SPAN / 2
        return max(0.0, min(1.0, (y - lo) / (hi - lo)))

    def _follow_tip(self, dt: float, now: float, wand: WandFeatures) -> None:
        """Move the height being flown to toward the wand's place in the band."""
        level = self.wand_level(now, wand)
        self.level = level
        if level is None:
            self._ride_rate = 0.0
            return
        low, high = self.height_range
        target = low + level * (high - low)
        mix = 1.0 - math.exp(-dt / HEIGHT_SMOOTHING) if dt > 0 else 1.0
        wanted = self._ride + (target - self._ride) * mix
        step = max(-HEIGHT_SPEED * dt, min(HEIGHT_SPEED * dt, wanted - self._ride))
        self._ride_rate = step / dt if dt > 0 else 0.0
        self._ride = max(low, min(high, self._ride + step))
        self.formation.ride = self._ride  # The dances fly at the same height.

    def set_height_range(self, low: float, high: float) -> None:
        bottom, top = HEIGHT_LIMITS
        low = max(bottom, min(top - 0.1, float(low)))
        high = max(low + 0.1, min(top, float(high)))
        self.height_range = (low, high)
        self.settings.drone_height_min, self.settings.drone_height_max = low, high

    def _height_hazards(self, now: float, flying: list[DroneUnit], fixes: dict[int, Fix | None]) -> set[int]:
        """Land a drone lost in the mocap too long, or the lower of two too close."""
        landing: set[int] = set()
        for unit in flying:
            fix = fixes.get(unit.index)
            # Its markers spin through a flip, so it may vanish for a moment.
            if unit.flip_until + 1.0 > now:
                continue
            if fix is not None and fix.age > LOST_LAND_SECONDS and unit.link.kind == "usb" and self.mode == "spells":
                # The spells keep it up until the game ends: it hovers on its own.
                if unit.index not in self._unseen_warned:
                    self._unseen_warned.add(unit.index)
                    self._note(f"{COLORS[unit.index]['name']} is lost in the mocap: it hovers on its own until it "
                               "is seen again")
                continue
            if fix is not None and fix.age > LOST_LAND_SECONDS and unit.link.kind == "usb":
                landing.add(unit.index)
                self.land(unit.index, by_hand=False)
                self.message = f"Landing {COLORS[unit.index]['name']}: lost in the mocap for too long"
        seen = [(u, fixes[u.index]) for u in flying if fixes.get(u.index) is not None and fixes[u.index].age < LOST_HOVER_SECONDS]
        for i, (a, fa) in enumerate(seen):
            for b, fb in seen[i + 1:]:
                key = (a.index, b.index)
                if float(np.linalg.norm(fa.pos - fb.pos)) < D_CRIT:
                    since = self._too_close.setdefault(key, now)
                    if now - since > CRIT_SECONDS:
                        lower = a if fa.pos[1] <= fb.pos[1] else b
                        landing.add(lower.index)
                        self.land(lower.index, by_hand=False)
                        self.message = f"Landing {COLORS[lower.index]['name']}: it came too close to another drone"
                        self._too_close.pop(key, None)
                else:
                    self._too_close.pop(key, None)
        return landing

    def _parked_spots(self, flying: dict[int, bool]) -> list[np.ndarray]:
        """Where every drone on the ground sits, flown in the formation or not."""
        spots = []
        for unit in self.units:
            if flying.get(unit.index) or unit.index in self.formation.pilots:
                continue  # Flying, or already known to the formation by its home.
            if unit.link.kind == "sim":
                spots.append(np.array((unit.link.x, 0.0, unit.link.z)))
        spots += [t.pos.copy() for t in self._other_scene_drones() if t.pos[1] - t.floor < BIND_RISE]
        return spots

    def _other_scene_drones(self) -> list:
        """The mocap scene's drone clusters that are none of the drones being
        flown: not matched to one, nor sitting on one followed by its rigid body."""
        if self.kind != "usb" or self.scene is None or not self.scene.captured:
            return []
        bound = set(self.bindings.values())
        followed = [seen[1] for u in self.units if (body := self.body_of(u.index)) is not None
                    and (seen := self._body_seen.get(body)) is not None]
        return [t for k, t in enumerate(self.scene.drones) if k not in bound
                and all(float(np.linalg.norm(t.pos - p)) > SAME_DRONE for p in followed)]

    def _fly_formation(self, dt: float, now: float, wand: WandFeatures, music: Music) -> None:
        self._follow_tip(dt, now, wand)
        fixes = {}
        flying = {}
        for unit in self.units:
            fix = self.fix(unit, now)
            if fix is not None:
                fixes[unit.index] = fix
            flying[unit.index] = unit.link.status().get("state") in FLYING_STATES
        gita = self.gita_place()
        self.formation.parked = self._parked_spots(flying)
        commands, landings = self.formation.step(now, fixes, flying, music, wand, gita)
        for index, reason in landings.items():
            self.land(index, by_hand=False)
            self.message = f"Landing {COLORS[index]['name']}: {reason}"
        count = len(self.units)
        if music.playing:
            self.dance = dance_for(music.bpm, self.dance)
        for unit in self.units:
            command = commands.get(unit.index)
            if command is not None:
                unit.gate.command(Sticks(command.roll, command.pitch, command.yaw, command.throttle), now)
            elif unit.index not in self.formation.pilots and music.playing and wand.tracked:
                # Not matched to any mocap markers, so it cannot be placed:
                # it dances the same dance open-loop rather than sitting still.
                moves = Sticks() if self.choreography == "height" else dance_sticks(self.dance, wand, music, unit.index, count, now)
                unit.gate.command(self._faded(unit, moves, music, now), now)
            sticks = unit.gate.step(dt, now)
            unit.send(sticks.powers(self.power), dt)

    def snapshot(self) -> dict:
        now = self._last_now
        drones = []
        for unit in self.units:
            entry = unit.snapshot()
            fix = self.fix(unit, now) if unit.link.kind == "usb" else None
            if fix is not None and fix.pos is not None:
                entry.update(x=float(fix.pos[0]), y=float(fix.pos[1]), z=float(fix.pos[2]), tracked=fix.age < 0.4)
            pilot = self.formation.pilots.get(unit.index)
            if (self._height_mode or self.mode == "spells") and unit.index in self._holds:
                pilot = self._holds[unit.index]  # Height mode's hold, in the same place on the page.
                pilot.target = pilot.home  # Its spot, so recordings show how far it drifted.
            entry["formation"] = None if pilot is None else {
                "phase": pilot.phase,
                "status": pilot.status,
                "heading": None if pilot.heading is None else math.degrees(pilot.heading),
                "target": None if pilot.target is None else [float(v) for v in pilot.target],
            }
            entry["bound"] = unit.link.kind == "sim" or unit.index in self.bindings or self.body_of(unit.index) is not None
            entry["body"] = self.body_of(unit.index)  # Its rigid body in Motive, if it is followed by one.
            pilot_ctl = self._pilots.get(unit.index) if (self._height_mode or self.mode == "spells") else None
            # What the controller has learnt of this drone, for recordings.
            entry["control"] = None if pilot_ctl is None else {
                "headingSd": math.degrees(pilot_ctl.model.heading_sd),
                "gain": pilot_ctl.model.gain,
                "rollSign": pilot_ctl.model.roll_sign,
                "drift": [float(v) for v in pilot_ctl.model.drift],
                "climb": [round(float(v), 3) for v in pilot_ctl.climber.theta],
            }
            drones.append(entry)
        return {
            "kind": self.kind,
            "mode": self.mode,
            "style": self.style,
            "power": self.power,
            "maxPower": MAX_POWER,
            "stopped": self.stopped,
            "message": self.message,
            "linkError": self.link_error,
            "count": self.settings.drone_count,
            "pattern": self.formation.pattern,
            "dance": self.dance,
            "autoFly": self.auto_fly,
            "crew": self.crew,
            "choreography": self.choreography,
            "heightRange": list(self.height_range),
            "heightLimits": list(HEIGHT_LIMITS),
            "rideHeight": self._ride,
            "following": self.following,
            "legs": {COLORS[i]["name"]: leg for i, leg in self._legs.items()},
            "wandLevel": self.level,
            "spells": self.spells_status(),
            "bodyPins": list(self.body_pins),
            "drones": drones,
        }

    def close(self, wait: float = 0.0) -> None:
        """Land everything and release the controllers."""
        self.mode = "off"
        self._close_links()
        deadline = time.monotonic() + wait
        for unit in self.units:
            if isinstance(unit.link, UsbDrone):
                unit.link.join(max(0.0, deadline - time.monotonic()))
