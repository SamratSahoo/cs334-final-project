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
from .formation import (CRIT_SECONDS, D_CRIT, D_SAFE, GITA_RADIUS, PARALLEL_ID_SPACING, Fix, Formation,
                        Pilot, forward_of, right_of)

log = logging.getLogger(__name__)

MODES = ("off", "teleop", "wand")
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

# Power is the share of full stick the dashboard may ever send. The ceiling is
# enforced here, not only on the slider.
MIN_POWER = 0.1
MAX_POWER = 1.0  # Full stick. Above HIGH_POWER the page warns: the drones get fast.
HIGH_POWER = 0.6

COMMAND_TIMEOUT = 0.3  # Seconds a stick command stays valid, as for Gita.
STICK_RISE = 3.0  # Fraction of full stick per second when speeding up.
STICK_FALL = 8.0  # And when easing off, which should be quicker.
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
HEIGHT_KP = 2.5  # Throttle per metre of height error.
HEIGHT_KD = 0.6  # Throttle per m/s, against the gap in climb rate.
HEIGHT_DEADBAND_ERROR = 0.04  # Metres: errors past this get at least...
HEIGHT_MIN_PUSH = 0.4  # ...this much throttle, to clear the drone's dead band.
HEIGHT_TAKEOFF_SPACING = 0.4  # Metres between drones to take off in Height mode.
HEIGHT_POWER = 0.6  # Throttle cap in Height mode; the power limit still caps the rest.
# Holding each drone over its takeoff spot in Height mode, by the mocap. The
# drones' own position hold drifts (one went 0.6 m in a minute), so once a
# drone's heading is known, roll and pitch pull it back.
HOLD_SETTLE = 1.0  # Seconds of steady flight before its heading test.
# The heading test: a push and the same back, so the drone does not coast off.
HOLD_TEST_STICK = 0.4  # 0.3 moved one drone 5 cm, no more than its drift.
HOLD_TEST_STEPS = (("settle", 0.5), ("pitch+", 0.5), ("pitch-", 0.5), ("coast", 0.6),
                   ("roll+", 0.5), ("roll-", 0.5), ("coast", 0.6))
HOLD_TEST_MIN_MOVE = 0.05  # Metres the farthest point must reach.
# These drones coast: a stick sets their acceleration more than their speed,
# so the hold leans on braking.
HOLD_KP = 0.9  # Stick per metre off its spot.
HOLD_KD = 1.1  # Stick per m/s, braking.
HOLD_MAX = 0.35  # The most stick the hold uses: a correction, never a dash.
# A drone's own drift is steady (one leaned 10 cm off for 15 s against the
# hold's pull), so a slow integral takes it out. Capped, so it cannot wind up.
HOLD_KI = 0.25  # Stick per metre-second off its spot.
HOLD_I_MAX = 0.15  # The most stick the integral adds.
HOLD_I_ZONE = 0.3  # Metres: it only gathers this close, not while far off.
# Before its heading test a drone must have stopped sliding from its takeoff:
# a slide outweighs the nudges and gives a wrong heading.
HOLD_STILL_SPEED = 0.06  # m/s.
HOLD_STILL_WAIT = 4.0  # Seconds to wait for that before testing anyway.
# Moving away from its spot while held means the heading is wrong: test again.
HOLD_RETEST = 0.35  # Metres off, and...
HOLD_RETEST_SPEED = 0.1  # ...still going away this fast (m/s).
HOLD_RETRIES = 2  # Tests again this many times before giving up the hold.
HOLD_GRACE = 2.0  # Seconds a new hold has to brake before it is judged.
# A wrong heading shows sooner than that: the drone moves against the push.
# (One pushed on a wrong heading went 0.8 m in 2 s.)
HOLD_AGAINST_SPEED = 0.12  # m/s against the way it is pushed...
HOLD_AGAINST_SECONDS = 0.4  # ...for this long, while pushed at least...
HOLD_AGAINST_PUSH = 0.12  # ...this hard: test again at once.
HOLD_RETRIES_RESET = 10.0  # Seconds of good holding that earn the retries back.
HOLD_AWAY_SECONDS = 0.6  # Going away this long, past HOLD_RETEST, is proof.
HOLD_GIVE_UP = 0.6  # Metres off its spot while holding: the heading is wrong; stop pulling.
LOST_HOVER_SECONDS = 0.4
LOST_LAND_SECONDS = 2.5
DANCE_FADE_BEATS = 8  # Open-loop dances grow in over this, spiralling out from the spot.
OPEN_LOOP_CLIMB = 0.5  # m/s of wand rise that asks an open-loop drone for full climb.

# Real drones with a mocap scene take off one at a time, so the cluster of
# markers that rises can be matched to the drone that was told to.
TAKEOFF_STAGGER = 2.5
BIND_RISE = 0.12  # Metres a cluster must climb to count as taking off.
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


def _limit(value: float, bound: float) -> float:
    if not math.isfinite(value):
        return 0.0  # NaN passes every comparison, so it would pass the clamp.
    return max(-bound, min(bound, value))


def _approach(current: float, target: float, dt: float) -> float:
    slowing = abs(target) < abs(current) or current * target < 0
    step = (STICK_FALL if slowing else STICK_RISE) * dt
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

    def step(self, dt: float, now: float) -> Sticks:
        self.stale = now - self._stamp > COMMAND_TIMEOUT
        target = Sticks() if self.stale else self._target
        self.output = Sticks(
            *(_approach(c, t, dt) for c, t in zip(self.output.values(), target.values()))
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

    def flip(self) -> None: ...

    def status(self) -> dict: ...

    def close(self) -> None: ...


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
            back = 0.35 / whole * step
            self.x -= math.sin(self.heading) * back
            self.z -= math.cos(self.heading) * back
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

    def flip(self) -> None:
        if self.state == "flight":
            self.state = "flip"
            self._flip_left = 1.0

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

    ports = [p.device for p in list_ports.comports() if p.vid in CONTROLLER_VIDS]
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

    def flip(self) -> None:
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
            for _ in range(3):  # Volatile radio, as for takeoff.
                drone.sendFlip(FlightEvent.FlipRear)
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
        self._takeoffs: list[tuple[float, int]] = []
        self._last_launch = -math.inf
        self._scene_version = -1
        self._flips: list[tuple[float, int]] = []
        self._flip_climb: dict[int, float] = {}  # Drone -> until when it climbs to flip height.
        self._flipped: dict[int, float] = {}  # Drone -> when it last flipped.
        self._against_since: dict[int, float] = {}
        self._hold_prev: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # (velocity, push) last tick.
        self._hold_accel: dict[int, np.ndarray] = {}
        self._test_height: dict[int, float] = {}  # Height held through each heading test.
        self._slide: dict[int, list] = {}  # Velocities over the step before a nudge.
        self._hold_started: dict[int, float] = {}
        self._away_since: dict[int, float] = {}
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
        # Height mode's position hold, per drone: its spot, and its heading once tested.
        self._holds: dict[int, Pilot] = {}
        self._flying_since: dict[int, float] = {}
        self._hold_far: dict[tuple[int, str], np.ndarray] = {}
        self._hold_i: dict[int, np.ndarray] = {}  # The hold's integral, per drone.
        self._retests: dict[int, int] = {}
        self._still_since: dict[int, float] = {}
        self._ready_since: dict[int, float] = {}
        self._hold_dt = 0.0
        self._tip_history: deque[tuple[float, float]] = deque()
        self.level: float | None = None  # The wand's place in its range, 0..1.
        self._ride_rate = 0.0
        self._too_close: dict[tuple[int, int], float] = {}
        self._was_playing = False
        self._quiet_since: float | None = None
        self._auto_launched: set[int] = set()
        self.dance = "weave"
        self._previous_dance = "weave"
        self._dance_switched = -math.inf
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
                if gap < GITA_RADIUS:
                    return f"{name} is {gap:.2f} m from Gita; move it at least {GITA_RADIUS} m away"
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
        elif self.scene is not None and self.scene.captured:
            self._binding[unit.index] = self._last_now
            self.bindings.pop(unit.index, None)
            self._last_launch = self._last_now
        unit.link.takeoff()

    def land(self, index: int | None = None, by_hand: bool = True) -> None:
        targets = {u.index for u in self._targets(index)}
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
                      climbing: bool = False) -> str | None:
        """Why this drone may not flip now, or None if it may. With climbing, a
        drone that is merely a little low counts, since it will climb first."""
        status = unit.link.status()
        hold = self._holds.get(unit.index)
        fix = self.fix(unit, now)
        if status.get("state") != "flight":
            return "not in steady flight"
        if now - self._flipped.get(unit.index, -math.inf) < FLIP_COOLDOWN:
            return "it flipped a moment ago"
        if hold is None or hold.phase != "flying" or hold.heading is None:
            return "its heading is not known yet, so which way is back is not either"
        if fix is None or fix.pos is None or fix.age > LOST_HOVER_SECONDS:
            return "the mocap cannot see it"
        lowest = FLIP_MIN_HEIGHT - (FLIP_CLIMB_TO - FLIP_MIN_HEIGHT + 0.5 if climbing else 0.0)
        if float(fix.pos[1]) < lowest:
            return f"only {fix.pos[1]:.2f} m up (it needs {FLIP_MIN_HEIGHT:.1f} m)"
        if not climbing and float(np.linalg.norm(fix.vel)) > FLIP_STEADY:
            return f"still moving ({np.linalg.norm(fix.vel):.2f} m/s)"
        lands = fix.pos - forward_of(hold.heading) * FLIP_TRAVEL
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
        return None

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
                self._hold_i[unit.index] = np.zeros(2)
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
        track_index = self.bindings.get(unit.index)
        if self.scene is None or track_index is None or track_index >= len(self.scene.drones):
            return None
        track = self.scene.drones[track_index]
        return Fix(track.pos.copy(), track.vel.copy(), max(0.0, now - track.seen), float(track.yaw))

    def _bind(self, now: float) -> None:
        """Match each drone told to take off with the cluster that rose."""
        if self.scene is None:
            return
        for index, started in sorted(self._binding.items(), key=lambda item: item[1]):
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
            elif now - started > BIND_TIMEOUT:
                del self._binding[index]
                self.message = (
                    f"{COLORS[index]['name']} took off but no tracked drone rose in the mocap; landing it"
                )
                self.land(index)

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

    def update(self, dt: float, now: float, wand: WandFeatures, music: Music) -> None:
        self._last_now = now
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
            grounded = [u.index for u in self.units if self._state(u.index) == "ready"]
            launched = []
            for index in grounded:
                self.takeoff(index)
                if self._airborne(index):
                    launched.append(index)
            self._auto_launched.update(launched)
            if launched:
                self.message = "You started conducting: " + self.message[0].lower() + self.message[1:]
        if playing:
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
        """Height mode: every flying drone holds its spot and flies at the wand
        tip's height, one to one.

        Height is steered straight from the mocap: a drone's altitude is known
        and the throttle works the same whichever way it faces, so this needs
        no heading test and no beat, only the wand in view. Sideways, sticks
        stay centred and each drone holds its place with its own position
        hold. A drone with no mocap position follows the wand's rise and fall.
        """
        self._follow_tip(dt, now, wand)
        self._hold_dt = dt
        fixes = {u.index: self.fix(u, now) for u in self.units}
        flying = [u for u in self.units if u.link.status().get("state") in FLYING_STATES]
        landing = self._height_hazards(now, flying, fixes)
        self._track_spots(now, flying, fixes)
        for unit in self.units:
            sticks = Sticks()
            fix = fixes.get(unit.index)
            if unit.flip_until > now:
                pass  # Mid-backflip: its own manoeuvre, sticks centred.
            elif unit in flying and unit.index not in landing and unit.link.status().get("state") != "takeoff":
                if fix is not None and fix.pos is not None:
                    if fix.age > LOST_HOVER_SECONDS:
                        sticks = Sticks()  # Lost in the mocap: hold still.
                    else:
                        target, rate = self._ride, self._ride_rate
                        hold = self._holds.get(unit.index)
                        if hold is not None and hold.phase == "identifying" and unit.index in self._test_height:
                            # Steady through its heading test: a climb at full
                            # throttle once swamped the nudges.
                            target, rate = self._test_height[unit.index], 0.0
                        elif self._flip_climb.get(unit.index, -math.inf) > now:
                            target, rate = max(target, FLIP_CLIMB_TO), 0.0  # Up to flip height first.
                        error = target - float(fix.pos[1])
                        throttle = HEIGHT_KP * error + HEIGHT_KD * (rate - float(fix.vel[1]))
                        # Past a small error, push at least hard enough to get
                        # out of the drone's own dead band.
                        if abs(error) > HEIGHT_DEADBAND_ERROR:
                            throttle = math.copysign(max(abs(throttle), HEIGHT_MIN_PUSH), throttle)
                        test = self._heading_test(unit, fix, now, fixes)
                        roll, pitch = test if test is not None else self._hold_spot(unit, fix, now)
                        sticks = Sticks(roll=roll, pitch=pitch, throttle=max(-1.0, min(1.0, throttle)))
                elif wand.tracked:
                    sticks = Sticks(throttle=max(-1.0, min(1.0, self._wand_rise / OPEN_LOOP_CLIMB)))
            unit.gate.command(sticks, now)
            # Climbing gets its own, higher cap: height is held inside the band
            # by the mocap, and at the sideways cap the push was too weak to
            # clear the drone's dead band.
            unit.send(unit.gate.step(dt, now).powers(self.power, max(self.power, HEIGHT_POWER)), dt)

    # Height mode's position hold.

    def _track_spots(self, now: float, flying: list[DroneUnit], fixes: dict[int, Fix | None]) -> None:
        """Each flight tests its heading afresh (a drone may have been picked up
        and turned). A real drone's spot comes from the cluster matched to it
        as it rose, never from an older match that a re-capture may have moved."""
        for unit in self.units:
            state = unit.link.status().get("state")
            if unit in flying:
                if state == "flight":
                    self._flying_since.setdefault(unit.index, now)
                continue
            self._flying_since.pop(unit.index, None)
            hold = self._holds.setdefault(unit.index, Pilot(unit.index))
            hold.phase, hold.heading, hold.status, hold.id_tries = "waiting", None, "Waiting for takeoff", 0
            hold.reset_id()
            self._hold_i[unit.index] = np.zeros(2)
            self._retests[unit.index] = 0
            self._still_since.pop(unit.index, None)
            fix = fixes.get(unit.index)
            if unit.link.kind == "sim" and fix is not None:
                hold.home = fix.pos.copy()
            elif unit.index not in self._binding:
                hold.home = None  # Set again when it is matched at takeoff.

    def _heading_test(self, unit: DroneUnit, fix: Fix, now: float,
                      fixes: dict[int, Fix | None]) -> tuple[float, float] | None:
        """Roll and pitch for the heading test, or None when it is not running.

        Once per flight: a short push forward then the same back, and the same
        sideways. The push back cancels the coasting (one firm nudge slid a
        drone half a metre), and the farthest point reached shows the way the
        stick pushes it. Height keeps following the wand throughout.
        """
        hold = self._holds.setdefault(unit.index, Pilot(unit.index))
        if hold.home is None:
            hold.home = fix.pos.copy()
        if hold.phase == "waiting":
            since = self._flying_since.get(unit.index)
            quiet_until = getattr(unit.link, "quiet_until", -math.inf)
            # Not until it is in steady flight and its takeoff has stopped
            # ignoring the sticks (they are not even sent until then).
            if since is None or now - since < HOLD_SETTLE or time.monotonic() < quiet_until + 0.3:
                return None
            # And not while it is still sliding from its takeoff (or the last
            # test): the slide would be read as the nudge.
            ready = max(since + HOLD_SETTLE, self._ready_since.setdefault(unit.index, now))
            if float(np.hypot(fix.vel[0], fix.vel[2])) > HOLD_STILL_SPEED:
                self._still_since.pop(unit.index, None)
            else:
                self._still_since.setdefault(unit.index, now)
            still = self._still_since.get(unit.index)
            if (still is None or now - still < 0.3) and now - ready < HOLD_STILL_WAIT:
                hold.status = "Heading test: waiting for it to settle"
                return None
            for other, h in self._holds.items():
                o = fixes.get(other)
                if (other != unit.index and h.phase == "identifying" and o is not None and o.pos is not None
                        and np.hypot(*(o.pos - fix.pos)[[0, 2]]) < PARALLEL_ID_SPACING):
                    return None  # Neighbours close enough to meet go in turn.
            hold.phase = "identifying"
            hold.reset_id()
            hold.id_started = now
            hold.id_marks = []  # Where each nudge starts: forward's, then sideways'.
            self._test_height[unit.index] = float(fix.pos[1])
            self._slide[unit.index] = []
            self._ready_since.pop(unit.index, None)
            self._hold_far.pop((unit.index, "far-pitch"), None)
            self._hold_far.pop((unit.index, "far-roll"), None)
        if hold.phase != "identifying":
            return None
        push = HOLD_TEST_STICK * (1.6 if hold.id_tries else 1.0)
        step, length = HOLD_TEST_STEPS[hold.id_step]
        if step == "settle":
            # Its own slide, measured before any nudge. (Not in the coasts
            # between: those are the last nudge still carrying it.)
            self._slide.setdefault(unit.index, []).append(fix.vel[[0, 2]].copy())
        if now - hold.id_started >= length:
            hold.id_step += 1
            hold.id_started = now
            if hold.id_step == len(HOLD_TEST_STEPS):
                return self._finish_heading_test(unit, hold, fix)
            step, _ = HOLD_TEST_STEPS[hold.id_step]
            if step in ("pitch+", "roll+"):
                # Where this nudge starts from, and the slide it already had,
                # averaged over the first pause (one moment's speed is noisy).
                seen = self._slide.get(unit.index) or [fix.vel[[0, 2]]]
                hold.id_marks.append((fix.pos.copy(), np.mean(seen, axis=0), now))
        # The farthest it gets from where each nudge started, less the slide it
        # already had, which would have carried it on anyway.
        if hold.id_marks and step != "settle":
            origin, slide, began = hold.id_marks[-1]
            moved = (fix.pos - origin)[[0, 2]] - slide * (now - began)
            # A coast belongs to the nudge before it: the first is forward's.
            key = "far-pitch" if len(hold.id_marks) == 1 else "far-roll"
            far = self._hold_far.setdefault((unit.index, key), np.zeros(2))
            if np.hypot(*moved) > np.hypot(*far):
                self._hold_far[(unit.index, key)] = moved
        hold.status = {"settle": "Heading test: holding", "pitch+": "Heading test: forward nudge",
                       "pitch-": "Heading test: forward nudge", "roll+": "Heading test: sideways nudge",
                       "roll-": "Heading test: sideways nudge", "coast": "Heading test: holding"}[step]
        return {"pitch+": (0.0, push), "pitch-": (0.0, -push), "roll+": (push, 0.0),
                "roll-": (-push, 0.0)}.get(step, (0.0, 0.0))

    def _finish_heading_test(self, unit: DroneUnit, hold: Pilot, fix: Fix) -> tuple[float, float]:
        name = COLORS[unit.index]["name"]
        marks = hold.id_marks
        far_pitch = self._hold_far.pop((unit.index, "far-pitch"), None)
        far_roll = self._hold_far.pop((unit.index, "far-roll"), None)
        hold.reset_id()
        if len(marks) < 2 or far_pitch is None or far_roll is None:
            failed = "it lost sight of the drone during the heading test"
        else:
            forward, sideways = far_pitch, far_roll
            if min(np.hypot(*forward), np.hypot(*sideways)) < HOLD_TEST_MIN_MOVE:
                failed = "it barely moved during the heading test"
            else:
                heading = math.atan2(forward[0], forward[1])
                right = right_of(heading)[[0, 2]]
                along = float(np.dot(sideways / np.hypot(*sideways), right))
                if abs(along) < 0.5:
                    failed = "the sideways nudge went neither left nor right of forward"
                else:
                    hold.heading = heading
                    hold.roll_sign = 1.0 if along > 0 else -1.0
                    hold.throttle_sign = 1.0
                    hold.phase = "flying"
                    hold.note = "roll stick reversed on this drone, corrected" if along < 0 else ""
                    self._hold_i[unit.index] = np.zeros(2)
                    self._hold_started[unit.index] = self._last_now
                    self._away_since.pop(unit.index, None)
                    self._hold_prev.pop(unit.index, None)
                    self._hold_accel.pop(unit.index, None)
                    hold.status = "Holding its spot" + (f"; {hold.note}" if hold.note else "")
                    return 0.0, 0.0
        if hold.id_tries < HOLD_RETRIES:
            # Again, a little firmer: a slide or a gust can spoil one test.
            hold.id_tries += 1
            hold.phase = "waiting"
            hold.status = f"Heading test again, firmer ({failed})"
            return 0.0, 0.0
        hold.phase = "nohold"
        hold.status = f"No position hold: {failed}"
        self.message = f"{name} may drift: {failed}"
        return 0.0, 0.0

    def _hold_spot(self, unit: DroneUnit, fix: Fix, now: float) -> tuple[float, float]:
        """Roll and pitch that pull a drone back over its spot."""
        hold = self._holds.get(unit.index)
        if hold is None or hold.phase != "flying" or hold.heading is None or hold.home is None:
            return 0.0, 0.0
        name = COLORS[unit.index]["name"]
        off = (hold.home - fix.pos)[[0, 2]]
        distance = float(np.hypot(*off))
        # Speed away from its spot: pulled back on a right heading, this is
        # soon negative; going on away means the heading is wrong.
        away = -float(np.dot(fix.vel[[0, 2]], off)) / max(distance, 1e-6)
        # Judged only once the hold has had time to brake whatever slide it
        # took over, and only if it keeps going away: a moment is not proof.
        if distance > HOLD_RETEST and away > HOLD_RETEST_SPEED:
            self._away_since.setdefault(unit.index, now)
        else:
            self._away_since.pop(unit.index, None)
        settled = now - self._hold_started.get(unit.index, now) > HOLD_GRACE
        going = now - self._away_since.get(unit.index, now) > HOLD_AWAY_SECONDS
        # A wrong heading shows sooner in which way it speeds up: pushed on the
        # right heading a drone speeds up along the push (even while it is
        # still braking out of a slide); on a wrong one, against it. Speed and
        # push are both measured, so this needs no grace period.
        vel = fix.vel[[0, 2]]
        last_vel, last_push = self._hold_prev.get(unit.index, (vel, np.zeros(2)))
        dt = self._hold_dt
        if dt > 0:
            sped = (vel - last_vel) / dt
            accel = self._hold_accel.get(unit.index, sped)
            accel = accel + (sped - accel) * min(1.0, dt / 0.15)
            self._hold_accel[unit.index] = accel
        else:
            accel = self._hold_accel.get(unit.index, np.zeros(2))
        size = float(np.hypot(*last_push))
        if size > HOLD_AGAINST_PUSH and float(np.dot(accel, last_push / size)) < -0.15 and \
                float(np.dot(vel, last_push / size)) < -HOLD_AGAINST_SPEED:
            self._against_since.setdefault(unit.index, now)
        else:
            self._against_since.pop(unit.index, None)
        against = now - self._against_since.get(unit.index, now) > HOLD_AGAINST_SECONDS
        if now - self._hold_started.get(unit.index, now) > HOLD_RETRIES_RESET:
            self._retests[unit.index] = 0  # A good long hold earns its retries back.
        # Far off counts only if it is not already on its way back.
        if against or (settled and ((distance > HOLD_GIVE_UP and away > 0.0) or going)):
            self._hold_prev.pop(unit.index, None)
            self._against_since.pop(unit.index, None)
            self._hold_i[unit.index] = np.zeros(2)
            if self._retests.get(unit.index, 0) < HOLD_RETRIES:
                self._retests[unit.index] = self._retests.get(unit.index, 0) + 1
                hold.phase, hold.heading, hold.id_tries = "waiting", None, 0
                hold.status = "Heading test again: it moved away while held"
                self.message = f"{name}: checking its heading again (it moved away while held)"
            else:
                hold.phase = "nohold"
                hold.status = "No position hold: it kept moving away while held"
                self.message = f"{name}: stopped holding its spot (it kept moving away)"
            return 0.0, 0.0
        integral = self._hold_i.setdefault(unit.index, np.zeros(2))
        if distance < HOLD_I_ZONE:
            integral += off * dt
            size = float(np.hypot(*integral)) * HOLD_KI
            if size > HOLD_I_MAX:
                integral *= HOLD_I_MAX / size
        # No dead band: inside one only the integral acted, with nothing to
        # brake it, and the drone circled slowly at the band's edge. The
        # mocap's noise (a millimetre or so) is far below what moves a drone.
        push = HOLD_KP * off - HOLD_KD * fix.vel[[0, 2]] + HOLD_KI * integral
        size = float(np.hypot(*push))
        if size > HOLD_MAX:
            push *= HOLD_MAX / size
        self._hold_prev[unit.index] = (vel.copy(), push.copy())
        # The heading from its test. The mocap's marker fit is no help here:
        # it flips a drone's yaw by 90-180 degrees when markers swap (that
        # turned one hold's aim round mid-flight), and these drones hold their
        # own heading by gyro, since no yaw is ever sent.
        heading = hold.heading
        horizontal = np.array((push[0], 0.0, push[1]))
        roll = hold.roll_sign * float(np.dot(horizontal, right_of(heading)))
        pitch = float(np.dot(horizontal, forward_of(heading)))
        return roll, pitch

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
        if self.kind == "usb" and self.scene is not None and self.scene.captured:
            bound = set(self.bindings.values())
            spots += [t.pos.copy() for k, t in enumerate(self.scene.drones)
                      if k not in bound and t.pos[1] - t.floor < BIND_RISE]
        return spots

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
            if self._height_mode and unit.index in self._holds:
                pilot = self._holds[unit.index]  # Height mode's hold, in the same place on the page.
                pilot.target = pilot.home  # Its spot, so recordings show how far it drifted.
            entry["formation"] = None if pilot is None else {
                "phase": pilot.phase,
                "status": pilot.status,
                "heading": None if pilot.heading is None else math.degrees(pilot.heading),
                "target": None if pilot.target is None else [float(v) for v in pilot.target],
            }
            entry["bound"] = unit.link.kind == "sim" or unit.index in self.bindings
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
            "wandLevel": self.level,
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
