"""Gita: teleop, wand control, and the two ways of reaching the robot.

The real interface was confirmed by discovery against the course's live Gita on
2026-11-01. Its bridge node exposes, under the robot's namespace ``/gita_<id>``:

    twist_cmd    geometry_msgs/Twist          drive velocity   (we publish)
    standing_cmd example_interfaces/Bool       stand / sit      (we publish)
    pairing_cmd  example_interfaces/Bool       pair / unpair    (we publish)
    robot_twist / robot_pose / robot_standing / robot_paired    (robot reports)

The boolean polarity (True = stand, True = pair) is inferred from the topic
names; watch the robot the first time to confirm it. Publishing still goes
through ``RosPublisherSet`` so the writer never crashes the robot's Foxy node;
see ``orchestra/robots/dds.py``.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Protocol

import numpy as np

from ..conductor.gesture import WandFeatures
from ..conductor.score import Music
from ..config import Settings
from .safety import DriveGate, DriveLimits

log = logging.getLogger(__name__)

MODES = ("off", "teleop", "wand")
WAND_STYLES = ("dance", "steer", "point")
ACTIONS = ("stand", "sit", "pair", "unpair")

DEAD_ZONE = 0.22  # Fraction of the conducting space that commands nothing.
# Point: Gita drives to the spot on the floor the wand points at.
POINT_DOWN = 0.08  # The wand must point at least this far below level (sine, about 5 degrees)...
POINT_RANGE = 4.0  # ...at a spot within this many metres. Otherwise Gita keeps on to the last spot.
POINT_SMOOTHING = 0.3  # Seconds: a hand's tremor, magnified by the distance, is smoothed away.
ARRIVE = 0.15  # Metres from the spot that count as there...
STAY = 0.3  # ...and once there, it stays until the spot moves this far. Held still
# 3 m away, the short wand's spot still wandered about 10 cm after smoothing
# (30 cm raw), which would keep a parked Gita shuffling.
TURN_GAIN = 2.0  # rad/s of turn per radian off course.
DRIVE_WITHIN = math.radians(60)  # Turning on the spot until it faces the spot this well...
SLOW_WITHIN = 0.5  # ...then driving, easing off over the last this many metres.
RIDDEN_SPEED = 0.5  # m/s at most while drones ride on it: they keep up to about this.
FIND_FRONT_SPEED = 0.15  # Not knowing which way it faces, it drives forward to find out...
FIND_FRONT_SECONDS = 2.0  # ...for this long at most.
# Keeps sending zeros this long after stopping, in case the network dropped one.
STOP_REPEAT_SECONDS = 1.0
STATUS_INTERVAL = 1.0


def _outside_dead_zone(value: float) -> float:
    magnitude = max(0.0, abs(value) - DEAD_ZONE) / (1.0 - DEAD_ZONE)
    return math.copysign(magnitude, value)


def wand_drive(
    wand: WandFeatures, music: Music, style: str, limits: DriveLimits, now: float
) -> tuple[float, float] | None:
    """What the wand asks of Gita. None means no valid command, so it stops.

    dance: Gita sways on the spot in time, more when its section leads. Motions
           average to zero over a bar, so it stays roughly where it started. This
           is the safer default for performing near people.
    steer: push the wand forward or back to drive, left or right to turn.
    point: Gita drives to where the wand points on the floor (Gita.aim, drive_to).
    """
    if not wand.tracked:
        return None

    if style == "steer":
        linear = _outside_dead_zone(wand.reach) * limits.max_linear
        # ROS convention: positive angular velocity turns left.
        angular = -_outside_dead_zone(wand.lateral) * limits.max_angular
        return linear, angular

    if not music.playing or music.last_beat is None:
        return 0.0, 0.0
    # A running beat count. last_beat moves on every beat, so time since it only
    # spans one beat; on its own the sway never swung back, and Gita turned one
    # way and crept forward for as long as the music played.
    beats = music.beats_heard + min(1.0, (now - music.last_beat) * music.bpm / 60.0)
    lead = 0.35 + 0.65 * (music.balance + 1.0) / 2.0
    sharp = 1.0 - wand.smoothness

    # How much it sways: a little whenever the music plays, a lot when the
    # conductor is vigorous, dialed down when the music is quiet.
    amount = (0.2 + 0.8 * wand.intensity) * lead * (0.5 + 0.5 * music.dynamics)

    def shaped(value: float) -> float:
        # Sharper gestures square the swing off into crisper, more abrupt sways;
        # the drive gate still caps acceleration, so it stays safe.
        return math.copysign(abs(value) ** (1.0 - 0.6 * sharp), value)

    angular = amount * limits.max_angular * shaped(math.sin(math.pi * beats))
    linear = amount * 0.35 * limits.max_linear * shaped(math.sin(math.pi * beats / 2.0))

    # Near the top of the dial the sway tips over into a slow spin on the spot.
    spin = max(0.0, (wand.intensity - 0.8) / 0.2)
    angular += spin * 0.35 * limits.max_angular
    return linear, angular


def floor_point(tip, butt) -> np.ndarray | None:
    """Where the wand points on the floor, as (x, z), or None if it points
    above level or farther away than POINT_RANGE."""
    tip, butt = np.asarray(tip, float), np.asarray(butt, float)
    along = tip - butt
    length = float(np.linalg.norm(along))
    if length < 1e-6:
        return None
    along /= length
    if along[1] > -POINT_DOWN:
        return None
    hit = tip + along * (-tip[1] / along[1])
    if math.hypot(hit[0] - tip[0], hit[2] - tip[2]) > POINT_RANGE:
        return None
    return np.array((hit[0], hit[2]))


def drive_to(pose: tuple[float, float, float], goal, speed: float, limits: DriveLimits) -> tuple[float, float]:
    """Linear and angular speed taking Gita at (x, z, heading) to goal (x, z):
    turning on the spot until roughly facing it, then driving and steering,
    easing off as it arrives."""
    x, z, heading = pose
    ex, ez = float(goal[0]) - x, float(goal[1]) - z
    distance = math.hypot(ex, ez)
    if distance < ARRIVE:
        return 0.0, 0.0
    off = math.remainder(math.atan2(ex, ez) - heading, 2 * math.pi)  # Positive: the spot is to its left.
    angular = max(-limits.max_angular, min(limits.max_angular, TURN_GAIN * off))
    if abs(off) > DRIVE_WITHIN:
        return 0.0, angular
    linear = speed * min(1.0, distance / SLOW_WITHIN) * math.cos(off)
    return linear, angular


# Turning in place for the Spells page lasts this long after it was last asked.
TURN_KEEP_SECONDS = 3.0

class GitaLink(Protocol):
    kind: str

    def drive(self, linear: float, angular: float, dt: float) -> None: ...

    def action(self, name: str) -> str: ...

    def status(self) -> dict: ...

    def close(self) -> None: ...


class SimulatedGita:
    """A virtual robot on the dashboard, so control can be rehearsed safely."""

    kind = "sim"

    def __init__(self) -> None:
        self.x = -0.8  # The conductor's right, where Gita's section sits.
        self.z = 2.0
        self.heading = math.pi  # Facing the conductor, along -z.
        self.posture = "standing"
        self.paired = False

    def drive(self, linear: float, angular: float, dt: float) -> None:
        if self.posture != "standing":
            return
        self.heading += angular * dt
        self.x += linear * math.sin(self.heading) * dt
        self.z += linear * math.cos(self.heading) * dt

    def action(self, name: str) -> str:
        if name == "stand":
            self.posture = "standing"
        elif name == "sit":
            self.posture = "sitting"
        elif name in ("pair", "unpair"):
            self.paired = name == "pair"
        return f"Simulated Gita: {name}"

    def status(self) -> dict:
        return {
            "kind": self.kind,
            "ok": True,
            "detail": "Simulated robot",
            "x": self.x,
            "z": self.z,
            "heading": self.heading,
            "posture": self.posture,
            "paired": self.paired,
            "actions": list(ACTIONS),
        }

    def close(self) -> None:
        pass


class DdsGita:
    """The real robot, over ROS 2's DDS transport with no ROS install."""

    kind = "dds"

    def __init__(self, settings: Settings) -> None:
        from .dds import TWIST, RosPublisherSet

        self._twist = TWIST
        self.topic = settings.gita_velocity_topic.replace("{id}", str(settings.gita_robot))
        # The stand and pair commands live beside the velocity topic, under the
        # same robot namespace. From "/gita_1/twist_cmd" that is "/gita_1".
        namespace = self.topic.rsplit("/", 1)[0]
        self._standing_topic = f"{namespace}/standing_cmd"
        self._pairing_topic = f"{namespace}/pairing_cmd"
        # Only offer the buttons when the topic really is a Gita namespace, not a
        # bare "/cmd_vel" where these sibling topics would not exist.
        self._has_actions = bool(namespace) and "/twist_cmd" in self.topic
        self.verified = settings.gita_verified
        peers = [p.strip() for p in settings.gita_peers.split(",") if p.strip()]
        self.ros = RosPublisherSet(
            settings.gita_domain, settings.gita_interface or None, peers or None
        )
        self.listeners = 0
        self.error: str | None = None
        self._checked = 0.0

    def _refresh(self) -> None:
        now = time.monotonic()
        if now - self._checked >= STATUS_INTERVAL:
            self._checked = now
            self.listeners = self.ros.subscriber_count(self.topic, self._twist)

    def drive(self, linear: float, angular: float, dt: float) -> None:
        try:
            self._refresh()
            self.ros.publish_twist(self.topic, linear, angular)
            self.error = None
        except RuntimeError as exc:
            self.error = str(exc)

    def action(self, name: str) -> str:
        from .dds import EXAMPLE_BOOL

        if not self._has_actions:
            return f"{name}: no Gita namespace on {self.topic}"
        topic, value = {
            "stand": (self._standing_topic, True),
            "sit": (self._standing_topic, False),
            "pair": (self._pairing_topic, True),
            "unpair": (self._pairing_topic, False),
        }[name]
        try:
            # A discrete command on volatile QoS can be missed if the robot is
            # mid-handshake, so send it a few times over a moment.
            for _ in range(5):
                self.ros.publish_value(topic, EXAMPLE_BOOL, value)
                time.sleep(0.02)
            self.error = None
            return f"Sent {name} to {topic}"
        except RuntimeError as exc:
            self.error = str(exc)
            return f"{name} failed: {exc}"

    def status(self) -> dict:
        try:
            self._refresh()
        except RuntimeError as exc:
            self.error = str(exc)
        ok = self.error is None and self.listeners > 0
        if self.error:
            detail = self.error
        elif self.listeners:
            detail = f"{self.listeners} listener(s) on {self.topic}"
        else:
            detail = f"Nothing is listening on {self.topic}, so commands go nowhere"
        return {
            "kind": self.kind,
            "ok": ok,
            "detail": detail,
            "listeners": self.listeners,
            "topic": self.topic,
            "verified": self.verified,
            "actions": list(ACTIONS) if self._has_actions else [],
        }

    def close(self) -> None:
        self.ros.close()


class Gita:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.gate = DriveGate(DriveLimits(max_linear=settings.gita_max_speed))
        self.link: GitaLink = SimulatedGita()
        self.mode = "off"
        self.style = settings.gita_wand_style
        self.message = ""
        self.link_error: str | None = None
        self._last_active = -math.inf
        self._spin_remaining = 0.0  # Radians left in a flourish spin.
        self._spin_rotations = max(1, int(settings.gita_spin_rotations))
        # Turning in place (the Spells page: the hoop rides on Gita, so it turns
        # with it), for as long as it is asked again in time.
        self._turn_rate = 0.0  # rad/s, + turns left.
        self._turn_until = -math.inf
        self._was_turning = False
        # Follow mode (switched by a stab): the arrow keys drive Gita, whatever
        # its own mode was, and the drones ride along above it.
        self.keyed = False
        self._mode_before = "off"
        # Pointing: where Gita is (x, z, heading, the heading None until known),
        # and the spot it is going to, both kept up to date by the engine.
        self.pose: tuple[float, float, float | None] | None = None
        self.goal: np.ndarray | None = None
        self._finding_front_since: float | None = None
        self._parked = False  # Arrived, and staying until the spot moves well away.

    def connect(self, kind: str) -> None:
        """Swap between the simulator and the real robot, always from a stop."""
        self.set_mode("off")
        self.link.drive(0.0, 0.0, 0.0)
        self.link.close()
        self.link_error = None
        if kind == "dds":
            try:
                self.link = DdsGita(self.settings)
                return
            except Exception as exc:  # Bad interface name, no network, and so on.
                log.exception("Could not open the DDS link")
                self.link_error = str(exc)
        self.link = SimulatedGita()

    def set_mode(self, mode: str) -> bool:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if mode != "off" and self.gate.stopped:
            self.message = "Clear the stop before driving"
            return False
        self.mode = mode
        return True

    def set_style(self, style: str) -> None:
        if style not in WAND_STYLES:
            raise ValueError(f"unknown wand style {style!r}")
        self.style = style
        self.settings.gita_wand_style = style

    def set_max_speed(self, speed: float) -> None:
        # The hard ceiling is here rather than only on the slider, so nothing
        # that reaches the socket can raise it further.
        self.gate.limits.max_linear = max(0.05, min(1.0, float(speed)))
        self.settings.gita_max_speed = self.gate.limits.max_linear

    def teleop(self, linear: float, angular: float, now: float | None = None) -> None:
        """A deadman hold: the UI must keep sending this for motion to continue."""
        if self.mode != "teleop":
            return
        limits = self.gate.limits
        # With drones riding on it, no faster than they can keep up.
        speed = min(limits.max_linear, RIDDEN_SPEED) if self.keyed else limits.max_linear
        self.gate.command(linear * speed, angular * limits.max_angular, now=now)

    def action(self, name: str) -> None:
        if name not in ACTIONS:
            raise ValueError(f"unknown action {name!r}")
        self.message = self.link.action(name)

    def emergency_stop(self) -> None:
        self.mode = "off"
        self.keyed, self._mode_before = False, "off"
        self._spin_remaining = 0.0
        self._turn_until = -math.inf
        self.gate.emergency_stop()
        self.link.drive(0.0, 0.0, 0.0)
        self._last_active = time.monotonic()

    def release(self) -> None:
        self.gate.release()

    def drive_by_keys(self, on: bool) -> bool:
        """Follow mode on or off. On, Gita is driven from the dashboard (the
        arrow keys, W A S D, or the drive stick) while the drones ride on it.
        Off, it goes back to the mode it had. Returns False if a stop is latched."""
        if on == self.keyed:
            return True
        if on:
            if self.gate.stopped:
                self.message = "Clear the stop before driving Gita"
                return False
            self._mode_before = self.mode
            self.mode = "teleop"
            self.message = "Driven by the arrow keys"
        else:
            self.mode = self._mode_before
            self.message = ""
        self.gate.command(0.0, 0.0)
        self.keyed = on
        return True

    def aim(self, pose: tuple[float, float, float | None] | None, pointed: np.ndarray | None, dt: float) -> None:
        """Where Gita is, and where the wand points now (None: at nothing,
        so the last spot stands)."""
        self.pose = pose
        if pointed is None:
            return
        if self.goal is None:
            self.goal = np.asarray(pointed, float).copy()
        else:
            self.goal = self.goal + (pointed - self.goal) * (1 - math.exp(-dt / POINT_SMOOTHING))

    def _point(self, now: float) -> tuple[float, float]:
        """What pointing asks of Gita now."""
        if self.goal is None or self.pose is None:
            return 0.0, 0.0
        x, z, heading = self.pose
        if heading is None:
            # Which way it faces is learnt from the mocap as it drives forward.
            self._finding_front_since = self._finding_front_since or now
            if now - self._finding_front_since < FIND_FRONT_SECONDS:
                self.message = "Driving forward a moment to see which way Gita faces"
                return FIND_FRONT_SPEED, 0.0
            self.message = "Cannot tell which way Gita faces: drive it forward a little, or turn its model"
            return 0.0, 0.0
        self._finding_front_since = None
        distance = math.hypot(float(self.goal[0]) - x, float(self.goal[1]) - z)
        if self._parked and distance < STAY:
            return 0.0, 0.0
        self._parked = distance < ARRIVE
        limits = self.gate.limits
        return drive_to((x, z, heading), self.goal, limits.max_linear, limits)

    def flourish_spin(self) -> bool:
        """Start a spin-in-place flourish. Returns False if it can't right now."""
        if self.gate.stopped or self.mode == "off":
            return False
        self._spin_remaining = self._spin_rotations * 2.0 * math.pi
        self.message = f"Spinning {self._spin_rotations}x"
        return True

    def spin(self, rotations: float = 1.0, why: str = "") -> bool:
        """A spin on the spot, whatever mode Gita is in (the Spells page's:
        when the drone is back from a hoop). Not while a stop is latched, nor
        while it is driven by the keys. Returns whether it spins."""
        if self.gate.stopped or self.keyed:
            return False
        self._spin_remaining = max(0.0, float(rotations)) * 2.0 * math.pi
        self.message = f"Spinning{f': {why}' if why else ''}"
        return self._spin_remaining > 0.0

    @property
    def spinning(self) -> bool:
        return self._spin_remaining > 0.0

    def turn_in_place(self, rate: float, now: float, keep: float = TURN_KEEP_SECONDS) -> bool:
        """Turn on the spot at `rate` rad/s (+ is left) until `keep` seconds
        from now: the Spells page asks again every second while it is open, so
        Gita stops by itself soon after it closes. Not while a stop is latched,
        nor while it is driven by the keys. Returns whether it turns."""
        if self.gate.stopped or self.keyed:
            return False
        limit = self.gate.limits.max_angular
        self._turn_rate = max(-limit, min(limit, float(rate)))
        self._turn_until = now + keep
        return True

    def stop_turning(self, now: float) -> None:
        if self._turn_until > now:
            self.gate.command(0.0, 0.0, now=now)
        self._turn_until = -math.inf

    def turning(self, now: float) -> bool:
        return self._turn_until > now

    def update(self, dt: float, now: float, wand: WandFeatures, music: Music) -> None:
        if self._spin_remaining > 0.0:
            # A flourish spin overrides normal control until it has turned enough.
            self.gate.command(0.0, self.gate.limits.max_spin_angular, now=now, spin=True)
        elif self._turn_until > now and not self.keyed:
            self.gate.command(0.0, self._turn_rate, now=now)
            self._was_turning = True
        elif self._was_turning:
            self._was_turning = False  # No longer asked: it stops.
            self.gate.command(0.0, 0.0, now=now)
        elif self.mode == "wand" and self.style == "point" and wand.tracked:
            self.gate.command(*self._point(now), now=now)
        elif self.mode == "wand":
            command = wand_drive(wand, music, self.style, self.gate.limits, now)
            if command is not None:
                self.gate.command(*command, now=now)
        linear, angular = self.gate.step(dt, now=now)

        if self._spin_remaining > 0.0:
            self._spin_remaining -= abs(angular) * dt
            if self._spin_remaining <= 0.0:
                self._spin_remaining = 0.0
                self.gate.command(0.0, 0.0, now=now)

        if self.mode != "off" or self.gate.moving:
            self._last_active = now
        # Publish only around activity, so an idle dashboard never competes with
        # anything else talking to the robot.
        if self.link.kind == "sim" or now - self._last_active <= STOP_REPEAT_SECONDS:
            self.link.drive(linear, angular, dt)

    def snapshot(self) -> dict:
        linear, angular = self.gate.output
        return {
            "mode": self.mode,
            "style": self.style,
            "keyed": self.keyed,
            "goal": None if self.goal is None else [float(self.goal[0]), float(self.goal[1])],
            "linear": linear,
            "angular": angular,
            "stale": self.gate.stale,
            "stopped": self.gate.stopped,
            "maxSpeed": self.gate.limits.max_linear,
            "turning": self._was_turning,  # Turning in place (the Spells page).
            "message": self.message,
            "linkError": self.link_error,
            "link": self.link.status(),
        }

    def close(self) -> None:
        self.link.drive(0.0, 0.0, 0.0)
        self.link.close()
