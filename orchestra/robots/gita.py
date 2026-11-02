"""Gita: teleop, wand control, and the two ways of reaching the robot.

Status of the real link: the transport is proven against a Foxy node, but the
robot's own interface is not. Its control node (``gita_test``) lives only on the
robodorm computer, so the velocity topic below is an unconfirmed default and the
sit, stand, pair and unpair commands stay disabled until
scripts/gita_probe.sh shows what they are. The dashboard's Scan button finds
real topics from the laptop when it is on EE-IoT.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Protocol

from ..conductor.gesture import WandFeatures
from ..conductor.score import Music
from ..config import Settings
from .safety import DriveGate, DriveLimits

log = logging.getLogger(__name__)

MODES = ("off", "teleop", "wand")
WAND_STYLES = ("dance", "steer")
ACTIONS = ("stand", "sit", "pair", "unpair")

DEAD_ZONE = 0.22  # Fraction of the conducting space that commands nothing.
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
    beats = (now - music.last_beat) * music.bpm / 60.0
    lead = 0.35 + 0.65 * (music.balance + 1.0) / 2.0
    amount = music.dynamics * lead
    angular = amount * limits.max_angular * math.sin(math.pi * beats)
    linear = amount * 0.35 * limits.max_linear * math.sin(math.pi * beats / 2.0)
    return linear, angular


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
        return f"{name}: not available until the robot's command topics are confirmed"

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
            "actions": [],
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

    def teleop(self, linear: float, angular: float) -> None:
        """A deadman hold: the UI must keep sending this for motion to continue."""
        if self.mode != "teleop":
            return
        limits = self.gate.limits
        self.gate.command(linear * limits.max_linear, angular * limits.max_angular)

    def action(self, name: str) -> None:
        if name not in ACTIONS:
            raise ValueError(f"unknown action {name!r}")
        self.message = self.link.action(name)

    def emergency_stop(self) -> None:
        self.mode = "off"
        self.gate.emergency_stop()
        self.link.drive(0.0, 0.0, 0.0)
        self._last_active = time.monotonic()

    def release(self) -> None:
        self.gate.release()

    def update(self, dt: float, now: float, wand: WandFeatures, music: Music) -> None:
        if self.mode == "wand":
            command = wand_drive(wand, music, self.style, self.gate.limits, now)
            if command is not None:
                self.gate.command(*command, now=now)
        linear, angular = self.gate.step(dt, now=now)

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
            "linear": linear,
            "angular": angular,
            "stale": self.gate.stale,
            "stopped": self.gate.stopped,
            "maxSpeed": self.gate.limits.max_linear,
            "message": self.message,
            "linkError": self.link_error,
            "link": self.link.status(),
        }

    def close(self) -> None:
        self.link.drive(0.0, 0.0, 0.0)
        self.link.close()
