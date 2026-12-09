"""Reachy Mini: teleop, wand-following, and the daemon it depends on.

The SDK talks to a daemon process, which owns the USB connection. The dashboard
can start one, or use one already running, such as the Reachy Mini Control
desktop app. A mockup daemon gives the real SDK path with no hardware.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from ..conductor.gesture import Beat, WandFeatures
from ..conductor.score import Music
from ..conductor.sequencer import Note
from ..config import DAEMON_LOG

log = logging.getLogger(__name__)

MODES = ("off", "teleop", "wand")

# The daemon the dashboard starts uses its own port, because 8000 is a popular
# default for other local servers. 8000 is still checked to find the desktop app.
DASHBOARD_DAEMON_PORT = 8100
DAEMON_PORTS = (DASHBOARD_DAEMON_PORT, 8000)

DATASETS = {
    "emotions": "pollen-robotics/reachy-mini-emotions-library",
    "dances": "pollen-robotics/reachy-mini-dances-library",
}

CONTROL_HZ = 50.0
TELEMETRY_HZ = 5.0
# Reachy Mini Lite's board, as its USB serial chip shows itself (the daemon
# looks for this and nothing else). A daemon that started before it was seen
# stays in error; it is started again once the board appears.
REACHY_USB = "1A86:55D3"
USB_RETRY_SECONDS = 2.0
# Start on the Spells page wakes Reachy unless it is awake already; if it is
# not connected yet (its daemon still starting), it wakes once it is, within this.
WAKE_PENDING_SECONDS = 60.0
NO_USB = "No Reachy Mini serial port found"
# On USB, but no motor answers (2026-11-29): its power supply is off or
# unplugged, since USB powers only the electronics. The daemon stays in error
# until it is started again, so it is started again every few seconds until
# the motors answer.
NO_MOTORS = "No motors detected"
MOTOR_RETRY_SECONDS = 5.0
NO_MOTORS_HELP = (
    "Reachy is on USB, but none of its motors answer: plug in Reachy's own power supply and switch it on (USB "
    "powers only its electronics, not its motors). It connects by itself within a few seconds of the motors "
    "getting power."
)
# Reachy's serial port was already open in another program when the daemon
# started (2026-11-29: a second daemon the dashboard launched at the same
# moment, which then quit when port 8100 was taken). The daemon stays in error
# after the port frees up, so it is started again every few seconds.
PORT_BUSY = "Device or resource busy"
PORT_BUSY_HELP = (
    "Another program had Reachy's USB port open when its daemon started (often a second Reachy daemon, or the "
    "Reachy Mini desktop app). Close it if one is open: Reachy connects by itself within a few seconds of the "
    "port coming free."
)
NO_USB_HELP = (
    "Reachy is not showing up on this laptop's USB: nothing with Reachy Mini's board (1a86:55d3) is plugged in "
    "as far as macOS can tell. Make sure Reachy's own power supply is plugged in and switched on (without it the "
    "board can keep resetting: on 2026-11-28 its USB-C port connected and dropped 2-3 times a second, never long "
    "enough to be seen). Use the cable that came with it (some carry power only), straight into the laptop, and "
    "if macOS asks whether to allow the accessory to connect, click Allow. It connects by itself as soon as it appears. "
    "(A Reachy Mini Wireless, the one with a power switch, never shows up on USB: it connects over Wi-Fi.)"
)


def daemon_error(error: object) -> str | None:
    """The daemon's own words, but for the errors everybody meets: what to do."""
    text = str(error or "")
    if NO_USB in text:
        return NO_USB_HELP
    if NO_MOTORS in text:
        return NO_MOTORS_HELP
    if PORT_BUSY in text:
        return PORT_BUSY_HELP
    return text or None


def reachy_usb_present() -> bool:
    """Whether Reachy Mini Lite's board is plugged in (its USB serial port)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return False
    return any(f"VID:PID={REACHY_USB}" in (port.hwid or "").upper() for port in list_ports.comports())

# Inside the documented hardware limits, leaving margin for the expressive
# motion added on top of the gaze.
MAX_PITCH = math.radians(30)
MAX_ROLL = math.radians(25)
MAX_HEAD_YAW = math.radians(60)
MAX_BODY_YAW = math.radians(70)
MAX_ANTENNA = math.radians(80)
MAX_LIFT = 0.02


@dataclass(slots=True)
class Pose:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    lift: float = 0.0  # Metres.
    body_yaw: float = 0.0
    antenna_right: float = 0.0
    antenna_left: float = 0.0

    def clamped(self) -> "Pose":
        return Pose(
            yaw=_limit(self.yaw, MAX_HEAD_YAW),
            pitch=_limit(self.pitch, MAX_PITCH),
            roll=_limit(self.roll, MAX_ROLL),
            lift=_limit(self.lift, MAX_LIFT),
            body_yaw=_limit(self.body_yaw, MAX_BODY_YAW),
            antenna_right=_limit(self.antenna_right, MAX_ANTENNA),
            antenna_left=_limit(self.antenna_left, MAX_ANTENNA),
        )


def _limit(value: float, bound: float) -> float:
    return max(-bound, min(bound, value))


def _finite(value: object, default: float = 0.0) -> float:
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else default


def aim_at(
    target: tuple[float, float, float],
    head: tuple[float, float, float],
    audience: tuple[float, float, float],
) -> tuple[float, float]:
    """(yaw, pitch) that point the head from ``head`` toward ``target``.

    Reachy is taken to face the conductor, with +yaw to its left and +pitch
    looking down, as the SDK defines them. Coordinates are the Y-up room frame.
    """
    to_audience = np.array((audience[0] - head[0], audience[2] - head[2]))
    norm = float(np.linalg.norm(to_audience))
    forward_xz = to_audience / norm if norm > 1e-6 else np.array((0.0, -1.0))
    delta = np.array(target, dtype=float) - np.array(head, dtype=float)
    ahead = delta[0] * forward_xz[0] + delta[2] * forward_xz[1]
    # Left of a Y-up viewer facing (fx, fz) is (fz, -fx).
    left = delta[0] * forward_xz[1] - delta[2] * forward_xz[0]
    yaw = math.atan2(left, ahead)
    pitch = -math.atan2(delta[1], math.hypot(ahead, left))
    return yaw, pitch


class Expression:
    """Motion on top of the gaze: nods on beats, antenna flicks on its notes."""

    NOD_DECAY = 0.16
    FLICK_DECAY = 0.11

    def __init__(self) -> None:
        self.nod = 0.0
        self.flick = 0.0
        self.side = 1.0
        self._upcoming: deque[tuple[float, float]] = deque(maxlen=256)

    def hear_notes(self, notes: list[Note]) -> None:
        for note in notes:
            # Reachy no longer has a section of its own; it moves to the drones'.
            if note.section == "drones" and note.voice in ("rhythm", "melody"):
                self._upcoming.append((note.at, note.gain))

    def on_beat(self, beat: Beat, music: Music) -> None:
        emphasis = 1.0 if beat.number == 1 else 0.6
        self.nod = max(self.nod, emphasis * (0.3 + 0.7 * music.dynamics))

    def advance(self, now: float, dt: float) -> None:
        self.nod *= math.exp(-dt / self.NOD_DECAY)
        self.flick *= math.exp(-dt / self.FLICK_DECAY)
        while self._upcoming and self._upcoming[0][0] <= now + 0.03:
            _, gain = self._upcoming.popleft()
            self.flick = min(1.0, self.flick + 0.25 + gain)
            self.side = -self.side


def wand_pose(
    wand: WandFeatures,
    music: Music,
    expression: Expression,
    head: tuple[float, float, float],
    audience: tuple[float, float, float],
) -> Pose:
    """Reachy's pose while following the wand.

    Two dials from the conductor shape it. Intensity (vigour and stroke size)
    perks the antennas up, grows the nods and flicks, and adds a live little
    weave, so a gentle hand leaves it calm and drooped and a vigorous hand makes
    it alert and animated. Sharpness is applied to the smoothing in ``_stream``.
    """
    intensity = wand.intensity if wand.tracked else 0.0
    yaw, pitch = aim_at(wand.tip, head, audience) if wand.tracked else (0.0, 0.0)
    # The head leads and the body turns part way, as a person looks round.
    body = 0.45 * yaw
    lead = 0.35 + 0.65 * (1.0 - music.balance) / 2.0

    # Antennas rise with intensity (relaxed when calm, standing when excited),
    # with the note flicks on top and a wider swing the more animated it is.
    antenna_base = math.radians(5) + intensity * math.radians(32)
    flick = expression.flick * math.radians(30 + 45 * intensity) * lead
    # A small head weave that only appears, and quickens, with intensity.
    weave = intensity * math.radians(4) * math.sin(wand.t * (3.0 + 7.0 * intensity))
    nod_gain = 0.6 + 0.9 * intensity

    return Pose(
        yaw=yaw - body + weave,
        pitch=pitch + expression.nod * math.radians(11) * nod_gain + intensity * math.radians(3),
        roll=expression.nod * expression.side * math.radians(5) + weave * 0.4,
        lift=(0.006 + 0.014 * intensity) * (0.5 + 0.5 * music.dynamics),
        body_yaw=body,
        antenna_right=antenna_base + expression.side * flick,
        antenna_left=antenna_base - expression.side * flick,
    ).clamped()


def http_json(url: str, method: str = "GET", timeout: float = 0.4) -> object | None:
    request = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def http_post(url: str, timeout: float = 2.0) -> bool:
    request = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except OSError:
        return False


def find_daemon(ports: tuple[int, ...] | None = None) -> tuple[int, dict] | None:
    """Locate a running daemon, checking that it really is one.

    Any local server can answer on these ports, so the reply has to identify
    itself before the robot is assumed to be behind it. ``ports`` reads the
    module global when omitted, rather than binding it as a default, so a test
    can point this away from a real robot's port.
    """
    for port in ports or DAEMON_PORTS:
        status = http_json(f"http://127.0.0.1:{port}/api/daemon/status", timeout=0.25)
        if isinstance(status, dict) and status.get("type") == "daemon_status":
            return port, status
    return None


class DaemonProcess:
    """A daemon started by the dashboard and stopped along with it."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.simulated = False

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, simulate: bool) -> None:
        if self.running:
            return
        command = [
            str(Path(sys.executable).parent / "reachy-mini-daemon"),
            "--headless",
            # The robot should not move until someone asks it to.
            "--no-wake-up-on-start",
            "--fastapi-port",
            str(DASHBOARD_DAEMON_PORT),
        ]
        if simulate:
            # A mockup has no speaker or camera, so skip media entirely.
            command += ["--mockup-sim", "--no-media", "--no-goto-sleep-on-stop"]
        # On the real robot media stays ON: recorded moves (dances, emotions) carry
        # sound the daemon plays through the robot's speaker, and --no-media would
        # silence them. Our SDK client is still no_media, so it never fights the
        # daemon for the camera or audio devices. Enabling media does make the
        # daemon depend on the camera at startup.
        DAEMON_LOG.parent.mkdir(parents=True, exist_ok=True)
        with DAEMON_LOG.open("ab") as logfile:
            self.process = subprocess.Popen(command, stdout=logfile, stderr=subprocess.STDOUT)
        self.simulated = simulate

    def stop(self) -> None:
        if not self.running:
            return
        assert self.process is not None
        self.process.terminate()
        try:
            self.process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.process = None


class Reachy:
    def __init__(self) -> None:
        self.mode = "off"
        self.daemon = DaemonProcess()
        self.port: int | None = None
        self.status: dict | None = None
        self.present: dict | None = None
        self.connected = False
        self.error: str | None = None
        self.message = ""
        self.busy = False
        self.moves: dict[str, list[str]] = {}
        self.audience: tuple[float, float, float] = (0.0, 1.3, 0.5)
        self.head: tuple[float, float, float] = (-0.8, 0.9, 2.0)
        self.expression = Expression()

        self._target = Pose()
        self._teleop = Pose()
        self._smoothed = Pose()
        self._seeded = False
        self._sharpness = 0.0  # 0 flowing .. 1 sharp; drives how snappy motion is.
        self._torque_on = False
        self._wake_wanted_until = 0.0  # time.monotonic() until which a wake, if asleep, is wanted.
        self._mini = None
        self._jobs: queue.Queue = queue.Queue()
        self._real_lock = threading.Lock()  # One swap to the real Reachy at a time.
        # One daemon start at a time: the Spells page starts it from two threads
        # at once, and two daemons fight over Reachy's serial port.
        self._start_lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._stop.clear()
        for target, name in ((self._control_loop, "reachy-ctl"), (self._telemetry_loop, "reachy-tel")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=2)
        self._threads.clear()
        self._disconnect()
        self.daemon.stop()

    # Commands, from the engine thread.

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        if mode == "teleop":
            # Start from where the robot is, so entering teleop never jumps.
            self._teleop = self._present_pose() or Pose()
        self._seeded = False
        self.mode = mode

    def set_teleop(self, **fields: float) -> None:
        known = {key: _finite(value) for key, value in fields.items() if key in Pose.__slots__}
        self._teleop = replace(self._teleop, **known).clamped()

    def wake(self) -> None:
        self._jobs.put(("wake", None))

    @property
    def awake(self) -> bool:
        """Its motors are on (the daemon's control mode); asleep, they are off."""
        return (self.present or {}).get("control_mode") == "enabled"

    def wake_if_asleep(self) -> None:
        """Wake it unless it is awake already (Start, on the Spells page), so its
        head moves as it speaks. Not connected yet: once it is."""
        self._wake_wanted_until = time.monotonic() + WAKE_PENDING_SECONDS

    def sleep(self) -> None:
        self.mode = "off"
        self._wake_wanted_until = 0.0
        self._jobs.put(("sleep", None))

    def center(self) -> None:
        self._teleop = Pose()

    def play_move(self, dataset: str, move: str) -> None:
        self._jobs.put(("move", (dataset, move)))

    def load_moves(self, dataset: str) -> None:
        self._jobs.put(("list", dataset))

    def flourish_dance(self) -> None:
        """Play a dance in response to a conductor's flourish gesture."""
        self._jobs.put(("flourish_dance", None))

    def emergency_stop(self) -> None:
        self.mode = "off"
        self._jobs.put(("cancel", None))

    def start_daemon(self, simulate: bool) -> None:
        with self._start_lock:
            # (A daemon started a moment ago may not answer yet; daemon.start then
            # sees it running and starts no second one.)
            existing = find_daemon()
            if existing:
                self.message = f"Using the daemon already running on port {existing[0]}"
                return
            self.error = None
            try:
                self.daemon.start(simulate)
                self.message = "Starting the daemon"
            except OSError as exc:
                self.error = f"Could not start the daemon: {exc}"

    def stop_daemon(self) -> None:
        self.mode = "off"
        self._disconnect()
        self.daemon.stop()

    def use_real(self) -> None:
        """The Spells page uses the real Reachy only: start its daemon if none
        runs, and swap a simulated one this dashboard started for the real one.
        On a thread of its own (stopping a daemon can take seconds), one at a time."""
        if self._real_lock.locked():
            return

        def swap() -> None:
            with self._real_lock:
                status = self.status or {}
                simulated = bool(status.get("mockup_sim_enabled") or status.get("simulation_enabled"))
                if self.status is None and not self.daemon.running:
                    self.start_daemon(False)
                elif simulated and self.daemon.running:
                    self.message = "Swapping the simulated Reachy for the real one"
                    self.stop_daemon()
                    self.start_daemon(False)
                elif simulated:
                    self.message = (f"A simulated Reachy daemon this dashboard did not start runs on port {self.port}: "
                                    "stop it to use the real Reachy")

        threading.Thread(target=swap, name="reachy-real", daemon=True).start()

    # From the engine's tick.

    def update(
        self, now: float, dt: float, wand: WandFeatures, music: Music, notes: list[Note], beats: list[Beat]
    ) -> None:
        self.expression.hear_notes(notes)
        for beat in beats:
            self.expression.on_beat(beat, music)
        self.expression.advance(now, dt)
        if self.mode == "wand":
            self._target = wand_pose(wand, music, self.expression, self.head, self.audience)
            self._sharpness = 1.0 - wand.smoothness

    # Worker threads.

    def _present_pose(self) -> Pose | None:
        present = self.present
        if not present:
            return None
        head = present.get("head_pose") or {}
        antennas = present.get("antennas_position") or (0.0, 0.0)
        return Pose(
            yaw=_finite(head.get("yaw", 0.0)) - _finite(present.get("body_yaw", 0.0)),
            pitch=_finite(head.get("pitch", 0.0)),
            roll=_finite(head.get("roll", 0.0)),
            lift=_finite(head.get("z", 0.0)),
            body_yaw=_finite(present.get("body_yaw", 0.0)),
            antenna_right=_finite(antennas[0]),
            antenna_left=_finite(antennas[1]),
        ).clamped()

    def _connect(self, port: int) -> None:
        from reachy_mini import ReachyMini

        self._mini = ReachyMini(
            connection_mode="localhost_only",
            media_backend="no_media",
            automatic_body_yaw=False,
            port=port,
            timeout=4.0,
        )
        self.connected = True
        self.error = None
        self.message = ""

    def _disconnect(self) -> None:
        mini, self._mini = self._mini, None
        self.connected = False
        self._torque_on = False
        if mini is not None:
            try:
                mini.client.disconnect()
            except Exception:  # Already gone; nothing useful to do.
                log.debug("Reachy disconnect failed", exc_info=True)

    def _set_torque(self, on: bool) -> None:
        """Turn the motors on (stiff) or off (limp).

        Without this the robot stays limp: the daemon starts with torque off,
        accepts every pose, reports success, and never moves. enable_motors pins
        the target to the present pose, so the robot holds where it is rather
        than snapping; re-seeding the smoother keeps the first command gentle.
        """
        if on == self._torque_on or self._mini is None:
            return
        if on:
            self._mini.enable_motors()
        else:
            self._mini.disable_motors()
        self._torque_on = on
        self._seeded = False

    def _telemetry_loop(self) -> None:
        period = 1.0 / TELEMETRY_HZ
        retry_at = 0.0
        while not self._stop.wait(period):
            found = find_daemon()
            if not found:
                self.port = self.status = self.present = None
                continue
            self.port, self.status = found
            error = str((self.status or {}).get("error") or "")
            if NO_USB in error and time.monotonic() >= retry_at:
                # Started before Reachy was plugged in (or seen): start it again once it is.
                retry_at = time.monotonic() + USB_RETRY_SECONDS
                if reachy_usb_present():
                    self.message = "Reachy is plugged in now: starting it"
                    http_post(f"http://127.0.0.1:{self.port}/api/daemon/start?wake_up=false")
            elif (NO_MOTORS in error or PORT_BUSY in error) and time.monotonic() >= retry_at:
                # Started before its motors had power, or while something else had
                # its port open: try again until it connects.
                retry_at = time.monotonic() + MOTOR_RETRY_SECONDS
                http_post(f"http://127.0.0.1:{self.port}/api/daemon/start?wake_up=false")
            state = http_json(f"http://127.0.0.1:{self.port}/api/state/full")
            self.present = state if isinstance(state, dict) else None

    def _run_job(self, job: str, argument: object) -> None:
        mini = self._mini
        self.busy = True
        try:
            if job == "wake" and mini:
                self._set_torque(True)  # wake_up plays a pose but leaves torque off.
                mini.wake_up()
            elif job == "sleep" and mini:
                mini.goto_sleep()
                self._set_torque(False)  # Relax once it has lowered its head.
            elif job == "cancel" and mini:
                mini.cancel_move()
            elif job == "move" and self.port:
                dataset, move = argument  # type: ignore[misc]
                name = urllib.parse.quote(DATASETS[dataset], safe="/")
                url = f"http://127.0.0.1:{self.port}/api/move/play/recorded-move-dataset/{name}/{urllib.parse.quote(move)}"
                if http_json(url, "POST", timeout=30.0) is None:
                    self.message = f"Could not play {move}. Moves download on first use, so check the network."
            elif job == "list" and self.port:
                name = urllib.parse.quote(DATASETS[str(argument)], safe="/")
                url = f"http://127.0.0.1:{self.port}/api/move/recorded-move-datasets/list/{name}"
                moves = http_json(url, timeout=60.0)
                if isinstance(moves, list):
                    self.moves[str(argument)] = sorted(moves)
                else:
                    self.message = "Could not list moves. They download on first use, so check the network."
            elif job == "flourish_dance" and self.port:
                name = urllib.parse.quote(DATASETS["dances"], safe="/")
                moves = self.moves.get("dances")
                if not moves:
                    listed = http_json(
                        f"http://127.0.0.1:{self.port}/api/move/recorded-move-datasets/list/{name}",
                        timeout=60.0,
                    )
                    moves = sorted(listed) if isinstance(listed, list) else []
                    self.moves["dances"] = moves
                if moves:
                    move = random.choice(moves)
                    self.message = f"Dancing: {move}"
                    url = f"http://127.0.0.1:{self.port}/api/move/play/recorded-move-dataset/{name}/{urllib.parse.quote(move)}"
                    if http_json(url, "POST", timeout=30.0) is None:
                        self.message = f"Could not play {move} (dances download on first use)."
                else:
                    self.message = "No dances available to play."
        finally:
            self.busy = False
            self._seeded = False

    def _stream(self, dt: float) -> None:
        from reachy_mini.utils import create_head_pose

        target = (self._teleop if self.mode == "teleop" else self._target).clamped()
        if not self._seeded:
            self._smoothed = self._present_pose() or Pose()
            self._seeded = True
        # A short low-pass turns stepped input into motion that is kind to the
        # motors, and bounds how hard a jumpy target can pull on them.
        # Sharp, staccato conducting snaps the head to the target; flowing motion
        # eases it. Only the wand sets sharpness; teleop keeps the steady default.
        tau = 0.07 if self.mode != "wand" else 0.12 - 0.08 * self._sharpness
        alpha = 1.0 - math.exp(-dt / tau)
        current = asdict(self._smoothed)
        for key, value in asdict(target).items():
            current[key] += (value - current[key]) * alpha
        self._smoothed = Pose(**current)

        pose = self._smoothed
        head = create_head_pose(
            z=pose.lift,
            roll=pose.roll,
            pitch=pose.pitch,
            yaw=pose.yaw + pose.body_yaw,
            degrees=False,
        )
        assert self._mini is not None
        self._mini.set_target(
            head=head, antennas=[pose.antenna_right, pose.antenna_left], body_yaw=pose.body_yaw
        )

    def _control_loop(self) -> None:
        period = 1.0 / CONTROL_HZ
        while not self._stop.wait(period):
            try:
                status = self.status
                ready = status is not None and status.get("state") == "running"
                if not ready:
                    if self.connected:
                        self._disconnect()
                    continue
                if self._mini is None:
                    assert self.port is not None
                    self._connect(self.port)
                if self._wake_wanted_until > time.monotonic() and self.present is not None:
                    self._wake_wanted_until = 0.0
                    if not self.awake:
                        self.message = "Waking Reachy for the game"
                        self._run_job("wake", None)
                    continue
                try:
                    job, argument = self._jobs.get_nowait()
                except queue.Empty:
                    if self.mode != "off":
                        # Torque may be off (fresh daemon, or after sleep), or
                        # may have been turned off from elsewhere; re-enable so
                        # the robot actually moves, not just reports that it did.
                        if (self.present or {}).get("control_mode") == "disabled":
                            self._torque_on = False
                        self._set_torque(True)
                        self._stream(period)
                else:
                    self._run_job(job, argument)
            except Exception as exc:  # The SDK raises many types when the link drops.
                log.warning("Reachy link error: %s", exc)
                self.error = str(exc)
                self._disconnect()
                self._stop.wait(1.0)

    def snapshot(self) -> dict:
        status = self.status or {}
        present = self.present or {}
        head = present.get("head_pose") or {}
        return {
            "mode": self.mode,
            "connected": self.connected,
            "daemon": {
                "found": self.status is not None,
                "port": self.port,
                "state": status.get("state"),
                "simulated": bool(status.get("mockup_sim_enabled") or status.get("simulation_enabled")),
                "ours": self.daemon.running,
                "error": daemon_error(status.get("error")),
            },
            "motors": present.get("control_mode"),
            "yaw": head.get("yaw"),
            "pitch": head.get("pitch"),
            "roll": head.get("roll"),
            "bodyYaw": present.get("body_yaw"),
            "antennas": present.get("antennas_position"),
            "teleop": asdict(self._teleop),
            "busy": self.busy,
            "error": self.error,
            "message": self.message,
            "moves": self.moves,
        }
