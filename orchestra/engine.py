"""The conductor's podium: one loop from wand to music to robots.

    mocap frames -> wand -> gesture -> conduct() -> sequencer -> notes
                                          |                       |
                                          +--> Gita, Reachy <-----+

Frames arrive on a background thread and are drained here, so everything
downstream runs in a single time-ordered sequence on a single thread.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import asdict

import numpy as np

from .conductor.gesture import Beat, GestureAnalyzer, WandFeatures
from .conductor.score import Mapping, Music, conduct
from .conductor.sequencer import ROOTS, SCALES, Note, Sequencer
from .conductor.sounds import SoundBank
from .config import GITA_ROBOTS, MOTIVE_ROOMS, Settings, save_settings
from .mocap.natnet import MocapFrame, NatNetClient, StreamClock
from .mocap.relay import RelayClient
from .mocap.sim import SimulatedConductor
from .mocap.wand import WandTracker
from .robots.gita import Gita
from .robots.reachy import DATASETS, Reachy

log = logging.getLogger(__name__)

TICK_SECONDS = 0.01
STREAM_SILENT_SECONDS = 0.25  # Mocap silence beyond this counts as losing the wand.
MAX_DRAWN_MARKERS = 64


class Engine:
    def __init__(self, settings: Settings, bank: SoundBank, persist: bool = True) -> None:
        self.settings = settings
        self.bank = bank
        self.persist = persist

        self.tracker = WandTracker(up_axis=settings.up_axis, length=settings.wand_length)
        self.analyzer = GestureAnalyzer(meter=settings.meter)
        self.analyzer.calibration.origin = np.array(settings.origin, dtype=float)
        self.analyzer.calibration.forward = np.array(settings.forward, dtype=float)
        self.mapping = Mapping(sensitivity=settings.sensitivity)
        self.music = Music()
        self.sequencer = Sequencer(bank, meter=settings.meter)
        self.sequencer.scale = settings.scale
        self.sequencer.root = settings.root
        self.sequencer.master = settings.master

        self.gita = Gita(settings)
        self.reachy = Reachy()
        self.reachy.head = tuple(settings.reachy_position)  # type: ignore[assignment]
        self.reachy.audience = tuple(settings.origin)  # type: ignore[assignment]

        self.source: NatNetClient | SimulatedConductor | None = None
        self.clock = StreamClock()
        self.frames: deque[MocapFrame] = deque(maxlen=2048)
        self.wand = WandFeatures(t=0.0)
        self.estopped = False
        self.last_flourish: float | None = None

        self.latest_markers: list[list[float]] = []
        self.frame_number = 0
        self.dropped_frames = 0
        self.rigid_bodies = 0
        self._frame_times: deque[float] = deque(maxlen=240)
        self._last_frame = -1e9
        self._last_tick: float | None = None
        self._pending_notes: list[Note] = []
        self._pending_beats: list[Beat] = []

    # Lifecycle.

    def start(self) -> None:
        self.reachy.start()
        self.set_mocap_source(self.settings.mocap_source)

    def stop(self) -> None:
        self.gita.emergency_stop()
        self._stop_source()
        self.gita.close()
        self.reachy.stop()

    def _stop_source(self) -> None:
        if self.source:
            self.source.stop()
            self.source = None

    def save(self) -> None:
        if self.persist:
            save_settings(self.settings)

    # Mocap source.

    def set_mocap_source(self, kind: str, ip: str | None = None, multicast: bool | None = None) -> None:
        self._stop_source()
        self.frames.clear()
        self.tracker.reset()
        self.analyzer.reset()
        self.clock = StreamClock()
        self.frame_number = 0
        self.dropped_frames = 0
        self._frame_times.clear()
        self.settings.mocap_source = kind
        if ip is not None:
            if kind == "relay":
                self.settings.relay_host = ip
            else:
                self.settings.motive_ip = ip
        if multicast is not None:
            self.settings.multicast = multicast
        if kind == "sim":
            self.source = SimulatedConductor(self.frames.append)
        elif kind == "natnet" and self.settings.motive_ip:
            try:
                self.source = NatNetClient(
                    self.settings.motive_ip, self.frames.append, multicast=self.settings.multicast
                )
            except OSError as exc:
                log.warning("Could not start NatNet: %s", exc)
                self.source = None
        elif kind == "relay" and self.settings.relay_host:
            self.source = RelayClient(self.settings.relay_host, self.frames.append)
        if self.source:
            self.source.start()
        self.save()

    # The loop.

    def _frame_time(self, frame: MocapFrame) -> float:
        if frame.motive_timestamp is None:
            return frame.received_at
        return self.clock.to_local(frame.motive_timestamp, frame.received_at)

    def _take_in_frame(self, frame: MocapFrame, previous_t: float | None) -> float:
        t = self._frame_time(frame)
        if self.frame_number and frame.number > self.frame_number + 1:
            self.dropped_frames += frame.number - self.frame_number - 1
        self.frame_number = frame.number
        self.rigid_bodies = frame.rigid_body_count
        self._frame_times.append(frame.received_at)
        self._last_frame = frame.received_at

        pose = self.tracker.update(t, frame.markers)
        self.wand = self.analyzer.update(pose) if pose else self.analyzer.lost(t)
        if self.wand.beat:
            self._pending_beats.append(self.wand.beat)
        if self.wand.flourish:
            self._fire_flourish(t)

        dt = 0.0 if previous_t is None else max(0.0, t - previous_t)
        self.music = conduct(self.wand, self.music, self.mapping, dt)
        if self.wand.beat:
            self.sequencer.on_beat(self.wand.beat, self.music)

        self.latest_markers = [
            [m.x, m.y, m.z] if self.settings.up_axis == "y" else [m.x, m.z, -m.y]
            for m in frame.markers[:MAX_DRAWN_MARKERS]
        ]
        return t

    def _fire_flourish(self, t: float) -> None:
        """A flourish gesture: spin Gita and send Reachy into a dance.

        Only acts on robots that are following the wand, so it never surprises a
        robot that is off or under manual control.
        """
        acted = False
        if self.gita.mode == "wand" and self.gita.flourish_spin():
            acted = True
        if self.reachy.mode == "wand":
            self.reachy.flourish_dance()
            acted = True
        if acted:
            self.last_flourish = t

    def tick(self, now: float) -> None:
        dt = TICK_SECONDS if self._last_tick is None else now - self._last_tick
        self._last_tick = now

        t = self.wand.t if self.wand.t else None
        had_frames = bool(self.frames)
        beats_before = len(self._pending_beats)
        while self.frames:
            t = self._take_in_frame(self.frames.popleft(), t)

        # A stream that goes quiet must count as a lost wand. Nothing else would
        # tell the music to stop, or the robots to stop following.
        if not had_frames and now - self._last_frame > STREAM_SILENT_SECONDS:
            self.tracker.reset()
            self.wand = self.analyzer.lost(now)
            self.latest_markers = []
            self.music = conduct(self.wand, self.music, self.mapping, dt)

        # A stop is a stop for the music too. The wand keeps being tracked, so
        # the orchestra can come back in cleanly after the stop is cleared.
        if self.estopped:
            self.sequencer.reset()
            notes: list[Note] = []
        else:
            notes = self.sequencer.advance(now, self.music)
        self._pending_notes.extend(notes)
        self.gita.update(dt, now, self.wand, self.music)
        self.reachy.update(
            now, dt, self.wand, self.music, notes, self._pending_beats[beats_before:]
        )

    def fps(self) -> float:
        times = self._frame_times
        if len(times) < 2 or times[-1] <= times[0]:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def _mocap_snapshot(self, now: float) -> dict:
        settings = self.settings
        source = self.source
        snapshot = {
            "source": settings.mocap_source,
            "fps": 0.0 if now - self._last_frame > 1.0 else self.fps(),
            "markers": self.latest_markers,
            "frame": self.frame_number,
            "dropped": self.dropped_frames,
            "jitterMs": self.clock.jitter * 1000.0,
            "rigidBodies": self.rigid_bodies,
            "wandLength": self.tracker.expected_spacing(),
            "serverIp": settings.motive_ip,
            "multicast": settings.multicast,
            "server": None,
            "error": None,
            "receiving": now - self._last_frame < 0.5,
        }
        if isinstance(source, NatNetClient):
            snapshot["error"] = source.last_error
            if source.server:
                snapshot["server"] = {
                    "name": source.server.app_name,
                    "version": ".".join(map(str, source.server.app_version)),
                    "natnet": ".".join(map(str, source.server.natnet_version)),
                }
        elif isinstance(source, RelayClient):
            snapshot["error"] = source.last_error
            snapshot["serverIp"] = source.host
            if source.connected:
                snapshot["server"] = {
                    "name": "Relay",
                    "version": "",
                    "natnet": source.natnet or "",
                }
        return snapshot

    def snapshot(self, now: float) -> dict:
        wand = self.wand
        music = self.music
        step = self.sequencer.step
        return {
            "t": now,
            "estop": self.estopped,
            "flourish": self.last_flourish is not None and now - self.last_flourish < 2.5,
            "mocap": self._mocap_snapshot(now),
            "wand": {
                "tracked": wand.tracked,
                "visible": wand.visible,
                "tip": wand.tip,
                "butt": wand.butt,
                "speed": wand.speed,
                "lateral": wand.lateral,
                "height": wand.height,
                "reach": wand.reach,
                "azimuth": wand.azimuth,
                "elevation": wand.elevation,
                "gestureSize": wand.gesture_size,
                "energy": wand.energy,
                "intensity": wand.intensity,
                "smoothness": wand.smoothness,
                "bpm": wand.bpm,
                "confidence": wand.confidence,
            },
            "music": {
                "playing": music.playing and not self.estopped,
                "bpm": music.bpm,
                "dynamics": music.dynamics,
                "density": music.density,
                "balance": music.balance,
                "register": music.register,
                "articulation": music.articulation,
                "step": step,
                "stepsPerBar": self.sequencer.steps_per_bar,
            },
            "gita": self.gita.snapshot(),
            "reachy": self.reachy.snapshot(),
        }

    def take_events(self) -> tuple[list[dict], list[dict]]:
        notes = [note.to_wire() for note in self._pending_notes]
        beats = [{"t": b.t, "depth": b.depth, "n": b.number} for b in self._pending_beats]
        self._pending_notes = []
        self._pending_beats = []
        return notes, beats

    def config(self) -> dict:
        return {
            "settings": asdict(self.settings),
            "rooms": MOTIVE_ROOMS,
            "robots": GITA_ROBOTS,
            "sounds": self.bank.manifest(),
            "scales": list(SCALES),
            "roots": list(ROOTS),
            "datasets": list(DATASETS),
        }

    # Commands from the dashboard. Each returns True if the config changed.

    def emergency_stop(self) -> None:
        self.estopped = True
        self.gita.emergency_stop()
        self.reachy.emergency_stop()

    def clear_stop(self) -> None:
        self.estopped = False
        self.gita.release()

    def calibrate(self) -> bool:
        """Take the wand's current pose as neutral position and facing."""
        pose = self.tracker.last
        if pose is None or pose.visible == 0:
            return False
        calibration = self.analyzer.calibration
        calibration.from_wand(pose)
        self.settings.origin = calibration.origin.tolist()
        self.settings.forward = calibration.forward.tolist()
        self.reachy.audience = tuple(self.settings.origin)  # type: ignore[assignment]
        self.save()
        return True

    def place_reachy(self) -> bool:
        """Record where Reachy's head is, by touching it with the wand tip."""
        pose = self.tracker.last
        if pose is None or pose.visible == 0:
            return False
        self.settings.reachy_position = pose.tip.tolist()
        self.reachy.head = tuple(self.settings.reachy_position)  # type: ignore[assignment]
        self.save()
        return True

    def set_wand_length(self, length: float | None) -> None:
        self.tracker.length = length
        self.tracker.reset()
        self.settings.wand_length = length
        self.save()

    def set_up_axis(self, axis: str) -> None:
        if axis not in ("y", "z"):
            raise ValueError(f"unknown up axis {axis!r}")
        self.tracker.up_axis = axis
        self.tracker.reset()
        self.settings.up_axis = axis
        self.save()

    def set_music(self, values: dict) -> None:
        settings = self.settings
        if "scale" in values and values["scale"] in SCALES:
            self.sequencer.scale = settings.scale = values["scale"]
        if "root" in values and values["root"] in ROOTS:
            self.sequencer.root = settings.root = values["root"]
        if "meter" in values and int(values["meter"]) in (2, 3, 4):
            settings.meter = int(values["meter"])
            self.sequencer.meter = settings.meter
            self.analyzer.set_meter(settings.meter)
        if "sensitivity" in values:
            self.mapping.sensitivity = max(0.2, min(3.0, float(values["sensitivity"])))
            settings.sensitivity = self.mapping.sensitivity
        if "master" in values:
            self.sequencer.master = max(0.0, min(1.0, float(values["master"])))
            settings.master = self.sequencer.master
        self.save()

    def set_gita(self, values: dict) -> None:
        settings = self.settings
        if "robot" in values:
            settings.gita_robot = int(values["robot"])
        if "domain" in values:
            settings.gita_domain = max(0, min(232, int(values["domain"])))
        if "interface" in values:
            settings.gita_interface = str(values["interface"]).strip()
        if "peers" in values:
            settings.gita_peers = str(values["peers"]).strip()
        if "velocityTopic" in values:
            settings.gita_velocity_topic = str(values["velocityTopic"]).strip()
            settings.gita_verified = bool(values.get("verified", False))
        if "spinRotations" in values:
            settings.gita_spin_rotations = max(1, min(12, int(values["spinRotations"])))
            self.gita._spin_rotations = settings.gita_spin_rotations
        self.save()
        # Re-open so changes reach a live link, from a stop.
        if self.gita.link.kind == "dds":
            self.gita.connect("dds")

    def simulate_pointer(self, lateral: float, height: float) -> None:
        if isinstance(self.source, SimulatedConductor):
            self.source.set_pointer(lateral, height)

    def set_sim_playing(self, playing: bool) -> None:
        if isinstance(self.source, SimulatedConductor):
            self.source.playing = playing

    def set_sim_tempo(self, bpm: float) -> None:
        if isinstance(self.source, SimulatedConductor):
            self.source.bpm = max(40.0, min(200.0, float(bpm)))

    def clients_gone(self) -> None:
        """Nobody is at the controls, so nothing keeps moving."""
        self.gita.set_mode("off")
        self.reachy.set_mode("off")


def monotonic() -> float:
    return time.monotonic()
