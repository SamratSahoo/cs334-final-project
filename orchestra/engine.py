"""The conductor's podium: one loop from wand to music to robots.

    mocap frames -> wand -> gesture -> conduct() -> sequencer -> notes
                                          |                       |
                                          +--> Gita, Reachy, drones

Frames arrive on a background thread and are drained here, so everything
downstream runs in a single time-ordered sequence on a single thread.
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .conductor.gesture import Beat, GestureAnalyzer, WandFeatures
from .conductor.score import Mapping, Music, conduct
from .conductor.sequencer import ROOTS, SCALES, Note, Sequencer
from .conductor.sounds import SoundBank
from .config import GITA_ROBOTS, LOG_DIR, MOTIVE_ROOMS, STATE_DIR, Settings, save_settings
from .mocap.bodies import BodyShape, body_markers
from .mocap.natnet import MocapFrame, NatNetClient, StreamClock
from .mocap.relay import RelayClient
from .mocap.replay import ReplaySource, resolve
from .mocap.scene import SceneTracker
from .mocap.sim import SimulatedConductor
from .mocap.wand import UpAxisDetector, WandTracker, to_room
from .robots.drones import MAX_DRONES, DroneFleet, Sticks
from .robots.spellflight import motion_for
from .robots.speech import Speaker
from .robots.gita import Gita, floor_point
from .robots.reachy import DATASETS, Reachy

log = logging.getLogger(__name__)

TICK_SECONDS = 0.01
RECAPTURE_EVERY = 5.0  # Seconds between automatic re-captures while drones are missing.
STREAM_SILENT_SECONDS = 0.25  # Mocap silence beyond this counts as losing the wand.
# The wand reads against where the conductor stood when they calibrated. If a
# reading sits pinned at an end this long while conducting, that calibration
# belongs somewhere else (another spot, another room): re-centre on the wand.
PINNED_SECONDS = 3.0
PINNED_AT = 0.95
# Nobody conducts from the floor. A drone's markers once passed for the wand,
# and the centre moved down to them.
RECENTRE_MIN_HEIGHT = 0.3
# When waving, the tip travels further than the end in the hand. If the end
# taken as the butt keeps travelling clearly further, the ends are the wrong
# way round, which would make pointing aim backwards: swap them.
ENDS_WINDOW = 3.0  # Seconds of travel compared.
ENDS_MIN_TRAVEL = 0.6  # Metres the tip and butt must cover between them.
ENDS_RATIO = 1.25
MAX_DRAWN_MARKERS = 64
# What a replay borrows from the recording, so its wand reads as it did then.
REPLAY_CALIBRATION = ("origin", "forward", "up_axis", "wand_length")



RINGS_FILE = STATE_DIR / "rings.json"
GITA_CONNECT_RETRY = 10.0  # Seconds between tries to connect the real Gita for the Spells page.


def _load_rings() -> dict[str, dict]:
    try:
        return json.loads(RINGS_FILE.read_text())
    except (OSError, ValueError):
        return {}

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
        # Reachy's voice (the Spells page's tutorial). Its speech is kept with the
        # dashboard's state, or, for a test's engine, somewhere of its own.
        self.speaker = Speaker(self.reachy, **({} if persist else {"folder": Path(tempfile.mkdtemp(prefix="speech-"))}))
        self.reachy.head = tuple(settings.reachy_position)  # type: ignore[assignment]
        self.reachy.audience = tuple(settings.origin)  # type: ignore[assignment]
        self.drones = DroneFleet(settings)
        self.scene = SceneTracker(up_axis=settings.up_axis)
        self.scene.expected_wand_length = settings.wand_length
        self.drones.world(self.scene, self._gita_place)
        # Rooms differ in which way their Motive streams up; each new stream
        # is checked, so moving between rooms needs no setting changed.
        self.up_detector = UpAxisDetector()

        self.source: NatNetClient | SimulatedConductor | RelayClient | ReplaySource | None = None
        self.log_dir = LOG_DIR
        # While replaying: the room's own calibration, put back afterwards.
        self._live_calibration: dict | None = None
        self.clock = StreamClock()
        self.frames: deque[MocapFrame] = deque(maxlen=2048)
        self.wand = WandFeatures(t=0.0)
        self.estopped = False
        self.last_flourish: float | None = None
        self.last_circle: float | None = None
        self.follow_gita = False  # The stab-switched mode: the wand steers Gita, the drones ride on it.
        self._pinned_since: float | None = None
        self._gita_seeded = -1
        self._recaptured = -math.inf
        self._ends: deque[tuple[float, float, float]] = deque()  # (t, tip step, butt step)
        self._last_ends: tuple[np.ndarray, np.ndarray] | None = None

        self.latest_markers: list[list[float]] = []
        self.frame_number = 0
        self.dropped_frames = 0
        self.rigid_bodies = 0
        # Each rigid body as last seen (by Streaming ID), Y up like the drawn
        # markers: the Spells page's wands.
        self.bodies: dict[int, dict] = {}
        # What shape each one's markers make (the wands are straight). Kept
        # while the stream lasts: a rigid body does not change shape.
        self.body_shapes: dict[int, BodyShape] = {}
        # Hoops' rings, learnt whenever all their markers are seen, kept between
        # sessions so the first frames (often three markers) place them exactly too.
        self._rings: dict[str, dict] = _load_rings() if persist else {}
        self._rings_saved_at = 0.0
        self._gita_connect_at = -math.inf  # When the Spells page last had the real Gita connected.
        self._frame_times: deque[float] = deque(maxlen=240)
        self._last_frame = -1e9
        self._last_tick: float | None = None
        self._pending_notes: list[Note] = []
        self._pending_beats: list[Beat] = []
        self.notices: list[str] = []  # For the dashboard to show, then clear.
        self.settings_changed = False  # Set when the engine changes a setting itself.
        self.recorder = None  # A Recorder, when this session is being recorded.
        self.gita_spins_after_hoop = True  # The Spells page: Gita spins when the drone is back from a hoop.

    # Lifecycle.

    def start(self) -> None:
        self.reachy.start()
        self.set_mocap_source(self.settings.mocap_source)

    def stop(self) -> None:
        self.gita.emergency_stop()
        self._stop_source()
        self.gita.close()
        # Give real drones a moment to hear the landing before their ports close.
        self.drones.close(wait=2.0)
        self.reachy.stop()

    def _stop_source(self) -> None:
        if self.source:
            self.source.stop()
            self.source = None

    def save(self) -> None:
        if self.persist:
            settings = self.settings
            if self._live_calibration is not None:
                # A replay borrows the recording's calibration; never save it as the room's.
                settings = replace(settings, **self._live_calibration)
            save_settings(settings)

    # Replay: a recorded session's mocap, back through everything, robots in sim.

    @property
    def replaying(self) -> bool:
        return isinstance(self.source, ReplaySource)

    def start_replay(self, name: str) -> None:
        path = resolve(self.log_dir, name)
        self.end_replay(restart=False)
        self._stop_source()
        self.set_all_links(False)  # A replay never moves a real robot.
        self._reset_stream()
        self.scene.reset()
        self.source = ReplaySource(path, self.frames.append)
        self.source.start()

    def end_replay(self, restart: bool = True) -> None:
        if not self.replaying:
            return
        self._stop_source()
        self._restore_calibration()
        if restart:
            self.scene.reset()
            self.set_mocap_source(self.settings.mocap_source)

    def _apply_recording_calibration(self, recorded: dict) -> None:
        self._live_calibration = {k: getattr(self.settings, k) for k in REPLAY_CALIBRATION}
        for key in REPLAY_CALIBRATION:
            # wand_length may rightly be None (the length is learned as it goes).
            if key in recorded and (recorded[key] is not None or key == "wand_length"):
                setattr(self.settings, key, recorded[key])
        self._use_calibration()

    def _restore_calibration(self) -> None:
        if self._live_calibration is None:
            return
        for key, value in self._live_calibration.items():
            setattr(self.settings, key, value)
        self._live_calibration = None
        self._use_calibration()

    def _use_calibration(self) -> None:
        s = self.settings
        self.tracker.up_axis = s.up_axis
        self.tracker.length = s.wand_length
        self.scene.expected_wand_length = s.wand_length
        self.scene.up_axis = s.up_axis
        self.analyzer.calibration.origin = np.array(s.origin, dtype=float)
        self.analyzer.calibration.forward = np.array(s.forward, dtype=float)
        self.reachy.audience = tuple(s.origin)  # type: ignore[assignment]
        self.tracker.reset()
        self.scene.reset()
        self.up_detector.reset()  # Check the recording's up axis against its own markers.

    def _replay_tick(self) -> None:
        source = self.source
        if not isinstance(source, ReplaySource):
            return
        recording = source.recording
        # The calibration is the recording's first event; borrow it once it is read.
        if (recording is not None and self._live_calibration is None
                and (recording.settings or recording.loaded)):
            self._apply_recording_calibration(recording.settings)
        if source.seeked:
            # A jump: what came before says nothing about where we land.
            source.seeked = False
            self.frames.clear()
            self.tracker.reset()
            self.analyzer.reset()
            self.bodies.clear()
            self.wand = self.analyzer.lost(time.monotonic())

    def _reset_stream(self) -> None:
        self.frames.clear()
        self.tracker.reset()
        self.up_detector.reset()
        self.analyzer.reset()
        self.clock = StreamClock()
        self.frame_number = 0
        self.dropped_frames = 0
        self.bodies.clear()
        self.body_shapes.clear()
        self._frame_times.clear()

    # Mocap source.

    def set_mocap_source(self, kind: str, ip: str | None = None, multicast: bool | None = None) -> None:
        self._stop_source()
        self._restore_calibration()
        self._reset_stream()
        self.settings.mocap_source = kind
        if ip is not None:
            if kind == "relay":
                self.settings.relay_host = ip
            else:
                self.settings.motive_ip = ip
        if multicast is not None:
            self.settings.multicast = multicast
        self._use_room_axis()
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

    def _use_room_axis(self) -> None:
        """A room whose up axis is known is read that way from the start of
        its stream, with nothing left to guess from the markers in view."""
        settings = self.settings
        host = {"relay": settings.relay_host, "natnet": settings.motive_ip}.get(settings.mocap_source)
        axis = next((room.get("up") for room in MOTIVE_ROOMS if host and room["ip"] == host), None)
        if axis is None:
            return
        if settings.up_axis != axis:
            was = settings.up_axis
            self.set_up_axis(axis, by_hand=False)
            name = next(room["name"] for room in MOTIVE_ROOMS if room["ip"] == host)
            self.notices.append(f"{name}'s Motive streams {axis.upper()} up, so switched from {was.upper()} up")
            self.settings_changed = True
        self.up_detector.decided = axis

    # The loop.

    def _frame_time(self, frame: MocapFrame) -> float:
        if frame.motive_timestamp is None:
            return frame.received_at
        return self.clock.to_local(frame.motive_timestamp, frame.received_at)

    def _take_in_frame(self, frame: MocapFrame, previous_t: float | None) -> float:
        if self.recorder is not None and not self.replaying:
            self.recorder.frame(frame.received_at, frame)
        t = self._frame_time(frame)
        if self.frame_number and frame.number > self.frame_number + 1:
            self.dropped_frames += frame.number - self.frame_number - 1
        self.frame_number = frame.number
        self.rigid_bodies = frame.rigid_body_count
        self._frame_times.append(frame.received_at)
        self._last_frame = frame.received_at

        up = self.up_detector.update(frame.markers)
        if up is not None and up != self.settings.up_axis:
            was = self.settings.up_axis
            self.set_up_axis(up, by_hand=False)
            self.settings_changed = True
            self.notices.append(
                f"This room's Motive streams {up.upper()} up (the robots on the floor sit at {up} = 0), "
                f"so switched from {was.upper()} up"
            )

        # Every marker, in the room's frame, with the rigid body it belongs to:
        # a drone whose rigid body Motive loses is followed by them.
        axis = self.settings.up_axis
        self.drones.markers = (t, [((m.id >> 16) & 0xFFFF, to_room(m, axis)) for m in frame.markers])

        # The scene follows the robots, and hands the wand tracker only markers
        # that belong to nothing else, so clutter cannot pass for the wand.
        # Neither sees the Spells page's wands (rigid bodies whose markers lie
        # in a line): held at a caster's chest, one was once taken for Gita for
        # a whole session, and the drone kept out of the caster's way as Gita's.
        wands = {bid for bid, shape in self.body_shapes.items() if shape.line}
        markers = [m for m in frame.markers if (m.id >> 16) & 0xFFFF not in wands] if wands else frame.markers
        self.scene.update(t, markers)
        pose = self.tracker.update(t, self.scene.wand_markers(markers))
        self.wand = self.analyzer.update(pose) if pose else self.analyzer.lost(t)
        if self.wand.beat:
            self._pending_beats.append(self.wand.beat)
        if self.wand.flourish:
            self._fire_flourish(t)
        if self.wand.stab:
            self.set_follow_gita(not self.follow_gita)
        if self.wand.circle and not self.follow_gita:  # (Riding on Gita, a flip would land on it.)
            flipping = self.drones.backflip(t, np.array(self.wand.tip))
            self.last_circle = t
            if flipping:
                self.notices.append(f"Circles! Backflip{'s' if len(flipping) > 1 else ''}: {', '.join(flipping)}")


        self._recentre_if_pinned(t)
        self._check_ends(t, pose)
        dt = 0.0 if previous_t is None else max(0.0, t - previous_t)
        self.music = conduct(self.wand, self.music, self.mapping, dt)
        if self.wand.beat:
            self.sequencer.on_beat(self.wand.beat, self.music)

        self.latest_markers = [
            [m.x, m.y, m.z] if self.settings.up_axis == "y" else [m.x, m.z, -m.y]
            for m in frame.markers[:MAX_DRAWN_MARKERS]
        ]
        y_up = self.settings.up_axis == "y"
        tracked_ids = {b.id for b in frame.rigid_bodies if b.tracked}
        owned = body_markers(frame.markers, tracked_ids) if tracked_ids else {}
        for body in frame.rigid_bodies:
            shape = self.body_shapes.get(body.id)
            if body.id in owned:
                if shape is None:
                    shape = self.body_shapes[body.id] = BodyShape()
                    if str(body.id) in self._rings:
                        shape.ring.load(self._rings[str(body.id)])
                learnt = shape.ring.learnt
                shape.add([p for _, p in owned[body.id]], ids=[i for i, _ in owned[body.id]])
                if shape.ring.learnt != learnt and shape.line is False:
                    self._keep_ring(body.id, shape, t)
            self.bodies[body.id] = {
                "id": body.id,
                "t": t,
                "p": [body.x, body.y, body.z] if y_up else [body.x, body.z, -body.y],
                "q": _y_up_quaternion(body, y_up),
                "tracked": body.tracked,
                # Its markers' shape: whether they lie in a line (None: not known),
                # how many, and how long the line through them is (metres).
                "line": shape.line if shape else None,
                "markers": shape.markers if shape else 0,
                "length": round(shape.length, 4) if shape else None,
                # Its markers' middle and the normal to their plane, Y up (a
                # hoop's: where its centre is, and which way is through it).
                "centre": _y_up_vector(shape.centre, y_up) if shape and shape.centre is not None else None,
                "normal": _y_up_vector(shape.normal, y_up) if shape and shape.normal is not None else None,
                "radius": round(shape.ring.radius, 4) if shape and shape.ring.radius else None,  # A hoop's ring.
            }
        return t

    def _keep_ring(self, body_id: int, shape: BodyShape, t: float) -> None:
        """Save a hoop's ring once in a while (it is learnt again every frame
        that shows all its markers)."""
        first = str(body_id) not in self._rings
        self._rings[str(body_id)] = shape.ring.to_json()
        if self.persist and (first or t - self._rings_saved_at > 30.0):
            self._rings_saved_at = t
            try:
                RINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
                RINGS_FILE.write_text(json.dumps(self._rings))
            except OSError:
                log.warning("Could not save the hoops' rings to %s", RINGS_FILE, exc_info=True)

    def _fire_flourish(self, t: float) -> None:
        """A flourish gesture: spin Gita, send Reachy into a dance, twirl the drones.

        Only acts on robots that are following the wand, so it never surprises a
        robot that is off or under manual control.
        """
        acted = False
        if self.gita.mode == "wand" and self.gita.flourish_spin():
            acted = True
        if self.reachy.mode == "wand":
            self.reachy.flourish_dance()
            acted = True
        if self.drones.flourish(t):
            acted = True
        if acted:
            self.last_flourish = t

    def tick(self, now: float) -> None:
        dt = TICK_SECONDS if self._last_tick is None else now - self._last_tick
        self._last_tick = now

        self._replay_tick()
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
            self.bodies.clear()
            self.music = conduct(self.wand, self.music, self.mapping, dt)

        # A stop is a stop for the music too. The wand keeps being tracked, so
        # the orchestra can come back in cleanly after the stop is cleared.
        # Reachy's tutorial (the Spells page) is heard on its own too: the music
        # holds from Start until it has been said (or skipped), then comes back
        # in from the top, fading in.
        hushed = self.speaker.busy
        if self.estopped or hushed:
            self.sequencer.reset(fade_in=hushed)
            notes: list[Note] = []
        else:
            # The music turns fancy for as long as the circles last.
            self.sequencer.fancy = self.wand.circling
            notes = self.sequencer.advance(now, self.music)
        self._pending_notes.extend(notes)
        pointed = floor_point(self.wand.tip, self.wand.butt) if self.wand.tracked else None
        self.gita.aim(self._gita_pose(now), pointed, dt)
        self.gita.update(dt, now, self.wand, self.music)
        self.reachy.update(
            now, dt, self.wand, self.music, notes, self._pending_beats[beats_before:]
        )
        self._seed_gita()
        self._recapture_if_short(now)
        # The Spells page's wands (rigid bodies whose markers lie in a line):
        # the drone's spells keep clear of the people holding them.
        self.drones.casters = [np.array(b["p"]) for b in self.bodies.values()
                               if b.get("line") and b["tracked"] and now - b["t"] < 0.5]
        self.drones.rigid_bodies = self.bodies  # A drone that is a rigid body is followed by it.
        self.drones.update(dt, now, self.wand, self.music)
        self._after_spells()
        self.notices.extend(self.drones.notices)
        self.drones.notices.clear()
        if self.gita.link.kind != "sim":
            self.scene.learn_gita_front(self.gita.gate.output[0])

    def fps(self) -> float:
        times = self._frame_times
        if len(times) < 2 or times[-1] <= times[0]:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def _mocap_snapshot(self, now: float) -> dict:
        settings = self.settings
        source = self.source
        snapshot = {
            "source": "replay" if isinstance(source, ReplaySource) else settings.mocap_source,
            "fps": 0.0 if now - self._last_frame > 1.0 else self.fps(),
            "markers": self.latest_markers,
            "frame": self.frame_number,
            "dropped": self.dropped_frames,
            "jitterMs": self.clock.jitter * 1000.0,
            "rigidBodies": self.rigid_bodies,
            # Seen in the last 2 s; "t" is the frame's capture time on the "t" clock.
            "bodies": [b for b in self.bodies.values() if now - b["t"] < 2.0],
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
            "circling": self.wand.circling,
            "followGita": self.follow_gita,
            "speech": self.speaker.status(),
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
                # The piece itself, which plays on between conducting.
                "tempo": self.sequencer.tempo,
                "layer": 0 if self.estopped else self.sequencer.level,
                "section": self.sequencer.section,
            },
            "gita": self.gita.snapshot(),
            "reachy": self.reachy.snapshot(),
            "drones": self.drones.snapshot(),
            "scene": self.scene.summary(),
            "recording": None if self.recorder is None else self.recorder.status(),
            "replay": self.source.status() if isinstance(self.source, ReplaySource) else None,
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
            "maxDrones": MAX_DRONES,
        }

    # Commands from the dashboard. Each returns True if the config changed.

    def set_follow_gita(self, on: bool) -> None:
        """Follow mode, switched by a stab of the wand: Gita is driven from
        the dashboard (the arrow keys) and the drones ride on top of it. Off
        again, Gita goes back to what it was doing and the wand conducts the
        drones' height as before."""
        if on == self.follow_gita:
            return
        if on and not self.gita.drive_by_keys(True):
            self.notices.append(f"Stab, but {self.gita.message[0].lower()}{self.gita.message[1:]}")
            return
        if not on:
            self.gita.drive_by_keys(False)
        self.follow_gita = on
        drones = self.drones.follow_gita(on)
        if on:
            self.notices.append("Stab! Drive Gita with the arrow keys (or W A S D); the drones ride on top. "
                                "Stab again to switch back. " + drones)
        else:
            self.notices.append("Stab! The wand conducts the drones again. " + drones)

    def emergency_stop(self) -> None:
        self.estopped = True
        if self.follow_gita:
            self.follow_gita = False
            self.drones.follow_gita(False)
        self.gita.emergency_stop()
        self.reachy.emergency_stop()
        self.drones.emergency_stop()

    def clear_stop(self) -> None:
        self.estopped = False
        self.gita.release()
        self.drones.release()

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

    def _recapture_if_short(self, now: float) -> None:
        """Fewer drones found than are connected: look again while they are all
        on the ground (their markers may have been out of view the first time)."""
        fleet = self.drones
        self.scene.expected_drones = len(fleet.units) if fleet.kind == "usb" else None
        if fleet.kind != "usb" or not self.scene.captured:
            return
        if len(self.scene.drones) >= len(fleet.units) or now - self._recaptured < RECAPTURE_EVERY:
            return
        if any(u.link.status().get("state") != "ready" for u in fleet.units):
            return
        self._recaptured = now
        before = len(self.scene.drones)
        self.capture_scene()
        if len(self.scene.drones) > before:
            self.notices.append(f"Found more drones in the mocap: now {len(self.scene.drones)} of {len(fleet.units)}")

    def _seed_gita(self) -> None:
        """Rehearsing with the simulated Gita in the real room: start it where
        the real Gita stands, turned the way it faces, from the mocap."""
        link = self.gita.link
        track = self.scene.gita
        if link.kind != "sim" or track is None or self.scene.version == self._gita_seeded:
            return
        if self.gita.mode != "off" or self.gita.gate.moving:
            return  # Never move it while it is being driven.
        self._gita_seeded = self.scene.version
        link.x, link.z = float(track.pos[0]), float(track.pos[2])
        link.heading = float(track.yaw + (self.scene.gita_front or 0.0))

    def _gita_pose(self, now: float) -> tuple[float, float, float | None] | None:
        """Where Gita is on the floor and which way it faces (None until the
        mocap has seen it drive forward), for driving it to a pointed spot."""
        link = self.gita.link
        if link.kind == "sim":
            return float(link.x), float(link.z), float(link.heading)
        track = self.scene.gita
        if track is None or not track.tracked(now):
            return None
        front = self.scene.gita_front
        return float(track.pos[0]), float(track.pos[2]), None if front is None else float(track.yaw + front)

    def _gita_place(self) -> tuple[np.ndarray, float] | None:
        """Gita's position and height, for keeping the drones clear of it."""
        link = self.gita.link
        track = self.scene.gita
        if link.kind == "sim":
            # The simulated Gita is the one dancing, so keep clear of it, at
            # the real one's height if the mocap knows it.
            top = max(track.top, 0.5) if track is not None else 0.5
            return np.array((link.x, 0.3, link.z)), top
        if track is not None and track.tracked(self._last_tick or 0.0):
            return track.pos.copy(), max(track.top, float(track.pos[1]))
        return None

    def capture_scene(self) -> dict:
        """Sort the marker cloud into drones, Gita, wand and clutter."""
        summary = self.scene.capture()
        if self.scene.wand_length:
            self.set_wand_length(self.scene.wand_length)
        self.drones.scene_changed()
        return summary

    def _check_ends(self, t: float, pose) -> None:
        if pose is None or pose.visible != 2:
            self._last_ends = None
            return
        if self._last_ends is not None:
            tip_step = float(np.linalg.norm(pose.tip - self._last_ends[0]))
            butt_step = float(np.linalg.norm(pose.butt - self._last_ends[1]))
            if tip_step < 0.2 and butt_step < 0.2:  # Ignore a jump to another pair.
                self._ends.append((t, tip_step, butt_step))
        self._last_ends = (pose.tip.copy(), pose.butt.copy())
        while self._ends and t - self._ends[0][0] > ENDS_WINDOW:
            self._ends.popleft()
        tip = sum(e[1] for e in self._ends)
        butt = sum(e[2] for e in self._ends)
        if tip + butt >= ENDS_MIN_TRAVEL and butt > ENDS_RATIO * tip:
            self.tracker.swap_ends()
            self._ends.clear()
            self._last_ends = None
            self.notices.append("Swapped the wand's ends: the end you hold moves least, so pointing aims the right way")

    def _recentre_if_pinned(self, t: float) -> None:
        wand = self.wand
        pinned = (wand.tracked and wand.tip[1] >= RECENTRE_MIN_HEIGHT
                  and max(abs(wand.lateral), abs(wand.height), abs(wand.reach)) >= PINNED_AT)
        if not pinned:
            self._pinned_since = None
            return
        self._pinned_since = self._pinned_since or t
        if t - self._pinned_since < PINNED_SECONDS:
            return
        self._pinned_since = None
        # Centre on the wand, keeping the facing already set.
        self.analyzer.calibration.origin = np.array(wand.tip, dtype=float)
        self.settings.origin = list(map(float, wand.tip))
        self.reachy.audience = tuple(self.settings.origin)  # type: ignore[assignment]
        self.save()
        self.notices.append("Re-centred on where you are conducting (the wand read as being at the very edge)")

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
        self.scene.expected_wand_length = length
        self.settings.wand_length = length
        self.save()

    def set_up_axis(self, axis: str, by_hand: bool = True) -> None:
        if axis not in ("y", "z"):
            raise ValueError(f"unknown up axis {axis!r}")
        if by_hand:
            self.up_detector.decided = axis  # The conductor's choice stands for this stream.
        self.tracker.up_axis = axis
        self.scene.up_axis = axis
        self.scene.reset()
        self.drones.frame_changed()  # Its tracks and wand heights were in the old frame.
        self.tracker.reset()
        self.analyzer.reset()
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
        """Nobody is at the controls, so nothing keeps moving, or flying."""
        self.gita.set_mode("off")
        self.reachy.set_mode("off")
        self.drones.set_mode("off")
        self.drones.land()

    # Every performing robot at once: Gita and the drones. Reachy is not part
    # of this performance, so it keeps its own controls.

    def set_all_modes(self, mode: str) -> bool:
        """Off, teleop or wand for every robot. False if any refused."""
        gita_ok = self.gita.set_mode(mode)
        drones_ok = self.drones.set_mode(mode)
        return gita_ok and drones_ok

    def set_all_links(self, real: bool) -> None:
        """Simulators or the real robots, for every robot, always from a stop."""
        if real and self.replaying:
            raise ValueError("a replay runs the robots in simulation only; stop the replay first")
        self.gita.connect("dds" if real else "sim")
        self.drones.connect("usb" if real else "sim")

    def spell_drone(self, message: dict) -> None:
        """The Spells page's game, on the drone: the page connects the real
        drones, Leviosa takes one off, each spell (or pair) flies its motion, a
        goal spell flies through the hoop, and the end of the game lands it."""
        action = message.get("action")
        fleet = self.drones
        if action == "connect":
            self.spells_connect()  # The real robots, all of them.
        elif action == "leviosa":
            fleet.spells_leviosa()
        elif action == "cast":
            shapes = [str(shape) for shape in message.get("shapes", [])][:2]
            players = 1 if int(message.get("players", 2)) == 1 else 2
            key = motion_for(shapes, players)
            if key is not None:
                fleet.spells_cast(key)
        elif action == "hoop":
            level = max(1, min(3, int(message.get("level", 1))))
            body = message.get("body")  # The hoop's rigid body, where one is set on the page.
            fleet.spells_cast("hoop", f"Through hoop {level}", hoop=None if body is None else int(body),
                              flip=str(message.get("flip", "off")))  # Off, after the hoop, or through it.
            self.gita_spins_after_hoop = bool(message.get("spin", True))
        elif action == "land":
            fleet.spells_land(after=bool(message.get("after")))
        else:
            raise ValueError(f"unknown spells action {action!r}")

    def spell_gita(self, message: dict) -> None:
        """The Spells page turns Gita in place while it is open (the hoop rides
        on Gita, so the drone has a turning hoop to fly through): "turn" at
        `rate` degrees a second, asked again every second, or "stop". Turning
        connects the real Gita if the simulator is in use (as the page does for
        the drone): a dashboard restart leaves Gita on the simulator, which
        turned while the real one stood still (2026-11-29)."""
        now = self._last_tick if self._last_tick is not None else time.monotonic()  # The robots' clock.
        if message.get("action") == "turn" and not self.replaying:
            self.gita.turn_in_place(math.radians(float(message.get("rate", 15.0))), now)
        else:
            self.gita.stop_turning(now)

    def spells_connect(self) -> None:
        """The Spells page uses the real robots only, never a simulator: the
        drone, Gita and Reachy, connected whenever the page is open (it asks
        every few seconds, so a robot that comes later is found too). A replay
        runs the robots in simulation, so not then."""
        if self.replaying:
            return
        now = self._last_tick if self._last_tick is not None else time.monotonic()
        if self.drones.kind != "usb":
            self.drones.connect("usb")
        if self.gita.link.kind == "sim" and now - self._gita_connect_at > GITA_CONNECT_RETRY:
            self._gita_connect_at = now  # (Not every few seconds, if the real one cannot be reached.)
            self.gita.connect("dds")
        self.reachy.use_real()

    def spell_tutorial(self, message: dict) -> None:
        """Reachy's short tutorial for the Spells page: made ready when the page
        opens (and Reachy's daemon started, if none runs), said at Start, and
        stopped when the round is called off or skipped."""
        action = message.get("action")
        if action == "prepare":
            self.speaker.prepare()
            if self.reachy.port is None and not self.reachy.daemon.running and not self.replaying:
                # On its own thread: looking for a daemon can take half a second.
                threading.Thread(target=self.reachy.start_daemon, args=(False,), name="reachy-start",
                                 daemon=True).start()
        elif action == "play":
            self.speaker.tutorial(1 if int(message.get("players", 2)) == 1 else 2)
        elif action == "stop":
            self.speaker.stop()
        else:
            raise ValueError(f"unknown tutorial action {action!r}")

    def _after_spells(self) -> None:
        """What follows a spell the drone has flown to the end: back from a
        hoop, Gita does a little spin (one turn, on the spot)."""
        done, self.drones.spells_done = self.drones.spells_done, []
        if "hoop" in done and self.gita_spins_after_hoop:
            if self.gita.spin(1.0, "the drone is back from the hoop"):
                self.notices.append("The drone is back from the hoop: Gita spins")
            elif self.gita.gate.stopped:
                self.notices.append("The drone is back from the hoop, but Gita is stopped: no spin")

    def drone_teleop(self, message: dict, now: float) -> None:
        index = message.get("index")
        sticks = Sticks(
            roll=float(message.get("roll", 0.0)),
            pitch=float(message.get("pitch", 0.0)),
            yaw=float(message.get("yaw", 0.0)),
            throttle=float(message.get("throttle", 0.0)),
        )
        self.drones.teleop(sticks, None if index is None else int(index), now)


def _y_up_vector(v, y_up: bool) -> list[float]:
    """A Motive point or direction in the Y-up frame the page uses, as the markers are."""
    x, y, z = (float(c) for c in v)
    return [round(x, 4), round(y, 4), round(z, 4)] if y_up else [round(x, 4), round(z, 4), round(-y, 4)]


def _y_up_quaternion(body, y_up: bool) -> list[float]:
    """A rigid body's orientation (x, y, z, w) in the Y-up frame the page uses.

    Z-up rooms are turned -90 degrees about X, as the markers are (x, z, -y).
    """
    if y_up:
        return [body.qx, body.qy, body.qz, body.qw]
    h = 0.7071067811865476
    return [h * (body.qx - body.qw), h * (body.qy + body.qz), h * (body.qz - body.qy), h * (body.qw + body.qx)]


def monotonic() -> float:
    return time.monotonic()
