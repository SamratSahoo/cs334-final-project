"""The local web server: dashboard page, live socket, and sound uploads.

It binds to localhost and checks each request's Origin. This server can move a
robot, and without the Origin check any website open in the same browser could
connect to a localhost socket and send it commands.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import contextlib
import json
import logging
import math
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import netinfo
from .conductor.sounds import AUDIO_SUFFIXES, SECTIONS, SoundBank
from .config import DEFAULT_PORT, FRONTEND_DIST, LEADERBOARD_DIR, LOG_DIR, SOUNDS_DIR, Settings, load_settings
from .leaderboard import Leaderboard
from .recorder import Recorder
from .engine import TICK_SECONDS, Engine, monotonic
from .mocap.natnet import probe_server
from .mocap.replay import ReplaySource, delete, list_sessions, load_names, rename
from .robots import dds as dds_scan

log = logging.getLogger(__name__)

SEND_EVERY_TICKS = 2  # 50 Hz.
RECORD_EVERY_TICKS = 4  # 25 Hz.
REPLAY_SIM_ONLY = "A replay runs every robot in simulation. Stop the replay to use the real robots."

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


def origin_allowed(origin: str | None) -> bool:
    """Same-machine pages only. Non-browser clients send no Origin at all."""
    if origin is None:
        return True
    return urlparse(origin).hostname in LOCAL_HOSTS


def _jsonable(value: object) -> object:
    """A numpy array or number that slipped into the state, as plain JSON.
    Without this, one such value stopped every tick to the page for good
    (json.dumps raised, and the page's sender died), while the page still
    showed itself connected."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    log.warning("Sending %r to the page as text: it is not JSON", type(value))
    return str(value)


def number(value: object) -> float:
    result = float(value)  # type: ignore[arg-type]
    if not math.isfinite(result):
        raise ValueError("expected a finite number")
    return result


class Client:
    """One browser tab. Slow tabs lose state frames, never notes."""

    def __init__(self, socket: WebSocket) -> None:
        self.socket = socket
        self.state: dict | None = None
        self.notes: list[dict] = []
        self.beats: list[dict] = []
        self.outbox: list[dict] = []
        self.ready = asyncio.Event()

    def offer(self, state: dict, notes: list[dict], beats: list[dict]) -> None:
        self.state = state
        self.notes.extend(notes)
        self.beats.extend(beats)
        self.ready.set()

    def post(self, message: dict) -> None:
        self.outbox.append(message)
        self.ready.set()

    async def send_loop(self) -> None:
        while True:
            await self.ready.wait()
            self.ready.clear()
            messages, self.outbox = self.outbox, []
            for message in messages:
                await self.socket.send_text(json.dumps(message, default=_jsonable))
            if self.state is not None:
                state, notes, beats = self.state, self.notes, self.beats
                self.state, self.notes, self.beats = None, [], []
                await self.socket.send_text(
                    json.dumps({"type": "tick", "state": state, "notes": notes, "beats": beats}, default=_jsonable)
                )


class Hub:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.clients: set[Client] = set()
        self._ticks = 0
        self.round_recording = False  # The recording going was started by a Spells round.

    def broadcast(self, message: dict) -> None:
        for client in self.clients:
            client.post(message)

    def broadcast_config(self) -> None:
        config = self.engine.config()
        self.broadcast({"type": "config", **config})
        if self.engine.recorder is not None:
            self.engine.recorder.config(monotonic(), config["settings"])

    async def run(self) -> None:
        engine = self.engine
        deadline = monotonic()
        while True:
            now = monotonic()
            try:
                engine.tick(now)
                self._ticks += 1
                recorder = engine.recorder
                if engine.settings_changed:
                    engine.settings_changed = False
                    self.broadcast_config()
                while engine.notices:
                    text = engine.notices.pop(0)
                    self.broadcast({"type": "notice", "text": text})
                    if recorder is not None:
                        recorder.notice(now, text)
                state = None
                if self._ticks % SEND_EVERY_TICKS == 0 and self.clients:
                    state = engine.snapshot(now)
                    notes, beats = engine.take_events()
                    for client in self.clients:
                        client.offer(state, notes, beats)
                    if recorder is not None:
                        recorder.notes(now, notes)
                elif not self.clients:
                    notes, _ = engine.take_events()
                    if recorder is not None:
                        recorder.notes(now, notes)
                # The whole state, 25 times a second, for the flight recorder.
                # A replay is not a new performance, so it is not recorded again.
                if (recorder is not None and recorder.on and not engine.replaying
                        and self._ticks % RECORD_EVERY_TICKS == 0):
                    recorder.state(now, state if state is not None else engine.snapshot(now))
            except Exception:
                # One bad frame must not take down the loop that keeps the
                # failsafes running.
                log.exception("Engine tick failed")
            deadline = max(deadline + TICK_SECONDS, monotonic())
            await asyncio.sleep(max(0.0, deadline - monotonic()))

    async def _join_wifi(self, device: str, ssid: str, password: str) -> None:
        """Switch Wi-Fi, then refresh the network view so the UI shows the result.

        This drops whatever the laptop was on, including the networks the robots
        and mocap are reached over, so the dashboard's own data links blink until
        it settles. The engine's failsafes stop the robots if that happens mid-drive.
        """
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, netinfo.join_wifi, device, ssid, password)
        self.broadcast({"type": "join", "ok": result["ok"], "result": result})
        snapshot = await loop.run_in_executor(None, netinfo.snapshot, self.engine.settings.motive_ip)
        self.broadcast({"type": "net", "ok": True, "result": snapshot})

    async def in_worker(self, reply: str, work, *args) -> None:
        """Run a blocking diagnostic off the loop, then report its result."""
        loop = asyncio.get_running_loop()
        try:
            result = await loop.run_in_executor(None, work, *args)
            self.broadcast({"type": reply, "ok": True, "result": result})
        except Exception as exc:  # A failed diagnostic is a result to show.
            log.warning("%s failed: %s", reply, exc)
            self.broadcast({"type": reply, "ok": False, "error": str(exc)})

    def handle(self, message: dict) -> None:
        kind = message.get("type")
        engine = self.engine
        if engine.recorder is not None and kind not in ("gita.teleop", "drones.teleop", "sim.pointer", "spells.log"):
            engine.recorder.command(monotonic(), message)  # Teleop streams are in the states.
        gita = engine.gita
        reachy = engine.reachy

        if kind == "estop":
            engine.emergency_stop()
        elif kind == "estop.clear":
            engine.clear_stop()
        elif kind == "follow.set":  # The same switch a stab of the wand throws.
            engine.set_follow_gita(bool(message["on"]))
        elif kind == "mocap.source":
            engine.set_mocap_source(
                str(message["source"]), message.get("ip"), message.get("multicast")
            )
            self.broadcast_config()
        elif kind == "mocap.probe":
            if message.get("relay"):
                host = str(message.get("ip") or engine.settings.relay_host)
                asyncio.create_task(self.in_worker("probe", _probe_relay, host))
            else:
                ip = str(message.get("ip") or engine.settings.motive_ip)
                asyncio.create_task(self.in_worker("probe", _probe, ip))
        elif kind in ("recording.start", "recording.stop"):
            self.round_recording = False  # By hand: a round's end will not stop it.
            self._record(kind == "recording.start")
        elif isinstance(kind, str) and kind.startswith("replay."):
            self._handle_replay(kind, message)
        elif kind == "mocap.upAxis":
            engine.set_up_axis(str(message["axis"]))
            self.broadcast_config()
        elif kind == "net.refresh":
            asyncio.create_task(self.in_worker("net", netinfo.snapshot, engine.settings.motive_ip))
        elif kind == "net.scan":
            device = str(message.get("device") or netinfo.wifi_device() or "en0")
            asyncio.create_task(self.in_worker("wifi", netinfo.scan_wifi, device))
        elif kind == "net.join":
            device = str(message.get("device") or netinfo.wifi_device() or "en0")
            ssid = str(message["ssid"])
            password = str(message.get("password", ""))
            asyncio.create_task(self._join_wifi(device, ssid, password))
        elif kind == "wand.calibrate":
            self.broadcast({"type": "notice", "text": "Calibrated" if engine.calibrate() else "No wand in view to calibrate from"})
            self.broadcast_config()
        elif kind == "all.mode":
            if not engine.set_all_modes(str(message["mode"])):
                self.broadcast({"type": "notice", "text": "Clear the stop before choosing a mode"})
        elif kind == "all.link":
            if message["real"] and engine.replaying:
                self.broadcast({"type": "notice", "text": REPLAY_SIM_ONLY})
            else:
                engine.set_all_links(bool(message["real"]))
        elif kind == "scene.turnGita":
            engine.scene.turn_gita_front(math.radians(number(message.get("degrees", 90))))
        elif kind == "scene.capture":
            summary = engine.capture_scene()
            self.broadcast({"type": "notice", "text": summary["message"]})
            self.broadcast_config()
        elif kind == "wand.swap":
            engine.tracker.swap_ends()
        elif kind == "wand.placeReachy":
            self.broadcast({"type": "notice", "text": "Reachy placed at the wand tip" if engine.place_reachy() else "No wand in view"})
            self.broadcast_config()
        elif kind == "wand.length":
            value = message.get("length")
            engine.set_wand_length(None if value is None else number(value))
            self.broadcast_config()
        elif kind == "sim.pointer":
            engine.simulate_pointer(number(message["lateral"]), number(message["height"]))
        elif kind == "sim.conducting":
            engine.set_sim_playing(bool(message["playing"]))
        elif kind == "sim.tempo":
            engine.set_sim_tempo(number(message["bpm"]))
        elif kind == "music.set":
            engine.set_music(message)
            self.broadcast_config()
        elif kind == "sounds.role":
            engine.bank.set_role(str(message["id"]), str(message["role"]))
            self.broadcast_config()
        elif kind == "sounds.rescan":
            engine.bank.rescan()
            self.broadcast_config()
        elif kind == "gita.mode":
            gita.set_mode(str(message["mode"]))
        elif kind == "gita.style":
            gita.set_style(str(message["style"]))
            engine.save()
        elif kind == "gita.teleop":
            gita.teleop(number(message["linear"]), number(message["angular"]))
        elif kind == "gita.action":
            gita.action(str(message["action"]))
        elif kind == "gita.maxSpeed":
            gita.set_max_speed(number(message["speed"]))
            engine.save()
        elif kind == "gita.link":
            if message["kind"] != "sim" and engine.replaying:
                self.broadcast({"type": "notice", "text": REPLAY_SIM_ONLY})
            else:
                gita.connect(str(message["kind"]))
        elif kind == "gita.set":
            engine.set_gita(message)
            self.broadcast_config()
        elif kind == "gita.scan":
            settings = engine.settings
            domains = [int(d) for d in message.get("domains", [settings.gita_domain])]
            asyncio.create_task(self.in_worker("scan", _scan, domains, settings))
        elif isinstance(kind, str) and kind.startswith("drones."):
            self._handle_drones(kind, message)
        elif kind == "spells.drone":
            engine.spell_drone(message)
        elif kind == "spells.gita":
            engine.spell_gita(message)
        elif kind == "spells.connect":
            engine.spells_connect()
        elif kind == "spells.tutorial":
            engine.spell_tutorial(message)
        elif kind == "spells.log":
            # The Spells page's own state and events, into the flight recording.
            if engine.recorder is not None and engine.recorder.on and not engine.replaying:
                engine.recorder.spells(monotonic(), {k: v for k, v in message.items() if k != "type"})
        elif kind == "spells.record":
            self._record_round(bool(message["on"]))
        elif kind == "reachy.mode":
            reachy.set_mode(str(message["mode"]))
        elif kind == "reachy.pose":
            reachy.set_teleop(**{k: v for k, v in message.items() if k != "type"})
        elif kind == "reachy.center":
            reachy.center()
        elif kind == "reachy.wake":
            if message.get("ifAsleep"):
                reachy.wake_if_asleep()  # Start, on the Spells page.
            else:
                reachy.wake()
        elif kind == "reachy.sleep":
            reachy.sleep()
        elif kind == "reachy.daemon":
            if message.get("action") == "stop":
                reachy.stop_daemon()
            else:
                reachy.start_daemon(simulate=bool(message.get("simulate")))
        elif kind == "reachy.loadMoves":
            reachy.load_moves(str(message["dataset"]))
        elif kind == "reachy.play":
            reachy.play_move(str(message["dataset"]), str(message["move"]))
        else:
            log.warning("Ignoring unknown message %r", kind)


    def _record(self, on: bool) -> None:
        engine = self.engine
        recorder = engine.recorder
        if recorder is None:
            raise ValueError("recording is not available here")
        if on:
            if engine.replaying:
                self.broadcast({"type": "notice", "text": "End the replay first; a replay is not recorded again."})
                return
            recorder.start()
            recorder.config(monotonic(), engine.config()["settings"])
            self.broadcast({"type": "notice", "text": f"Recording to {recorder.path.name}"})
        elif recorder.on:
            name = recorder.path.name if recorder.path else ""
            asyncio.create_task(self._finish_recording(name))

    def _record_round(self, on: bool) -> None:
        """A Spells round is recorded from its start until its drone is down. A
        recording already going (by hand, or an earlier round) is left going,
        and one started by hand is never stopped from here."""
        recorder = self.engine.recorder
        if recorder is None or self.engine.replaying:
            return
        if on:
            if not recorder.on:
                self._record(True)
                self.round_recording = True
        elif self.round_recording:
            self.round_recording = False
            if recorder.on:
                self._record(False)

    async def _finish_recording(self, name: str) -> None:
        """Stopping waits for the file to be written out, off the loop."""
        recorder = self.engine.recorder
        await asyncio.get_running_loop().run_in_executor(None, recorder.stop)
        self.broadcast({"type": "notice", "text": f"Saved {name}. It is in Replays."})
        self._handle_replay("replay.list", {})

    def _handle_replay(self, kind: str, message: dict) -> None:
        engine = self.engine
        if kind in ("replay.list", "replay.rename", "replay.delete"):
            if kind == "replay.delete":
                file = str(message["file"])
                recorder = engine.recorder
                if recorder is not None and recorder.on and recorder.path and recorder.path.name == file:
                    raise ValueError("that session is being recorded; stop recording first")
                if isinstance(engine.source, ReplaySource) and engine.source.path.name == file:
                    engine.end_replay()
                    self.broadcast_config()
                delete(engine.log_dir, file)
                self.broadcast({"type": "notice", "text": f"Deleted {file}"})
            if kind == "replay.rename":
                rename(engine.log_dir, str(message["file"]), str(message.get("name", "")))
                if isinstance(engine.source, ReplaySource) and engine.source.path.name == message["file"]:
                    engine.source.name = load_names(engine.log_dir).get(engine.source.path.name, "")
            recorder = engine.recorder
            current = recorder.path.name if recorder is not None and recorder.on and recorder.path else None
            sessions = [s for s in list_sessions(engine.log_dir) if s["file"] != current]
            self.broadcast({"type": "replays", "sessions": sessions})
            return
        if kind == "replay.open":
            engine.start_replay(str(message["file"]))
            self.broadcast({"type": "notice", "text": "Replaying. Every robot is in simulation until you stop the replay."})
            return
        if kind == "replay.stop":
            engine.end_replay()
            self.broadcast_config()
            return
        source = engine.source
        if not isinstance(source, ReplaySource):
            raise ValueError("nothing is being replayed")
        if kind == "replay.play":
            source.set_playing(bool(message.get("playing", True)))
        elif kind == "replay.seek":
            source.seek(number(message["position"]))
        elif kind == "replay.speed":
            source.set_speed(number(message["speed"]))
        else:
            raise ValueError(f"unknown command {kind!r}")

    def _handle_drones(self, kind: str, message: dict) -> None:
        engine = self.engine
        drones = engine.drones
        index = message.get("index")
        index = None if index is None else int(index)
        if kind == "drones.link":
            if message["kind"] != "sim" and self.engine.replaying:
                self.broadcast({"type": "notice", "text": REPLAY_SIM_ONLY})
            else:
                drones.connect(str(message["kind"]))
        elif kind == "drones.count":
            drones.set_count(int(message["count"]))
            engine.save()
            self.broadcast_config()
        elif kind == "drones.mode":
            drones.set_mode(str(message["mode"]))
        elif kind == "drones.style":
            drones.set_style(str(message["style"]))
            engine.save()
        elif kind == "drones.heightRange":
            drones.set_height_range(number(message["low"]), number(message["high"]))
            engine.save()
            self.broadcast_config()
        elif kind == "drones.choreography":
            drones.set_choreography(str(message["name"]))
            engine.save()
        elif kind == "drones.autoFly":
            drones.set_auto_fly(bool(message["on"]))
            engine.save()
        elif kind == "drones.power":
            drones.set_power(number(message["power"]))
            engine.save()
        elif kind == "drones.teleop":
            for axis in ("roll", "pitch", "yaw", "throttle"):
                number(message.get(axis, 0.0))  # Rejects NaN and junk up front.
            engine.drone_teleop(message, monotonic())
        elif kind == "drones.takeoff":
            drones.takeoff(index)
        elif kind == "drones.land":
            drones.land(index)
        elif kind == "drones.kill":
            drones.kill()
        elif kind == "drones.identify":
            drones.identify(int(message["index"]))
        elif kind == "drones.body":
            drones.set_body(int(message["index"]), message.get("body"))  # Checks the ID itself.
            engine.save()
        else:
            log.warning("Ignoring unknown message %r", kind)


def _probe_relay(host: str) -> dict:
    from .mocap.relay import probe_relay

    info = probe_relay(host)
    if info is None:
        return {"ip": host, "reachable": False}
    return {"ip": host, "reachable": True, "name": "Relay", "natnet": info["natnet"]}


def _probe(ip: str) -> dict:
    info = probe_server(ip)
    if info is None:
        return {"ip": ip, "reachable": False}
    return {
        "ip": ip,
        "reachable": True,
        "name": info.app_name,
        "version": ".".join(map(str, info.app_version)),
        "natnet": ".".join(map(str, info.natnet_version)),
    }


def _scan(domains: list[int], settings: Settings) -> dict:
    peers = [p.strip() for p in settings.gita_peers.split(",") if p.strip()]
    found = []
    for domain in domains:
        topics = dds_scan.scan(domain, 2.5, settings.gita_interface or None, peers or None)
        found += [
            {"domain": domain, "name": t.name, "kind": t.kind, "type": t.type,
             "publishers": t.publishers, "subscribers": t.subscribers}
            for t in topics
        ]
    return {"topics": found, "domains": domains}


def create_app(
    settings: Settings | None = None,
    sounds_dir: Path = SOUNDS_DIR,
    dist: Path = FRONTEND_DIST,
    persist: bool = True,
    leaderboard_dir: Path | None = None,
) -> FastAPI:
    bank = SoundBank(sounds_dir)
    if leaderboard_dir is None:
        leaderboard_dir = LEADERBOARD_DIR if persist else Path(tempfile.mkdtemp(prefix="leaderboard-"))
    board = Leaderboard(leaderboard_dir)
    engine = Engine(settings or load_settings(), bank, persist=persist)
    if persist:
        # Ready to record; the Record button starts it. Tests (persist=False) have none.
        engine.recorder = Recorder(LOG_DIR)
    hub = Hub(engine)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine.start()
        task = asyncio.create_task(hub.run())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            engine.stop()
            if engine.recorder is not None:
                engine.recorder.stop()

    app = FastAPI(title="Robot Orchestra", lifespan=lifespan)
    app.state.engine = engine
    app.state.hub = hub

    @app.websocket("/ws")
    async def socket(websocket: WebSocket) -> None:
        if not origin_allowed(websocket.headers.get("origin")):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        client = Client(websocket)
        hub.clients.add(client)
        client.post({"type": "config", **engine.config()})
        sender = asyncio.create_task(client.send_loop())
        try:
            while True:
                text = await websocket.receive_text()
                try:
                    hub.handle(json.loads(text))
                except (KeyError, TypeError, ValueError) as exc:
                    # A malformed command should be reported, not end the session
                    # and with it the stop button.
                    client.post({"type": "notice", "text": f"Rejected command: {exc}"})
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(client)
            sender.cancel()
            if not hub.clients:
                engine.clients_gone()

    @app.post("/api/sounds/{section}")
    async def upload_sound(section: str, file: UploadFile, request: Request) -> dict:
        if not origin_allowed(request.headers.get("origin")):
            raise HTTPException(403, "Cross-site upload refused")
        if section not in SECTIONS:
            raise HTTPException(404, "Unknown section")
        name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "").name).strip(". ")
        if not name or Path(name).suffix.lower() not in AUDIO_SUFFIXES:
            raise HTTPException(415, "Not a supported audio file")
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is too large")
        folder = sounds_dir / section
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
        bank.rescan()
        hub.broadcast_config()
        return {"saved": name}

    # The Spells leaderboard: each timed round's points and Leviosa photo.
    @app.get("/api/leaderboard")
    async def leaderboard() -> dict:
        return {"entries": board.entries()}

    @app.post("/api/leaderboard")
    async def leaderboard_add(request: Request) -> dict:
        if not origin_allowed(request.headers.get("origin")):
            raise HTTPException(403, "Cross-site entry refused")
        try:
            body = await request.json()
            photo = body.get("photo")
            data = base64.b64decode(photo, validate=True) if photo else None
            return board.add(body.get("points"), body.get("hoops", 0), body.get("mana", 0),
                             body.get("players", 2), body.get("seconds", 0), data)
        except (ValueError, TypeError, AttributeError, binascii.Error) as exc:
            raise HTTPException(422, f"Not a leaderboard entry: {exc}") from exc

    @app.get("/api/leaderboard/{entry_id}/photo")
    async def leaderboard_photo(entry_id: str) -> FileResponse:
        try:
            path = board.photo_path(entry_id)
        except ValueError:
            raise HTTPException(404, "No such entry") from None
        if not path.exists():
            raise HTTPException(404, "No photo")
        return FileResponse(path, media_type="image/jpeg")

    @app.delete("/api/leaderboard/{entry_id}")
    async def leaderboard_delete(entry_id: str, request: Request) -> dict:
        if not origin_allowed(request.headers.get("origin")):
            raise HTTPException(403, "Cross-site delete refused")
        try:
            removed = board.delete(entry_id)
        except ValueError:
            removed = False
        if not removed:
            raise HTTPException(404, "No such entry")
        return {"removed": entry_id}

    @app.delete("/api/leaderboard")
    async def leaderboard_clear(request: Request) -> dict:
        if not origin_allowed(request.headers.get("origin")):
            raise HTTPException(403, "Cross-site clear refused")
        return {"cleared": board.clear()}

    app.mount("/sounds", StaticFiles(directory=sounds_dir), name="sounds")

    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        page = dist / "index.html"
        if not page.exists():
            raise HTTPException(503, "The dashboard is not built. Start it with ./run.sh")
        # Always asked afresh: a cached page names the last build's script, so a
        # rebuild would not show. The scripts' names carry their hash; they may cache.
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Robot Orchestra dashboard")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="127.0.0.1", port=arguments.port, log_level="warning")


if __name__ == "__main__":
    main()
