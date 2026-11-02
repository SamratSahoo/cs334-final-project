"""The local web server: dashboard page, live socket, and sound uploads.

It binds to localhost and checks each request's Origin. This server can move a
robot, and without the Origin check any website open in the same browser could
connect to a localhost socket and send it commands.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import re
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import netinfo
from .conductor.sounds import AUDIO_SUFFIXES, SECTIONS, SoundBank
from .config import DEFAULT_PORT, FRONTEND_DIST, SOUNDS_DIR, Settings, load_settings
from .engine import TICK_SECONDS, Engine, monotonic
from .mocap.natnet import probe_server
from .robots import dds as dds_scan

log = logging.getLogger(__name__)

SEND_EVERY_TICKS = 2  # 50 Hz.
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


def origin_allowed(origin: str | None) -> bool:
    """Same-machine pages only. Non-browser clients send no Origin at all."""
    if origin is None:
        return True
    return urlparse(origin).hostname in LOCAL_HOSTS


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
                await self.socket.send_text(json.dumps(message))
            if self.state is not None:
                state, notes, beats = self.state, self.notes, self.beats
                self.state, self.notes, self.beats = None, [], []
                await self.socket.send_text(
                    json.dumps({"type": "tick", "state": state, "notes": notes, "beats": beats})
                )


class Hub:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.clients: set[Client] = set()
        self._ticks = 0

    def broadcast(self, message: dict) -> None:
        for client in self.clients:
            client.post(message)

    def broadcast_config(self) -> None:
        self.broadcast({"type": "config", **self.engine.config()})

    async def run(self) -> None:
        engine = self.engine
        deadline = monotonic()
        while True:
            now = monotonic()
            try:
                engine.tick(now)
                self._ticks += 1
                if self._ticks % SEND_EVERY_TICKS == 0 and self.clients:
                    state = engine.snapshot(now)
                    notes, beats = engine.take_events()
                    for client in self.clients:
                        client.offer(state, notes, beats)
                elif not self.clients:
                    engine.take_events()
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
        gita = engine.gita
        reachy = engine.reachy

        if kind == "estop":
            engine.emergency_stop()
        elif kind == "estop.clear":
            engine.clear_stop()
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
            gita.connect(str(message["kind"]))
        elif kind == "gita.set":
            engine.set_gita(message)
            self.broadcast_config()
        elif kind == "gita.scan":
            settings = engine.settings
            domains = [int(d) for d in message.get("domains", [settings.gita_domain])]
            asyncio.create_task(self.in_worker("scan", _scan, domains, settings))
        elif kind == "reachy.mode":
            reachy.set_mode(str(message["mode"]))
        elif kind == "reachy.pose":
            reachy.set_teleop(**{k: v for k, v in message.items() if k != "type"})
        elif kind == "reachy.center":
            reachy.center()
        elif kind == "reachy.wake":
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
) -> FastAPI:
    bank = SoundBank(sounds_dir)
    engine = Engine(settings or load_settings(), bank, persist=persist)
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

    app.mount("/sounds", StaticFiles(directory=sounds_dir), name="sounds")

    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        page = dist / "index.html"
        if not page.exists():
            raise HTTPException(503, "The dashboard is not built. Start it with ./run.sh")
        return FileResponse(page)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Robot Orchestra dashboard")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="127.0.0.1", port=arguments.port, log_level="warning")


if __name__ == "__main__":
    main()
