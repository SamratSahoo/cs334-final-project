#!/usr/bin/env python3
"""TACO capture bridge: run this ON THE LAPTOP that is on the mocap Wi-Fi and on the VPN.

The UI runs on the cluster, which reaches neither the Motive computer nor the phone. The laptop sees
all three: the Motive computer (through ``mocap_relay.py``, which runs there), the phone (same Wi-Fi)
and the UI (through the SSH tunnel over the VPN). This program sits in the middle:

  * it reads the relay's NatNet frames (TCP, the laptop opens the connection, as the relay expects),
    keeps the last seconds in memory and, during a take, writes every frame raw with its arrival time;
  * it serves the phone's camera page over HTTPS on the Wi-Fi (the phone's browser gives a page the
    camera only on HTTPS; the certificate is self-signed, so the phone asks once to accept it), tells
    the phone to start / stop, answers its clock pings and receives its video;
  * it answers the Collect page of the UI on http://127.0.0.1 (the page runs in this laptop's browser);
  * when a take is complete it uploads it to the UI (and keeps a local copy).

Every time in a take is on this program's clock (``time.monotonic``): the mocap arrival times and the
phone's clock pings. The UI turns them into one time line (``taco_capture/timing.py``).

Standard library only (Python 3.8+), one file, like ``mocap_relay.py``: download it from the UI
(Collect page, step 1) and run

    python3 bridge.py --relay <Motive PC address>          # --ui http://localhost:8080 by default

It needs ``openssl`` on the PATH once, to make its certificate (macOS and Linux have it).
"""

from __future__ import annotations

import argparse
import collections
import http.client
import http.server
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request

BRIDGE_VERSION = 3   # 2: the phone's live preview; 3: takes deleted in the UI are dropped (the Collect page asks for this or later)

RELAY_MAGIC = b"MCR1"
RELAY_PORT = 51510
MOCAP_MAGIC = b"TCMOCAP1"  # a take's mocap.bin: magic, NatNet version (4 bytes), then records
RECORD = struct.Struct("<dI")  # arrival time (bridge clock, s), payload length; then the payload

PREROLL_S = 2.0   # mocap kept from before the start command (the phone's first frame comes later)
TAIL_S = 1.0      # mocap kept after the stop command (the phone's last frame comes later)
PHONE_UPLOAD_TIMEOUT_S = 300.0
PHONE_FILES = ("video.mp4", "video.webm", "phone_log.json")
TAKE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")


def now() -> float:
    return time.monotonic()


# ───────────────────────────────────────────────────────────────────────── NatNet frames

class _Reader:
    __slots__ = ("data", "pos")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def skip(self, n: int) -> None:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated NatNet frame")
        self.pos += n

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ValueError("truncated NatNet frame")
        value = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return value

    def i32(self) -> int:
        return self.unpack("<i")[0]

    def count(self, limit: int = 100000) -> int:
        value = self.i32()
        if not 0 <= value <= limit:
            raise ValueError(f"implausible NatNet count {value}")
        return value

    def cstring(self) -> str:
        end = self.data.index(b"\0", self.pos)
        value = self.data[self.pos:end].decode("utf-8", "replace")
        self.pos = end + 1
        return value


RIGID_BODY_BYTES = 4 + 12 + 16 + 4 + 2   # id, position, orientation, mean error, params (NatNet >= 3)
MARKER_BYTES = 4 + 12 + 4 + 2 + 4        # id, position, size, params, residual


def parse_frame(payload: bytes, major: int, minor: int) -> dict:
    """Decode a NAT_FRAMEOFDATA payload (the bytes after the 4-byte message header), NatNet 3.x / 4.x.

    Returns ``number``, ``timestamp`` (s, Motive's clock), ``bodies``: a list of
    ``(id, x, y, z, qx, qy, qz, qw, mean_error, tracked)`` in Motive's frame (metres; ``tracked`` is bit 0
    of the body's params), ``labeled_markers`` (count), ``loose_markers``: ``(x, y, z)`` of the markers of
    no rigid body (Motive's streaming option "Unlabeled Markers") and, when present, the high-resolution
    ``mid_exposure`` / ``transmit`` ticks. The layout follows OptiTrack's NatNet SDK sample client
    (the marker parser of the cs334 project, ``orchestra/mocap/natnet.py``, which skips the bodies)."""
    if major < 3:
        raise ValueError("NatNet < 3.0 is not supported")
    r = _Reader(payload)
    sized = major > 4 or (major == 4 and minor > 0)  # from 4.1 each section carries its byte count

    def section_count() -> int:
        n = r.count()
        if sized:
            r.skip(4)
        return n

    number = r.i32()
    for _ in range(section_count()):          # marker sets
        r.cstring()
        r.skip(r.count() * 12)
    legacy = [r.unpack("<3f") for _ in range(section_count())]   # legacy "other" (unlabeled) markers
    bodies = []
    for _ in range(section_count()):          # rigid bodies
        rid, x, y, z, qx, qy, qz, qw, err, params = r.unpack("<i3f4ffh")
        bodies.append((rid, x, y, z, qx, qy, qz, qw, err, bool(params & 0x01)))
    for _ in range(section_count()):          # skeletons
        r.skip(4)
        r.skip(r.count() * RIGID_BODY_BYTES)
    if sized:                                 # assets (4.1+)
        for _ in range(section_count()):
            r.skip(4)
            r.skip(r.count() * RIGID_BODY_BYTES)
            r.skip(r.count() * MARKER_BYTES)
    labeled = section_count()                 # labeled markers (unlabeled ones too, with model id 0)
    markers = []
    for _ in range(labeled):
        mid, x, y, z, _size, _params, _residual = r.unpack("<i3ffhf")
        markers.append((mid & 0xFFFF, (mid >> 16) & 0xFFFF, x, y, z))
    for _ in range(2):                        # force plates, devices
        for _ in range(section_count()):
            r.skip(4)
            for _ in range(r.count()):
                r.skip(r.count() * 4)
    r.skip(8)                                 # timecode, timecode sub
    timestamp = r.unpack("<d")[0]
    # Markers that belong to no asset: the labeled list's model id 0, else the legacy list.
    loose = [(x, y, z) for _, model, x, y, z in markers if model == 0] or [tuple(p) for p in legacy]
    frame = {"number": number, "timestamp": timestamp, "bodies": bodies, "labeled_markers": labeled,
             "loose_markers": loose}
    try:
        mid, received, transmit = r.unpack("<QQQ")
        frame.update(mid_exposure=mid, data_received=received, transmit=transmit)
    except ValueError:
        pass
    return frame


def read_mocap_file(path: str):
    """``(natnet (major, minor, build, revision), [(arrival, payload), ...])`` of a take's mocap.bin."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != MOCAP_MAGIC:
        raise ValueError(f"{path}: not a capture mocap file")
    version = tuple(data[8:12])
    out, pos = [], 12
    while pos + RECORD.size <= len(data):
        arrival, n = RECORD.unpack_from(data, pos)
        pos += RECORD.size
        if pos + n > len(data):
            break  # a file cut while it was written: keep the complete records
        out.append((arrival, data[pos:pos + n]))
        pos += n
    return version, out


# ───────────────────────────────────────────────────────────────────────── relay client

def _recv_exactly(sock: socket.socket, n: int):
    chunks, got = [], 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            return None
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class RelayClient(threading.Thread):
    """Reconnecting TCP client of ``mocap_relay.py``: header ``MCR1`` + NatNet version, then frames
    ``[>i length][payload]`` (length 0 = keepalive)."""

    def __init__(self, host: str, port: int, on_payload) -> None:
        super().__init__(name="relay", daemon=True)
        self.host, self.port, self.on_payload = host, port, on_payload
        self.version = None
        self.connected = False
        self.last_error = None
        self.frames = 0

    def run(self) -> None:
        while True:
            try:
                self._session()
            except OSError as e:
                self.last_error = f"relay {self.host}:{self.port}: {e}"
            self.connected = False
            time.sleep(2.0)

    def _session(self) -> None:
        with socket.create_connection((self.host, self.port), timeout=5.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(10.0)
            header = _recv_exactly(sock, 8)
            if header is None or header[:4] != RELAY_MAGIC:
                self.last_error = "not a mocap relay (bad header)"
                return
            self.version = tuple(header[4:8])
            self.connected = True
            self.last_error = None
            while True:
                head = _recv_exactly(sock, 4)
                if head is None:
                    self.last_error = "relay closed the connection"
                    return
                (length,) = struct.unpack(">i", head)
                if length == 0:
                    continue
                if not 0 < length <= 1 << 20:
                    self.last_error = "relay stream out of sync"
                    return
                payload = _recv_exactly(sock, length)
                if payload is None:
                    return
                arrival = now()
                self.frames += 1
                self.on_payload(arrival, payload)


# ───────────────────────────────────────────────────────────────────────── takes

class TakeGone(Exception):
    """The UI no longer has the take (deleted on the Collect page)."""


class Take:
    def __init__(self, root: str, take_id: str, kind: str, version, ui: str) -> None:
        self.id, self.kind, self.ui = take_id, kind, ui
        self.dir = os.path.join(root, take_id)
        os.makedirs(self.dir, exist_ok=True)
        self.version = version or (0, 0, 0, 0)
        self.mocap = open(os.path.join(self.dir, "mocap.bin"), "wb")
        self.mocap.write(MOCAP_MAGIC + bytes(self.version))
        self.frames = 0
        self.state = "recording"   # recording -> tail -> waiting_phone -> queued -> uploading -> uploaded | failed
        self.events = []
        self.phone_files = set()
        self.phone_done = threading.Event()
        self.started = now()
        self.stop_at = None
        self.error = None
        self.upload = {"bytes": 0, "total": 0, "file": None}

    def event(self, what: str, **info) -> None:
        self.events.append({"t": now(), "event": what, **info})

    def write(self, arrival: float, payload: bytes) -> None:
        if self.mocap is None:
            return
        self.mocap.write(RECORD.pack(arrival, len(payload)))
        self.mocap.write(payload)
        self.frames += 1

    def close_mocap(self) -> None:
        if self.mocap is not None:
            self.mocap.close()
            self.mocap = None


class Bridge:
    def __init__(self, args) -> None:
        self.args = args
        self.lock = threading.RLock()
        self.ring = collections.deque()
        self.take: Take | None = None          # the take being recorded (or in its tail)
        self.pending: dict[str, Take] = {}     # takes waiting for the phone's files
        self.finished: dict[str, Take] = {}
        self.bodies: dict[int, dict] = {}
        self._last_parse = 0.0
        self.parse_errors = 0          # frames the live view could not decode (a NatNet layout mismatch)
        self.loose_markers: list = []  # markers of no rigid body in the latest frame
        self.parse_error = None
        self.relay = RelayClient(args.relay, args.relay_port, self.on_payload) if args.relay else None
        self.started_wall = time.time()
        self.started_mono = now()
        self.clock_pings = 0
        # The phone: commands it polls for, what it last told us.
        self.commands: list[dict] = []
        self.command_cv = threading.Condition()
        self.phone = {"last_seen": None, "state": None, "info": {}}
        self.phone_page_cache: dict[str, bytes] = {}
        # The phone's live preview (small JPEGs it posts a few times a second) for the Collect page.
        self.preview = {"jpeg": None, "t": None, "seq": 0}
        self.preview_cv = threading.Condition()
        self.upload_queue: collections.deque = collections.deque()
        self.upload_cv = threading.Condition()
        os.makedirs(args.out, exist_ok=True)

    # ── mocap ──
    def on_payload(self, arrival: float, payload: bytes) -> None:
        with self.lock:
            self.ring.append((arrival, payload))
            while self.ring and arrival - self.ring[0][0] > PREROLL_S:
                self.ring.popleft()
            take = self.take
            if take is not None and take.state in ("recording", "tail"):
                take.write(arrival, payload)
                if take.state == "tail" and arrival >= take.stop_at:
                    take.close_mocap()
                    take.state = "waiting_phone"
                    take.event("mocap_closed", frames=take.frames)
                    self.take = None
                    threading.Thread(target=self._finish, args=(take,), daemon=True).start()
        if arrival - self._last_parse >= 1.0 / 30.0:
            self._last_parse = arrival
            self._update_bodies(arrival, payload)

    def _update_bodies(self, arrival: float, payload: bytes) -> None:
        version = self.relay.version if self.relay else None
        if not version:
            return
        try:
            frame = parse_frame(payload, version[0], version[1])
        except (ValueError, struct.error, IndexError) as e:
            self.parse_errors += 1
            self.parse_error = f"NatNet {'.'.join(map(str, version))}: {e}"
            return
        with self.lock:
            self.loose_markers = [list(p) for p in frame["loose_markers"]]
            for rid, x, y, z, qx, qy, qz, qw, err, tracked in frame["bodies"]:
                b = self.bodies.setdefault(rid, {"id": rid, "trail": collections.deque()})
                b.update(pos=[x, y, z], quat=[qx, qy, qz, qw], tracked=tracked, error=err, seen=arrival)
                if tracked:
                    b["trail"].append((arrival, x, y, z))
                while b["trail"] and arrival - b["trail"][0][0] > 2.0:
                    b["trail"].popleft()

    def body_status(self) -> list[dict]:
        t = now()
        out = []
        with self.lock:
            for b in sorted(self.bodies.values(), key=lambda b: b["id"]):
                trail = list(b["trail"])
                motion = 0.0
                if len(trail) > 1:
                    xs = [p[1:] for p in trail]
                    motion = max(sum((a - c) ** 2 for a, c in zip(p, xs[0])) ** 0.5 for p in xs)
                out.append({"id": b["id"], "tracked": b.get("tracked", False) and t - b["seen"] < 0.5,
                            "pos": b.get("pos"), "quat": b.get("quat"), "error": b.get("error"),
                            "motion_2s": motion, "age": t - b["seen"]})
        return out

    # ── takes ──
    def start_take(self, take_id: str, kind: str, ui: str | None) -> dict:
        if not TAKE_ID.match(take_id or ""):
            raise ValueError(f"bad take id {take_id!r}")
        with self.lock:
            if self.take is not None and self.take.state in ("recording", "tail"):
                raise RuntimeError(f"take {self.take.id} is still recording")
            if self.relay is None or not self.relay.connected:
                raise RuntimeError("no mocap: the relay is not connected")
            if self.phone_connected() and self.phone.get("state") in ("recording", "stopping", "uploading"):
                raise RuntimeError("the phone is still busy with the last take (uploading): wait a moment")
            take = Take(self.args.out, take_id, kind, self.relay.version, ui or self.args.ui)
            for arrival, payload in self.ring:
                take.write(arrival, payload)
            take.event("start", preroll_frames=take.frames)
            self.take = take
            self.pending[take_id] = take
        self.send_phone({"cmd": "start", "take_id": take_id, "kind": kind})
        return {"ok": True, "take_id": take_id, "phone_connected": self.phone_connected()}

    def stop_take(self, take_id: str | None) -> dict:
        with self.lock:
            take = self.take
            if take is None or take.state != "recording" or (take_id and take.id != take_id):
                raise RuntimeError("no take is recording")
            take.event("stop")
            take.stop_at = now() + TAIL_S
            take.state = "tail"
        self.send_phone({"cmd": "stop", "take_id": take.id})
        # Without mocap frames the tail never ends on its own.
        threading.Timer(TAIL_S + 2.0, self._force_tail_end, args=(take,)).start()
        return {"ok": True}

    def _force_tail_end(self, take: Take) -> None:
        with self.lock:
            if take.state != "tail":
                return
            take.close_mocap()
            take.state = "waiting_phone"
            take.event("mocap_closed", frames=take.frames, forced=True)
            if self.take is take:
                self.take = None
        threading.Thread(target=self._finish, args=(take,), daemon=True).start()

    def cancel_take(self, take_id: str | None) -> dict:
        with self.lock:
            take = self.take if self.take is not None and (not take_id or self.take.id == take_id) else self.pending.get(take_id or "")
            if take is None:
                raise RuntimeError("no take to cancel")
            take.close_mocap()
            take.state = "cancelled"
            self.take = None
            self.pending.pop(take.id, None)
        self.send_phone({"cmd": "cancel", "take_id": take.id})
        shutil.rmtree(take.dir, ignore_errors=True)
        return {"ok": True}

    def _finish(self, take: Take) -> None:
        """After the mocap tail: wait for the phone's files, write the bridge log, queue the upload."""
        recorded = any(e["event"] == "phone_state" and e.get("state") == "recording" for e in take.events)
        got = take.phone_done.wait(PHONE_UPLOAD_TIMEOUT_S if recorded else 5.0)
        if not got:
            take.event("phone_timeout", files=sorted(take.phone_files))
        log = {
            "bridge_version": BRIDGE_VERSION, "take_id": take.id, "kind": take.kind,
            "clock": "time.monotonic of the bridge (s)", "bridge_started_wall": self.started_wall,
            "bridge_started_mono": self.started_mono, "natnet": list(take.version),
            "relay": {"host": self.args.relay, "port": self.args.relay_port},
            "mocap_frames": take.frames, "events": take.events, "phone_files": sorted(take.phone_files),
            "phone_info": self.phone.get("info"),
        }
        with open(os.path.join(take.dir, "bridge_log.json"), "w") as f:
            json.dump(log, f, indent=1)
        with open(os.path.join(take.dir, "upload.json"), "w") as f:
            json.dump({"ui": take.ui, "state": "queued", "kind": take.kind}, f)
        with self.lock:
            take.state = "queued"
            self.finished[take.id] = take
            self.pending.pop(take.id, None)
            if self.take is take:
                self.take = None
        with self.upload_cv:
            self.upload_queue.append(take)
            self.upload_cv.notify_all()

    def phone_file(self, take_id: str, name: str, length: int, stream) -> None:
        if name not in PHONE_FILES:
            raise ValueError(f"unexpected file {name!r}")
        with self.lock:
            take = self.pending.get(take_id)
        if take is None:
            raise RuntimeError(f"take {take_id} is not waiting for files")
        path = os.path.join(take.dir, name)
        remaining = length
        with open(path + ".part", "wb") as f:
            while remaining > 0:
                chunk = stream.read(min(1 << 20, remaining))
                if not chunk:
                    raise IOError("upload cut short")
                f.write(chunk)
                remaining -= len(chunk)
        os.replace(path + ".part", path)
        take.phone_files.add(name)
        take.event("phone_file", file=name, bytes=length)
        if name == "phone_log.json":
            take.phone_done.set()  # the phone sends its log last

    # ── uploads to the UI ──
    def uploader(self) -> None:
        for name in sorted(os.listdir(self.args.out)):   # takes a previous run did not finish uploading
            state_path = os.path.join(self.args.out, name, "upload.json")
            try:
                with open(state_path) as f:
                    state = json.load(f)
            except (OSError, ValueError):
                continue
            if state.get("state") != "uploaded":
                take = Take.__new__(Take)
                take.id, take.dir, take.ui, take.state, take.error = name, os.path.join(self.args.out, name), state.get("ui") or self.args.ui, "queued", None
                take.upload = {"bytes": 0, "total": 0, "file": None}
                take.kind = state.get("kind", "take")
                self.finished[name] = take
                self.upload_queue.append(take)
        while True:
            with self.upload_cv:
                while not self.upload_queue:
                    self.upload_cv.wait()
                take = self.upload_queue[0]
            delay = 5.0
            while True:
                try:
                    self._upload(take)
                    break
                except TakeGone as e:   # deleted in the UI: nothing to upload it to
                    take.state, take.error = "dropped", str(e)
                    with open(os.path.join(take.dir, "upload.json"), "w") as f:
                        json.dump({"ui": take.ui, "state": "dropped", "kind": take.kind, "reason": str(e)}, f)
                    break
                except Exception as e:  # noqa: BLE001 -- keep retrying; the dashboard shows the error
                    take.state, take.error = "retrying", f"{type(e).__name__}: {e}"
                    time.sleep(delay)
                    delay = min(delay * 2, 60.0)
            with self.upload_cv:
                self.upload_queue.popleft()

    def _upload(self, take: Take) -> None:
        take.state = "uploading"
        names = [n for n in ("mocap.bin", "bridge_log.json", "phone_log.json", "video.mp4", "video.webm")
                 if os.path.exists(os.path.join(take.dir, n))]
        take.upload = {"bytes": 0, "total": sum(os.path.getsize(os.path.join(take.dir, n)) for n in names), "file": None}
        base = urllib.parse.urlsplit(take.ui)
        for name in names:
            path = os.path.join(take.dir, name)
            take.upload["file"] = name
            size = os.path.getsize(path)
            conn = _connection(base, timeout=120)
            try:
                conn.putrequest("PUT", f"{base.path.rstrip('/')}/api/collect/takes/{take.id}/files/{name}")
                conn.putheader("Content-Length", str(size))
                conn.putheader("Content-Type", "application/octet-stream")
                conn.endheaders()
                with open(path, "rb") as f:
                    while True:
                        chunk = f.read(1 << 20)
                        if not chunk:
                            break
                        conn.send(chunk)
                        take.upload["bytes"] += len(chunk)
                resp = conn.getresponse()
                body = resp.read()
                if resp.status == 404:
                    raise TakeGone(f"the UI has no take {take.id} (deleted there); the local copy stays in {take.dir}")
                if resp.status != 200:
                    raise IOError(f"UI answered {resp.status} for {name}: {body[:300]!r}")
            finally:
                conn.close()
        conn = _connection(base, timeout=60)
        try:
            conn.request("POST", f"{base.path.rstrip('/')}/api/collect/takes/{take.id}/complete",
                         body=json.dumps({"files": names}), headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise IOError(f"UI answered {resp.status} to complete: {body[:300]!r}")
        finally:
            conn.close()
        take.state, take.error = "uploaded", None
        with open(os.path.join(take.dir, "upload.json"), "w") as f:
            json.dump({"ui": take.ui, "state": "uploaded", "kind": take.kind, "at": time.time()}, f)

    # ── phone ──
    def send_phone(self, command: dict) -> None:
        with self.command_cv:
            command = {**command, "seq": len(self.commands) + 1}
            self.commands.append(command)
            self.command_cv.notify_all()

    def wait_command(self, after: int, timeout: float = 20.0):
        deadline = now() + timeout
        with self.command_cv:
            while len(self.commands) <= after:
                left = deadline - now()
                if left <= 0:
                    return None
                self.command_cv.wait(left)
            return self.commands[after]

    def put_preview(self, jpeg: bytes) -> None:
        with self.preview_cv:
            self.preview.update(jpeg=jpeg, t=now(), seq=self.preview["seq"] + 1)
            self.preview_cv.notify_all()

    def wait_preview(self, after: int, timeout: float = 5.0):
        """``(seq, jpeg)`` of the first preview newer than ``after``, or None after ``timeout``."""
        deadline = now() + timeout
        with self.preview_cv:
            while self.preview["seq"] <= after:
                left = deadline - now()
                if left <= 0:
                    return None
                self.preview_cv.wait(left)
            return self.preview["seq"], self.preview["jpeg"]

    def phone_status(self, body: dict) -> None:
        state = body.get("state")
        with self.lock:
            changed = state != self.phone.get("state")
            self.phone.update(last_seen=now(), state=state, info=body.get("info") or {})
            take = self.pending.get(body.get("take_id") or "")
            if take is not None and changed:
                take.event("phone_state", state=state)

    def phone_connected(self) -> bool:
        seen = self.phone.get("last_seen")
        return seen is not None and now() - seen < 5.0

    def status(self) -> dict:
        with self.lock:
            take = self.take or next(iter(self.pending.values()), None)
            current = None if take is None else {
                "id": take.id, "kind": take.kind, "state": take.state, "frames": take.frames,
                "elapsed": now() - take.started, "phone_files": sorted(take.phone_files)}
            finished = [{"id": t.id, "kind": t.kind, "state": t.state, "error": t.error, "upload": t.upload}
                        for t in list(self.finished.values())[-20:]]
        relay = self.relay
        return {
            "bridge_version": BRIDGE_VERSION, "t": now(),
            "relay": None if relay is None else {
                "host": relay.host, "port": relay.port, "connected": relay.connected,
                "natnet": ".".join(map(str, relay.version)) if relay.version else None,
                "frames": relay.frames, "error": relay.last_error,
                "fps": _ring_fps(self.ring), "parse_errors": self.parse_errors, "parse_error": self.parse_error},
            "bodies": self.body_status(),
            "loose_markers": self.loose_markers,
            "phone": {"connected": self.phone_connected(), "state": self.phone.get("state"),
                      "info": self.phone.get("info"), "url": self.args.phone_url,
                      "seen_ago": None if self.phone["last_seen"] is None else now() - self.phone["last_seen"],
                      "preview_ago": None if self.preview["t"] is None else now() - self.preview["t"]},
            "take": current, "finished": finished, "ui": self.args.ui, "out": self.args.out,
        }

    def ui_file(self, path: str) -> bytes:
        with urllib.request.urlopen(f"{self.args.ui.rstrip('/')}/{path}", timeout=20) as resp:
            return resp.read()

    def phone_page(self, name: str) -> bytes:
        """The phone's page comes from the UI (``vis/ui/static/collect/``), so it changes with the repo."""
        url = f"{self.args.ui.rstrip('/')}/static/collect/{name}"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                data = resp.read()
            self.phone_page_cache[name] = data
        except OSError:
            data = self.phone_page_cache.get(name)
            if data is None:
                raise
        return data


def _ring_fps(ring) -> float | None:
    try:
        items = list(ring)
    except RuntimeError:
        return None
    if len(items) < 2:
        return None
    span = items[-1][0] - items[0][0]
    return (len(items) - 1) / span if span > 0 else None


def _connection(base, timeout: float):
    port = base.port or (443 if base.scheme == "https" else 80)
    if base.scheme == "https":
        return http.client.HTTPSConnection(base.hostname, port, timeout=timeout)
    return http.client.HTTPConnection(base.hostname, port, timeout=timeout)


# ───────────────────────────────────────────────────────────────────────── HTTP servers

class _Handler(http.server.BaseHTTPRequestHandler):
    bridge: Bridge = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet: the phone pings several times a second
        if self.bridge.args.verbose:
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._extra_headers()
        self.end_headers()
        self.wfile.write(body)

    def _extra_headers(self) -> None:
        pass

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode())

    def _body_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n) or b"{}")

    def _query(self) -> dict:
        return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(self.path).query))

    def _route(self) -> str:
        return urllib.parse.urlsplit(self.path).path

    def _guard(self, fn) -> None:
        try:
            fn()
        except (ValueError, RuntimeError) as e:
            self._json(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


class DashboardHandler(_Handler):
    """``http://127.0.0.1:<port>``: the Collect page (served by the UI, running in this laptop's browser)."""

    def _extra_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin") or "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Vary", "Origin")

    def do_OPTIONS(self):
        self._send(204, b"")

    def do_GET(self):
        route = self._route()
        if route == "/preview.mjpg":
            return self._stream_preview()
        if route == "/preview.jpg":
            jpeg = self.bridge.preview["jpeg"]
            return self._send(200, jpeg, "image/jpeg") if jpeg else self._json(404, {"error": "no preview yet"})
        self._guard(lambda: self._json(200, self.bridge.status()) if route in ("/", "/status")
                    else self._json(404, {"error": "not found"}))

    def _stream_preview(self) -> None:
        """The phone's preview as MJPEG (an <img> shows it live) until the page closes it."""
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._extra_headers()
        self.end_headers()
        seq = 0
        try:
            while True:
                got = self.bridge.wait_preview(seq, timeout=5.0)
                if got is None:
                    continue
                seq, jpeg = got
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                                 + b"\r\n\r\n" + jpeg + b"\r\n")
                self.wfile.flush()
        except (ConnectionError, OSError):
            return

    def do_POST(self):
        def run():
            route, body = self._route(), self._body_json()
            if route == "/take/start":
                self._json(200, self.bridge.start_take(body.get("take_id"), body.get("kind", "take"), body.get("ui")))
            elif route == "/take/stop":
                self._json(200, self.bridge.stop_take(body.get("take_id")))
            elif route == "/take/cancel":
                self._json(200, self.bridge.cancel_take(body.get("take_id")))
            else:
                self._json(404, {"error": "not found"})
        self._guard(run)


class PhoneHandler(_Handler):
    """``https://<laptop>:<phone port>``: the phone's camera page and its API."""

    def do_GET(self):
        def run():
            route = self._route()
            if route in ("/", "/index.html"):
                self._send(200, self.bridge.phone_page("phone.html"), "text/html; charset=utf-8")
            elif route == "/phone.js":
                self._send(200, self.bridge.phone_page("phone.js"), "text/javascript; charset=utf-8")
            elif route == "/board":   # the calibration board on a tablet / second phone, instead of on paper
                self._send(200, self.bridge.phone_page("board.html"), "text/html; charset=utf-8")
            elif route == "/board.png":
                self._send(200, self.bridge.ui_file("api/collect/board_screen.png"), "image/png")
            elif route == "/clock":
                self.bridge.clock_pings += 1
                self._json(200, {"t": now()})
            elif route == "/poll":
                after = int(self._query().get("after", 0))
                self.bridge.phone["last_seen"] = now()
                # after < 0: the page just loaded; it skips the commands sent before it was there.
                command = None if after < 0 else self.bridge.wait_command(after)
                self.bridge.phone["last_seen"] = now()
                self._json(200, {"command": command, "latest": len(self.bridge.commands)})
            else:
                self._json(404, {"error": "not found"})
        self._guard(run)

    def do_POST(self):
        def run():
            route, q = self._route(), self._query()
            if route == "/status":
                body = self._body_json()
                self.bridge.phone_status(body)
                self._json(200, {"ok": True, "t": now()})
            elif route == "/preview":
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 4 << 20:
                    raise ValueError("bad preview size")
                self.bridge.put_preview(self.rfile.read(n))
                self._json(200, {"ok": True})
            elif route == "/upload":
                n = int(self.headers.get("Content-Length") or 0)
                self.bridge.phone_file(q.get("take", ""), q.get("name", ""), n, self.rfile)
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": "not found"})
        self._guard(run)


def make_certificate(cert_dir: str) -> tuple[str, str]:
    cert, key = os.path.join(cert_dir, "cert.pem"), os.path.join(cert_dir, "key.pem")
    if os.path.exists(cert) and os.path.exists(key):
        return cert, key
    os.makedirs(cert_dir, exist_ok=True)
    if shutil.which("openssl") is None:
        sys.exit("openssl is not on the PATH: install it (or copy cert.pem / key.pem into " + cert_dir + ")")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert,
                    "-days", "825", "-subj", "/CN=taco-capture-bridge"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return cert, key


def local_ip_for(host: str) -> str:
    """The address of this laptop on the network that routes to ``host`` (the Wi-Fi), sending nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((host, 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def serve(server_cls, handler, address, ssl_context=None):
    server = server_cls(address, handler)
    if ssl_context is not None:
        server.socket = ssl_context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True, name=f"http-{address[1]}").start()
    return server


class _QuietServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # a phone that drops a connection is not news
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, ssl.SSLError, TimeoutError, OSError)):
            return
        super().handle_error(request, client_address)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="TACO capture bridge (laptop): mocap relay + phone + UI")
    p.add_argument("--relay", required=True, help="address of the Motive computer running mocap_relay.py")
    p.add_argument("--relay-port", type=int, default=RELAY_PORT)
    p.add_argument("--ui", default="http://localhost:8080", help="the UI, as this laptop reaches it (SSH tunnel)")
    p.add_argument("--port", type=int, default=8765, help="the Collect page's API (127.0.0.1 only)")
    p.add_argument("--phone-port", type=int, default=8443, help="the phone's HTTPS page (all interfaces)")
    p.add_argument("--phone-host", default=None, help="the address the phone uses (default: this laptop's Wi-Fi address)")
    p.add_argument("--out", default=os.path.expanduser("~/taco_capture_takes"), help="local copy of every take")
    p.add_argument("--cert-dir", default=os.path.expanduser("~/.taco_capture"))
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    host = args.phone_host or local_ip_for(args.relay)
    args.phone_url = f"https://{host}:{args.phone_port}/"

    bridge = Bridge(args)
    _Handler.bridge = bridge
    cert, key = make_certificate(args.cert_dir)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    serve(_QuietServer, PhoneHandler, ("0.0.0.0", args.phone_port), ctx)
    serve(_QuietServer, DashboardHandler, ("127.0.0.1", args.port))
    bridge.relay.start()
    threading.Thread(target=bridge.uploader, daemon=True, name="uploader").start()

    print(f"TACO capture bridge v{BRIDGE_VERSION}")
    print(f"  mocap relay   {args.relay}:{args.relay_port}")
    print(f"  phone         open {args.phone_url} on the phone (accept the certificate warning once)")
    print(f"  Collect page  talks to http://127.0.0.1:{args.port}")
    print(f"  UI            {args.ui} (takes are uploaded there; local copies in {args.out})")
    last = None
    try:
        while True:
            time.sleep(2.0)
            st = bridge.status()
            r, ph, tk = st["relay"], st["phone"], st["take"]
            fps = "" if r["fps"] is None else " %.0f fps" % r["fps"]
            tracked = [b["id"] for b in st["bodies"] if b["tracked"]]
            take = "-" if tk is None else "%s %s" % (tk["id"], tk["state"])
            line = "relay %s%s  bodies %s  phone %s  take %s" % (
                "ok" if r["connected"] else "DOWN", fps, tracked, "ok" if ph["connected"] else "-", take)
            if r["error"] and not r["connected"]:
                line += f"  ({r['error']})"
            if line != last:
                print("  " + line, flush=True)
                last = line
    except KeyboardInterrupt:
        print("\nbridge stopped")


if __name__ == "__main__":
    main()
