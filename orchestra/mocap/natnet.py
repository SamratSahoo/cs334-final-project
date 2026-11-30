"""Minimal NatNet client for receiving marker data from OptiTrack Motive.

Why not vendor OptiTrack's sample ``NatNetClient.py``: it builds a full object
model per frame, which is slow at 240 Hz, and it prints. We only need the marker
cloud, so this decodes just that and walks past everything else. The wire layout
follows OptiTrack's Apache-2.0 sample client (NatNet 3.x and 4.x).

Why markers, not rigid bodies: a two-marker wand cannot be a rigid body, because
Motive needs at least three markers to define one. That also rules out VRPN,
which only carries rigid bodies. In Motive's streaming settings, *Labeled
Markers* and *Unlabeled Markers* must both be on.

Rigid bodies are read too (their Streaming ID, pose and whether Motive is
tracking them): the Spells page's wands are rigid bodies. Their names travel in
a separate model-definition packet the relay does not forward, so they are
known by ID.
"""

from __future__ import annotations

import logging
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)

NAT_CONNECT = 0
NAT_SERVERINFO = 1
NAT_FRAMEOFDATA = 7
NAT_KEEPALIVE = 10

COMMAND_PORT = 1510
DATA_PORT = 1511
MULTICAST_GROUP = "239.255.42.99"

_I32 = struct.Struct("<i")
_VEC3 = struct.Struct("<fff")
_F32 = struct.Struct("<f")
_F64 = struct.Struct("<d")


@dataclass(slots=True)
class Marker:
    id: int
    x: float
    y: float
    z: float
    size: float = 0.0
    labeled: bool = False


@dataclass(slots=True)
class RigidBody:
    id: int  # Motive's Streaming ID.
    x: float
    y: float
    z: float
    qx: float = 0.0
    qy: float = 0.0
    qz: float = 0.0
    qw: float = 1.0
    error: float = 0.0  # Mean marker error, metres.
    tracked: bool = True


@dataclass(slots=True)
class MocapFrame:
    number: int
    markers: list[Marker]
    rigid_body_count: int = 0
    rigid_bodies: list[RigidBody] = field(default_factory=list)
    motive_timestamp: float | None = None
    received_at: float = field(default_factory=time.monotonic)


@dataclass(slots=True)
class ServerInfo:
    app_name: str
    app_version: tuple[int, int, int, int]
    natnet_version: tuple[int, int, int, int]


def encode_connect(version: tuple[int, int, int, int] = (4, 1, 0, 0)) -> bytes:
    """Build the NAT_CONNECT "Ping" packet that asks Motive to identify itself."""
    body = bytearray(270)
    body[:4] = b"Ping"
    body[265:269] = bytes(version)
    return struct.pack("<hh", NAT_CONNECT, len(body) + 1) + bytes(body) + b"\0"


def encode_keepalive() -> bytes:
    return struct.pack("<hh", NAT_KEEPALIVE, 0) + b"\0"


def parse_server_info(payload: bytes) -> ServerInfo:
    name = payload[:256].partition(b"\0")[0].decode("utf-8", "replace")
    app = tuple(payload[256:260])
    natnet = tuple(payload[260:264])
    return ServerInfo(name, app, natnet)  # type: ignore[arg-type]


class _Reader:
    """Bounds-checked cursor. A short packet raises rather than yielding junk."""

    __slots__ = ("data", "pos")

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def skip(self, n: int) -> None:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated NatNet frame")
        self.pos += n

    def i32(self) -> int:
        value = _I32.unpack_from(self.data, self.pos)[0]
        self.pos += 4
        return value

    def vec3(self) -> tuple[float, float, float]:
        value = _VEC3.unpack_from(self.data, self.pos)
        self.pos += 12
        return value

    def f32(self) -> float:
        value = _F32.unpack_from(self.data, self.pos)[0]
        self.pos += 4
        return value

    def f64(self) -> float:
        value = _F64.unpack_from(self.data, self.pos)[0]
        self.pos += 8
        return value

    def cstring(self) -> str:
        end = self.data.index(b"\0", self.pos)
        value = self.data[self.pos : end].decode("utf-8", "replace")
        self.pos = end + 1
        return value

    def count(self, limit: int = 100_000) -> int:
        value = self.i32()
        if not 0 <= value <= limit:
            raise ValueError(f"implausible NatNet count {value}")
        return value


def _skip_rigid_body(r: _Reader, major: int) -> None:
    r.skip(4 + 12 + 16)  # id, position, orientation
    if major < 3:
        raise ValueError("NatNet < 3.0 is not supported")
    r.skip(4 + 2)  # mean error, tracking-valid param


def _rigid_body(r: _Reader, major: int) -> RigidBody:
    if major < 3:
        raise ValueError("NatNet < 3.0 is not supported")
    body_id = r.i32()
    x, y, z = r.vec3()
    qx, qy, qz = r.vec3()
    qw = r.f32()
    error = r.f32()
    params = struct.unpack_from("<h", r.data, r.pos)[0]
    r.skip(2)
    return RigidBody(body_id, x, y, z, qx, qy, qz, qw, error, tracked=bool(params & 0x01))


def parse_frame(payload: bytes, major: int, minor: int) -> MocapFrame:
    """Decode a NAT_FRAMEOFDATA payload (the bytes after the 4-byte header)."""
    r = _Reader(payload)
    # From 4.1 each section carries a byte count we do not need.
    sized = major > 4 or (major == 4 and minor > 0)

    number = r.i32()

    # Marker sets: named groups of positions, which duplicate the labeled list.
    set_count = r.count()
    if sized:
        r.skip(4)
    for _ in range(set_count):
        r.cstring()
        r.skip(r.count() * 12)

    # Legacy "other markers" are the only source of unlabeled points on some
    # configurations, so keep them as a fallback.
    legacy_count = r.count()
    if sized:
        r.skip(4)
    legacy = [r.vec3() for _ in range(legacy_count)]

    rigid_body_count = r.count()
    if sized:
        r.skip(4)
    rigid_bodies = [_rigid_body(r, major) for _ in range(rigid_body_count)]

    skeleton_count = r.count()
    if sized:
        r.skip(4)
    for _ in range(skeleton_count):
        r.skip(4)  # skeleton id
        for _ in range(r.count()):
            _skip_rigid_body(r, major)

    if sized:
        asset_count = r.count()
        r.skip(4)
        for _ in range(asset_count):
            r.skip(4)  # asset id
            r.skip(r.count() * (4 + 12 + 16 + 4 + 2))  # asset rigid bodies
            r.skip(r.count() * (4 + 12 + 4 + 2 + 4))  # asset markers

    markers: list[Marker] = []
    labeled_count = r.count()
    if sized:
        r.skip(4)
    for _ in range(labeled_count):
        raw_id = r.i32()
        x, y, z = r.vec3()
        size = r.f32()
        r.skip(2 + 4)  # params, residual
        # The high 16 bits name the owning asset; zero means unlabeled.
        model_id = (raw_id >> 16) & 0xFFFF
        markers.append(Marker(raw_id, x, y, z, size, labeled=model_id != 0))

    if not markers and legacy:
        markers = [Marker(-i - 1, *p) for i, p in enumerate(legacy)]

    # Force plates and devices share one shape: per unit, per channel, a run of
    # float samples. They are walked only to reach the timestamp behind them.
    for _ in range(2):
        unit_count = r.count()
        if sized:
            r.skip(4)
        for _ in range(unit_count):
            r.skip(4)  # unit id
            for _ in range(r.count()):
                r.skip(r.count() * 4)

    r.skip(4 + 4)  # timecode, timecode sub
    timestamp = r.f64()

    return MocapFrame(number, markers, rigid_body_count, rigid_bodies, timestamp)


class StreamClock:
    """Maps Motive's capture timestamps onto this machine's clock.

    Wi-Fi delivers frames in bursts, read off the socket microseconds apart.
    Stamping them on arrival divides a normal movement by almost no time. In
    simulation that left beat counts alone but read speed about 12x too high,
    doubled beat-timing jitter, and pinned articulation at staccato. Capture
    times are evenly spaced, so they are used instead. The smallest
    (arrival - capture) gap seen is the true path latency, and anything above it
    is network jitter.
    """

    # Seconds per frame. Lets the estimate follow real clock drift, which is at
    # most about 0.1 ms/s, while staying far below one frame so it adds no ripple.
    LEAK = 2e-6
    RESET = 1.0  # A larger jump means Motive restarted or its clock changed.

    def __init__(self) -> None:
        self.offset: float | None = None
        self.jitter = 0.0

    def to_local(self, captured: float, received: float) -> float:
        gap = received - captured
        if self.offset is None or abs(gap - self.offset) > self.RESET:
            self.offset = gap
        self.offset = min(self.offset + self.LEAK, gap)
        self.jitter = gap - self.offset
        return captured + self.offset


def probe_server(server_ip: str, timeout: float = 1.0) -> ServerInfo | None:
    """Ask Motive to identify itself. Returns None when nothing answers."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        try:
            sock.sendto(encode_connect(), (server_ip, COMMAND_PORT))
            data, _ = sock.recvfrom(4096)
        except OSError:
            return None
    if len(data) < 268 or struct.unpack_from("<h", data)[0] != NAT_SERVERINFO:
        return None
    return parse_server_info(data[4:])


def local_ip_for(server_ip: str) -> str:
    """Find which local address routes to the server, without sending anything."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((server_ip, COMMAND_PORT))
        return sock.getsockname()[0]


class NatNetClient:
    """Background receiver that hands decoded frames to a callback.

    Motive's bitstream version is learned from its SERVERINFO reply, so frames
    arriving before that reply are dropped rather than decoded with a guess.
    """

    def __init__(
        self,
        server_ip: str,
        on_frame: Callable[[MocapFrame], None],
        multicast: bool = True,
        local_ip: str | None = None,
        multicast_group: str = MULTICAST_GROUP,
        command_port: int = COMMAND_PORT,
        data_port: int = DATA_PORT,
    ) -> None:
        self.server_ip = server_ip
        self.on_frame = on_frame
        self.multicast = multicast
        self.local_ip = local_ip or local_ip_for(server_ip)
        self.multicast_group = multicast_group
        self.command_port = command_port
        self.data_port = data_port
        self.server: ServerInfo | None = None
        self.bad_packets = 0
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="natnet", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    def _open_command_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.local_ip, 0))
        sock.setblocking(False)
        return sock

    def _open_data_socket(self, join_multicast: bool) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        # Motive bursts frames; a large buffer rides out a slow Python tick.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        # Bind the group rather than the host address: on macOS a socket bound
        # to a unicast address never sees multicast traffic.
        sock.bind(("", self.data_port))
        if join_multicast:
            membership = socket.inet_aton(self.multicast_group) + socket.inet_aton(self.local_ip)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        sock.setblocking(False)
        return sock

    def _run(self) -> None:
        command: socket.socket | None = None
        data: socket.socket | None = None
        try:
            command = self._open_command_socket()
            # Listen on the data port in both modes. Multicast delivers frames to
            # the group; unicast delivers them to this port directly. Only the
            # multicast case joins the group.
            data = self._open_data_socket(join_multicast=self.multicast)
            sockets = [command, data]
            address = (self.server_ip, self.command_port)
            next_ping = 0.0
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= next_ping:
                    # Unicast clients stay subscribed only while they keep
                    # talking to Motive; before SERVERINFO we retry the connect.
                    packet = encode_keepalive() if self.server else encode_connect()
                    try:
                        command.sendto(packet, address)
                    except OSError as exc:
                        self.last_error = f"cannot reach {self.server_ip}: {exc}"
                    next_ping = now + 1.0

                ready, _, _ = select.select(sockets, [], [], 0.05)
                for sock in ready:
                    while True:
                        try:
                            packet, _ = sock.recvfrom(65536)
                        except (BlockingIOError, InterruptedError):
                            break
                        self._handle(packet)
        except OSError as exc:
            self.last_error = str(exc)
            log.warning("NatNet receiver stopped: %s", exc)
        finally:
            for sock in (command, data):
                if sock:
                    sock.close()

    def _handle(self, packet: bytes) -> None:
        if len(packet) < 4:
            return
        message_id = struct.unpack_from("<h", packet)[0]
        if message_id == NAT_SERVERINFO:
            self.server = parse_server_info(packet[4:])
            self.last_error = None
            log.info("Connected to %s, NatNet %s", self.server.app_name, self.server.natnet_version)
        elif message_id == NAT_FRAMEOFDATA and self.server:
            major, minor = self.server.natnet_version[:2]
            try:
                frame = parse_frame(packet[4:], major, minor)
            except (ValueError, struct.error):
                self.bad_packets += 1
                return
            self.on_frame(frame)
