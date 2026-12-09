"""Encodes NatNet packets the way Motive does, for testing the client.

Written from the frame layout rather than from our parser, including sections a
two-marker wand never uses, so a mis-skipped section shows up as wrong markers.
"""

from __future__ import annotations

import socket
import struct
import threading

from orchestra.mocap.natnet import COMMAND_PORT, NAT_CONNECT, NAT_FRAMEOFDATA, NAT_SERVERINFO


def _section(count: int, body: bytes, sized: bool) -> bytes:
    size = struct.pack("<i", len(body)) if sized else b""
    return struct.pack("<i", count) + size + body


def _rigid_body(body: tuple | None = None) -> bytes:
    """(id, x, y, z, qx, qy, qz, qw, tracked); a fixed one by default."""
    if body is None:
        return struct.pack("<i3f4ffh", 7, 1, 2, 3, 0, 0, 0, 1, 0.001, 1)
    body_id, x, y, z, qx, qy, qz, qw, tracked = body
    return struct.pack("<i3f4ffh", body_id, x, y, z, qx, qy, qz, qw, 0.0004, 1 if tracked else 0)


def encode_frame(
    number: int,
    markers: list[tuple[int, float, float, float]],
    major: int,
    minor: int,
    rigid_bodies: int = 0,
    bodies: list[tuple] | None = None,
    skeletons: int = 0,
    assets: int = 0,
    marker_sets: bool = True,
    legacy: list[tuple[float, float, float]] | None = None,
    force_plates: int = 0,
    devices: int = 0,
    timestamp: float = 1.5,
) -> bytes:
    sized = major > 4 or (major == 4 and minor > 0)
    out = struct.pack("<i", number)

    sets = b""
    if marker_sets:
        sets = b"all\0" + struct.pack("<i", 2) + struct.pack("<3f", 9, 9, 9) * 2
    out += _section(1 if marker_sets else 0, sets, sized)

    legacy = legacy or []
    out += _section(len(legacy), b"".join(struct.pack("<3f", *p) for p in legacy), sized)
    if bodies:
        out += _section(len(bodies), b"".join(_rigid_body(b) for b in bodies), sized)
    else:
        out += _section(rigid_bodies, _rigid_body() * rigid_bodies, sized)

    skeleton = struct.pack("<ii", 1, 2) + _rigid_body() * 2
    out += _section(skeletons, skeleton * skeletons, sized)

    if sized:
        asset_rigid = struct.pack("<i3f4ffh", 1, 0, 0, 0, 0, 0, 0, 1, 0.0, 0)
        asset_marker = struct.pack("<i3ffhf", 1, 0, 0, 0, 0.01, 0, 0.0)
        asset = struct.pack("<ii", 1, 1) + asset_rigid + struct.pack("<i", 2) + asset_marker * 2
        out += _section(assets, asset * assets, sized)

    labeled = b"".join(
        struct.pack("<i3ffhf", marker_id, x, y, z, 0.014, 0, 0.0002)
        for marker_id, x, y, z in markers
    )
    out += _section(len(markers), labeled, sized)

    # A unit with 2 channels of 3 samples each; force plates and devices match.
    unit = struct.pack("<ii", 1, 2) + (struct.pack("<i", 3) + struct.pack("<3f", 0, 0, 0)) * 2
    out += _section(force_plates, unit * force_plates, sized)
    out += _section(devices, unit * devices, sized)
    out += struct.pack("<ii", 0, 0)  # Timecode.
    out += struct.pack("<d", timestamp)
    out += struct.pack("<qqq", 1, 2, 3)  # High-resolution stamps.
    if major >= 4:
        out += struct.pack("<ii", 0, 0)  # Precision timestamp.
    out += struct.pack("<h", 0)
    return out


def encode_server_info(major: int, minor: int) -> bytes:
    name = b"Motive".ljust(256, b"\0")
    body = name + bytes((3, 1, 0, 0)) + bytes((major, minor, 0, 0))
    return struct.pack("<hh", NAT_SERVERINFO, len(body)) + body


class FakeMotive:
    """Answers NatNet pings on localhost, and sends frames to whoever pinged."""

    def __init__(self, major: int = 4, minor: int = 1) -> None:
        self.major = major
        self.minor = minor
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.1)
        self.port = self.sock.getsockname()[1]
        self.client: tuple[str, int] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "FakeMotive":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.sock.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                packet, address = self.sock.recvfrom(4096)
            except TimeoutError:
                continue
            if struct.unpack_from("<h", packet)[0] == NAT_CONNECT:
                self.client = address
                self.sock.sendto(encode_server_info(self.major, self.minor), address)

    def send_frame(self, number: int, markers: list[tuple[int, float, float, float]]) -> None:
        assert self.client
        payload = encode_frame(number, markers, self.major, self.minor)
        packet = struct.pack("<hh", NAT_FRAMEOFDATA, len(payload) % 32768) + payload
        self.sock.sendto(packet, self.client)


__all__ = ["COMMAND_PORT", "FakeMotive", "encode_frame", "encode_server_info"]
