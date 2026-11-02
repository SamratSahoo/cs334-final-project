"""Receive mocap frames from a relay running on the Motive computer.

This is the laptop side of ``scripts/mocap_relay.py``. It opens a TCP connection
to the relay — which the mocap network's firewall allows, because the laptop
initiates it — and reads the frames the relay forwards. Frames are the same
NatNet payloads as a direct connection, so ``parse_frame`` decodes them exactly
as it would live data.
"""

from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from typing import Callable

from .natnet import MocapFrame, parse_frame

log = logging.getLogger(__name__)

MAGIC = b"MCR1"
DEFAULT_PORT = 51510
RECONNECT_SECONDS = 2.0


def _recv_exactly(sock: socket.socket, n: int) -> bytes | None:
    chunks = []
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            return None
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class RelayClient:
    """Reconnecting TCP client for the mocap relay."""

    def __init__(
        self,
        host: str,
        on_frame: Callable[[MocapFrame], None],
        port: int = DEFAULT_PORT,
    ) -> None:
        self.host = host
        self.port = port
        self.on_frame = on_frame
        self.server = None  # Mirrors NatNetClient so the engine can read it.
        self.natnet: str | None = None  # NatNet version reported by the relay.
        self.connected = False
        self.bad_packets = 0
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="mocap-relay", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._session()
            except OSError as exc:
                self.last_error = f"relay {self.host}:{self.port}: {exc}"
                self.connected = False
            if not self._stop.wait(RECONNECT_SECONDS):
                continue

    def _session(self) -> None:
        with socket.create_connection((self.host, self.port), timeout=5.0) as sock:
            sock.settimeout(8.0)
            header = _recv_exactly(sock, 8)
            if header is None or header[:4] != MAGIC:
                self.last_error = "not a mocap relay (bad header)"
                return
            major, minor = header[4], header[5]
            self.natnet = ".".join(str(b) for b in header[4:8])
            self.connected = True
            self.last_error = None
            while not self._stop.is_set():
                length_bytes = _recv_exactly(sock, 4)
                if length_bytes is None:
                    break
                length = struct.unpack(">i", length_bytes)[0]
                if length == 0:  # The relay's keepalive while no frames flow.
                    continue
                if not 0 < length <= 1 << 20:
                    self.last_error = "relay stream out of sync"
                    break
                payload = _recv_exactly(sock, length)
                if payload is None:
                    break
                try:
                    self.on_frame(parse_frame(payload, major, minor))
                except (ValueError, struct.error):
                    self.bad_packets += 1
        self.connected = False


def probe_relay(host: str, port: int = DEFAULT_PORT, timeout: float = 2.0) -> dict | None:
    """Check a relay is there and reporting a Motive version."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            header = _recv_exactly(sock, 8)
    except OSError:
        return None
    if header is None or header[:4] != MAGIC:
        return None
    return {"natnet": ".".join(str(b) for b in header[4:8])}
