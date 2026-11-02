#!/usr/bin/env python3
"""Mocap relay — run this ON the Motive computer.

Why this exists: the mocap network sits behind a NAT/firewall that only lets the
laptop's *own* requests back through. Motive's streamed frames are pushed from a
different port, so they are dropped before they reach a laptop on another network
(for example EE-IoT, where the robots live). This relay runs on the Motive
machine itself, where there is no NAT, receives the stream locally, and hands it
to the laptop over a TCP connection the *laptop* opens — which the firewall
allows. No extra network hardware, no network changes.

It is standard-library only (Python 3.8+), so it runs on the Motive PC's Python
with nothing to install. It only reads mocap data and serves it; it sends no
commands to Motive and needs no admin rights.

    python mocap_relay.py                 # Motive on this machine, unicast
    python mocap_relay.py --multicast     # if Motive streams multicast
    python mocap_relay.py --server <ip>   # Motive on another machine

Then on the laptop's dashboard: Setup - Motion capture - Relay, and enter this
machine's address.
"""

import argparse
import socket
import struct
import sys
import threading
import time

NAT_CONNECT = 0
NAT_SERVERINFO = 1
NAT_FRAMEOFDATA = 7
NAT_KEEPALIVE = 10
COMMAND_PORT = 1510
DATA_PORT = 1511
MULTICAST_GROUP = "239.255.42.99"

MAGIC = b"MCR1"  # Mocap relay, protocol 1.
RELAY_PORT = 51510


def connect_packet(version=(4, 1, 0, 0)) -> bytes:
    body = bytearray(270)
    body[:4] = b"Ping"
    body[265:269] = bytes(version)
    return struct.pack("<hh", NAT_CONNECT, len(body) + 1) + bytes(body) + b"\0"


def keepalive_packet() -> bytes:
    return struct.pack("<hh", NAT_KEEPALIVE, 0) + b"\0"


def local_ip_for(server_ip: str) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect((server_ip, COMMAND_PORT))
            return sock.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class Receiver:
    """A minimal NatNet client. Keeps the newest raw FRAME_OF_DATA payload."""

    def __init__(self, server: str, multicast: bool) -> None:
        self.server = server
        self.multicast = multicast
        self.local_ip = local_ip_for(server)
        self.version = (4, 1, 0, 0)
        self.connected = False
        self.frames = 0
        self.latest: bytes | None = None
        self.seq = 0
        self._lock = threading.Condition()
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _data_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        sock.bind(("", DATA_PORT))
        if self.multicast:
            membership = socket.inet_aton(MULTICAST_GROUP) + socket.inet_aton(self.local_ip)
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        sock.setblocking(False)
        return sock

    def _run(self) -> None:
        import select

        command = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        command.bind((self.local_ip, 0))
        command.setblocking(False)
        data = self._data_socket()
        sockets = [command, data]
        address = (self.server, COMMAND_PORT)
        next_ping = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_ping:
                command.sendto(keepalive_packet() if self.connected else connect_packet(), address)
                next_ping = now + 1.0
            ready, _, _ = select.select(sockets, [], [], 0.1)
            for sock in ready:
                while True:
                    try:
                        packet, _ = sock.recvfrom(65536)
                    except (BlockingIOError, InterruptedError):
                        break
                    except OSError:
                        break
                    self._handle(packet)

    def _handle(self, packet: bytes) -> None:
        if len(packet) < 4:
            return
        message_id = struct.unpack_from("<h", packet)[0]
        if message_id == NAT_SERVERINFO and len(packet) >= 268:
            self.version = tuple(packet[4 + 260 : 4 + 264])
            self.connected = True
        elif message_id == NAT_FRAMEOFDATA:
            with self._lock:
                self.latest = packet[4:]  # payload only; the client adds nothing
                self.seq += 1
                self.frames += 1
                self._lock.notify_all()

    def wait_frame(self, last_seq: int, timeout: float) -> tuple[int, bytes] | None:
        with self._lock:
            if self.seq == last_seq:
                self._lock.wait(timeout)
            if self.seq == last_seq or self.latest is None:
                return None
            return self.seq, self.latest


def serve_client(conn: socket.socket, receiver: Receiver) -> None:
    conn.settimeout(10.0)
    conn.sendall(MAGIC + bytes(receiver.version))
    last = -1
    try:
        while True:
            result = receiver.wait_frame(last, timeout=5.0)
            if result is None:
                conn.sendall(struct.pack(">i", 0))  # keepalive: zero-length frame
                continue
            last, payload = result
            conn.sendall(struct.pack(">i", len(payload)) + payload)
    except OSError:
        pass
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Relay OptiTrack mocap to a laptop over TCP.")
    parser.add_argument("--server", default="127.0.0.1", help="Motive address (default: this machine)")
    parser.add_argument("--multicast", action="store_true", help="Motive streams multicast, not unicast")
    parser.add_argument("--port", type=int, default=RELAY_PORT, help=f"TCP port to serve on (default {RELAY_PORT})")
    args = parser.parse_args()

    receiver = Receiver(args.server, args.multicast)
    receiver.start()
    print(f"Connecting to Motive at {args.server} ({'multicast' if args.multicast else 'unicast'})...")
    for _ in range(50):
        if receiver.connected:
            break
        time.sleep(0.1)
    print("Connected." if receiver.connected else "No answer yet from Motive (will keep trying).")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("0.0.0.0", args.port))
    listener.listen(5)
    print(f"Relay ready on TCP port {args.port}. Point the dashboard's Relay source at this machine.")
    print("Leave this window open while you perform. Ctrl-C to stop.")

    def status() -> None:
        last = 0
        while True:
            time.sleep(5)
            fps = (receiver.frames - last) / 5
            last = receiver.frames
            print(f"  [{time.strftime('%H:%M:%S')}] receiving ~{fps:.0f} fps from Motive")

    threading.Thread(target=status, daemon=True).start()
    try:
        while True:
            conn, addr = listener.accept()
            print(f"  laptop connected from {addr[0]}")
            threading.Thread(target=serve_client, args=(conn, receiver), daemon=True).start()
    except KeyboardInterrupt:
        print("\nStopping relay.")
        sys.exit(0)


if __name__ == "__main__":
    main()
