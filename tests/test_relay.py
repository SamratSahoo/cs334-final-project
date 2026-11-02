"""End-to-end test of the mocap relay: fake Motive -> relay -> dashboard client."""

import importlib.util
import socket
import threading
import time
from pathlib import Path

import pytest

from orchestra.mocap.relay import RelayClient, probe_relay

from .fake_motive import FakeMotive

WAND = [(1, 0.1, 1.5, 0.2), (2, 0.1, 1.2, 0.05)]


def load_relay():
    path = Path(__file__).resolve().parent.parent / "scripts" / "mocap_relay.py"
    spec = importlib.util.spec_from_file_location("mocap_relay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def start_relay_server(relay_module, receiver):
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = listener.getsockname()[1]

    def accept_loop():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(
                target=relay_module.serve_client, args=(conn, receiver), daemon=True
            ).start()

    threading.Thread(target=accept_loop, daemon=True).start()
    return port, listener


def test_frames_cross_from_motive_through_relay_to_the_laptop():
    relay = load_relay()
    with FakeMotive(major=4, minor=1) as motive:
        relay.COMMAND_PORT = motive.port  # point the relay's receiver at the fake
        receiver = relay.Receiver("127.0.0.1", multicast=False)
        receiver.start()
        deadline = time.monotonic() + 3
        while not receiver.connected and time.monotonic() < deadline:
            time.sleep(0.05)
        assert receiver.connected
        assert receiver.version[:2] == (4, 1)

        port, listener = start_relay_server(relay, receiver)

        # Relay reachable before any frames flow.
        assert probe_relay("127.0.0.1", port)["natnet"] == "4.1.0.0"

        stop = threading.Event()

        def stream():
            number = 0
            while not stop.is_set():
                number += 1
                motive.send_frame(number, WAND)
                time.sleep(1 / 120)

        threading.Thread(target=stream, daemon=True).start()

        received = []
        client = RelayClient("127.0.0.1", received.append, port=port)
        client.start()
        time.sleep(2)
        stop.set()
        client.stop()
        listener.close()

    assert len(received) > 80  # ~120 fps for ~2 s
    frame = received[-1]
    assert [m.id for m in frame.markers] == [1, 2]
    assert frame.markers[0].y == pytest.approx(1.5)
    assert frame.markers[1].z == pytest.approx(0.05)


def test_relay_client_reports_no_relay_when_nothing_listens():
    assert probe_relay("127.0.0.1", 0) is None
    received = []
    client = RelayClient("127.0.0.1", received.append, port=1)
    client.start()
    time.sleep(0.3)
    client.stop()
    assert received == []
    assert client.connected is False
