"""Reachy Mini Lite not found on USB (2026-11-28): the daemon the dashboard
started stays in error ("No Reachy Mini serial port found"). The page says
what to do, and once Reachy's board appears the daemon is started again."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

from orchestra.robots import reachy as reachy_module
from orchestra.robots.reachy import NO_MOTORS_HELP, NO_USB_HELP, Reachy, reachy_usb_present


def test_reachys_board_is_told_apart_from_the_drone_controller(monkeypatch):
    ports = [SimpleNamespace(hwid="USB VID:PID=0483:5740 SER=395A37653134 LOCATION=0-1.4")]  # A CoDrone controller.
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)
    assert not reachy_usb_present()
    ports.append(SimpleNamespace(hwid="USB VID:PID=1a86:55d3 SER=5A7A0123 LOCATION=0-1.2"))
    assert reachy_usb_present()


class StuckDaemon:
    """A daemon that started before Reachy was plugged in."""

    def __init__(self, error="No Reachy Mini serial port found. "
                 "Check USB connection and permissions. Or directly specify the serial port using --serialport."):
        self.started = []
        self.error = error
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/api/daemon/status"):
                    body = {"type": "daemon_status", "state": "error", "error": outer.error}
                else:
                    body = {}
                data = json.dumps(body).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                outer.started.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"job_id": "1"}')

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def test_the_page_says_what_to_do_and_the_daemon_is_started_once_reachy_appears(monkeypatch):
    daemon = StuckDaemon()
    monkeypatch.setattr(reachy_module, "DAEMON_PORTS", (daemon.port,))
    monkeypatch.setattr(reachy_module, "USB_RETRY_SECONDS", 0.2)
    plugged = {"in": False}
    monkeypatch.setattr(reachy_module, "reachy_usb_present", lambda: plugged["in"])
    reachy = Reachy()
    reachy.start()
    try:
        time.sleep(1.0)
        snapshot = reachy.snapshot()["daemon"]
        assert snapshot["state"] == "error" and snapshot["error"] == NO_USB_HELP
        assert "power supply" in NO_USB_HELP and "click Allow" in NO_USB_HELP
        assert daemon.started == []  # Nothing to start it with yet.
        plugged["in"] = True
        end = time.monotonic() + 3
        while not daemon.started and time.monotonic() < end:
            time.sleep(0.05)
        assert daemon.started and daemon.started[0] == "/api/daemon/start?wake_up=false"  # Started, not woken.
    finally:
        reachy.stop()
        daemon.server.shutdown()


def test_motors_without_power_say_so_and_the_daemon_tries_again_until_they_answer(monkeypatch):
    """2026-11-29: a Lite on USB with its power supply off. The daemon found its
    board but no motors, and stayed in error after the power came on."""
    daemon = StuckDaemon("No motors detected. Check if the power supply is connected and turned on!")
    monkeypatch.setattr(reachy_module, "DAEMON_PORTS", (daemon.port,))
    monkeypatch.setattr(reachy_module, "MOTOR_RETRY_SECONDS", 0.2)
    reachy = Reachy()
    reachy.start()
    try:
        end = time.monotonic() + 3
        while len(daemon.started) < 2 and time.monotonic() < end:
            time.sleep(0.05)
        assert reachy.snapshot()["daemon"]["error"] == NO_MOTORS_HELP and "power supply" in NO_MOTORS_HELP
        assert len(daemon.started) >= 2  # Again and again, while the motors stay silent...
        assert set(daemon.started) == {"/api/daemon/start?wake_up=false"}  # ...started, never woken.
    finally:
        reachy.stop()
        daemon.server.shutdown()
