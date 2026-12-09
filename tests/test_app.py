import io
import math
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from orchestra.app import create_app, origin_allowed
from orchestra.config import Settings


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(22050)
        file.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 8))) for i in range(4000)))
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path) -> TestClient:
    (tmp_path / "sounds" / "drones").mkdir(parents=True)
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<title>ok</title>")
    app = create_app(Settings(), tmp_path / "sounds", dist, persist=False)
    with TestClient(app) as test_client:
        yield test_client


def next_tick(socket) -> dict:
    for _ in range(200):
        message = socket.receive_json()
        if message["type"] == "tick":
            return message
    raise AssertionError("no tick arrived")


def test_page_is_served(client):
    assert "ok" in client.get("/").text


def test_the_page_is_never_used_from_the_browser_cache_unchecked(client):
    # Else a rebuilt dashboard keeps showing the old page until a hard reload.
    assert client.get("/").headers["cache-control"] == "no-cache"


def test_only_local_pages_may_connect():
    assert origin_allowed(None)
    assert origin_allowed("http://localhost:8765")
    assert origin_allowed("http://127.0.0.1:5173")
    assert not origin_allowed("https://evil.example")
    assert not origin_allowed("http://localhost.evil.example")


def test_cross_site_socket_is_refused(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}):
            pass


def test_socket_sends_config_then_live_state(client):
    with client.websocket_connect("/ws", headers={"origin": "http://127.0.0.1:8765"}) as socket:
        assert socket.receive_json()["type"] == "config"
        state = next_tick(socket)["state"]
        assert {"mocap", "wand", "music", "gita", "reachy", "drones"} <= set(state)


def test_stop_command_takes_effect_and_is_visible(client):
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "gita.mode", "mode": "teleop"})
        socket.send_json({"type": "estop"})
        for _ in range(200):
            state = next_tick(socket)["state"]
            if state["estop"]:
                break
        assert state["estop"]
        assert state["gita"]["mode"] == "off"


def test_bad_commands_are_reported_and_the_session_survives(client):
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "gita.teleop", "linear": "NaN", "angular": 0})
        socket.send_text("not json")
        socket.send_json({"type": "gita.mode", "mode": "ludicrous"})
        socket.send_json({"type": "estop"})
        for _ in range(300):
            message = socket.receive_json()
            if message["type"] == "tick" and message["state"]["estop"]:
                return
    raise AssertionError("stop was lost after bad commands")


def test_drone_commands_reach_the_fleet_and_bad_ones_are_refused(client):
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "drones.teleop", "roll": "NaN"})
        socket.send_json({"type": "drones.mode", "mode": "sideways"})
        socket.send_json({"type": "drones.count", "count": 2})
        socket.send_json({"type": "drones.takeoff", "index": 1})
        for _ in range(300):
            drones = next_tick(socket)["state"]["drones"]
            if len(drones["drones"]) == 2 and drones["drones"][1]["state"] != "ready":
                break
        assert [d["state"] for d in drones["drones"]][0] == "ready"
        assert drones["drones"][1]["state"] in ("takeoff", "flight")


def test_closing_the_tab_turns_driving_off(client):
    with client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "gita.mode", "mode": "teleop"})
        for _ in range(100):
            if next_tick(socket)["state"]["gita"]["mode"] == "teleop":
                break
    engine = client.app.state.engine
    for _ in range(200):
        if engine.gita.mode == "off":
            break
        import time

        time.sleep(0.01)
    assert engine.gita.mode == "off"


def test_uploaded_sound_joins_the_bank(client):
    response = client.post(
        "/api/sounds/drones", files={"file": ("beep.wav", wav_bytes(), "audio/wav")}
    )
    assert response.status_code == 200
    names = [s.name for s in client.app.state.engine.bank.samples]
    assert "beep" in names


def test_upload_cannot_escape_the_sounds_folder(client, tmp_path):
    response = client.post(
        "/api/sounds/drones", files={"file": ("../../evil.wav", wav_bytes(), "audio/wav")}
    )
    assert response.status_code == 200
    assert not (tmp_path / "evil.wav").exists()
    assert (tmp_path / "sounds" / "drones" / "evil.wav").exists()


def test_upload_rejects_non_audio_and_unknown_sections(client):
    assert client.post("/api/sounds/drones", files={"file": ("x.exe", b"x")}).status_code == 415
    assert client.post("/api/sounds/nope", files={"file": ("x.wav", b"x")}).status_code == 404


def test_cross_site_upload_is_refused(client):
    response = client.post(
        "/api/sounds/drones",
        files={"file": ("a.wav", wav_bytes(), "audio/wav")},
        headers={"origin": "https://evil.example"},
    )
    assert response.status_code == 403


def test_missing_build_explains_how_to_fix_it(tmp_path):
    (tmp_path / "sounds").mkdir()
    app = create_app(Settings(), tmp_path / "sounds", tmp_path / "none", persist=False)
    with TestClient(app) as test_client:
        response = test_client.get("/")
    assert response.status_code == 503
    assert "run.sh" in response.text


def test_real_sound_files_are_served_for_the_browser(client, tmp_path):
    Path(tmp_path / "sounds" / "drones" / "x.wav").write_bytes(wav_bytes())
    assert client.get("/sounds/drones/x.wav").status_code == 200


def test_a_session_is_recorded_and_the_report_reads_it(tmp_path):
    import gzip
    import json
    import subprocess
    import sys
    import time

    from orchestra.recorder import Recorder

    (tmp_path / "sounds" / "drones").mkdir(parents=True)
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<title>ok</title>")
    app = create_app(Settings(mocap_source="sim"), tmp_path / "sounds", dist, persist=False)
    app.state.engine.recorder = Recorder(tmp_path / "logs")
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as socket:
            next_tick(socket)
            assert not list((tmp_path / "logs").glob("session-*"))  # Nothing until Record.
            socket.send_json({"type": "recording.start"})
            socket.send_json({"type": "drones.takeoff"})
            for _ in range(100):
                next_tick(socket)
            time.sleep(1.5)
            socket.send_json({"type": "recording.stop"})
            for _ in range(10):
                next_tick(socket)
            time.sleep(0.5)
            assert not app.state.engine.recorder.on
    files = list((tmp_path / "logs").glob("session-*.jsonl.gz"))
    assert len(files) == 1
    kinds = {}
    with gzip.open(files[0], "rt") as lines:
        for line in lines:
            event = json.loads(line)
            kinds[event["k"]] = kinds.get(event["k"], 0) + 1
            if event["k"] == "state":
                assert "sent" in event["s"]["drones"]["drones"][0]
    assert kinds["frame"] > 100 and kinds["state"] > 25 and kinds["cmd"] >= 1 and kinds["config"] >= 1
    report = subprocess.run([sys.executable, "scripts/analyze_log.py", str(files[0])],
                            capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
    assert report.returncode == 0, report.stderr
    assert "mocap frames" in report.stdout and "Red:" in report.stdout and "drones.takeoff" in report.stdout
