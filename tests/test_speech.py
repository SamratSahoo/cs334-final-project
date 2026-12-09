"""Reachy's tutorial on the Spells page: made with macOS's `say`, played
through Reachy's speaker by its daemon (with its head wobbling along), or by
the laptop when there is no real Reachy to speak through."""

import json
import shutil
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import Engine
from orchestra.robots import speech as speech_module
from orchestra.robots.speech import TUTORIAL, Speaker, kokoro_ready, render, seconds_of

SOUNDS = Path(__file__).resolve().parent.parent / "sounds"
needs_say = pytest.mark.skipif(shutil.which("say") is None, reason="macOS's `say` makes the speech")
needs_kokoro = pytest.mark.skipif(not kokoro_ready(), reason="Kokoro's model files (scripts/get_kokoro.py)")


@pytest.fixture
def no_kokoro(tmp_path):
    """A place with no Kokoro model: the system voice speaks (quick, for the
    tests about where the speech is played)."""
    empty = tmp_path / "no-model"
    empty.mkdir()
    return empty


class FakeDaemon:
    """A Reachy daemon that only notes what it is asked."""

    def __init__(self, ok=True):
        self.calls, self.ok = [], ok
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.calls.append((self.path, body))
                self.send_response(200 if outer.ok else 503)
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def paths(self):
        return [path for path, _ in self.calls]

    def close(self):
        self.server.shutdown()


def wait_for(condition, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def laptop(monkeypatch):
    """The laptop's player, noted rather than heard."""
    played = []

    class Player:
        def poll(self):
            return None

        def terminate(self):
            played.append("stopped")

    def play(path):
        played.append(("afplay", str(path)))
        return Player()
    monkeypatch.setattr(speech_module, "play_on_laptop", play)
    monkeypatch.setattr(speech_module, "DAEMON_WAIT", 0.3)
    return played


@needs_kokoro
def test_kokoro_says_each_tutorial_in_under_30_seconds(tmp_path):
    for text in TUTORIAL.values():
        path = render(text, tmp_path)
        assert 15 < seconds_of(path) < 30
        with wave.open(str(path)) as w:
            assert w.getframerate() == 24000 and w.getsampwidth() == 2  # Kokoro's own rate, 16-bit.
    assert render(TUTORIAL[2], tmp_path) == render(TUTORIAL[2], tmp_path)  # Made once, kept.


@needs_say
def test_without_kokoro_the_system_voice_says_it_and_each_tutorial_says_what_the_game_is(tmp_path, no_kokoro):
    for players, text in TUTORIAL.items():
        path = render(text, tmp_path, no_kokoro)
        assert seconds_of(path) < 30
        with wave.open(str(path)) as w:
            assert w.getframerate() == 22050  # macOS's `say`.
        for words in ("Leviosa", "two-minute", "mana", "square", "heart", "star", "hoop"):
            assert words in text, (players, words)
    assert "together" in TUTORIAL[2] and "together" not in TUTORIAL[1]  # One player has no one to cast with.


@needs_say
def test_it_speaks_through_reachy_with_its_head_wobbling_along(tmp_path, laptop, no_kokoro):
    daemon = FakeDaemon()
    reachy = SimpleNamespace(port=daemon.port, status={"state": "running"})
    speaker = Speaker(reachy, folder=tmp_path, models=no_kokoro)
    try:
        speaker.tutorial(2)
        assert wait_for(lambda: "/api/media/wobbling/enable" in daemon.paths())
        path, body = daemon.calls[0]
        assert path == "/api/media/play_sound" and Path(body["file"]).is_absolute() and Path(body["file"]).exists()
        status = speaker.status()
        assert status["speaking"] and status["via"] == "reachy" and 20 < status["left"] < 30
        assert laptop == []  # Not the laptop as well.
        speaker.stop()
        assert "/api/media/stop_sound" in daemon.paths() and not speaker.status()["speaking"]
        assert daemon.paths()[-1] == "/api/media/wobbling/disable"
    finally:
        daemon.close()


@needs_say
@pytest.mark.parametrize("reachy", [
    SimpleNamespace(port=None, status=None),  # No daemon at all.
    SimpleNamespace(port=1, status={"state": "running", "mockup_sim_enabled": True}),  # A simulated one: no speaker.
])
def test_with_no_real_reachy_the_laptop_says_it(tmp_path, laptop, reachy, no_kokoro):
    speaker = Speaker(reachy, folder=tmp_path, models=no_kokoro)
    speaker.tutorial(1)
    assert wait_for(lambda: laptop)
    assert laptop[0][0] == "afplay" and laptop[0][1].endswith(".wav")
    assert speaker.status()["via"] == "laptop"
    speaker.stop()
    assert laptop[-1] == "stopped"


@needs_say
def test_a_reachy_that_will_not_play_it_hands_over_to_the_laptop(tmp_path, laptop, no_kokoro):
    daemon = FakeDaemon(ok=False)
    speaker = Speaker(SimpleNamespace(port=daemon.port, status={"state": "running"}), folder=tmp_path, models=no_kokoro)
    try:
        speaker.tutorial(2)
        assert wait_for(lambda: laptop)
        assert "did not take it" in speaker.status()["error"]
    finally:
        daemon.close()


def test_opening_the_spells_page_starts_reachys_daemon_once_if_none_is_running(monkeypatch):
    engine = Engine(Settings(), SoundBank(SOUNDS), persist=False)
    started = []
    monkeypatch.setattr(engine.reachy, "start_daemon", lambda simulate: started.append(simulate))
    monkeypatch.setattr(engine.speaker, "prepare", lambda: None)
    engine.spell_tutorial({"action": "prepare"})
    assert wait_for(lambda: started == [False], 2.0)  # The real robot's daemon, not a simulated one.
    engine.reachy.port = 8100  # One is running.
    engine.spell_tutorial({"action": "prepare"})
    time.sleep(0.2)
    assert started == [False]
    with pytest.raises(ValueError):
        engine.spell_tutorial({"action": "dance"})


def test_the_page_is_told_when_reachy_is_speaking():
    engine = Engine(Settings(), SoundBank(SOUNDS), persist=False)
    speech = engine.snapshot(0.0)["speech"]
    assert speech == {"speaking": False, "pending": False, "via": "", "left": 0.0, "what": "", "error": ""}
    json.dumps(engine.snapshot(0.0))


@pytest.fixture
def slow_render(tmp_path, monkeypatch):
    """Speech that takes as long to make as the test wants (a Kokoro render
    not yet cached), then a 2-second clip; or that cannot be made at all."""
    clip = tmp_path / "clip.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 16000)
    gate = threading.Event()
    fail = []

    def render(text, folder, models=None):
        gate.wait(5.0)
        if fail:
            raise OSError("disk full")
        return clip
    monkeypatch.setattr(speech_module, "render", render)
    return SimpleNamespace(release=gate.set, fail=lambda: fail.append(True))


def test_it_counts_as_busy_from_the_moment_it_is_asked_until_it_has_finished(laptop, slow_render, tmp_path):
    """So the music can hold for the whole tutorial: while its speech is still
    being made, or Reachy's daemon awaited, as well as while it is said."""
    speaker = Speaker(SimpleNamespace(port=None, status=None), folder=tmp_path)
    assert not speaker.busy
    speaker.tutorial(2)
    status = speaker.status()
    assert speaker.busy and status["pending"] and not status["speaking"]
    slow_render.release()
    assert wait_for(lambda: speaker.speaking)
    assert speaker.busy and not speaker.status()["pending"]  # Never neither, on the way.
    assert wait_for(lambda: not speaker.busy, 4.0)  # Done: the clip has been said.


def test_a_skip_while_it_is_still_getting_ready_ends_the_wait_and_nothing_is_said(laptop, slow_render, tmp_path):
    speaker = Speaker(SimpleNamespace(port=None, status=None), folder=tmp_path)
    speaker.tutorial(1)
    speaker.stop()
    assert not speaker.busy
    slow_render.release()
    time.sleep(0.6)  # (Past DAEMON_WAIT: it would have spoken by now.)
    assert laptop == [] and not speaker.busy


def test_speech_that_cannot_be_made_does_not_leave_it_busy(laptop, slow_render, tmp_path):
    speaker = Speaker(SimpleNamespace(port=None, status=None), folder=tmp_path)
    speaker.tutorial(2)
    slow_render.fail()
    slow_render.release()
    assert wait_for(lambda: not speaker.busy, 2.0)
    assert "disk full" in speaker.status()["error"] and laptop == []
