"""Reachy speaks: the Spells page's short tutorial, read out when Start is pressed.

The words are turned into speech on this laptop by Kokoro (an open-weight
82M-parameter text-to-speech model, run with onnxruntime: no network, and far
more natural than the system voice), once per script, kept in .orchestra/speech.
Its model files live in .orchestra/models/kokoro (`scripts/get_kokoro.py`
fetches them); without them, macOS's own `say` makes the speech instead.
They are played through Reachy Mini's speaker by its
daemon (which runs on this laptop, so it can read the file where it is), with
the daemon's "wobbling" on: Reachy's head moves with its voice, as if talking.
With no Reachy to speak through (no daemon running, or a simulated one, which
has no speaker), the laptop's own speakers say it instead, and the page says so.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from ..config import STATE_DIR

log = logging.getLogger(__name__)

SPEECH_DIR = STATE_DIR / "speech"
KOKORO_DIR = STATE_DIR / "models" / "kokoro"
KOKORO_MODEL = "kokoro-v1.0.onnx"  # Full precision: made once, so quality over speed.
KOKORO_VOICES = "voices-v1.0.bin"
KOKORO_VOICE = "af_heart"  # Kokoro's best-rated voice: both scripts under 30 s (25 s and 23.5 s).
KOKORO_SPEED = 1.0
# Without Kokoro: macOS's system voice.
VOICE = "Samantha"
RATE = 175  # Words a minute: both scripts under 30 s (27 s and 25 s).
# How long to wait for a Reachy daemon that is still starting before the
# laptop's speakers say it instead.
DAEMON_WAIT = 4.0

# The tutorial, for one player or two: what the game is, the spells, and how to win.
TUTORIAL = {
    2: ("Welcome to Timeless! I'm Reachy, your guide. Twirl your wands in loops to cast Leviosa. "
        "That wakes the drone and starts your two-minute clock. Then draw spells in the air, and hold still "
        "to cast them. Lines, triangles and circles make the drone dance and fill your mana. Cast them together "
        "for bonus mana. With full mana, draw a square, then a heart, then a star, to fly the drone through "
        "the hoop. Every hoop scores a point. Ready? Raise your wands!"),
    1: ("Welcome to Timeless! I'm Reachy, your guide. Twirl your wand in loops to cast Leviosa. "
        "That wakes the drone and starts your two-minute clock. Then draw spells in the air, and hold still "
        "to cast them. Lines, triangles and circles make the drone dance and fill your mana. With full mana, "
        "draw a square, then a heart, then a star, to fly the drone through the hoop. Every hoop scores a "
        "point. Ready? Raise your wand!"),
}


_render_lock = threading.Lock()  # One render at a time: the page's prepare and a Start can overlap.
_kokoro = None


def kokoro_ready(models: Path | None = None) -> bool:
    models = models or KOKORO_DIR
    if not ((models / KOKORO_MODEL).exists() and (models / KOKORO_VOICES).exists()):
        return False
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        return False
    return True


def _kokoro_engine(models: Path):
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro
        _kokoro = Kokoro(str(models / KOKORO_MODEL), str(models / KOKORO_VOICES))
    return _kokoro


def _write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    pcm = (np.clip(np.asarray(samples, float), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(int(rate))
        out.writeframes(pcm.tobytes())


def render(text: str, folder: Path = SPEECH_DIR, models: Path | None = None) -> Path:
    """The text as a WAV file, made once and kept (named by its words and the
    voice that says it): Kokoro's, or macOS's without Kokoro."""
    models = models or KOKORO_DIR
    kokoro = kokoro_ready(models)
    voice = f"kokoro|{KOKORO_VOICE}|{KOKORO_SPEED}" if kokoro else f"say|{VOICE}|{RATE}"
    key = hashlib.sha1(f"{voice}|{text}".encode()).hexdigest()[:16]
    path = folder / f"speech-{key}.wav"
    with _render_lock:
        if path.exists() and path.stat().st_size > 1000:
            return path
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part.wav")
        if kokoro:
            samples, rate = _kokoro_engine(models).create(text, voice=KOKORO_VOICE, speed=KOKORO_SPEED, lang="en-us")
            _write_wav(partial, samples, rate)
        else:
            if shutil.which("say") is None:
                raise RuntimeError("no Kokoro model (run scripts/get_kokoro.py), and no macOS `say` either")
            subprocess.run(["say", "-v", VOICE, "-r", str(RATE), "--file-format=WAVE", "--data-format=LEI16@22050",
                            "-o", str(partial), text], check=True, timeout=60, capture_output=True)
        partial.replace(path)
    return path


def seconds_of(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / float(w.getframerate())


def play_on_laptop(path: Path) -> subprocess.Popen:
    """Play a sound file on this laptop's own speakers."""
    return subprocess.Popen(["afplay", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _post(url: str, body: dict | None = None, timeout: float = 2.0) -> bool:
    data = json.dumps(body or {}).encode()
    request = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except OSError:
        return False


class Speaker:
    """Says one thing at a time, through Reachy if it can, else the laptop."""

    def __init__(self, reachy, folder: Path = SPEECH_DIR, models: Path | None = None) -> None:
        self.reachy = reachy
        self.folder = folder
        self.models = models  # Kokoro's model files (None: the usual place).
        self.via = ""  # "reachy" or "laptop" while speaking.
        self.until = 0.0  # time.monotonic() when it will have finished.
        self.what = ""
        self.error = ""
        self._afplay: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._turn = 0  # Each say() is a turn; a stop or a newer say() ends an older one.
        # The turn about to speak (its speech being made, or Reachy's daemon
        # awaited), 0 if none: the music holds for it as it does for the speech.
        self._pending = 0

    def prepare(self) -> None:
        """Make the tutorial's speech ahead of time (off the engine's thread)."""
        def work():
            for text in TUTORIAL.values():
                try:
                    render(text, self.folder, self.models)
                except Exception as exc:  # No `say`, a full disk: said when it is wanted.
                    log.warning("Could not make the tutorial's speech: %s", exc)
        threading.Thread(target=work, name="speech-prepare", daemon=True).start()

    def tutorial(self, players: int) -> None:
        self.say(TUTORIAL[1 if players == 1 else 2], "the tutorial")

    def say(self, text: str, what: str = "") -> None:
        with self._lock:
            self._turn += 1
            turn = self._pending = self._turn
        self._stop_playing()
        threading.Thread(target=self._say, args=(text, what, turn), name="speech", daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            self._turn += 1
            self._pending = 0
        self._stop_playing()

    @property
    def speaking(self) -> bool:
        return time.monotonic() < self.until

    @property
    def busy(self) -> bool:
        """Speaking, or about to: from the moment it is asked to say something
        until it has finished (or given up), so nothing else is heard over it."""
        return self._pending != 0 or self.speaking

    def status(self) -> dict:
        left = max(0.0, self.until - time.monotonic())
        return {"speaking": left > 0, "pending": self._pending != 0, "via": self.via if left > 0 else "",
                "left": round(left, 1), "what": self.what if left > 0 else "", "error": self.error}

    # On its own thread.

    def _current(self, turn: int) -> bool:
        with self._lock:
            return turn == self._turn

    def _reachy_port(self) -> int | None:
        """A daemon for a real Reachy (a simulated one has no speaker), ready."""
        status = self.reachy.status or {}
        simulated = bool(status.get("mockup_sim_enabled") or status.get("simulation_enabled"))
        if self.reachy.port is None or simulated or status.get("state") != "running":
            return None
        return self.reachy.port

    def _begun(self, turn: int) -> None:
        """The turn's speech has begun (self.until is set first, so it is never
        neither pending nor speaking), or never will."""
        with self._lock:
            if self._pending == turn:
                self._pending = 0

    def _say(self, text: str, what: str, turn: int) -> None:
        try:
            self._speak(text, what, turn)
        finally:
            self._begun(turn)  # (Gave up: no speech, no player. Begun already: no change.)

    def _speak(self, text: str, what: str, turn: int) -> None:
        try:
            path = render(text, self.folder, self.models)
        except Exception as exc:
            self.error = f"Could not make speech: {exc}"
            log.warning(self.error)
            return
        length = seconds_of(path)
        deadline = time.monotonic() + DAEMON_WAIT
        port = self._reachy_port()
        while port is None and time.monotonic() < deadline and self._current(turn):
            time.sleep(0.25)  # A daemon still starting (the Spells page starts one).
            port = self._reachy_port()
        if not self._current(turn):
            return
        base = f"http://127.0.0.1:{port}/api/media" if port is not None else None
        if base and _post(f"{base}/play_sound", {"file": str(path.resolve())}):
            _post(f"{base}/wobbling/enable")
            self.via, self.what, self.error = "reachy", what, ""
            self.until = time.monotonic() + length
            self._begun(turn)
            time.sleep(length + 0.3)
            if self._current(turn) or not self.speaking:
                _post(f"{base}/wobbling/disable")
            return
        if shutil.which("afplay") is None:
            self.error = "No Reachy to speak through, and no laptop player either"
            return
        self.error = "" if base is None else "Reachy's speaker did not take it; the laptop says it instead"
        with self._lock:
            if turn != self._turn:  # (Not _current: that takes this same lock.)
                return
            self._afplay = play_on_laptop(path)
        self.via, self.what = "laptop", what
        self.until = time.monotonic() + length
        self._begun(turn)

    def _stop_playing(self) -> None:
        was_reachy = self.via == "reachy" and self.speaking
        self.until = 0.0
        with self._lock:
            player, self._afplay = self._afplay, None
        if player is not None and player.poll() is None:
            player.terminate()
        port = self._reachy_port()
        if was_reachy and port is not None:
            base = f"http://127.0.0.1:{port}/api/media"
            _post(f"{base}/stop_sound")
            _post(f"{base}/wobbling/disable")
