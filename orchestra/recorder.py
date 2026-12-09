"""A flight recorder: everything that happens in a session, for debugging later.

Recording starts and stops from the dashboard's Record button; each recording
is one gzip-compressed JSON-lines file,
``.orchestra/logs/session-<date>-<time>.jsonl.gz``. One line per event:

    {"k": "frame",  "t": ..., "n": frame number, "m": [[id, x, y, z, labeled], ...]}
                    every mocap frame, raw Motive coordinates, as it arrives
    {"k": "state",  "t": ..., "s": {...}}   the dashboard's full state, 25 a second
    {"k": "cmd",    "t": ..., "c": {...}}   every command from the page (buttons, sliders)
    {"k": "notes",  "t": ..., "n": [...]}   notes the composer played
    {"k": "note",   "t": ..., "text": ...}  notices shown on the page
    {"k": "config", "t": ..., "settings": {...}}   at the start and on each change
    {"k": "spells", "t": ..., "e": {...}}   the Spells page's own state and events:
                    its wands, strokes (3D points, what they read as), outcomes,
                    the game and the round (see frontend/src/spells/engine.ts)

``t`` is the engine's monotonic clock, the one every state timestamp uses.
Writing happens on a thread of its own, so a slow disk never holds up the
engine; if the queue ever backs up, frames are dropped before anything else.

Read one with ``uv run python scripts/analyze_log.py <file>``.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import queue
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

KEEP_SESSIONS = 20
QUEUE_LIMIT = 20000


def _clean(value):
    """JSON-safe: numpy numbers and arrays to plain ones, NaN and inf to None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    if hasattr(value, "item"):
        return _clean(value.item())
    return value


class Recorder:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.path: Path | None = None
        self.on = False
        self.events = 0
        self.dropped = 0
        self.started: float | None = None  # time.monotonic() when this recording began.
        self._queue: queue.Queue = queue.Queue(maxsize=QUEUE_LIMIT)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self.on:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / time.strftime("session-%Y%m%d-%H%M%S.jsonl.gz")
        self.events = self.dropped = 0
        self.started = time.monotonic()
        self.on = True
        self._thread = threading.Thread(target=self._write, name="recorder", daemon=True)
        self._thread.start()
        self._prune()

    def stop(self) -> None:
        if not self.on:
            return
        self.on = False
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=3)
        self._thread = None

    def _put(self, event: dict, droppable: bool = False) -> None:
        if not self.on:
            return
        try:
            if droppable and self._queue.qsize() > QUEUE_LIMIT // 2:
                raise queue.Full
            self._queue.put_nowait(event)
        except queue.Full:
            self.dropped += 1

    # What gets recorded.

    def frame(self, t: float, frame) -> None:
        entry = {"k": "frame", "t": t, "n": frame.number,
                 "m": [[m.id, round(m.x, 5), round(m.y, 5), round(m.z, 5), int(m.labeled)] for m in frame.markers]}
        if frame.rigid_bodies:
            entry["r"] = [[b.id, round(b.x, 5), round(b.y, 5), round(b.z, 5), round(b.qx, 5), round(b.qy, 5),
                           round(b.qz, 5), round(b.qw, 5), int(b.tracked)] for b in frame.rigid_bodies]
        self._put(entry, droppable=True)

    def state(self, t: float, snapshot: dict) -> None:
        self._put({"k": "state", "t": t, "s": snapshot})

    def command(self, t: float, message: dict) -> None:
        self._put({"k": "cmd", "t": t, "c": message})

    def notes(self, t: float, notes: list[dict]) -> None:
        if notes:
            self._put({"k": "notes", "t": t, "n": notes}, droppable=True)

    def notice(self, t: float, text: str) -> None:
        self._put({"k": "note", "t": t, "text": text})

    def spells(self, t: float, event: dict) -> None:
        # Its periodic state may be dropped if the disk falls behind; its events not.
        self._put({"k": "spells", "t": t, "e": event}, droppable=event.get("what") == "state")

    def config(self, t: float, settings: dict) -> None:
        self._put({"k": "config", "t": t, "settings": settings})

    def status(self) -> dict:
        return {"on": self.on, "file": self.path.name if self.path else None,
                "events": self.events, "dropped": self.dropped,
                "since": self.started if self.on else None}

    # The writing thread.

    def _write(self) -> None:
        assert self.path is not None
        try:
            with gzip.open(self.path, "wt", encoding="utf-8", compresslevel=5) as out:
                while True:
                    event = self._queue.get()
                    if event is None:
                        break
                    out.write(json.dumps(_clean(event), separators=(",", ":")) + "\n")
                    self.events += 1
                    if self.events % 2000 == 0:
                        out.flush()  # A crash still leaves most of the session.
        except OSError as exc:
            log.warning("Recording stopped: %s", exc)
            self.on = False

    def _prune(self) -> None:
        """Keep the newest sessions, and every one that has been given a name."""
        try:
            named = set(json.loads((self.folder / "names.json").read_text()))
        except (OSError, ValueError, TypeError):
            named = set()
        sessions = sorted(p for p in self.folder.glob("session-*.jsonl.gz") if p.name not in named)
        for old in sessions[:-KEEP_SESSIONS]:
            try:
                old.unlink()
            except OSError:
                pass
