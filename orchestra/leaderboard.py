"""The Spells leaderboard: each timed round's points and its Leviosa photo.

Kept on disk so a round is never lost to a closed browser tab: a JSON list of
entries, and beside it one JPEG per entry that has a photo. Written whole and
swapped in, so a crash mid-write leaves the last good list.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

ENTRIES_FILE = "entries.json"
MAX_PHOTO_BYTES = 3 * 1024 * 1024
JPEG_MAGIC = b"\xff\xd8\xff"


def _count(value: object, name: str, top: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= top:
        raise ValueError(f"{name} must be a number from 0 to {top}")
    return int(value)


class Leaderboard:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()

    @property
    def _file(self) -> Path:
        return self.folder / ENTRIES_FILE

    def _read(self) -> list[dict]:
        try:
            entries = json.loads(self._file.read_text())
        except (OSError, ValueError):
            return []
        return entries if isinstance(entries, list) else []

    def _write(self, entries: list[dict]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self._file.with_suffix(".tmp")
        temporary.write_text(json.dumps(entries, indent=1) + "\n")
        temporary.replace(self._file)

    def entries(self) -> list[dict]:
        """Best first: most points, then whoever got there first."""
        with self._lock:
            entries = self._read()
        return sorted(entries, key=lambda e: (-e.get("points", 0), e.get("at", 0)))

    def add(self, points: object, hoops: object, mana: object, players: object, seconds: object,
            photo: bytes | None) -> dict:
        if photo is not None and (len(photo) > MAX_PHOTO_BYTES or not photo.startswith(JPEG_MAGIC)):
            raise ValueError("the photo must be a JPEG of at most 3 MB")
        entry = {
            "id": secrets.token_hex(6),
            "points": _count(points, "points", 100_000),
            "hoops": _count(hoops, "hoops", 10_000),
            "mana": _count(mana, "mana", 100_000),
            "players": _count(players, "players", 2) or 1,
            "seconds": _count(seconds, "seconds", 3600),
            "at": time.time(),
            "photo": photo is not None,
        }
        with self._lock:
            if photo is not None:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.photo_path(entry["id"]).write_bytes(photo)
            entries = self._read()
            entries.append(entry)
            self._write(entries)
        return entry

    def photo_path(self, entry_id: str) -> Path:
        if not entry_id.isalnum():
            raise ValueError("no such entry")
        return self.folder / f"{entry_id}.jpg"

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            entries = self._read()
            kept = [e for e in entries if e.get("id") != entry_id]
            if len(kept) == len(entries):
                return False
            self._write(kept)
            self.photo_path(entry_id).unlink(missing_ok=True)
        return True

    def clear(self) -> int:
        """Remove every entry and every photo; returns how many entries there were."""
        with self._lock:
            count = len(self._read())
            self._write([])
            # The folder is the leaderboard's own, so any JPEG in it is a photo,
            # including one left behind by a write that failed partway.
            for photo in self.folder.glob("*.jpg"):
                photo.unlink(missing_ok=True)
        return count
