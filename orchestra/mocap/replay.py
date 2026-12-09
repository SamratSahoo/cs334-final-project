"""Play a recorded session's mocap back, as if Motive were streaming it again.

The frames go through the same pipeline as live ones (scene, wand, music,
robots), so a replay shows what the dashboard, as it is now, makes of that
performance. The engine keeps every robot in simulation while replaying.

Loading happens on a thread of its own and playback starts as soon as the
first frames are read, so even a session of hours plays at once; seeking
reaches as far as has been read so far.
"""

from __future__ import annotations

import bisect
import gzip
import json
import threading
import time
from array import array
from pathlib import Path
from typing import Callable

from .natnet import Marker, MocapFrame, RigidBody

SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
MAX_BURST = 240  # Frames handed over in one go after a stall, at most.
NAMES_FILE = "names.json"  # Names given to recordings, beside them; the files keep theirs.
MAX_NAME = 80


def load_names(folder: Path) -> dict[str, str]:
    try:
        names = json.loads((folder / NAMES_FILE).read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in names.items()} if isinstance(names, dict) else {}


def rename(folder: Path, file: str, name: str) -> None:
    """Give a recording a name; an empty one takes it away. Named recordings
    are kept when old sessions are cleared out."""
    path = resolve(folder, file)
    names = {k: v for k, v in load_names(folder).items() if (folder / k).exists()}
    name = " ".join(name.split())[:MAX_NAME]
    if name:
        names[path.name] = name
    else:
        names.pop(path.name, None)
    temporary = folder / (NAMES_FILE + ".tmp")
    temporary.write_text(json.dumps(names, indent=2) + "\n")
    temporary.replace(folder / NAMES_FILE)


def delete(folder: Path, file: str) -> None:
    """Remove a recording from disk, and its name."""
    path = resolve(folder, file)
    path.unlink()
    if path.name in load_names(folder):
        rename_all = {k: v for k, v in load_names(folder).items() if k != path.name}
        temporary = folder / (NAMES_FILE + ".tmp")
        temporary.write_text(json.dumps(rename_all, indent=2) + "\n")
        temporary.replace(folder / NAMES_FILE)


def list_sessions(folder: Path) -> list[dict]:
    """The recordings on disk, newest first."""
    names = load_names(folder)
    out = []
    for path in sorted(folder.glob("session-*.jsonl.gz"), reverse=True):
        try:
            stat = path.stat()
        except OSError:
            continue
        out.append({"file": path.name, "name": names.get(path.name, ""),
                    "bytes": stat.st_size, "modified": stat.st_mtime})
    return out


def resolve(folder: Path, name: str) -> Path:
    """A recording by file name, refusing anything outside the folder."""
    path = (folder / Path(name).name).resolve()
    if path.parent != folder.resolve() or not path.name.startswith("session-") or not path.exists():
        raise ValueError(f"no recording named {name!r}")
    return path


class Recording:
    """A session's mocap frames, packed tight: a three-hour session is over a
    million frames, which as Python lists would take gigabytes.

    Loading appends as it reads, so playback can start while the rest loads.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.times = array("d")  # Seconds from the first frame.
        self.numbers = array("q")
        self.starts = array("q", [0])  # Frame i's markers are [starts[i], starts[i+1]).
        self.ids = array("i")
        self.xyz = array("f")
        self.labeled = array("b")
        # Rigid bodies the same way: frame i's are [body_starts[i], body_starts[i+1]),
        # each an ID, a pose (x y z qx qy qz qw) and whether it was tracked.
        self.body_starts = array("q", [0])
        self.body_ids = array("i")
        self.body_pose = array("f")
        self.body_tracked = array("b")
        self.settings: dict = {}  # The calibration in force when it was recorded.
        self.loaded = False

    def __len__(self) -> int:
        return len(self.times)

    def load(self, stop: threading.Event | None = None) -> None:
        t0 = None
        try:
            with gzip.open(self.path, "rt", encoding="utf-8") as lines:
                for line in lines:
                    if stop is not None and stop.is_set():
                        return
                    # The 25-a-second states are most of each file and not needed here.
                    if line.startswith('{"k":"state"') or line.startswith('{"k":"notes"'):
                        continue
                    try:
                        e = json.loads(line)
                    except ValueError:
                        break  # A session cut off mid-line: keep what is there.
                    k = e.get("k")
                    if k == "frame":
                        t0 = e["t"] if t0 is None else t0
                        for m in e["m"]:
                            self.ids.append(int(m[0]))
                            self.xyz.extend((m[1], m[2], m[3]))
                            self.labeled.append(1 if m[4] else 0)
                        for body in e.get("r", ()):
                            self.body_ids.append(int(body[0]))
                            self.body_pose.extend(body[1:8])
                            self.body_tracked.append(1 if body[8] else 0)
                        self.body_starts.append(len(self.body_ids))
                        self.numbers.append(int(e["n"]))
                        self.starts.append(len(self.ids))
                        self.times.append(e["t"] - t0)  # Last, so a frame is whole once counted.
                    elif k == "config" and not self.settings:
                        self.settings = e.get("settings", {})
        except (EOFError, OSError):
            pass  # Still being written, or truncated by a crash.
        finally:
            self.loaded = True

    def frame(self, i: int, received_at: float) -> MocapFrame:
        a, b = self.starts[i], self.starts[i + 1]
        xyz = self.xyz
        markers = [Marker(id=self.ids[j], x=xyz[3 * j], y=xyz[3 * j + 1], z=xyz[3 * j + 2],
                          labeled=bool(self.labeled[j])) for j in range(a, b)]
        # Capture time from Motive's frame number, as live frames carry it:
        # recordings keep only when each frame arrived, and Wi-Fi delivers in
        # bursts, which read a normal movement as a leap (6 m/s and more).
        captured = (self.numbers[i] - self.numbers[0]) / self.capture_rate
        pose = self.body_pose
        bodies = [RigidBody(self.body_ids[j], *pose[7 * j : 7 * j + 7], tracked=bool(self.body_tracked[j]))
                  for j in range(self.body_starts[i], self.body_starts[i + 1])]
        return MocapFrame(number=self.numbers[i], markers=markers, rigid_body_count=len(bodies),
                          rigid_bodies=bodies, motive_timestamp=captured, received_at=received_at)

    @property
    def capture_rate(self) -> float:
        """Motive frames per second, from the recording itself."""
        n = len(self.times)
        if n > 200 and self.times[n - 1] > 2.0:
            return max(1.0, (self.numbers[n - 1] - self.numbers[0]) / self.times[n - 1])
        return 100.0

    @property
    def duration(self) -> float:
        return self.times[-1] if self.times else 0.0


class ReplaySource:
    """A mocap source with a transport: play, pause, seek and speed."""

    def __init__(self, path: Path, on_frame: Callable[[MocapFrame], None]) -> None:
        self.path = path
        self.on_frame = on_frame
        self.name = load_names(path.parent).get(path.name, "")
        self.recording: Recording | None = None
        self.loading = True
        self.error: str | None = None
        self.playing = True
        self.speed = 1.0
        self.position = 0.0  # Seconds into the recording.
        self.seeked = False  # Set on a jump, so the engine can forget the past.
        self._index = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="replay", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    # Transport.

    def set_playing(self, playing: bool) -> None:
        with self._lock:
            if playing and self.recording and self.position >= self.recording.duration:
                self._seek(0.0)  # Play again from the top.
            self.playing = playing

    def set_speed(self, speed: float) -> None:
        self.speed = min(SPEEDS, key=lambda s: abs(s - speed))

    def seek(self, seconds: float) -> None:
        with self._lock:
            self._seek(seconds)

    def _seek(self, seconds: float) -> None:
        if self.recording is None:
            return
        r = self.recording
        self.position = max(0.0, min(float(seconds), r.duration))
        self._index = bisect.bisect_left(r.times, self.position, hi=len(r))
        self.seeked = True

    def status(self) -> dict:
        r = self.recording
        return {
            "file": self.path.name,
            "name": self.name,
            "loading": self.loading,
            "error": self.error,
            "playing": self.playing and not self.loading,
            "speed": self.speed,
            "position": self.position,
            "duration": r.duration if r else 0.0,
            "frames": len(r) if r else 0,
            "calibrated": bool(r and r.settings),
        }

    # The thread.

    def _run(self) -> None:
        recording = Recording(self.path)
        self.recording = recording
        loader = threading.Thread(target=self._load, args=(recording,), name="replay-load", daemon=True)
        loader.start()

        last = time.monotonic()
        while not self._stop.is_set():
            time.sleep(1 / 240)
            now = time.monotonic()
            step, last = now - last, now
            if self.loading and len(recording) == 0:
                continue  # Nothing read yet.
            due = []
            with self._lock:
                if not self.playing or self.error:
                    continue
                count = len(recording)
                times = recording.times
                end_time = times[count - 1]
                self.position = min(self.position + step * self.speed, end_time)
                end = bisect.bisect_right(times, self.position, lo=self._index, hi=count)
                start = max(self._index, end - MAX_BURST)
                # Each frame stamped as if it had just arrived at its own moment,
                # so speeds and beat timing come out as they were (times speed).
                due = [(i, now - (self.position - times[i]) / self.speed) for i in range(start, end)]
                self._index = end
                if self.position >= end_time and not self.loading:
                    self.playing = False
            for i, at in due:
                self.on_frame(recording.frame(i, at))

    def _load(self, recording: Recording) -> None:
        try:
            recording.load(self._stop)
        except Exception as exc:  # A corrupt file is a message, not a crash.
            self.error = f"Could not read {self.path.name}: {exc}"
        if not len(recording) and not self.error:
            self.error = f"{self.path.name} has no mocap frames"
        self.loading = False
