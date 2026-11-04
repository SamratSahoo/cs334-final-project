import time
from pathlib import Path

import pytest

from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import Engine
from orchestra.mocap.natnet import Marker, MocapFrame
from orchestra.mocap.replay import Recording, ReplaySource, list_sessions, resolve
from orchestra.mocap.sim import SimulatedConductor
from orchestra.recorder import Recorder


def record(folder: Path, seconds: float = 3.0, settings: dict | None = None) -> Path:
    """A session made by the real recorder: the simulated conductor's frames."""
    recorder = Recorder(folder)
    recorder.start()
    recorder.config(0.0, settings or {"origin": [0.1, 1.2, 0.3], "forward": [0, 0, 1], "up_axis": "y", "wand_length": None})
    sim = SimulatedConductor(lambda f: None, seed=1)
    dt = 1 / 120
    for i in range(int(seconds * 120)):
        frame = MocapFrame(number=i + 1, markers=sim.markers_at(i * dt, dt), received_at=100.0 + i * dt)
        recorder.frame(frame.received_at, frame)
        if i % 5 == 0:
            recorder.state(frame.received_at, {"big": list(range(50))})
    recorder.stop()
    return recorder.path


def wait(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_recording_reads_frames_compactly_and_skips_states(tmp_path):
    path = record(tmp_path)
    r = Recording(path)
    r.load()
    assert len(r) == 360
    assert r.duration == pytest.approx(359 / 120)
    assert r.settings["up_axis"] == "y"
    frame = r.frame(10, 5.0)
    assert frame.number == 11 and frame.markers and frame.received_at == 5.0


def test_a_truncated_recording_still_plays(tmp_path):
    path = record(tmp_path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    r = Recording(path)
    r.load()
    assert 0 < len(r) < 360 and r.loaded


def test_only_recordings_in_the_folder_can_be_opened(tmp_path):
    path = record(tmp_path)
    assert [s["file"] for s in list_sessions(tmp_path)] == [path.name]
    assert resolve(tmp_path, path.name) == path.resolve()
    for name in ("../settings.json", "nope.jsonl.gz", "session-missing.jsonl.gz"):
        with pytest.raises(ValueError):
            resolve(tmp_path, name)


def test_source_plays_in_time_and_can_seek_pause_and_change_speed(tmp_path):
    frames: list[MocapFrame] = []
    source = ReplaySource(record(tmp_path), frames.append)
    source.start()
    try:
        assert wait(lambda: len(frames) > 20)
        # Frames arrive at about the recorded rate, stamped a frame apart.
        gaps = [b.received_at - a.received_at for a, b in zip(frames[-10:], frames[-9:])]
        assert sum(gaps) / len(gaps) == pytest.approx(1 / 120, rel=0.2)
        source.set_playing(False)
        time.sleep(0.05)
        count = len(frames)
        time.sleep(0.1)
        assert len(frames) == count
        source.seek(2.5)
        assert source.seeked and source.position == pytest.approx(2.5)
        source.set_speed(3.7)
        assert source.speed == 4.0
        source.set_playing(True)
        assert wait(lambda: not source.playing)  # Ran to the end and stopped there.
        assert source.position == pytest.approx(source.recording.duration)
        source.set_playing(True)  # Play again starts from the top.
        assert source.position < 0.5
    finally:
        source.stop()


def test_replay_runs_the_current_pipeline_in_simulation_and_puts_things_back(tmp_path):
    engine = Engine(Settings(), SoundBank(tmp_path / "sounds"), persist=False)
    engine.log_dir = tmp_path
    engine.settings.origin = [9.0, 9.0, 9.0]
    engine.set_mocap_source("sim")
    path = record(tmp_path)
    engine.start_replay(path.name)
    try:
        assert engine.replaying
        assert engine.drones.kind == "sim" and engine.gita.link.kind == "sim"
        with pytest.raises(ValueError):
            engine.set_all_links(True)
        tracked = False
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            engine.tick(time.monotonic())
            tracked |= engine.wand.tracked
            time.sleep(0.01)
        snapshot = engine.snapshot(time.monotonic())
        assert snapshot["mocap"]["source"] == "replay"
        assert snapshot["replay"]["file"] == path.name
        assert tracked  # The wand is found by today's tracker in yesterday's frames.
        assert engine.settings.origin == [0.1, 1.2, 0.3]  # Borrowed from the recording.
    finally:
        engine.end_replay()
    assert not engine.replaying
    assert isinstance(engine.source, SimulatedConductor)
    assert engine.settings.origin == [9.0, 9.0, 9.0]
    engine.stop()


def test_recordings_can_be_named_and_named_ones_survive_clearing_out(tmp_path):
    from orchestra.mocap.replay import load_names, rename
    from orchestra.recorder import KEEP_SESSIONS

    old = record(tmp_path, seconds=0.1)
    rename(tmp_path, old.name, "  First   good take ")
    assert load_names(tmp_path) == {old.name: "First good take"}
    assert list_sessions(tmp_path)[0]["name"] == "First good take"
    for i in range(KEEP_SESSIONS + 1):
        (tmp_path / f"session-29990101-0000{i:02d}.jsonl.gz").write_bytes(b"")
    Recorder(tmp_path)._prune()
    assert old.exists()  # Named, so kept, though it is the oldest.
    rename(tmp_path, old.name, "")
    assert load_names(tmp_path) == {}
    with pytest.raises(ValueError):
        rename(tmp_path, "../escape.jsonl.gz", "x")


def test_a_recording_can_be_deleted_with_its_name(tmp_path):
    from orchestra.mocap.replay import delete, load_names, rename

    path = record(tmp_path, seconds=0.1)
    rename(tmp_path, path.name, "Take")
    delete(tmp_path, path.name)
    assert not path.exists() and load_names(tmp_path) == {}
    with pytest.raises(ValueError):
        delete(tmp_path, "../settings.json")
