"""Runs the whole loop on simulated frames, in virtual time."""

import time
from pathlib import Path

import numpy as np
import pytest

from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import STREAM_SILENT_SECONDS, Engine
from orchestra.mocap.natnet import Marker, MocapFrame
from orchestra.mocap.sim import RATE_HZ, SimulatedConductor

PLACEHOLDERS = Path(__file__).resolve().parent.parent / "sounds"
DT = 1.0 / RATE_HZ


@pytest.fixture
def engine() -> Engine:
    return Engine(Settings(), SoundBank(PLACEHOLDERS), persist=False)


def conduct_for(engine: Engine, seconds: float, start: float = 100.0, bpm: float = 96.0) -> float:
    """Feed frames and tick in lockstep, as the live threads would."""
    conductor = SimulatedConductor(lambda _: None, seed=1)
    conductor.bpm = bpm
    frames = int(seconds * RATE_HZ)
    for i in range(frames):
        now = start + i * DT
        markers = conductor.markers_at(now, DT)
        engine.frames.append(MocapFrame(i + 1, markers, received_at=now))
        engine.tick(now)
    return start + frames * DT


def test_placeholder_sounds_cover_every_role(engine):
    roles = {(s.section, s.role) for s in engine.bank.samples}
    assert {(section, role) for section in ("drones", "gita") for role in ("hit", "tone", "texture")} <= roles


def test_conducting_starts_the_music_and_produces_notes(engine):
    conduct_for(engine, 8.0)
    assert engine.music.playing
    assert engine.music.bpm == pytest.approx(96, rel=0.08)
    notes, beats = engine.take_events()
    assert len(notes) > 40
    assert len(beats) > 8
    assert {note["sec"] for note in notes} == {"drones", "gita"}


def test_silent_stream_stops_the_music_and_any_wand_driven_robot(engine):
    engine.gita.set_style("steer")
    engine.gita.set_mode("wand")
    now = conduct_for(engine, 6.0)
    assert engine.music.playing

    for i in range(300):
        engine.tick(now + i * 0.01)

    assert engine.wand.tracked is False
    assert engine.music.playing is False
    assert engine.gita.gate.output == (0.0, 0.0)
    assert engine.latest_markers == []
    assert now + STREAM_SILENT_SECONDS < now + 3.0


def deliver_in_bursts(engine: Engine, burst: int, seconds: float = 12.0) -> dict:
    """Feed frames in clumps read off the socket microseconds apart, like Wi-Fi."""
    conductor = SimulatedConductor(lambda _: None, seed=1)
    conductor.bpm = 96.0
    speeds, beats, number = [], [], 0
    for clump in range(int(seconds * RATE_HZ / burst)):
        arrival = 100.0 + (clump + 1) * burst * DT
        for i in range(burst):
            number += 1
            captured = (number - 1) * DT
            engine.frames.append(
                MocapFrame(
                    number,
                    conductor.markers_at(captured, DT),
                    motive_timestamp=captured,
                    received_at=arrival + i * 20e-6,
                )
            )
        engine.tick(arrival)
        beats += engine.take_events()[1]
        if number > 240:
            speeds.append(engine.wand.speed)
    intervals = np.diff([beat["t"] for beat in beats])
    return {"peak": max(speeds), "jitter": float(np.std(intervals))}


def test_wifi_bursts_do_not_distort_the_measured_motion():
    """Bursts must look like even delivery, or speed and timing are corrupted."""
    bank = SoundBank(PLACEHOLDERS)
    even = deliver_in_bursts(Engine(Settings(), bank, persist=False), burst=1)
    burst = deliver_in_bursts(Engine(Settings(), bank, persist=False), burst=6)
    assert burst["peak"] == pytest.approx(even["peak"], rel=0.05)
    assert burst["jitter"] == pytest.approx(even["jitter"], abs=0.002)


def test_dropped_frames_are_counted(engine):
    markers = [Marker(1, 0, 1.6, 0.5), Marker(2, 0, 1.3, 0.4)]
    for number in (1, 2, 6):
        engine.frames.append(MocapFrame(number, markers, received_at=100.0 + number * DT))
    engine.tick(100.1)
    assert engine.dropped_frames == 3


def shake(engine, freq=5.0, amplitude=0.2, seconds=1.5, start=100.0):
    """Feed fast vertical wand shakes through the engine, like a flourish gesture."""
    import math

    frames = int(seconds * RATE_HZ)
    for i in range(frames):
        t = start + i * DT
        y = 1.3 + amplitude * math.sin(2 * math.pi * freq * t)
        markers = [Marker(1, 0.0, y + 0.05, 0.5), Marker(2, 0.0, y - 0.05, 0.4)]
        engine.frames.append(MocapFrame(i + 1, markers, received_at=t))
        engine.tick(t)
    return start + frames * DT


def test_fast_shake_triggers_a_flourish_when_conducting(engine):
    engine.gita.set_mode("wand")
    engine.reachy.set_mode("wand")
    shake(engine)
    assert engine.gita.spinning
    assert ("flourish_dance", None) in list(engine.reachy._jobs.queue)
    assert engine.last_flourish is not None
    assert engine.snapshot(engine.wand.t)["flourish"] is True


def test_no_flourish_when_the_robots_are_off(engine):
    shake(engine)  # robots default to off
    assert not engine.gita.spinning
    assert engine.last_flourish is None


def test_gentle_conducting_does_not_flourish(engine):
    engine.gita.set_mode("wand")
    engine.reachy.set_mode("wand")
    shake(engine, freq=1.5, amplitude=0.15, seconds=4.0)
    assert not engine.gita.spinning
    assert engine.last_flourish is None


def test_emergency_stop_reaches_both_robots(engine):
    engine.gita.set_mode("wand")
    engine.reachy.set_mode("wand")
    engine.emergency_stop()
    assert engine.estopped
    assert engine.gita.mode == "off"
    assert engine.reachy.mode == "off"
    engine.clear_stop()
    assert not engine.estopped
    assert engine.gita.set_mode("teleop")


def test_stop_silences_the_music_and_clearing_it_brings_it_back(engine):
    now = conduct_for(engine, 6.0)
    engine.take_events()
    engine.emergency_stop()
    now = conduct_for(engine, 2.0, start=now)
    assert engine.take_events()[0] == []
    assert engine.snapshot(now)["music"]["playing"] is False

    engine.clear_stop()
    conduct_for(engine, 2.0, start=now)
    assert engine.take_events()[0]


def test_the_music_holds_while_reachy_explains_the_game_then_fades_back_in(engine):
    """The Spells page's tutorial is heard on its own: no music from Start
    until Reachy has finished (or been skipped), then the piece from its top,
    from nothing up."""
    def idle(seconds: float, start: float) -> tuple[list[dict], float]:
        steps = int(seconds / 0.01)
        for i in range(steps):
            engine.tick(start + i * 0.01)
        return engine.take_events()[0], start + steps * 0.01

    notes, now = idle(4.0, 100.0)
    assert notes  # The music plays even with no one conducting.
    loud = max(n["g"] for n in notes)

    engine.speaker.until = time.monotonic() + 60.0  # Reachy is saying the tutorial.
    notes, now = idle(3.0, now)
    assert notes == []

    engine.speaker.stop()  # Said (or skipped).
    first, now = idle(0.6, now)
    assert first and max(n["g"] for n in first) < 0.5 * loud  # Fading in, not straight back at full.
    later, now = idle(8.0, now)
    assert max(n["g"] for n in later) > 0.8 * loud


def test_closing_the_last_tab_releases_the_robots(engine):
    engine.gita.set_mode("teleop")
    engine.reachy.set_mode("wand")
    engine.clients_gone()
    assert engine.gita.mode == "off"
    assert engine.reachy.mode == "off"


def test_calibrate_needs_a_wand_in_view(engine):
    assert engine.calibrate() is False
    conduct_for(engine, 0.5)
    assert engine.calibrate() is True


def test_snapshot_is_plain_json(engine):
    import json

    conduct_for(engine, 1.0)
    json.dumps(engine.snapshot(101.0))
    json.dumps(engine.config())


def test_settings_survive_a_save_and_load(tmp_path):
    from orchestra.config import load_settings, save_settings

    path = tmp_path / "settings.json"
    save_settings(Settings(motive_ip="10.0.0.9", gita_robot=3), path)
    loaded = load_settings(path)
    assert loaded.motive_ip == "10.0.0.9"
    assert loaded.gita_robot == 3


def test_corrupt_settings_fall_back_to_defaults(tmp_path):
    from orchestra.config import load_settings

    path = tmp_path / "settings.json"
    path.write_text("{ not json")
    assert load_settings(path).mocap_source == "sim"


def test_the_wand_ends_are_put_right_from_how_it_moves(engine):
    """Held tip-down, the higher marker (taken as the tip) is really the butt."""
    import math

    from orchestra.mocap.natnet import Marker

    t = 100.0
    for i in range(int(5 * 120)):
        t += 1 / 120
        swing = 0.3 * math.sin(2 * math.pi * 1.5 * t)
        # The hand end stays nearly still, high; the tip swings, below it.
        hand = (0.0 + 0.02 * swing, 1.40, 0.5)
        tip = (0.0 + swing, 1.33, 0.5)
        engine.frames.append(MocapFrame(i + 1, [Marker(1, *hand), Marker(2, *tip)], received_at=t))
        engine.tick(t)
    assert engine.tracker.last is not None
    assert engine.tracker.last.tip[1] < engine.tracker.last.butt[1]  # The low, swinging end is the tip.
    assert any("Swapped" in n for n in engine.notices)


def test_circles_reach_the_drones_and_the_music(engine, monkeypatch):
    from orchestra.conductor.gesture import WandFeatures
    from orchestra.mocap.natnet import Marker, MocapFrame

    flips = []
    monkeypatch.setattr(engine.drones, "backflip", lambda t, conductor: flips.append(t) or ["Red"])
    circling = WandFeatures(t=1.0, tracked=True, tip=(0.0, 1.3, 0.5), circling=True, circle=True)
    monkeypatch.setattr(engine.analyzer, "update", lambda pose: circling)
    import numpy as np
    from orchestra.mocap.wand import WandPose
    pose = WandPose(t=1.0, tip=np.array((0.0, 1.3, 0.5)), butt=np.array((0.0, 1.2, 0.45)), visible=2)
    monkeypatch.setattr(engine.tracker, "update", lambda t, markers: pose)
    engine.frames.append(MocapFrame(number=1, markers=[Marker(1, 0.0, 1.3, 0.5)], received_at=1.0))
    engine.tick(1.0)
    assert flips == [1.0]
    assert engine.sequencer.fancy
    assert engine.snapshot(1.0)["circling"] is True
    assert any("Backflip" in n for n in engine.notices)
