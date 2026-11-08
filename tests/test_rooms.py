"""Each room's Motive streams its own way up: the Kitchen Z up, the Dance
Studio Y up. Session 20261107-231808 ran the Dance Studio with the Kitchen's
Z up saved. The wand's up-and-down waving read as forward and back, so the
drone's height ignored it, and Red's takeoff was never seen to rise, so after
5 s it was landed with no reason shown."""

import math
from pathlib import Path

import pytest

from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import Engine
from orchestra.mocap.natnet import Marker, MocapFrame
from orchestra.mocap.scene import SceneTracker
from orchestra.mocap.wand import UpAxisDetector
from orchestra.robots.drones import BIND_TIMEOUT, DroneFleet

from .test_formation import kitchen_frame

SOUNDS = Path(__file__).resolve().parent.parent / "sounds"
RATE = 120

# Raw Motive positions from the Dance Studio session's first frame.
RED = [(-0.65371, 0.02239, -0.41592), (-0.65396, 0.0235, -0.45681),
       (-0.64336, 0.02248, -0.43957), (-0.66372, 0.02653, -0.43827)]
PARKED = [(-3.42095, 0.03063, 0.26256), (-3.38093, 0.02857, 0.24985), (-3.40063, 0.02061, 0.26274),
          (-3.56753, 0.03699, 0.28114), (-3.52715, 0.02802, 0.26126), (-3.54965, 0.03039, 0.27191)]
WAND = [(-2.70977, 0.66638, 1.02788), (-2.6426, 0.69012, 1.00953)]
STRAY = (-3.02288, 0.75233, 1.42678)


def dance_frame(t: float = 0.0, lift: float = 0.0, wave: float = 0.0) -> list[Marker]:
    """Motive Y up, as the Dance Studio streams it: Red on its own, two drones
    with no controller parked side by side, the wand held at waist height, and
    one stray marker."""
    markers = [Marker(100 + i, x, y + lift, z) for i, (x, y, z) in enumerate(RED)]
    markers += [Marker(200 + i, x, y, z) for i, (x, y, z) in enumerate(PARKED)]
    bob = wave * math.sin(4 * t)
    markers += [Marker(300 + i, x, y + bob, z) for i, (x, y, z) in enumerate(WAND)]
    return markers + [Marker(400, *STRAY)]


def detect(frames) -> str | None:
    detector = UpAxisDetector()
    return next((axis for axis in map(detector.update, frames) if axis), None)


def stream(engine: Engine, frames: list[list[Marker]], start: float = 100.0) -> float:
    now = start
    for i, markers in enumerate(frames):
        now = start + i / RATE
        engine.frames.append(MocapFrame(i + 1, markers, received_at=now))
        engine.tick(now)
    return now


def engine_with(up_axis: str) -> Engine:
    # The wand's length saved, as it was: the wand is tracked from the first frame.
    return Engine(Settings(up_axis=up_axis, wand_length=0.0743), SoundBank(SOUNDS), persist=False)


def test_the_kitchen_reads_z_up_and_the_dance_studio_y_up():
    assert detect(kitchen_frame(i / RATE) for i in range(240)) == "z"
    assert detect(dance_frame(i / RATE) for i in range(240)) == "y"


def test_a_wand_with_nothing_on_the_floor_decides_nothing():
    only_wand = ([m for m in dance_frame(i / RATE, wave=0.3) if m.id in (300, 301)] for i in range(600))
    assert detect(only_wand) is None


def test_the_dance_studio_is_read_the_right_way_up_after_the_kitchen():
    engine = engine_with("z")
    engine.drones.set_auto_fly(False)
    engine.drones.set_mode("wand")  # Height mode, following the wand.
    t = stream(engine, [dance_frame(i / RATE) for i in range(int(3.5 * RATE))])
    assert engine.settings.up_axis == "y"
    assert engine.settings_changed  # So the Setup page shows it.
    assert any("streams Y up" in notice for notice in engine.notices)
    # The wand reads at its real height, waist high, not 1 m along the floor.
    assert engine.wand.tracked and engine.wand.tip[1] == pytest.approx(0.69, abs=0.03)
    # Held still, it asks for mid-band. Heights read before the switch, mixed
    # in, once made it look like the bottom of its range.
    assert engine.drones.level == pytest.approx(0.5, abs=0.05)
    scene = engine.scene
    assert scene.captured and len(scene.drones) == 3 and scene.gita is None
    red = min(scene.drones, key=lambda d: abs(d.pos[0] + 0.655))
    assert red.pos[1] < 0.05  # On the floor.
    # And a takeoff is seen to rise.
    stream(engine, [dance_frame(i / RATE, lift=min(0.6, 0.8 * i / RATE)) for i in range(RATE)], start=t + 0.01)
    assert red.pos[1] - red.floor > 0.5


@pytest.mark.parametrize("saved", ["y", "z"])
def test_the_kitchen_is_read_z_up_whatever_was_saved(saved):
    engine = engine_with(saved)
    stream(engine, [kitchen_frame(i / RATE) for i in range(int(3.5 * RATE))])
    assert engine.settings.up_axis == "z"
    assert engine.settings_changed is (saved != "z")
    assert len(engine.scene.drones) == 3 and engine.scene.gita is not None


def test_an_axis_chosen_by_hand_is_not_overruled():
    engine = engine_with("y")
    engine.set_up_axis("z")
    stream(engine, [dance_frame(i / RATE) for i in range(2 * RATE)])
    assert engine.settings.up_axis == "z" and not engine.notices


def dance_scene(expected: int) -> SceneTracker:
    scene = SceneTracker(up_axis="y")
    scene.expected_drones = expected
    for i in range(240):
        scene.update(i / RATE, dance_frame(i / RATE))
    scene.capture()
    return scene


def test_a_wand_held_still_at_waist_height_is_not_taken_for_gita():
    scene = dance_scene(1)
    assert scene.gita is None
    assert "lying still" in scene.message
    assert sorted(m.id for m in scene.wand_markers(dance_frame(2.0))) == [300, 301]


def hidden_third_marker(t: float = 0.0) -> list[Marker]:
    """The Dance Studio with one parked drone's third marker hidden: what the
    capture saw in session 20261107-233858, leaving a still pair 4.2 cm apart
    on the floor."""
    return [m for m in dance_frame(t) if m.id not in (202, 300, 301)]


def waving_wand(t: float, start_id: int) -> list[Marker]:
    """The real wand, 7.4 cm long, waved up and down. Motive gave its markers
    fresh ids every few frames there, so they do too."""
    y = 0.95 + 0.3 * math.sin(2 * math.pi * 0.8 * t)
    ids = start_id + 2 * int(t * 30)
    return [Marker(ids, -2.0, y, 0.6), Marker(ids + 1, -2.0 + 0.0743, y, 0.6)]


def test_a_parked_drones_two_visible_markers_are_not_taken_for_a_resting_wand():
    for known in (None, 0.0743):
        scene = SceneTracker(up_axis="y")
        scene.expected_wand_length = known
        for i in range(240):
            scene.update(i / RATE, hidden_third_marker(i / RATE))
        scene.capture()
        assert scene.wand_length is None, known
        assert not [m for m in scene.wand_markers(hidden_third_marker()) if m.id in (200, 201)]


def test_the_wand_is_followed_not_a_still_pair_on_the_floor():
    engine = Engine(Settings(up_axis="y", wand_length=0.0743, origin=[-2.0, 0.95, 0.6]),
                    SoundBank(SOUNDS), persist=False)
    t = stream(engine, [hidden_third_marker(i / RATE) for i in range(int(3.5 * RATE))])
    assert engine.scene.captured
    heights = []
    for i in range(4 * RATE):
        now = t + (i + 1) / RATE
        markers = hidden_third_marker(now) + waving_wand(i / RATE, 90_000)
        engine.frames.append(MocapFrame(10_000 + i, markers, received_at=now))
        engine.tick(now)
        if engine.wand.tracked:
            heights.append(engine.wand.tip[1])
    assert len(heights) > 3 * RATE
    assert min(heights) > 0.6 and max(heights) > 1.2  # The wand's own rise and fall.


def test_the_tracker_will_not_take_a_pair_far_shorter_than_the_wand():
    from orchestra.mocap.wand import WandTracker
    tracker = WandTracker(up_axis="y", length=0.0743)
    floor_pair = [Marker(1, -3.421, 0.031, 0.263), Marker(2, -3.381, 0.029, 0.250)]  # 4.2 cm.
    assert tracker.update(0.0, floor_pair) is None


def test_never_recentred_onto_a_wand_lying_on_the_floor():
    engine = Engine(Settings(up_axis="y", wand_length=0.0743, origin=[-2.0, 1.0, 0.6]),
                    SoundBank(SOUNDS), persist=False)
    lying = [Marker(1, 1.5, 0.02, 1.5), Marker(2, 1.5 + 0.0743, 0.02, 1.5)]  # Far off, on the floor.
    stream(engine, [lying] * (5 * RATE))
    assert engine.settings.origin == [-2.0, 1.0, 0.6]


def height_fleet(count: int, scene: SceneTracker) -> DroneFleet:
    fleet = DroneFleet(Settings(drone_count=count))
    fleet.set_choreography("height")
    fleet.mode = "wand"
    fleet.kind = "usb"  # As if connected, checked against the mocap scene.
    fleet.world(scene, lambda: None)
    return fleet


def test_one_drone_takes_off_beside_two_parked_close_together():
    """The two parked drones, 0.15 m apart, have no controller: they never fly."""
    assert height_fleet(1, dance_scene(1))._crowded_start() is None


def test_two_drones_that_would_fly_too_close_are_still_refused():
    reason = height_fleet(2, dance_scene(2))._crowded_start()
    assert reason and "0.15 m apart" in reason


def test_a_drone_the_mocap_never_sees_rise_is_landed_and_the_page_says_why():
    fleet = height_fleet(1, dance_scene(1))
    link = fleet.units[0].link
    link.takeoff()
    fleet._binding[0] = 0.0
    fleet._bind(BIND_TIMEOUT + 0.1)
    assert link.state == "landing"
    assert "Red" in fleet.message and "never saw it rise" in fleet.message
