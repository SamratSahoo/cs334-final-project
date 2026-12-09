"""Rigid bodies (the Spells page's wands) on their way to the page."""

import math
from pathlib import Path

import pytest

from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import Engine
from orchestra.mocap.natnet import Marker, MocapFrame, RigidBody
from orchestra.mocap.replay import Recording
from orchestra.recorder import Recorder

PLACEHOLDERS = Path(__file__).resolve().parent.parent / "sounds"


def engine_with(up_axis: str) -> Engine:
    engine = Engine(Settings(), SoundBank(PLACEHOLDERS), persist=False)
    engine.set_up_axis(up_axis)
    return engine


def rotate(q, v):
    """Rotates v by the unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # v + 2w (q x v) + 2 q x (q x v)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (vx + 2 * (w * cx + ccx), vy + 2 * (w * cy + ccy), vz + 2 * (w * cz + ccz))


def test_bodies_reach_the_snapshot_y_up_in_a_z_up_room():
    engine = engine_with("z")
    # Turned 90 degrees about Motive's Z (up here): its local X points along +Y.
    s = math.sqrt(0.5)
    body = RigidBody(3, 1.0, 2.0, 1.5, 0.0, 0.0, s, s, tracked=True)
    engine.frames.append(MocapFrame(1, [], rigid_body_count=1, rigid_bodies=[body], received_at=10.0))
    engine.tick(10.0)
    [seen] = engine.snapshot(10.0)["mocap"]["bodies"]
    assert seen["id"] == 3 and seen["tracked"]
    # Height 1.5 m is the page's Y; Motive's Y becomes the page's -Z.
    assert seen["p"] == pytest.approx([1.0, 1.5, -2.0])
    # The body's local X, which pointed along Motive's +Y, points along the page's -Z.
    assert rotate(seen["q"], (1, 0, 0)) == pytest.approx((0, 0, -1), abs=1e-6)
    # And up stays up: the turn was about the vertical.
    assert rotate(seen["q"], (0, 0, 1)) == pytest.approx(rotate([0, 0, 0, 1], (0, 1, 0)), abs=1e-6)


def test_bodies_pass_through_unchanged_in_a_y_up_room_and_age_out():
    engine = engine_with("y")
    body = RigidBody(1, 0.2, 1.1, -0.4, 0.1, 0.2, 0.3, 0.927, tracked=False)
    engine.frames.append(MocapFrame(1, [], rigid_body_count=1, rigid_bodies=[body], received_at=20.0))
    engine.tick(20.0)
    [seen] = engine.snapshot(20.0)["mocap"]["bodies"]
    assert seen["p"] == pytest.approx([0.2, 1.1, -0.4])
    assert seen["q"] == pytest.approx([0.1, 0.2, 0.3, 0.927])
    assert not seen["tracked"]
    # Not seen for over 2 s: gone from what the page is sent.
    assert engine.snapshot(22.5)["mocap"]["bodies"] == []


def test_recordings_keep_rigid_bodies_for_replay(tmp_path):
    recorder = Recorder(tmp_path)
    recorder.start()
    for i in range(5):
        bodies = [RigidBody(1, 0.1 * i, 1.0, 0.0, tracked=True), RigidBody(2, 0.0, 1.2, 0.5, tracked=i != 2)]
        recorder.frame(100.0 + i / 100, MocapFrame(i + 1, [], rigid_body_count=2, rigid_bodies=bodies))
    recorder.frame(100.05, MocapFrame(6, []))  # A frame with none.
    recorder.stop()
    recording = Recording(recorder.path)
    recording.load()
    assert len(recording) == 6
    frame = recording.frame(3, 0.0)
    assert [b.id for b in frame.rigid_bodies] == [1, 2]
    assert frame.rigid_bodies[0].x == pytest.approx(0.3)
    assert recording.frame(2, 0.0).rigid_bodies[1].tracked is False
    assert recording.frame(5, 0.0).rigid_bodies == []


def _marker(body_id: int, index: int, x: float, y: float, z: float) -> Marker:
    # Motive labels a rigid body's markers with its Streaming ID in the high 16 bits.
    return Marker((body_id << 16) | index, x, y, z, labeled=True)


def _body_frames(engine: Engine, frames: list[tuple[list[RigidBody], list[Marker]]], t0: float = 30.0) -> dict:
    for i, (bodies, markers) in enumerate(frames):
        engine.frames.append(MocapFrame(i + 1, markers, rigid_body_count=len(bodies), rigid_bodies=bodies,
                                        received_at=t0 + i / 100))
    t = t0 + len(frames) / 100
    engine.tick(t)
    return {b["id"]: b for b in engine.snapshot(t)["mocap"]["bodies"]}


# The Dance Studio's wand 55 as Motive streamed it (2026-11-28): four markers
# along 14 cm, the farthest 9 mm off their line.
WAND_55 = [(-0.687, 0.491, 0.441), (-0.695, 0.496, 0.393), (-0.665, 0.488, 0.498), (-0.686, 0.489, 0.356)]
# A drone's markers, spread over its frame.
DRONE = [(0.0, 0.1, 0.0), (0.09, 0.1, 0.02), (0.1, 0.11, 0.1), (-0.02, 0.1, 0.07)]


def test_a_body_whose_markers_lie_in_a_line_is_told_apart_from_one_whose_spread():
    engine = engine_with("y")
    bodies = [RigidBody(55, -0.68, 0.49, 0.42), RigidBody(7, 0.05, 0.1, 0.05), RigidBody(9, 1.0, 1.0, 1.0)]
    markers = [_marker(55, i + 1, *p) for i, p in enumerate(WAND_55)]
    markers += [_marker(7, i + 1, *p) for i, p in enumerate(DRONE)]
    markers += [Marker(43321, 2.0, 1.0, 0.0)]  # A loose marker, of no rigid body.
    seen = _body_frames(engine, [(bodies, markers)] * 3)
    assert seen[55]["line"] is True and seen[55]["markers"] == 4
    assert seen[55]["length"] == pytest.approx(0.144, abs=0.002)
    assert seen[7]["line"] is False and seen[7]["markers"] == 4
    # No markers of its own came (as when Motive streams no labeled markers): not known.
    assert seen[9]["line"] is None and seen[9]["markers"] == 0


def test_a_shape_is_judged_at_the_most_markers_seen_and_one_bad_frame_does_not_flip_it():
    engine = engine_with("z")
    # A T: three markers in a line and one off to the side.
    tee = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0), (0.2, 0.0, 1.0), (0.1, 0.08, 1.0)]
    body = RigidBody(12, 0.1, 0.0, 1.0)
    whole = [_marker(12, i + 1, *p) for i, p in enumerate(tee)]
    seen = _body_frames(engine, [([body], whole)] * 5 + [([body], whole[:3])] * 5)
    # With the side marker hidden the rest look like a line; it is still not one.
    assert seen[12]["line"] is False and seen[12]["markers"] == 4

    engine = engine_with("y")
    wand = [_marker(55, i + 1, *p) for i, p in enumerate(WAND_55)]
    swapped = [_marker(55, i + 1, *p) for i, p in enumerate(DRONE)]  # One frame of mislabelled markers.
    seen = _body_frames(engine, [([RigidBody(55, 0, 0, 0)], wand)] * 10 + [([RigidBody(55, 0, 0, 0)], swapped)])
    assert seen[55]["line"] is True


def test_an_untracked_body_says_nothing_of_its_shape_and_a_new_stream_forgets_shapes():
    engine = engine_with("y")
    markers = [_marker(55, i + 1, *p) for i, p in enumerate(WAND_55)]
    seen = _body_frames(engine, [([RigidBody(55, 0, 0, 0, tracked=False)], markers)])
    assert seen[55]["line"] is None
    seen = _body_frames(engine, [([RigidBody(55, 0, 0, 0)], markers)], t0=31.0)
    assert seen[55]["line"] is True
    engine._reset_stream()  # As when the source changes or a replay starts.
    assert engine.body_shapes == {}
