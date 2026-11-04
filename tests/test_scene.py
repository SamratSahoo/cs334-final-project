"""The scene tracker against what the Kitchen's markers actually do:
ghost markers flickering in and out, markers dropping out, robots moving."""

import math

import numpy as np
import pytest

from orchestra.mocap.natnet import Marker
from orchestra.mocap.scene import SceneTracker

RATE = 120


def gita_markers(x, y, yaw=0.0, drop=(), first_id=200):
    """Gita's four steady markers (Motive z-up), turned by yaw about vertical."""
    layout = [(0.0, 0.10), (0.0, -0.07), (0.04, 0.0), (-0.05, 0.16)]
    heights = [0.49, 0.44, 0.47, 0.48]
    out = []
    for k, ((dx, dy), h) in enumerate(zip(layout, heights)):
        if k in drop:
            continue
        # Turn in the room frame (Y up, as the Stage draws it), then back to
        # Motive's z-up: room (x, z) is Motive (x, -y).
        rx, rz = dx, -dy
        c, s = math.cos(yaw), math.sin(yaw)
        tx, tz = c * rx + s * rz, -s * rx + c * rz
        out.append(Marker(first_id + k, x + tx, y - tz, h))
    return out


def drone_markers(x, y, z=0.035, first_id=100):
    offsets = [(0, 0.02), (0.02, 0), (0, -0.02), (-0.015, 0.005)]
    return [Marker(first_id + k, x + dx, y + dy, z) for k, (dx, dy) in enumerate(offsets)]


def ghosts(rng, x, y, n=3):
    """Short-lived reflections near Gita, each with a fresh id."""
    return [Marker(9000 + int(rng.integers(1e6)), x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2),
                   rng.uniform(0.3, 0.6)) for _ in range(int(rng.integers(0, n + 1)))]


def captured(gx=0.29, gy=0.55):
    scene = SceneTracker(up_axis="z")
    for i in range(int(2.2 * RATE)):
        scene.update(i / RATE, gita_markers(gx, gy) + drone_markers(1.18, 0.42) + drone_markers(2.11, 0.31, first_id=110))
    scene.capture()
    assert scene.gita is not None and len(scene.drones) == 2
    return scene, 2.2


def test_ghost_markers_do_not_move_gita():
    scene, t = captured()
    rng = np.random.default_rng(0)
    start = scene.gita.pos.copy()
    worst = 0.0
    for i in range(3 * RATE):
        t += 1 / RATE
        scene.update(t, gita_markers(0.29, 0.55) + ghosts(rng, 0.29, 0.55))
        worst = max(worst, float(np.linalg.norm(scene.gita.pos - start)))
    assert worst < 0.005


def test_markers_dropping_in_and_out_do_not_shift_the_centre():
    scene, t = captured()
    rng = np.random.default_rng(1)
    start = scene.gita.pos.copy()
    worst = 0.0
    for i in range(3 * RATE):
        t += 1 / RATE
        drop = tuple(k for k in range(4) if rng.random() < 0.5)
        if len(drop) == 4:
            drop = drop[:3]
        scene.update(t, gita_markers(0.29, 0.55, drop=drop))
        worst = max(worst, float(np.linalg.norm(scene.gita.pos - start)))
        assert scene.gita.tracked(t)
    assert worst < 0.01


def test_gitas_turn_is_followed_and_reported():
    scene, t = captured()
    for i in range(2 * RATE):
        t += 1 / RATE
        yaw = 0.5 * math.pi * min(1.0, i / RATE)  # Turn a quarter over a second.
        scene.update(t, gita_markers(0.29, 0.55, yaw=yaw))
    assert scene.gita.yaw == pytest.approx(math.pi / 2, abs=0.05)
    # The centre is where the markers' centre really is, after the turn.
    from orchestra.mocap.wand import to_room

    centre = np.mean([to_room(m, "z") for m in gita_markers(0.29, 0.55, yaw=math.pi / 2)], axis=0)
    assert np.linalg.norm(scene.gita.pos - centre) < 0.01


def test_a_robot_that_vanishes_and_reappears_elsewhere_is_found_again():
    scene, t = captured()
    for i in range(2 * RATE):  # Gone for two seconds, the drones still seen.
        t += 1 / RATE
        scene.update(t, drone_markers(1.18, 0.42) + drone_markers(2.11, 0.31, first_id=110))
    assert not scene.gita.tracked(t)
    for i in range(RATE // 2):  # Back, 0.6 m away, with new marker ids.
        t += 1 / RATE
        scene.update(t, gita_markers(0.29 + 0.6, 0.55, first_id=500) + drone_markers(1.18, 0.42) + drone_markers(2.11, 0.31, first_id=110))
    assert scene.gita.tracked(t)
    assert scene.gita.pos[0] == pytest.approx(0.89, abs=0.03)


def test_a_lost_robot_never_takes_a_tracked_ones_markers():
    scene, t = captured()
    for i in range(3 * RATE):  # Gita gone; the drones stay put.
        t += 1 / RATE
        scene.update(t, drone_markers(1.18, 0.42) + drone_markers(2.11, 0.31, first_id=110))
    assert scene.drones[0].tracked(t) and scene.drones[1].tracked(t)
    assert scene.drones[0].pos[0] == pytest.approx(1.18, abs=0.01)


def test_a_flying_drone_is_followed_through_dropouts():
    scene, t = captured()
    rng = np.random.default_rng(2)
    for i in range(3 * RATE):
        t += 1 / RATE
        z = 0.035 + min(1.0, 0.8 * i / RATE)  # Takes off to a metre.
        markers = [m for m in drone_markers(1.18, 0.42, z) if rng.random() > 0.3]
        if i % 40 < 6:
            markers = []  # Gaps of 50 ms, as on a busy Wi-Fi link.
        scene.update(t, markers + gita_markers(0.29, 0.55) + drone_markers(2.11, 0.31, first_id=110))
    assert scene.drones[0].pos[1] == pytest.approx(1.035, abs=0.05)


def test_the_robots_are_found_without_pressing_anything():
    scene = SceneTracker(up_axis="z")
    t = 0.0
    for i in range(int(3.5 * RATE)):
        t = i / RATE
        scene.update(t, gita_markers(0.29, 0.55) + drone_markers(1.18, 0.42))
    assert scene.captured and "automatically" in scene.message
    assert scene.gita is not None and len(scene.drones) == 1


def test_gitas_front_is_learnt_from_the_way_it_drives():
    scene, t = captured()
    for i in range(RATE):
        t += 1 / RATE
        # Driving along Motive -y (room +z) at 0.3 m/s.
        scene.update(t, gita_markers(0.29, 0.55 - 0.3 * i / RATE))
        scene.learn_gita_front(linear=0.3)
    assert scene.gita_front is not None
    assert math.cos(scene.gita_front + scene.gita.yaw) == pytest.approx(1.0, abs=0.02)  # Facing +z.


def test_drones_motive_has_labeled_are_still_found():
    """Regression: one session arrived with every marker labeled, and all three
    drones were filed as background, so nothing steered them."""
    def labeled(markers):
        return [Marker(m.id, m.x, m.y, m.z, labeled=True) for m in markers]

    scene = SceneTracker(up_axis="z")
    scene.expected_drones = 3
    for i in range(int(2.2 * RATE)):
        scene.update(i / RATE, labeled(drone_markers(0.33, 0.59) + drone_markers(1.31, 0.53, first_id=110)
                                       + drone_markers(2.61, 0.44, first_id=120)))
    scene.capture()
    assert len(scene.drones) == 3
    assert "labeled" in scene.message


def test_labeled_room_fixtures_stay_background_when_the_robots_are_unlabeled():
    scene = SceneTracker(up_axis="z")
    fixture = [Marker(300 + k, 3.0 + 0.02 * k, 2.0, 0.03, labeled=True) for k in range(3)]
    for i in range(int(2.2 * RATE)):
        scene.update(i / RATE, gita_markers(0.29, 0.55) + drone_markers(1.18, 0.42) + fixture)
    scene.capture()
    assert len(scene.drones) == 1 and scene.gita is not None
