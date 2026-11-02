import numpy as np
import pytest

from orchestra.mocap.natnet import Marker
from orchestra.mocap.wand import HOLD_SECONDS, WandTracker


def marker(i, x, y, z):
    return Marker(i, x, y, z)


TIP = marker(1, 0.0, 1.6, 0.5)
BUTT = marker(2, 0.0, 1.3, 0.4)


def spacing():
    return float(np.linalg.norm(np.subtract((0.0, 1.6, 0.5), (0.0, 1.3, 0.4))))


def test_higher_marker_is_taken_as_the_tip():
    pose = WandTracker().update(0.0, [BUTT, TIP])
    assert pose.tip[1] == pytest.approx(1.6)
    assert pose.butt[1] == pytest.approx(1.3)
    assert pose.visible == 2


def test_tip_identity_survives_the_wand_being_turned_upside_down():
    """Continuity, not height, decides once tracking has started."""
    tracker = WandTracker()
    tracker.update(0.0, [TIP, BUTT])
    # Rotate the wand through horizontal in small steps until the tip is lowest.
    for step, angle in enumerate(np.linspace(0, np.pi, 40), start=1):
        centre = np.array((0.0, 1.45, 0.45))
        half = np.array((0.0, np.cos(angle), np.sin(angle))) * spacing() / 2
        tip, butt = centre + half, centre - half
        pose = tracker.update(step * 0.01, [marker(1, *tip), marker(2, *butt)])
    assert pose.tip[1] < pose.butt[1]


def test_swap_ends_flips_tip_and_butt():
    tracker = WandTracker()
    tracker.update(0.0, [TIP, BUTT])
    tracker.swap_ends()
    assert tracker.update(0.01, [TIP, BUTT]).tip[1] == pytest.approx(1.3)


def test_stray_marker_is_ignored_once_spacing_is_known():
    tracker = WandTracker()
    for i in range(20):
        tracker.update(i * 0.01, [TIP, BUTT])
    stray = marker(9, 0.05, 1.45, 0.48)  # Close to the wand, wrong spacing.
    pose = tracker.update(0.3, [TIP, stray, BUTT])
    assert pose.visible == 2
    assert pose.length == pytest.approx(spacing())


def test_known_length_picks_the_wand_among_several_markers_on_acquisition():
    tracker = WandTracker(length=spacing(), tolerance=0.02)
    wrong_a, wrong_b = marker(7, 2, 1, 1), marker(8, 2, 1.8, 1)
    pose = tracker.update(0.0, [wrong_a, TIP, wrong_b, BUTT])
    assert pose.tip[1] == pytest.approx(1.6)
    assert pose.tip[0] == pytest.approx(0.0)


def test_occluded_marker_is_inferred_from_the_visible_end():
    tracker = WandTracker()
    tracker.update(0.0, [TIP, BUTT])
    moved_tip = marker(1, 0.02, 1.62, 0.5)
    pose = tracker.update(0.01, [moved_tip])
    assert pose.visible == 1
    assert pose.butt[0] == pytest.approx(0.02)
    assert pose.length == pytest.approx(spacing())


def test_total_dropout_coasts_briefly_then_reports_lost():
    tracker = WandTracker()
    tracker.update(0.0, [TIP, BUTT])
    assert tracker.update(HOLD_SECONDS / 2, []).visible == 0
    assert tracker.update(HOLD_SECONDS + 0.05, []) is None


def test_wand_is_reacquired_after_being_lost():
    tracker = WandTracker()
    tracker.update(0.0, [TIP, BUTT])
    assert tracker.update(1.0, []) is None
    assert tracker.update(1.01, [TIP, BUTT]).visible == 2


def test_a_lone_marker_never_acquires_a_wand():
    assert WandTracker().update(0.0, [TIP]) is None


def test_z_up_streams_are_converted_to_the_y_up_room_frame():
    pose = WandTracker(up_axis="z").update(
        0.0, [marker(1, 0.0, -0.5, 1.6), marker(2, 0.0, -0.4, 1.3)]
    )
    assert pose.tip[1] == pytest.approx(1.6)
    assert pose.tip[2] == pytest.approx(0.5)
