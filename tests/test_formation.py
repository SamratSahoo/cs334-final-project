"""The mocap formation, flown end to end on simulated drones."""

import itertools
import math

import numpy as np
import pytest

from orchestra.conductor.gesture import WandFeatures
from orchestra.conductor.score import Music
from orchestra.config import Settings
from orchestra.mocap.natnet import Marker
from orchestra.mocap.scene import SceneTracker
from orchestra.robots import formation as F
from orchestra.robots.drones import SIM_ROW_Z, DroneFleet
from orchestra.robots.formation import Layout, keep_targets_safe, pattern_targets

GITA = (np.array((-0.8, 0.3, 2.0)), 0.5)  # SimulatedGita's spot, 1.2 m from drone 2.


def beating(t: float, bpm: float) -> Music:
    period = 60.0 / bpm
    count = int(t / period)
    return Music(playing=True, bpm=bpm, dynamics=0.7, last_beat=count * period, beats_heard=count)


def wand(intensity=0.5):
    return WandFeatures(t=0.0, tracked=True, intensity=intensity, tip=(0.0, 1.3, -1.5))


def fleet_with(headings=(0.6, 2.2, -1.3), roll_signs=(1, 1, 1)):
    fleet = DroneFleet(Settings(drone_count=len(headings), drone_power=0.4))
    fleet.world(None, lambda: GITA)
    for unit, heading, sign in zip(fleet.units, headings, roll_signs):
        unit.link.heading = heading  # Unknown to the controller.
        unit.link.roll_sign = sign
    fleet.set_style("formation")
    fleet.set_mode("wand")
    fleet.set_auto_fly(False)  # All of them, by hand: these test the shapes.
    fleet.set_choreography("dances")
    return fleet


def fly(fleet, seconds, start=0.0, bpm=None, watch=None):
    dt = 0.01
    t = start
    for _ in range(int(seconds / dt)):
        t += dt
        music = beating(t, bpm) if bpm else Music()
        fleet.update(dt, t, wand(), music)
        if watch:
            watch(t)
    return t


def positions(fleet):
    return [np.array((u.link.x, u.link.y, u.link.z)) for u in fleet.units]


def test_heading_test_finds_each_drones_real_heading_and_a_reversed_stick():
    fleet = fleet_with(roll_signs=(1, -1, 1))
    fleet.takeoff()
    t = fly(fleet, 40.0)
    for unit in fleet.units:
        pilot = fleet.formation.pilots[unit.index]
        assert pilot.phase == "flying", pilot.status
        error = (pilot.heading - unit.link.heading + math.pi) % (2 * math.pi) - math.pi
        assert abs(error) < math.radians(12)
    assert fleet.formation.pilots[1].roll_sign == -1.0
    assert "reversed" in fleet.formation.pilots[1].note


def test_a_whole_piece_keeps_drones_apart_and_clear_of_gita_and_lands_nobody():
    fleet = fleet_with(roll_signs=(1, -1, 1))
    fleet.takeoff()
    t = fly(fleet, 40.0)
    closest = [math.inf]
    gita_gap = [math.inf]
    seen = set()

    def watch(now):
        ps = positions(fleet)
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                closest[0] = min(closest[0], float(np.linalg.norm(ps[i] - ps[j])))
            low = ps[i][1] < GITA[1] + F.GITA_CLEARANCE
            if low:
                gita_gap[0] = min(gita_gap[0], math.hypot(ps[i][0] - GITA[0][0], ps[i][2] - GITA[0][2]))
        seen.add(fleet.formation.pattern)

    for bpm in (70, 100, 140, 100, 70):
        t = fly(fleet, 25.0, start=t, bpm=bpm, watch=watch)
    assert {"carousel", "weave", "helix"} <= seen
    assert all(u.link.state == "flight" for u in fleet.units), fleet.message
    # Tempo changes switch patterns back and forth (row, ring, row) and the
    # drones still never come inside the spacing they are kept to.
    assert closest[0] > F.D_SAFE
    assert gita_gap[0] > F.GITA_RADIUS


def test_drones_actually_follow_the_orbit():
    fleet = fleet_with()
    fleet.takeoff()
    t = fly(fleet, 40.0)
    t = fly(fleet, 30.0, start=t, bpm=140)
    errors = [
        float(np.linalg.norm(p - fleet.formation.pilots[i].target))
        for i, p in enumerate(positions(fleet))
    ]
    assert max(errors) < 0.35


def test_a_drone_lost_from_the_mocap_holds_then_lands():
    fleet = fleet_with()
    fleet.takeoff()
    t = fly(fleet, 40.0)
    real = fleet.fix
    fleet.fix = lambda unit, now: None if unit.index == 0 else real(unit, now)
    t = fly(fleet, 3.0, start=t, bpm=100)
    assert fleet.units[0].link.state in ("landing", "ready")
    assert "lost in the mocap" in fleet.message
    assert fleet.units[1].link.state == "flight"


def test_crowded_drones_take_their_heading_tests_one_at_a_time(monkeypatch):
    monkeypatch.setattr(F, "PARALLEL_ID_SPACING", 5.0)  # As if they stood close together.
    fleet = fleet_with()
    fleet.takeoff()
    most = [0]

    def watch(now):
        testing = [p for p in fleet.formation.pilots.values() if p.phase == "identifying"]
        most[0] = max(most[0], len(testing))

    fly(fleet, 40.0, watch=watch)
    assert most[0] == 1


def test_tempo_picks_the_pattern_with_hysteresis():
    formation = F.Formation()
    formation.choreography = "dances"
    for bpm, expected in ((70, "carousel"), (88, "carousel"), (92, "weave"), (128, "weave"), (132, "helix"), (122, "helix"), (118, "weave")):
        formation.choose_pattern(Music(playing=True, bpm=bpm), 0.0)
        assert formation.pattern == expected, bpm
    formation.choose_pattern(Music(playing=False), 0.0)
    assert formation.pattern == "hover"


@pytest.mark.parametrize("pattern", F.PATTERNS)
def test_every_pattern_keeps_targets_apart_and_out_of_keep_outs(pattern):
    homes = [np.array((x, 0.0, -0.26)) for x in (1.28, 1.93, 2.81)]  # The Kitchen layout.
    layout = Layout.from_homes(homes)
    gita = (np.array((0.4, 0.47, -0.1)), 0.49)
    fence = (np.array((-0.2, 0, -1.8)), np.array((4.3, 0, 1.3)))
    for k in range(200):
        t = k * 0.1
        raw = pattern_targets(pattern, layout, beating(t, 140), wand(1.0), t, phase=0.3 * t, gita=gita)
        targets = keep_targets_safe(raw, fence, gita, None)
        for i in range(3):
            for j in range(i + 1, 3):
                gap = targets[i] - targets[j]
                # Apart sideways, or passing one over the other with height between.
                assert math.hypot(gap[0], gap[2]) > F.TARGET_SPACING - 0.02 or abs(gap[1]) >= F.VERTICAL_PASS - 0.02
                assert float(np.linalg.norm(gap)) > F.D_SAFE
            gap = math.hypot(targets[i][0] - 0.4, targets[i][2] + 0.1)
            assert gap > F.GITA_RADIUS - 0.02 or targets[i][1] >= 0.49 + F.GITA_CLEARANCE


# The scene: sorting real-looking markers.


def drone_markers(centre, first_id):
    offsets = [(0, 0.02, 0), (0.02, 0, 0), (0, -0.02, 0), (-0.015, 0, 0.005)]
    return [Marker(first_id + i, centre[0] + dx, centre[1] + dy, centre[2] + dz) for i, (dx, dy, dz) in enumerate(offsets)]


def kitchen_frame(t, lift=0.0):
    """Motive z-up, like the Kitchen: three drones, Gita, a waving wand, a table."""
    markers = []
    for k, (x, y) in enumerate(((1.28, 0.28), (1.93, 0.26), (2.81, 0.24))):
        markers += drone_markers((x, y, 0.035 + (lift if k == 1 else 0.0)), 100 + 10 * k)
    markers += [Marker(200, 0.40, 0.135, 0.487), Marker(201, 0.403, -0.029, 0.44), Marker(202, 0.396, 0.201, 0.479)]
    sway = 0.2 * math.sin(4 * t)
    markers += [Marker(300, 1.15 + sway, -2.66, 0.84), Marker(301, 1.17 + sway, -2.66, 0.91)]
    markers += [Marker(400 + i, 1.5 + 0.03 * (i % 4), 1.75 + 0.02 * (i // 4), 0.93) for i in range(14)]
    markers += [Marker((25 << 16) | i, x, y, 0.93, labeled=True) for i, (x, y) in enumerate(((2.62, 2.43), (0.4, 2.54), (0.36, 1.69), (2.58, 1.58)))]
    return markers


def test_capture_sorts_the_kitchen_into_drones_gita_wand_and_clutter():
    scene = SceneTracker(up_axis="z")
    for i in range(240):
        scene.update(i / 120, kitchen_frame(i / 120))
    summary = scene.capture()
    assert len(summary["drones"]) == 3
    assert summary["gita"] is not None
    assert summary["wandLength"] == pytest.approx(0.073, abs=0.003)
    # Only the wand's two markers reach the wand tracker.
    kept = scene.wand_markers(kitchen_frame(2.0))
    assert sorted(m.id for m in kept) == [300, 301]


def test_a_wand_lying_still_during_the_capture_is_not_filed_as_clutter():
    scene = SceneTracker(up_axis="z")
    for i in range(240):
        frame = [m for m in kitchen_frame(0.0) if m.id not in (300, 301)]
        frame += [Marker(300, 1.15, -2.66, 0.84), Marker(301, 1.17, -2.66, 0.91)]  # Resting.
        scene.update(i / 120, frame)
    summary = scene.capture()
    assert summary["wandLength"] == pytest.approx(0.073, abs=0.003)
    assert "lying still" in summary["message"]
    kept = scene.wand_markers(kitchen_frame(2.0))
    assert sorted(m.id for m in kept) == [300, 301]


def test_a_drone_is_matched_to_the_cluster_that_rises_when_it_takes_off():
    scene = SceneTracker(up_axis="z")
    for i in range(240):
        scene.update(i / 120, kitchen_frame(i / 120))
    scene.capture()
    fleet = DroneFleet(Settings(drone_count=3))
    fleet.world(scene, lambda: None)
    fleet._binding[2] = 2.0  # Orange was just told to take off...
    for i in range(240, 360):
        t = i / 120
        scene.update(t, kitchen_frame(t, lift=min(0.5, (t - 2.0) * 0.8)))  # ...and the middle one rises.
        fleet._bind(t)
    assert fleet.bindings == {2: 1}
    assert fleet.formation.pilots[2].home[1] == pytest.approx(0.035, abs=0.01)


def test_a_heading_test_next_to_gita_makes_room_and_finishes():
    """Regression: a nudge ending just inside Gita's circle paused the test forever."""
    fleet = fleet_with(headings=(0.0, 0.0))  # At x = +0.4 and -0.4.
    # Blue starts 0.85 m from Gita, and its sideways nudge (towards -x) ends
    # inside Gita's circle.
    fleet.world(None, lambda: (np.array((-1.25, 0.3, SIM_ROW_Z)), 0.5))
    fleet.takeoff()
    fly(fleet, 60.0)
    for pilot in fleet.formation.pilots.values():
        assert pilot.phase == "flying", pilot.status


def test_a_drone_that_never_finds_room_lands_and_says_why():
    fleet = fleet_with(headings=(0.0,))
    fleet.takeoff()
    fly(fleet, 3.0)
    # Then a tall obstacle arrives beside it, too tall to climb over.
    fleet.world(None, lambda: (np.array((0.0, 0.3, SIM_ROW_Z + 0.5)), 3.0))
    fly(fleet, 40.0)
    assert fleet.units[0].link.state in ("landing", "ready")
    assert "no clear space" in fleet.message


def test_drones_really_travel_round_in_every_dance():
    fleet = fleet_with()
    fleet.takeoff()
    t = fly(fleet, 30.0)
    for bpm in (70, 100, 140):
        paths = {u.index: [] for u in fleet.units}

        def watch(now):
            for u in fleet.units:
                paths[u.index].append((u.link.x, u.link.z))

        t = fly(fleet, 25.0, start=t, bpm=bpm, watch=watch)
        for index, points in paths.items():
            a = np.array(points[len(points) // 3:])  # Once into the dance.
            assert max(np.ptp(a[:, 0]), np.ptp(a[:, 1])) > 0.6, (bpm, index)


def test_the_weave_overlaps_drones_with_height_between_them():
    fleet = fleet_with(headings=(0.6, 2.2))  # Two drones: they cross in the middle.
    fleet.takeoff()
    t = fly(fleet, 30.0)
    crossings = []

    def watch(now):
        a, b = positions(fleet)
        if math.hypot(a[0] - b[0], a[2] - b[2]) < 0.45:  # Truly overlapping, seen from above.
            crossings.append(abs(a[1] - b[1]))

    fly(fleet, 40.0, start=t, bpm=100, watch=watch)
    assert crossings, "they never overlapped"
    assert min(crossings) > 0.3  # And always with height between them.


def test_heading_tests_run_together_when_the_drones_are_spread_out():
    fleet = fleet_with()
    fleet.takeoff()
    most = [0]

    def watch(now):
        most[0] = max(most[0], sum(p.phase == "identifying" for p in fleet.formation.pilots.values()))

    fly(fleet, 12.0, watch=watch)
    assert most[0] == 3
    assert all(p.phase == "flying" for p in fleet.formation.pilots.values())


def test_by_default_all_three_hold_their_spots_and_ride_at_the_wand_tip():
    fleet = DroneFleet(Settings(drone_count=3, drone_power=0.4))
    fleet.world(None, lambda: GITA)
    for unit, heading in zip(fleet.units, (0.6, 2.2, -1.3)):
        unit.link.heading = heading
    fleet.set_style("formation")
    fleet.set_mode("wand")
    homes = [(u.link.x, u.link.z) for u in fleet.units]
    dt, t = 0.01, 0.0
    for _ in range(int(30.0 / dt)):  # Conducting starts: up they all go.
        t += dt
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, intensity=0.5, tip=(0.0, 1.2, -1.5)), beating(t, 100))
    assert all(u.link.state == "flight" for u in fleet.units)
    assert fleet.formation.pattern == "hover"
    low, high = fleet.height_range
    for unit, (x, z) in zip(fleet.units, homes):
        assert unit.link.y == pytest.approx((low + high) / 2, abs=0.08)  # A held wand: mid-band.
        assert math.hypot(unit.link.x - x, unit.link.z - z) < 0.25  # Holding its spot.


def test_drones_follow_the_wand_up_and_down():
    fleet = fleet_with()
    fleet.takeoff()
    t = fly(fleet, 30.0)  # Up, and their heading tests done.
    dt = 0.01
    wand_h, drone_h = [], []
    for k in range(int(20.0 / dt)):
        t += dt
        height = 1.1 + 0.4 * math.sin(2 * math.pi * 0.15 * t)  # The tip sweeping 0.7 to 1.5 m.
        w = WandFeatures(t=t, tracked=True, intensity=0.4, tip=(0.0, height, -1.5))
        fleet.update(dt, t, w, beating(t, 100))
        wand_h.append(height)
        drone_h.append(np.mean([u.link.y for u in fleet.units]))
    wand_h, drone_h = np.array(wand_h[300:]), np.array(drone_h[300:])
    # Lagged a little, but they follow: strongly correlated, and over a big range.
    best = max(np.corrcoef(wand_h[: len(wand_h) - lag], drone_h[lag:])[0, 1] for lag in range(0, 150, 10))
    assert best > 0.85
    assert np.ptp(drone_h) > 0.6
    # The wand's range maps onto the band, so the drones sweep most of it.
    low, high = fleet.height_range
    assert np.ptp(drone_h) > 0.7 * (high - low)


def test_following_the_wand_never_leaves_the_safe_height_band():
    fleet = fleet_with()
    fleet.takeoff()
    t = fly(fleet, 30.0)
    dt = 0.01
    lowest, highest = math.inf, -math.inf
    for k in range(int(15.0 / dt)):
        t += dt
        tip = 2.8 if (k // 300) % 2 else 0.1  # Far beyond the safe band, abruptly.
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, tip, -1.5)), beating(t, 140))
        for u in fleet.units:
            lowest, highest = min(lowest, u.link.y), max(highest, u.link.y)
    assert lowest > F.TARGET_ALTITUDE[0] - 0.15 and highest < F.TARGET_ALTITUDE[1] + 0.15


def test_an_open_loop_drone_climbs_and_descends_with_the_wand():
    fleet = DroneFleet(Settings(drone_count=1, drone_power=0.4))
    fleet.set_style("dance")
    fleet.set_auto_fly(False)
    fleet.set_mode("wand")
    fleet.takeoff()
    t = fly(fleet, 12.0)  # Past takeoff and the heading test.
    dt = 0.01

    def sweep(rate, seconds):
        nonlocal t
        start = fleet.units[0].link.y
        y = 1.3
        for _ in range(int(seconds / dt)):
            t += dt
            y += rate * dt
            fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, y, -1.5)), beating(t, 100))
        return fleet.units[0].link.y - start

    assert sweep(+0.5, 1.0) > 0.15  # Wand up: it climbs.
    assert sweep(-0.5, 1.0) < -0.15  # Wand down: it descends.


def test_rehearsing_in_the_real_room_starts_the_simulated_robots_on_the_real_spots():
    from pathlib import Path as _Path

    from orchestra.conductor.sounds import SoundBank
    from orchestra.engine import Engine

    engine = Engine(Settings(up_axis="z"), SoundBank(_Path(__file__).resolve().parent.parent / "sounds"), persist=False)
    for i in range(240):
        engine.scene.update(i / 120, kitchen_frame(i / 120))
    engine.scene.capture()
    engine.tick(2.1)
    xs = sorted(round(u.link.x, 2) for u in engine.drones.units)
    assert xs == [1.28, 1.93, 2.81]  # The Kitchen drones' spots.
    gita = engine.scene.gita.pos
    assert (engine.gita.link.x, engine.gita.link.z) == pytest.approx((gita[0], gita[2]), abs=0.01)


def kitchen_lifted(t, lifts):
    """The Kitchen frame with each floor cluster (left to right) raised by lifts[k](t)."""
    markers = []
    for k, (x, y) in enumerate(((1.28, 0.28), (1.93, 0.26), (2.81, 0.24))):
        markers += drone_markers((x, y, 0.035 + lifts[k](t)), 100 + 10 * k)
    return markers + [m for m in kitchen_frame(t) if m.id >= 200]


@pytest.mark.parametrize("placement", list(itertools.permutations(range(3))))
def test_each_drone_is_matched_to_its_own_cluster_whatever_order_they_sit_in(placement):
    """placement[unit] is the floor cluster (left to right) that drone really is."""
    scene = SceneTracker(up_axis="z")
    for i in range(240):
        scene.update(i / 120, kitchen_frame(i / 120))
    scene.capture()
    fleet = DroneFleet(Settings(drone_count=3))
    fleet.world(scene, lambda: None)
    stagger = 2.5
    launch = {unit: 2.0 + stagger * unit for unit in range(3)}  # Launched in index order.
    lifts = [lambda t: 0.0] * 3
    for unit, cluster in enumerate(placement):
        lifts[cluster] = (lambda start: lambda t: max(0.0, min(0.6, (t - start - 0.4) * 0.8)))(launch[unit])
    for i in range(240, int(10.5 * 120)):
        t = i / 120
        for unit, at in launch.items():
            if at <= t and unit not in fleet._binding and unit not in fleet.bindings:
                fleet._binding[unit] = at
        scene.update(t, kitchen_lifted(t, lifts))
        fleet._bind(t)
    # Clusters are numbered left to right; each drone must have its own.
    assert fleet.bindings == {unit: cluster for unit, cluster in enumerate(placement)}


def test_two_drones_rising_together_are_not_guessed_between():
    scene = SceneTracker(up_axis="z")
    for i in range(240):
        scene.update(i / 120, kitchen_frame(i / 120))
    scene.capture()
    fleet = DroneFleet(Settings(drone_count=3))
    fleet.world(scene, lambda: None)
    fleet._binding.update({0: 2.0, 1: 2.0})
    rise = lambda t: max(0.0, min(0.5, (t - 2.0) * 0.8))
    for i in range(240, 420):
        t = i / 120
        scene.update(t, kitchen_lifted(t, [rise, lambda t: 0.0, rise]))
        fleet._bind(t)
    assert fleet.bindings == {}  # Either way round could be right; it waits.


def test_takeoffs_asked_for_separately_still_go_one_at_a_time():
    scene = SceneTracker(up_axis="z")
    for i in range(240):
        scene.update(i / 120, kitchen_frame(i / 120))
    scene.capture()
    fleet = DroneFleet(Settings(drone_count=3))
    fleet.world(scene, lambda: None)
    fleet.kind = "usb"  # Real drones stagger; the links here stay simulated.
    fleet._last_now = 5.0
    for index in range(3):  # As conducting does: one call per drone, same moment.
        fleet.takeoff(index)
    times = sorted(t for t, _ in fleet._takeoffs)
    assert len(times) == 3 and all(b - a >= 2.5 - 1e-9 for a, b in zip(times, times[1:]))
