"""The stab, and the follow mode it switches: the wand steers Gita and the
drones ride on top of it, until a second stab switches back."""

import math
from pathlib import Path

import numpy as np
import pytest

from orchestra.conductor.gesture import StabDetector
from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import Engine
from orchestra.mocap.natnet import Marker, MocapFrame
from orchestra.robots.formation import GITA_CLEARANCE, GITA_RADIUS

from .test_conductor import perform

RATE = 100.0
WAND = 0.074
SOUNDS = Path(__file__).resolve().parent.parent / "sounds"


def stroke(start, direction, length, seconds, begin):
    """A straight move of the tip, easing in and out (its speed peaks at
    pi/2 times the average, as a hand's does)."""
    direction = np.asarray(direction, float) / np.linalg.norm(direction)

    def at(t):
        u = min(1.0, max(0.0, (t - begin) / seconds))
        return np.asarray(start, float) + direction * length * (1 - math.cos(math.pi * u)) / 2
    return at


def run(tip_at, axis, seconds, rate=RATE, noise=0.001, seed=0):
    """Times a StabDetector fires, for a tip path and the wand pointing along axis."""
    rng = np.random.default_rng(seed)
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    detector, fired = StabDetector(), []
    for i in range(int(seconds * rate)):
        t = i / rate
        tip = tip_at(t) + rng.normal(0, noise, 3)
        if detector.update(t, tip, tip - axis * WAND):
            fired.append(t)
    return fired


def stab_and_back(length=0.9, out=0.4, back=0.8, axis=(0.0, 0.0, 1.0)):
    """A stab straight out along the wand, a pause, then the slower pull back."""
    start = np.array((0.0, 1.3, 0.3))
    go = stroke(start, axis, length, out, 0.5)
    ret = stroke(go(10.0), -np.asarray(axis, float), length, back, 0.5 + out + 0.2)
    return lambda t: go(t) if t < 0.5 + out + 0.2 else ret(t)


def test_a_fierce_stab_is_noticed_once_and_its_pull_back_is_not():
    fired = run(stab_and_back(), (0.0, 0.0, 1.0), 3.0)
    assert len(fired) == 1
    assert 0.8 < fired[0] < 1.3  # As it ends, not after the pull back.


@pytest.mark.parametrize("axis", [(1.0, 0.0, 0.0), (0.6, 0.1, -0.8)])
def test_a_stab_counts_whichever_way_it_points(axis):
    assert len(run(stab_and_back(axis=axis), axis, 3.0)) == 1


def test_a_second_stab_after_the_cooldown_fires_again():
    one = stab_and_back()
    assert len(run(lambda t: one(t if t < 2.5 else t - 2.5), (0.0, 0.0, 1.0), 5.0)) == 2


@pytest.mark.parametrize("what, tip_at, axis", [
    # The same reach, but slowly: moving the wand somewhere, not stabbing.
    ("a slow push", stroke((0, 1.3, 0.3), (0, 0, 1), 0.9, 1.1, 0.5), (0, 0, 1)),
    # Fast, but sideways across the wand: a sweep.
    ("a sweep", stroke((0, 1.3, 0.3), (1, 0, 0), 0.9, 0.4, 0.5), (0, 0, 1)),
    # Fast and along the wand, but downwards: a chop.
    ("a chop", stroke((0, 1.6, 0.3), (0, -1, 0.3), 0.9, 0.4, 0.5), (0, -1, 0.3)),
    # Fierce and along the wand, but short: a flick.
    ("a flick", stroke((0, 1.3, 0.3), (0, 0, 1), 0.3, 0.15, 0.5), (0, 0, 1)),
])
def test_moves_that_are_not_stabs(what, tip_at, axis):
    assert run(tip_at, axis, 2.5) == [], what


def test_conducting_circles_and_shakes_are_not_stabs():
    for bpm in (60, 96, 144):
        assert not any(f.stab for f in perform(bpm, 20.0))
    shake = lambda t: np.array((0.0, 1.3 + 0.2 * math.sin(2 * math.pi * 5 * t), 0.4))
    circle = lambda t: np.array((0.3 * math.cos(2 * math.pi * 1.5 * t), 1.3, 0.4 + 0.3 * math.sin(2 * math.pi * 1.5 * t)))
    for path in (shake, circle):
        assert run(path, (0.0, 0.3, 1.0), 6.0) == []


# Follow mode, through the whole engine.


class Wand:
    """Feeds the engine a two-marker wand at given tip positions."""

    def __init__(self, engine):
        self.engine, self.t, self.n = engine, 100.0, 0
        self.axis = np.array((0.0, 0.0, 1.0))

    def hold(self, tip, seconds, each=None):
        return self.move(lambda t: np.asarray(tip, float), seconds, each)

    def point_at(self, spot, seconds, tip):
        """Hold the wand at tip, pointing at a spot (x, z) on the floor."""
        aim = np.array((spot[0], 0.0, spot[1])) - np.asarray(tip, float)
        self.axis = aim / np.linalg.norm(aim)
        self.hold(tip, seconds)
        self.axis = np.array((0.0, 0.0, 1.0))

    def move(self, tip_at, seconds, each=None):
        start = self.t
        for _ in range(int(seconds * RATE)):
            self.t += 1 / RATE
            self.n += 1
            if each:
                each(self.t)
            tip = tip_at(self.t - start)
            butt = tip - self.axis * WAND
            markers = [Marker(1, *tip), Marker(2, *butt)]
            self.engine.frames.append(MocapFrame(self.n, markers, motive_timestamp=self.t, received_at=self.t))
            self.engine.tick(self.t)
        return tip_at(seconds)


@pytest.fixture
def scene():
    engine = Engine(Settings(wand_length=WAND), SoundBank(SOUNDS), persist=False)
    fleet = engine.drones
    fleet.set_choreography("height")
    fleet.set_auto_fly(False)
    fleet.set_mode("wand")
    wand = Wand(engine)
    rest = (0.0, 1.3, 0.5)  # The default centre of the conducting space.
    wand.hold(rest, 0.5)
    fleet.takeoff()
    wand.hold(rest, 8.0)  # Up, and holding their spots.
    assert all(fleet._holds[u.index].phase == "flying" for u in fleet.units)
    return engine, wand, rest


def stab(wand, rest):
    """A fierce stab forward along the wand, then back to where it was."""
    out = wand.move(stroke(rest, (0, 0, 1), 0.9, 0.4, 0.0), 0.6)
    wand.move(stroke(out, (0, 0, -1), 0.9, 0.8, 0.0), 1.6)


def test_a_stab_hands_gita_to_the_arrow_keys_and_the_drones_ride_on_it(scene):
    engine, wand, rest = scene
    gita, fleet = engine.gita, engine.drones
    gita.set_max_speed(1.0)
    assert gita.mode == "off"
    stab(wand, rest)
    assert engine.follow_gita and gita.keyed and gita.mode == "teleop" and fleet.following
    assert any("arrow keys" in notice for notice in engine.notices)
    start = (gita.link.x, gita.link.z)
    # The wand no longer drives Gita, wherever it points.
    wand.point_at((start[0] + 1.0, start[1] + 0.6), 3.0, rest)
    assert math.hypot(gita.link.x - start[0], gita.link.z - start[1]) < 0.01
    # The up arrow held for 3 s, sent as the dashboard sends it, then let go.
    fastest = []

    def up_arrow(t):
        gita.teleop(1.0, 0.0, now=t)
        fastest.append(gita.gate.output[0])
    wand.hold(rest, 3.0, each=up_arrow)
    let_go = (gita.link.x, gita.link.z)
    assert math.hypot(let_go[0] - start[0], let_go[1] - start[1]) > 1.0
    assert max(fastest) <= 0.5 + 1e-6  # No faster than the riding drones can keep up.
    wand.hold(rest, 8.0)  # Keys up: it stops, and the drones catch up.
    assert math.hypot(gita.link.x - let_go[0], gita.link.z - let_go[1]) < 0.3
    where = np.array((gita.link.x, gita.link.z))
    for unit in fleet.units:
        drone = np.array((unit.link.x, unit.link.z))
        assert fleet._legs[unit.index] == "ride"
        assert np.linalg.norm(drone - where - fleet._ride_spot[unit.index]) < 0.1
        assert unit.link.y > 0.5 + GITA_CLEARANCE - 0.1  # Over Gita, clear of it.


def test_circles_neither_turn_gita_nor_flip_the_drones_while_they_ride(scene):
    engine, wand, rest = scene
    stab(wand, rest)
    turned = engine.gita.link.heading
    loop = lambda t: np.array((rest[0] + 0.2 * math.cos(2 * math.pi * 1.5 * t), rest[1] + 0.2 * math.sin(2 * math.pi * 1.5 * t), rest[2]))
    wand.move(loop, 4.0)
    assert engine.wand.circling  # They were seen as circles...
    assert engine.gita.link.heading == pytest.approx(turned)  # ...and Gita stayed as it was.
    assert not any(u.link.state == "flip" for u in engine.drones.units)
    assert not any("Backflip" in notice for notice in engine.notices)


def test_a_second_stab_gives_gita_back_and_the_drones_go_home(scene):
    engine, wand, rest = scene
    fleet, gita = engine.drones, engine.gita
    homes = {u.index: fleet._holds[u.index].home.copy() for u in fleet.units}
    stab(wand, rest)
    wand.hold(rest, 8.0)
    gita_at = np.array((gita.link.x, 0.0, gita.link.z))
    low = []

    def watch(t):
        for u in fleet.units:
            if np.hypot(u.link.x - gita_at[0], u.link.z - gita_at[2]) < GITA_RADIUS - 0.1:
                low.append(u.link.y)
        return np.asarray(rest, float)
    stab(wand, rest)
    assert not engine.follow_gita and not gita.keyed and gita.mode == "off"
    wand.move(watch, 10.0)
    assert min(low) > 0.5 + GITA_CLEARANCE - 0.1  # Never came down over Gita.
    for u in fleet.units:
        assert np.hypot(u.link.x - homes[u.index][0], u.link.z - homes[u.index][2]) < 0.1
    assert not fleet._legs


def test_a_stop_ends_follow_mode(scene):
    engine, wand, rest = scene
    stab(wand, rest)
    engine.emergency_stop()
    engine.clear_stop()
    assert not engine.follow_gita and not engine.gita.keyed and not engine.drones.following


def test_riding_drones_do_not_land_when_driving_gita_makes_no_music(scene):
    engine, wand, rest = scene
    engine.drones.set_auto_fly(True)
    engine.drones._auto_launched.update(u.index for u in engine.drones.units)  # As if conducting launched them.
    stab(wand, rest)
    wand.hold(rest, 12.0)  # Still: no beats, no music, longer than the 8 s that lands them otherwise.
    assert all(u.link.state == "flight" for u in engine.drones.units)


# Pointing.

from orchestra.robots.gita import ARRIVE, FIND_FRONT_SECONDS, Gita, drive_to, floor_point
from orchestra.robots.safety import DriveLimits


def test_the_spot_pointed_at_is_where_the_wand_meets_the_floor():
    tip = np.array((0.0, 1.3, 0.0))
    down45 = np.array((0.0, -1.0, 1.0)) / math.sqrt(2)
    assert floor_point(tip, tip - down45 * WAND) == pytest.approx([0.0, 1.3], abs=1e-6)
    sideways = np.array((1.0, -1.0, 0.0)) / math.sqrt(2)
    assert floor_point(tip, tip - sideways * WAND) == pytest.approx([1.3, 0.0], abs=1e-6)


@pytest.mark.parametrize("what, axis", [("level", (0.0, 0.0, 1.0)), ("up", (0.0, 0.5, 1.0)),
                                        ("too far", (0.0, -0.2, 1.0))])
def test_pointing_at_no_spot_on_the_floor_nearby_is_pointing_at_nothing(what, axis):
    tip = np.array((0.0, 1.3, 0.0))
    axis = np.array(axis) / np.linalg.norm(axis)
    assert floor_point(tip, tip - axis * WAND) is None, what


def drive(gita_pose, goal, seconds, limits=DriveLimits(max_linear=0.5)):
    """A simulated Gita driven by drive_to; its path."""
    x, z, heading = gita_pose
    path = []
    for _ in range(int(seconds / 0.01)):
        linear, angular = drive_to((x, z, heading), goal, limits.max_linear, limits)
        heading += angular * 0.01
        x += linear * math.sin(heading) * 0.01
        z += linear * math.cos(heading) * 0.01
        path.append((x, z, linear))
    return path


@pytest.mark.parametrize("heading", [0.0, math.pi / 2, math.pi, -2.5])
def test_gita_turns_to_the_spot_drives_there_and_stops(heading):
    path = drive((0.0, 0.0, heading), (1.0, 1.5), 15.0)
    x, z, _ = path[-1]
    assert math.hypot(x - 1.0, z - 1.5) < ARRIVE
    assert path[-1][2] == 0.0  # Stopped there.
    assert all(linear >= 0 for *_, linear in path)  # Forwards only: it turns to face the spot first.


def test_gita_set_to_point_goes_where_the_wand_points_outside_follow_mode_too():
    from orchestra.conductor.gesture import WandFeatures
    from orchestra.conductor.score import Music
    gita = Gita(Settings(gita_max_speed=0.5))
    gita.set_mode("wand")
    gita.set_style("point")
    spot = np.array((gita.link.x + 0.8, gita.link.z - 0.8))
    for k in range(1200):
        t = k * 0.01
        gita.aim((gita.link.x, gita.link.z, gita.link.heading), spot, 0.01)
        gita.update(0.01, t, WandFeatures(t=t, tracked=True), Music())
    assert math.hypot(gita.link.x - spot[0], gita.link.z - spot[1]) < ARRIVE + 0.05


def test_not_knowing_which_way_gita_faces_it_drives_forward_a_moment_to_find_out():
    from orchestra.conductor.gesture import WandFeatures
    from orchestra.conductor.score import Music
    gita = Gita(Settings())
    gita.set_mode("wand")
    gita.set_style("point")
    driven = []
    for k in range(int((FIND_FRONT_SECONDS + 1.0) / 0.01)):
        t = k * 0.01
        gita.aim((0.0, 0.0, None), np.array((2.0, 2.0)), 0.01)  # Seen, but its front not yet learnt.
        gita.update(0.01, t, WandFeatures(t=t, tracked=True), Music())
        driven.append(gita.gate.output[0])
    assert max(driven) > 0.1  # Forward, slowly...
    assert driven[-1] == pytest.approx(0.0, abs=1e-6)  # ...for a moment, then it stops and says why.
    assert "which way Gita faces" in gita.message


def test_once_there_gita_stays_put_while_the_spot_wobbles_but_goes_when_it_moves():
    """A short wand held still 3 m away still wobbles its spot about 10 cm."""
    from orchestra.conductor.gesture import WandFeatures
    from orchestra.conductor.score import Music
    gita = Gita(Settings(gita_max_speed=0.5))
    gita.set_mode("wand")
    gita.set_style("point")
    spot = np.array((gita.link.x, gita.link.z + 1.0))
    moved = []
    for k in range(2000):
        t = k * 0.01
        # A hand's slow tremor, as the spot 3 m away shows it: about 10 cm either way.
        wobble = 0.14 * np.array((math.sin(2 * math.pi * 1.3 * t), math.cos(2 * math.pi * 0.9 * t))) if t > 8 else 0.0
        target = spot + (np.array((0.0, 0.8)) if t > 16 else 0.0)
        gita.aim((gita.link.x, gita.link.z, gita.link.heading), target + wobble, 0.01)
        before = (gita.link.x, gita.link.z)
        gita.update(0.01, t, WandFeatures(t=t, tracked=True), Music())
        if 9 < t < 16:
            moved.append(math.hypot(gita.link.x - before[0], gita.link.z - before[1]))
    assert sum(moved) < 0.05  # Parked through the wobble...
    assert math.hypot(gita.link.x - spot[0], gita.link.z - spot[1] - 0.8) < 0.2  # ...and off to the new spot.
