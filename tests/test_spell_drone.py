"""The Spells page's game on the drone: Leviosa takes it off, each spell (or
pair of spells) flies its motion, a goal spell flies it through the hoop, and
the end of the game lands it. Flown here on the simulated drone, through the
whole engine, by its flight controller."""

import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from orchestra.conductor.sounds import SoundBank
from orchestra.config import Settings
from orchestra.engine import Engine
from orchestra.mocap.natnet import Marker, MocapFrame, RigidBody
from orchestra.robots import drones as drones_module
from orchestra.robots.drones import HEIGHT_LIMITS
from orchestra.robots.spellflight import FLIP_RECOVER, MOTIONS, PERFORM, SPELL_HEIGHT, Performance, motion_for, pace_for
from orchestra.robots.spellflight import Path as MotionPath

SOUNDS = Path(__file__).resolve().parent.parent / "sounds"
DT = 0.01


# The motions themselves.


def test_every_spell_and_every_pair_has_its_motion():
    assert set(PERFORM) <= set(MOTIONS)
    pairs = {"+".join(sorted(p)) for p in itertools.combinations_with_replacement(PERFORM, 2)}
    assert len(pairs) == 10 and pairs <= set(MOTIONS)
    assert "hoop" in MOTIONS
    # The names in the spellbook's pairs.
    assert MOTIONS["hline+hline"].name == "Grand Sway" and MOTIONS["circle+triangle"].name == "Trick Triangle"


def test_one_player_flies_the_pair_of_two_of_a_spell_two_players_its_own():
    assert motion_for(["hline"], players=1) == "hline+hline"
    assert motion_for(["circle"], players=1) == "circle+circle"
    assert motion_for(["hline"], players=2) == "hline"
    assert motion_for(["triangle", "circle"], players=2) == "circle+triangle"
    assert motion_for(["vline", "hline"], players=2) == "hline+vline"
    assert motion_for(["twirl"], players=1) is None and motion_for(["square", "square"], players=2) is None


@pytest.mark.parametrize("key", sorted(MOTIONS))
def test_every_motion_starts_and_ends_on_the_spot_gently_and_in_bounds(key):
    motion = MOTIONS[key]
    assert np.allclose(motion.at(0.0), 0) and np.allclose(motion.at(motion.seconds), 0, atol=1e-9)
    assert motion.peak_side <= 0.72 and motion.peak_up <= 0.55  # What the drones follow well.
    for t in np.arange(0, motion.seconds, 0.05):
        here, _, acc = motion.moving(float(t))
        assert HEIGHT_LIMITS[0] + 0.3 <= SPELL_HEIGHT + here[1] <= HEIGHT_LIMITS[1]
        assert float(np.linalg.norm(acc)) < 2.5  # No jolts.


def test_the_circle_spells_loop_the_loop_and_nothing_flips():
    """The CoDrones refused every flip on 2026-11-28 (they had no lift to
    spare), so the spellbook loops the loop instead: a vertical circle facing
    the casters, flown by the controller like any other path."""
    assert all(not m.flips for m in MOTIONS.values())
    for key, turns in (("circle", 1), ("circle+circle", 2)):
        motion = MOTIONS[key]
        points = np.array([motion.at(t) for t in np.arange(0, motion.seconds, 0.02)])
        # Round and round in the casters' view (right and up), about its middle.
        middle = (points.max(axis=0) + points.min(axis=0)) / 2
        angles = np.unwrap(np.arctan2(points[:, 1] - middle[1], points[:, 0] - middle[0]))
        assert abs(angles[-1] - angles[0]) > 2 * math.pi * turns * 0.95, key
    for key in ("circle", "circle+circle", "circle+vline", "circle+triangle", "circle+hline"):
        motion = MOTIONS[key]
        heights = [motion.at(t)[1] for t in np.arange(0, motion.seconds, 0.02)]
        assert np.ptp(heights) > 0.3, key  # A loop tall enough to see...
    assert np.ptp([MOTIONS["circle"].at(t)[2] for t in np.arange(0, 5, 0.1)]) < 1e-9  # ...facing the casters.


@pytest.fixture
def flipping(monkeypatch):
    """The circle spells as they were, with real flips (Path.flip), for a
    drone with lift to spare: the flip machinery is still there."""
    monkeypatch.setitem(MOTIONS, "circle", MotionPath("circle", "Does a flip").flip().build())
    monkeypatch.setitem(MOTIONS, "circle+circle", MotionPath("circle+circle", "Double Flip").flip().flip().build())


TRIANGLES = ("triangle", "triangle+triangle", "hline+triangle", "triangle+vline", "circle+triangle")


@pytest.mark.parametrize("key", TRIANGLES)
def test_the_triangles_stand_upright_and_never_come_nearer_the_casters(key):
    """Flown flat, the Slalom looked like sliding about from where the casters
    stand (2026-11-29). Each triangle now stands in an upright plane, facing
    the casters (the spellbook's XZ) or, the Rising Triangle, side-on (YZ)."""
    motion = MOTIONS[key]
    points = np.array([motion.at(t) for t in np.arange(0, motion.seconds, 0.02)])
    right, up, forward = np.ptp(points, axis=0)
    assert up > 0.45, key  # Tall enough to see.
    if key == "triangle+vline":
        assert right < 1e-9 and forward > 0.5  # Side-on.
    else:
        assert forward < 1e-9 and right > 0.5  # Facing the casters.
    assert points[:, 2].min() > -1e-9  # Never toward the casters.


def test_the_triangle_spin_draws_a_star():
    """Its second lap is the first turned a sixth of a turn: point down."""
    points = np.array([MOTIONS["triangle+triangle"].at(t) for t in np.arange(0, 20.4, 0.02)])
    assert points[:, 1].max() > 0.45 and points[:, 1].min() < -0.45


def test_a_low_power_limit_slows_a_motion_rather_than_clipping_it():
    sway = MOTIONS["hline+hline"]
    assert pace_for(sway, 1.0, 1.0) == 1.0
    assert 0.3 <= pace_for(sway, 0.3, 0.6) < 0.5


# Flown on the simulated drone.


class Game:
    """An engine with simulated drones, and the casters' wands held at the
    given spots: Motive streams each as a rigid body with four markers in a
    line, as the Dance Studio's wands are."""

    def __init__(self, count=1, power=1.0, casters=((0.0, 1.2, 1.2),)):
        self.engine = Engine(Settings(drone_count=count, drone_power=power), SoundBank(SOUNDS), persist=False)
        self.engine.up_detector.decided = "y"  # The room's axis is known.
        self.fleet = self.engine.drones
        self.fleet.spells_real_only = False  # Rehearsed here on simulated drones.
        self.t = 100.0
        self.n = 0
        self.casters = [np.array(c, float) for c in casters]

    def say(self, **message):
        self.engine.spell_drone(message)

    def frame(self):
        bodies, markers = [], []
        for i, c in enumerate(self.casters):
            body = 50 + i
            bodies.append(RigidBody(body, *c))
            markers += [Marker((body << 16) | (k + 1), c[0] + 0.05 * k - 0.075, c[1], c[2], labeled=True) for k in range(4)]
        self.n += 1
        return MocapFrame(self.n, markers, rigid_body_count=len(bodies), rigid_bodies=bodies,
                          motive_timestamp=self.t, received_at=self.t)

    def run(self, seconds, each=None):
        for _ in range(int(round(seconds / DT))):
            self.t += DT
            self.engine.frames.append(self.frame())
            self.engine.tick(self.t)
            if each:
                each(self)

    def up(self):
        self.say(action="leviosa")
        self.run(12.0)
        hold = self.fleet._holds[self.fleet.spell_index]
        assert hold.phase == "flying"
        return self.fleet.units[self.fleet.spell_index]

    def fly(self, seconds=40.0, **message):
        """Cast, and follow the drone until the motion is done. Returns its
        track: (t, x, y, z, state) and how far it was from its spot."""
        self.say(**message)
        self.run(0.05)
        perf = self.fleet._spell_now
        unit = self.fleet.units[self.fleet.spell_index]
        track, misses = [], []

        def each(game):
            link = unit.link
            track.append((game.t, link.x, link.y, link.z, link.state))
            # (Not while a flip carries it off its path, nor while it comes back after.)
            if game.fleet._spell_now is perf and perf is not None and link.state == "flight" \
                    and game.t > unit.flip_until + FLIP_RECOVER:
                misses.append(float(np.linalg.norm(np.array((link.x, link.y, link.z)) - perf.target()[0])))
        end = self.t + seconds
        while self.fleet._spell_now is perf and perf is not None and self.t < end:
            self.run(0.1, each)
        self.run(2.5, each)
        return perf, track, misses


def flips_in(track):
    return sum(1 for a, b in zip(track, track[1:]) if b[4] == "flip" and a[4] != "flip")


def test_the_fleet_knows_where_the_casters_wands_are():
    game = Game(casters=((0.0, 1.2, 1.2), (1.0, 1.3, 1.0)))
    game.run(0.2)
    seen = sorted(tuple(np.round(c, 2)) for c in game.fleet.casters)
    assert seen == [(0.0, 1.2, 1.2), (1.0, 1.3, 1.0)]


def test_leviosa_takes_off_one_drone_to_hover_for_the_spells():
    game = Game(count=3)
    game.say(action="leviosa")
    assert game.fleet.mode == "spells"
    game.run(12.0)
    states = [u.link.state for u in game.fleet.units]
    assert states.count("flight") == 1 and states.count("ready") == 2
    assert abs(game.fleet.units[game.fleet.spell_index].link.y - SPELL_HEIGHT) < 0.05
    assert game.fleet.snapshot()["spells"]["drone"] == "Red"


def test_a_spell_cast_before_any_drone_is_up_flies_nothing():
    game = Game()
    assert "Leviosa first" in game.fleet.spells_cast("hline")
    assert game.fleet._spell_next is None


def test_the_grand_sway_sways_wide_to_the_casters_left_and_right_and_comes_home():
    game = Game()  # The casters stand toward -z from the drone: their right is -x.
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    perf, track, misses = game.fly(action="cast", shapes=["hline"], players=1)
    assert perf.motion.name == "Grand Sway"
    xs = np.array([x for _, x, _, _, _ in track])
    zs = np.array([z for _, _, _, z, _ in track])
    assert xs.max() - home[0] > 0.5 and home[0] - xs.min() > 0.5  # Wide, both ways...
    assert np.ptp(zs) < 0.1  # ...across the casters' view, not toward them.
    assert np.median(misses) < 0.08 and max(misses) < 0.15
    assert math.hypot(unit.link.x - home[0], unit.link.z - home[2]) < 0.05


def test_two_players_lone_line_is_the_smaller_sway():
    game = Game()
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    perf, track, _ = game.fly(action="cast", shapes=["hline"], players=2)
    assert perf.motion.name == "Moves left and right"
    reach = max(abs(x - home[0]) for _, x, _, _, _ in track)
    assert 0.3 < reach < 0.45


def test_the_grand_bob_rises_and_dips_extra_tall():
    game = Game()
    game.up()
    perf, track, misses = game.fly(action="cast", shapes=["vline", "vline"], players=2)
    ys = [y for _, _, y, _, _ in track]
    assert max(ys) > SPELL_HEIGHT + 0.4 and min(ys) < SPELL_HEIGHT - 0.4
    assert np.median(misses) < 0.05


@pytest.mark.parametrize("shapes, players, flips", [
    (["circle"], 2, 1),  # Does a flip.
    (["circle"], 1, 2),  # One player: the Double Flip.
])
def test_the_flips_happen_and_the_drone_comes_back_to_its_spot(flipping, shapes, players, flips):
    game = Game()
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    _, track, _ = game.fly(action="cast", shapes=shapes, players=players)
    assert flips_in(track) == flips, game.fleet.message
    assert unit.link.state == "flight"
    assert math.hypot(unit.link.x - home[0], unit.link.z - home[2]) < 0.1


def test_a_flip_carries_the_drone_away_from_the_casters(flipping):
    game = Game()
    unit = game.up()
    _, track, _ = game.fly(action="cast", shapes=["circle"], players=2)
    during = [z for _, _, _, z, s in track if s == "flip"]
    assert during[-1] - during[0] > 0.2  # Toward +z: away from the casters at z 1.2.


def test_the_barrel_roll_loops_the_loop_as_it_slides_to_the_casters_right():
    game = Game()
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    perf, track, misses = game.fly(action="cast", shapes=["hline", "circle"], players=2)
    assert perf.motion.name == "Barrel Roll" and flips_in(track) == 0
    xs = np.array([x for _, x, _, _, _ in track])
    ys = np.array([y for _, _, y, _, _ in track])
    assert xs.min() < home[0] - 0.3 and xs.max() > home[0] + 0.2  # Across in front of them (their right is -x)...
    assert np.ptp(ys) > 0.3  # ...looping as it goes...
    assert np.median(misses) < 0.06  # ...along the path.
    assert math.hypot(unit.link.x - home[0], unit.link.z - home[2]) < 0.05


def test_through_the_hoop_flies_away_from_the_casters_and_back():
    game = Game()
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    perf, track, misses = game.fly(action="hoop", level=2)
    assert game.fleet.snapshot()["spells"]["doing"] == "" and "hoop 2" in game.fleet.message
    assert max(z for _, _, _, z, _ in track) > home[2] + 1.1
    assert np.median(misses) < 0.08


def test_every_pair_is_flown_and_followed_closely():
    game = Game()
    game.up()
    for key in sorted(k for k in MOTIONS if "+" in k):
        perf, _, misses = game.fly(action="cast", shapes=key.split("+"), players=2)
        assert perf is not None and perf.motion.key == key, game.fleet.message
        assert np.median(misses) < 0.08 and np.percentile(misses, 90) < 0.12, key


def test_the_latest_spell_cast_mid_motion_flies_next():
    game = Game()
    game.up()
    game.say(action="cast", shapes=["hline", "hline"], players=2)
    game.run(1.0)
    game.say(action="cast", shapes=["vline"], players=2)
    game.say(action="cast", shapes=["triangle"], players=2)
    assert game.fleet.snapshot()["spells"]["next"] == "Flies a triangle"
    game.run(16.0)
    assert game.fleet.snapshot()["spells"]["doing"] == "Flies a triangle"


def test_a_motion_that_would_crowd_a_caster_is_flown_smaller_or_not_at_all(flipping):
    near = Game(casters=((0.0, 1.2, 1.2), (-1.0, 1.2, 3.2)))  # Someone off to the casters' right.
    near.up()
    near.fly(action="cast", shapes=["hline", "hline"], players=2)
    assert "smaller" in near.fleet.message
    close = Game(casters=((0.0, 1.2, 1.2), (0.0, 1.2, 3.8)))  # Someone just where a flip would come down.
    unit = close.up()
    perf, track, _ = close.fly(action="cast", shapes=["circle"], players=2)
    assert flips_in(track) == 0 and "caster is standing where it would come down" in close.fleet.message


def test_gita_in_the_way_shrinks_the_motion():
    game = Game()
    game.fleet.gita_place = lambda: (np.array((-1.2, 0.0, 3.2)), 0.8)  # Too tall to fly over at 1.2 m.
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    _, track, _ = game.fly(action="cast", shapes=["hline", "hline"], players=2)
    assert "smaller" in game.fleet.message
    assert min(x for _, x, _, _, _ in track) > -1.2 + 0.75


def test_a_low_power_limit_flies_the_same_shape_slower():
    game = Game(power=0.3)
    unit = game.up()
    home = game.fleet._holds[unit.index].home.copy()
    perf, track, misses = game.fly(seconds=60.0, action="cast", shapes=["hline"], players=2)
    assert perf.pace < 0.5 and "slower" in game.fleet.message
    assert max(abs(x - home[0]) for _, x, _, _, _ in track) > 0.35
    assert np.median(misses) < 0.05


def test_the_end_of_the_game_lands_the_drone_now_or_after_its_spell():
    game = Game()
    unit = game.up()
    game.say(action="cast", shapes=["hline", "hline"], players=2)
    game.run(1.0)
    game.say(action="land", after=True)  # Time is up: once the sway is done.
    game.run(5.0)
    assert unit.link.state == "flight"
    game.run(14.0)
    assert unit.link.state in ("landing", "ready")
    game.run(5.0)
    assert unit.link.state == "ready"
    unit = game.up()
    game.say(action="cast", shapes=["hline", "hline"], players=2)
    game.run(1.0)
    game.say(action="land")  # A new game: at once.
    game.run(0.1)
    assert unit.link.state == "landing" and game.fleet._spell_now is None


def test_a_stop_ends_the_spells_and_leviosa_waits_for_it_to_be_cleared():
    game = Game()
    unit = game.up()
    game.engine.emergency_stop()
    game.run(4.0)
    assert unit.link.state == "ready" and game.fleet.mode == "off"
    game.say(action="leviosa")
    game.run(2.0)
    assert unit.link.state == "ready" and "Clear the stop" in game.fleet.message


def test_unknown_spell_actions_are_refused():
    game = Game()
    with pytest.raises(ValueError):
        game.say(action="explode")


def test_a_drone_parked_nearby_only_keeps_the_sway_smaller_and_the_page_says_why():
    game = Game(count=3)  # Red takes off; Blue sits parked 0.8 m off its right.
    game.up()
    game.say(action="cast", shapes=["hline", "hline"], players=2)
    game.run(0.1)
    perf = game.fleet._spell_now
    assert perf is not None and perf.scale < 1.0
    note = game.fleet.snapshot()["spells"]["note"]
    assert note.startswith("Grand Sway, smaller") and "Blue is in the way" in note
    game.run(20.0)
    assert game.fleet.snapshot()["spells"]["note"] == ""  # Shown for a while, then gone.


# Real drones only, on the Spells page.


def test_the_spells_never_fly_a_simulated_drone():
    engine = Engine(Settings(drone_count=1), SoundBank(SOUNDS), persist=False)
    assert engine.drones.kind == "sim" and engine.drones.spells_real_only
    engine.tick(100.0)
    engine.spell_drone({"action": "leviosa"})
    for i in range(1, 300):
        engine.tick(100.0 + i * DT)
    assert engine.drones.units[0].link.state == "ready"
    assert "no real drone is connected" in engine.drones.snapshot()["spells"]["note"]


def test_the_page_connects_the_real_drones_and_only_when_it_needs_to(monkeypatch):
    engine = Engine(Settings(drone_count=1), SoundBank(SOUNDS), persist=False)
    asked = []
    monkeypatch.setattr(engine.drones, "connect", lambda kind: asked.append(kind))
    engine.spell_drone({"action": "connect"})
    assert asked == ["usb"]
    engine.drones.kind = "usb"  # Already real: left alone (a reconnect would land them).
    engine.spell_drone({"action": "connect"})
    assert asked == ["usb"]


def test_with_no_controller_plugged_in_it_stays_off_the_simulator_for_spells_and_says_why(monkeypatch):
    engine = Engine(Settings(drone_count=1), SoundBank(SOUNDS), persist=False)
    monkeypatch.setattr(drones_module, "load_library", lambda: None)
    monkeypatch.setattr(drones_module, "find_controllers", lambda: [])
    engine.spell_drone({"action": "connect"})
    assert engine.drones.kind == "sim" and "No CoDrone controller found" in engine.drones.link_error
    engine.spell_drone({"action": "leviosa"})
    assert engine.drones.units[0].link.state == "ready"


# A drone that is a rigid body in Motive, as Red is in the Dance Studio
# (2026-11-28: body 57, four markers within 4.4 cm). Flown here as a real one
# would be: the dashboard knows where it is only from the mocap.

from orchestra.robots.drones import BIND_TIMEOUT, DroneUnit, SimulatedDrone


class RealLike(SimulatedDrone):
    """Moves like the simulator, but says it is real: nothing reads its place
    but the mocap."""

    kind = "usb"


class RoomGame(Game):
    """The Dance Studio: one drone, a rigid body on the floor; a caster's wand."""

    def __init__(self, seen=True, **kw):
        super().__init__(count=1, **kw)
        self.fleet.spells_real_only = True
        self.fleet.kind = "usb"
        self.fleet.units = [DroneUnit(0, RealLike(0, 1))]
        self.seen = seen  # Whether Motive tracks the drone's rigid body.

    def frame(self):
        frame = super().frame()
        link = self.fleet.units[0].link
        if self.seen:
            p = (link.x, link.y + 0.03, link.z)
            frame.rigid_bodies.append(RigidBody(57, *p))
            square = [(0.0, 0.0), (0.04, 0.0), (0.04, 0.025), (0.0, 0.025)]  # Spread out: not a wand.
            frame.markers += [Marker((57 << 16) | (k + 1), p[0] + dx, p[1], p[2] + dz, labeled=True)
                              for k, (dx, dz) in enumerate(square)]
            frame.rigid_body_count = len(frame.rigid_bodies)
        return frame


def test_a_drone_that_is_a_rigid_body_is_found_as_it_rises_and_flies_the_spells():
    game = RoomGame()
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    fleet, unit = game.fleet, game.fleet.units[0]
    assert fleet.body_bindings == {0: 57} and unit.link.state == "flight"
    assert fleet._holds[0].phase == "flying"
    perf, track, misses = game.fly(action="cast", shapes=["vline"], players=2)
    assert perf is not None and perf.motion.name == "Moves up and down"
    ys = [y for _, _, y, _, _ in track]
    assert max(ys) > SPELL_HEIGHT + 0.25 and min(ys) < SPELL_HEIGHT - 0.25
    assert np.median(misses) < 0.05
    assert all(state in ("flight",) for *_, state in track)  # Never landing.


def test_the_spells_drone_is_not_landed_when_the_mocap_never_sees_it_rise():
    game = RoomGame(seen=False)
    game.fleet.rigid_bodies = {}  # (Checked as the engine hands them over.)
    game.run(0.5)
    game.engine.bodies[58] = {"id": 58, "t": game.t, "p": [3.0, 0.1, 3.0], "q": [0, 0, 0, 1], "tracked": True,
                              "line": False}  # Something else in the room, so the takeoff is allowed.
    game.say(action="leviosa")
    game.run(BIND_TIMEOUT + 10.0)
    unit = game.fleet.units[0]
    assert unit.link.state == "flight"  # Still up: hovering on its own.
    assert "hovers on its own" in game.fleet.snapshot()["spells"]["note"] or any(
        "hovers on its own" in n for n in game.engine.notices)
    game.say(action="cast", shapes=["vline"], players=2)
    game.run(1.0)
    assert game.fleet._spell_now is None and game.fleet._spell_next is not None  # Waiting to be seen.
    game.seen = True  # Motive finds it: it is matched, and flies the spell.
    game.run(10.0)
    assert game.fleet.body_bindings == {0: 57}
    assert game.fleet._spell_now is not None or game.fleet._spell_next is None


def test_the_spells_drone_is_not_landed_when_the_mocap_loses_it_mid_game():
    game = RoomGame()
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.seen = False  # Lost: say, the drone's markers are hidden for a while.
    game.run(6.0)
    assert game.fleet.units[0].link.state == "flight"
    assert "lost in the mocap" in game.fleet.snapshot()["spells"]["note"]
    game.seen = True
    game.run(3.0)
    assert game.fleet.units[0].link.state == "flight"


def test_the_end_of_the_round_still_lands_it():
    game = RoomGame()
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.say(action="land", after=True)
    game.run(6.0)
    assert game.fleet.units[0].link.state == "ready"


def test_a_wand_raised_as_the_drone_takes_off_is_not_taken_for_it():
    game = RoomGame()
    game.run(0.5)
    game.say(action="leviosa")
    game.casters[0] = game.casters[0] + np.array((0.0, 0.5, 0.0))  # Wand raised high meanwhile.
    game.run(12.0)
    assert game.fleet.body_bindings == {0: 57}


@pytest.mark.parametrize("host, axis", [("172.24.68.67", "y"), ("172.24.69.102", "z")])
def test_a_known_room_is_read_its_own_way_up_whatever_was_saved(monkeypatch, host, axis):
    import orchestra.engine as engine_module

    class Quiet:
        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

        def stop(self):
            pass
    monkeypatch.setattr(engine_module, "RelayClient", Quiet)
    saved = "z" if axis == "y" else "y"
    engine = Engine(Settings(mocap_source="relay", relay_host=host, up_axis=saved), SoundBank(SOUNDS), persist=False)
    engine.set_mocap_source("relay")
    assert engine.settings.up_axis == axis and engine.up_detector.decided == axis
    assert any("streams" in n for n in engine.notices)
    engine.set_mocap_source("relay", ip="10.0.0.9")  # A room it does not know: worked out from the markers.
    assert engine.up_detector.decided is None


def test_the_page_is_told_whether_the_mocap_sees_the_spells_drone():
    game = RoomGame(seen=False)
    game.run(0.5)
    game.engine.bodies[58] = {"id": 58, "t": game.t, "p": [3.0, 0.1, 3.0], "q": [0, 0, 0, 1], "tracked": True,
                              "line": False}
    game.say(action="leviosa")
    game.run(BIND_TIMEOUT + 2.0)
    assert game.fleet.snapshot()["spells"]["seen"] is False
    game.seen = True
    game.run(1.0)
    assert game.fleet.snapshot()["spells"]["seen"] is True


# Which rigid body a drone is, set by hand.


def test_a_drone_set_to_its_rigid_body_is_followed_by_it_from_takeoff_with_nothing_to_match():
    game = RoomGame()
    game.fleet.set_body(0, 57)
    assert game.engine.settings.drone_bodies == [57, None, None]  # Saved with the settings.
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    assert game.fleet.body_bindings == {} and game.fleet.body_of(0) == 57
    assert game.fleet._holds[0].phase == "flying"
    perf, track, misses = game.fly(action="cast", shapes=["vline"], players=2)
    assert perf is not None and np.median(misses) < 0.05
    assert game.fleet.snapshot()["drones"][0]["body"] == 57


def test_a_drone_set_to_a_rigid_body_motive_is_not_tracking_does_not_take_off():
    game = RoomGame()
    game.fleet.set_body(0, 61)
    game.run(0.5)
    game.say(action="leviosa")
    game.run(2.0)
    assert game.fleet.units[0].link.state == "ready"
    assert "rigid body (61) is not tracked" in game.fleet.snapshot()["spells"]["note"]


def test_one_rigid_body_is_one_drone():
    fleet = Engine(Settings(drone_count=3), SoundBank(SOUNDS), persist=False).drones
    fleet.set_body(0, 57)
    fleet.set_body(1, 57)
    assert fleet.body_pins == [None, 57, None]
    fleet.set_body(1, None)
    assert fleet.body_pins == [None, None, None]
    with pytest.raises(ValueError):
        fleet.set_body(5, 3)


def test_saved_rigid_bodies_come_back_with_the_settings():
    engine = Engine(Settings(drone_count=1, drone_bodies=[57, None, 12]), SoundBank(SOUNDS), persist=False)
    assert engine.drones.body_pins == [57, None, 12]


def test_the_spells_state_tells_a_recording_where_the_drone_was_meant_to_be():
    game = Game()
    game.up()
    game.say(action="cast", shapes=["hline"], players=2)
    game.run(1.0)
    debug = game.fleet.snapshot()["spells"]["debug"]
    motion = debug["motion"]
    assert motion["key"] == "hline" and 0.9 < motion["clock"] < 1.1 and len(motion["target"]) == 3
    assert debug["casters"] and debug["bodies"] == {"Red": None}
    assert game.fleet.snapshot()["drones"][0]["control"] is not None  # What its controller has learnt.


# A round is recorded, the page's own state with it.


def test_a_round_is_recorded_with_the_pages_own_state_and_stops_only_its_own_recording(tmp_path):
    import gzip
    import json
    import time

    from fastapi.testclient import TestClient

    from orchestra.app import create_app
    from orchestra.recorder import Recorder

    (tmp_path / "sounds").mkdir()
    app = create_app(Settings(mocap_source="sim"), tmp_path / "sounds", tmp_path / "dist", persist=False,
                     leaderboard_dir=tmp_path / "board")
    recorder = app.state.engine.recorder = Recorder(tmp_path / "logs")

    def ticks(socket, n):
        for _ in range(n * 3):
            if socket.receive_json()["type"] == "tick":
                n -= 1
                if n <= 0:
                    return

    with TestClient(app) as client, client.websocket_connect("/ws") as socket:
        ticks(socket, 2)
        socket.send_json({"type": "spells.record", "on": True})
        ticks(socket, 5)
        assert recorder.on
        socket.send_json({"type": "spells.log", "what": "stroke", "caster": 0, "points": [[0, 1, 2]]})
        socket.send_json({"type": "spells.log", "what": "state", "game": {"mana": 40}})
        ticks(socket, 30)
        socket.send_json({"type": "spells.record", "on": False})
        ticks(socket, 10)
        time.sleep(0.5)
        assert not recorder.on
        # One started by hand is left alone by a round's end.
        socket.send_json({"type": "recording.start"})
        ticks(socket, 5)
        socket.send_json({"type": "spells.record", "on": True})
        socket.send_json({"type": "spells.record", "on": False})
        ticks(socket, 10)
        assert recorder.on
        socket.send_json({"type": "recording.stop"})
        ticks(socket, 10)
        time.sleep(0.5)
    first = sorted((tmp_path / "logs").glob("session-*.jsonl.gz"))[0]
    events = [json.loads(line) for line in gzip.open(first, "rt")]
    spells = [e["e"] for e in events if e["k"] == "spells"]
    assert [e["what"] for e in spells] == ["stroke", "state"] and spells[0]["points"] == [[0, 1, 2]]
    commands = [e["c"]["type"] for e in events if e["k"] == "cmd"]
    assert "spells.log" not in commands  # Kept as its own kind, not twice.
    assert any(e["k"] == "state" and "spells" in e["s"]["drones"] for e in events)


@pytest.mark.parametrize("shapes", [["hline"], ["circle", "circle"]])
def test_the_whole_state_stays_plain_json_while_a_spell_is_flown(shapes):
    """Regression: the spell's debug detail once held numpy arrays, which the
    page's sender could not turn into JSON. Every tick to the page stopped,
    for good, from the first spell on, while the page still showed itself
    connected (so the drone seemed never to land, and recordings never stopped)."""
    import json

    game = Game()
    game.up()
    game.say(action="cast", shapes=shapes, players=2)
    for _ in range(40):
        game.run(0.1)
        json.dumps(game.engine.snapshot(game.t))  # Strict: no fallback for numpy here.


def test_the_page_keeps_getting_ticks_through_a_spell(tmp_path):
    from fastapi.testclient import TestClient

    from orchestra.app import create_app

    (tmp_path / "sounds").mkdir()
    app = create_app(Settings(mocap_source="sim", drone_count=1, drone_power=1.0), tmp_path / "sounds",
                     tmp_path / "dist", persist=False, leaderboard_dir=tmp_path / "board")
    app.state.engine.drones.spells_real_only = False
    with TestClient(app) as client, client.websocket_connect("/ws") as socket:
        socket.send_json({"type": "spells.drone", "action": "leviosa"})
        seen = []
        for _ in range(6000):
            message = socket.receive_json()
            if message["type"] != "tick":
                continue
            spells = message["state"]["drones"]["spells"]
            seen.append(spells["doing"])
            if spells["state"] == "flight" and (message["state"]["drones"]["drones"][0].get("formation") or {}).get(
                    "phase") == "flying" and not any(seen[:-1]):
                socket.send_json({"type": "spells.drone", "action": "cast", "shapes": ["hline"], "players": 2})
            if "Moves left and right" in seen and seen[-1] == "" and seen.count("Moves left and right") > 20:
                break
    assert seen.count("Moves left and right") > 20 and seen[-1] == ""  # Ticks all through it, and after.


# Through a hoop that is a rigid body in Motive.

from orchestra.mocap.bodies import plane
from orchestra.robots.spellflight import HOOP_APPROACH, through_hoop


def ring(centre, normal, radius=0.3, count=5):
    """Markers round a hoop: centre (x, y, z), square to normal."""
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    a = np.cross(normal, (0.0, 1.0, 0.0) if abs(normal[1]) < 0.9 else (1.0, 0.0, 0.0))
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    return [np.asarray(centre, float) + radius * (math.cos(k * 2.4) * a + math.sin(k * 2.4) * b) for k in range(count)]


def test_a_rings_markers_give_its_centre_and_the_way_through_it():
    centre, normal = plane(ring((1.0, 1.2, 3.0), (0.3, 0.0, 1.0)))
    assert np.allclose(centre, (1.0, 1.2, 3.0), atol=0.06)
    assert abs(float(normal @ (np.array((0.3, 0.0, 1.0)) / np.hypot(0.3, 1.0)))) > 0.999


def test_the_path_through_a_hoop_goes_from_the_drones_side_through_its_centre_and_home():
    origin = np.array((0.0, 1.2, 3.2))
    right, forward = np.array((-1.0, 0.0, 0.0)), np.array((0.0, 0.0, 1.0))
    centre = np.array((0.0, 1.0, 4.4))
    motion = through_hoop("Through hoop 1", origin, right, forward, centre, np.array((0.0, 0.0, -1.0)))
    perf = Performance(motion, origin, right, forward)
    points = perf.path_points(0.02)
    assert np.allclose(points[0], origin) and np.allclose(points[-1], origin, atol=1e-6)
    nearest = min(points, key=lambda p: np.linalg.norm(p - centre))
    assert np.linalg.norm(nearest - centre) < 0.03  # Right through the middle.
    assert max(p[2] for p in points) == pytest.approx(4.4 + HOOP_APPROACH, abs=0.01)  # Out beyond it...
    assert motion.peak_side <= 0.72


class HoopGame(RoomGame):
    """The room, with a hoop that is a rigid body (ID 70)."""

    def __init__(self, hoop=None, **kw):
        super().__init__(**kw)
        self.hoop = hoop  # (centre, normal), or None: not in view.

    def frame(self):
        frame = super().frame()
        if self.hoop is not None:
            markers = ring(*self.hoop)
            frame.rigid_bodies.append(RigidBody(70, *np.mean(markers, axis=0)))
            frame.markers += [Marker((70 << 16) | (k + 1), *m, labeled=True) for k, m in enumerate(markers)]
            frame.rigid_body_count = len(frame.rigid_bodies)
        return frame


@pytest.mark.parametrize("centre, normal, axis", [
    ((0.0, 1.3, 4.5), (0.0, 0.0, 1.0), 2),  # Ahead, away from the casters.
    ((-1.3, 1.0, 3.2), (1.0, 0.0, 0.0), 0),  # Off to the casters' right, lower.
])
def test_the_drone_flies_through_the_hoop_it_is_given(centre, normal, axis):
    game = HoopGame(hoop=(centre, normal))
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    perf, track, misses = game.fly(action="hoop", level=1, body=70)
    assert perf is not None and perf.motion.name == "Through hoop 1", game.fleet.message
    # Where it crossed the hoop's plane, it was this far from the hoop's centre.
    crossings = []
    for (_, *a, _), (_, *b, _) in zip(track, track[1:]):
        a, b = np.array(a), np.array(b)
        if (a[axis] - centre[axis]) * (b[axis] - centre[axis]) < 0:
            f = (centre[axis] - a[axis]) / (b[axis] - a[axis])
            crossings.append(float(np.linalg.norm(a + f * (b - a) - np.array(centre))))
    assert len(crossings) == 2 and max(crossings) < 0.1, crossings  # Through and back, near the middle.
    assert np.median(misses) < 0.06


def test_a_hoop_the_mocap_cannot_see_gets_the_straight_pass_and_the_page_says_so():
    game = HoopGame(hoop=None)
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.say(action="hoop", level=2, body=70)
    game.run(0.2)
    assert game.fleet._spell_now is not None and game.fleet._spell_now.motion is MOTIONS["hoop"]
    assert "hoop 70 is not in the mocap's view" in game.fleet.snapshot()["spells"]["note"]


# From the session of 2026-11-28 19:52 (session-20261128-195221): every spell
# was refused, "a parked drone is in the way" (the scene had captured the
# drone's own rigid-body markers as a second drone), then, with that fixed,
# "within 0.9 m of a caster" (the caster stood 0.89 m off; and the scene had
# taken the caster's wand for Gita).

from types import SimpleNamespace


class SceneSeesTheDrone:
    """A captured scene whose one drone cluster is the drone's own markers."""

    def __init__(self, link):
        self.link, self.captured, self.version = link, True, 1

    @property
    def drones(self):
        return [SimpleNamespace(pos=np.array((self.link.x, self.link.y + 0.03, self.link.z)), floor=0.0,
                                vel=np.zeros(3), seen=1e9, yaw=0.0)]


def test_the_scene_capturing_the_drones_own_markers_does_not_put_it_in_its_own_way():
    game = RoomGame()
    game.fleet.scene = SceneSeesTheDrone(game.fleet.units[0].link)
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    # Followed (by its rigid body or by that cluster: both are its own markers)...
    assert game.fleet.fix(game.fleet.units[0], game.t) is not None
    perf, _, misses = game.fly(action="cast", shapes=["vline"], players=1)
    assert perf is not None and perf.motion.name == "Grand Bob", game.fleet.message  # ...and not in its own way.
    assert np.median(misses) < 0.05


def test_a_drone_parked_elsewhere_is_still_kept_clear_of():
    game = RoomGame()
    link = game.fleet.units[0].link
    elsewhere = SimpleNamespace(captured=True, version=1, drones=[SimpleNamespace(pos=np.array((-0.4, 0.03, 3.2)), floor=0.0)])
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.fleet.scene = elsewhere
    game.say(action="cast", shapes=["hline", "hline"], players=2)
    game.run(0.2)
    assert "parked drone" in game.fleet.snapshot()["spells"]["note"]  # Smaller, or not flown.


def test_a_caster_standing_as_close_as_in_that_session_still_sees_the_spells():
    game = Game(casters=((0.0, 1.0, 3.2 - 0.89),))  # 0.89 m from where it hovers.
    game.up()
    for shapes in (["hline"], ["vline"], ["circle"], ["triangle"]):
        perf, _, _ = game.fly(action="cast", shapes=shapes, players=1)
        assert perf is not None, f"{shapes}: {game.fleet.message}"


def test_a_caster_standing_closer_still_only_stops_what_would_come_closer(monkeypatch):
    game = Game(casters=((0.0, 1.0, 3.2 - 0.45),))
    game.up()
    perf, _, _ = game.fly(action="cast", shapes=["hline", "hline"], players=2)
    assert perf is not None  # Sideways: never nearer than they stand.
    # No spell in the spellbook comes toward the casters; one that did would be stopped.
    toward = MotionPath("triangle+triangle", "Comes closer").to(2.0, (0, 0, -0.4)).to(2.0, (0, 0, 0)).build()
    monkeypatch.setitem(MOTIONS, "triangle+triangle", toward)
    game.say(action="cast", shapes=["triangle", "triangle"], players=2)
    game.run(0.2)
    assert game.fleet._spell_now is None and "caster" in game.fleet.snapshot()["spells"]["note"]


def test_the_scene_is_never_shown_the_spells_wands():
    game = Game(casters=((0.0, 1.2, 1.2),))
    seen = []
    update = game.engine.scene.update
    game.engine.scene.update = lambda t, markers: (seen.append({(m.id >> 16) & 0xFFFF for m in markers}), update(t, markers))
    game.run(1.0)
    assert all(50 not in models for models in seen[5:])  # The wand (body 50), once known to be one.


# After a hoop: Gita does a little spin.


def gita_turned(game, seconds, step=0.1):
    """How far Gita turns (radians) over the next seconds, and when it starts."""
    link, turned, started = game.engine.gita.link, 0.0, None
    last = link.heading
    for _ in range(int(seconds / step)):
        game.run(step)
        change = abs(link.heading - last)
        last = link.heading
        if change > 1e-6 and started is None:
            started = game.t
        turned += change
    return turned, started


def test_gita_spins_once_when_the_drone_is_back_from_the_hoop():
    game = Game()
    assert game.engine.gita.mode == "off"  # Not driven by anything else.
    game.up()
    game.say(action="hoop", level=1, spin=True)
    game.run(0.2)
    perf = game.fleet._spell_now
    assert perf is not None
    ends = game.t + perf.motion.seconds - perf.clock
    turned, started = gita_turned(game, perf.motion.seconds + 8.0)
    assert started is not None and started >= ends - 0.1  # Only once the drone is back...
    assert 2 * math.pi * 0.9 < turned < 2 * math.pi * 1.2  # ...one turn...
    assert game.engine.gita.mode == "off"  # ...and its mode is left as it was.


def test_no_spin_after_other_spells_or_when_it_is_switched_off():
    game = Game()
    game.up()
    game.fly(action="cast", shapes=["hline"], players=2)
    turned, _ = gita_turned(game, 2.0)
    assert turned < 1e-6
    game.fly(action="hoop", level=1, spin=False)
    turned, _ = gita_turned(game, 6.0)
    assert turned < 1e-6


def test_no_spin_while_gita_is_stopped():
    game = Game()
    game.up()
    game.engine.gita.emergency_stop()
    game.fly(action="hoop", level=1, spin=True)
    turned, _ = gita_turned(game, 6.0)
    assert turned < 1e-6


# A flip on a battery too low for one.


def test_on_a_battery_too_low_to_flip_it_hops_instead_and_the_page_says_why(flipping):
    game = RoomGame()
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.fleet.units[0].link.battery = 29
    perf, track, _ = game.fly(action="cast", shapes=["circle"], players=2)
    assert flips_in(track) == 0
    assert max(y for _, _, y, _, _ in track) > SPELL_HEIGHT + 0.18  # The hop.
    assert perf is not None and perf.hop_at is not None
    game.say(action="cast", shapes=["circle"], players=2)
    game.run(1.0)
    assert "battery is 29%" in game.fleet.snapshot()["spells"]["note"]
    assert "hops instead" in game.fleet.snapshot()["spells"]["note"]


def test_between_40_and_50_percent_it_still_tries_and_warns(flipping):
    game = RoomGame()
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.fleet.units[0].link.battery = 45
    game.say(action="cast", shapes=["circle"], players=2)
    game.run(1.2)
    assert "may refuse to flip" in game.fleet.snapshot()["spells"]["note"]
    assert game.fleet.units[0].link.state == "flip"


# From the session of 2026-11-28 20:39 (session-20261128-203903): Motive lost
# Red's rigid body for 90 s (only 2-3 of its 4 markers in view, so it could
# not solve it) while those markers went on being seen, loose. Nothing steered
# the drone all that time, and the spells cast waited behind a frozen one.


class LosesItsBody(RoomGame):
    """Motive stops solving the drone's rigid body; `visible` of its markers
    are still seen, unlabeled."""

    def __init__(self, visible=2, **kw):
        super().__init__(**kw)
        self.lost, self.visible = False, visible

    def frame(self):
        frame = super().frame()
        if self.lost:
            body = next(b for b in frame.rigid_bodies if b.id == 57)
            body.tracked = False
            drone = [m for m in frame.markers if (m.id >> 16) == 57][: self.visible]
            frame.markers = [m for m in frame.markers if (m.id >> 16) != 57]
            frame.markers += [Marker(64000 + k, m.x, m.y, m.z) for k, m in enumerate(drone)]
        return frame


def up_and_lose_it(**kw):
    game = LosesItsBody(**kw)
    game.run(0.5)
    game.say(action="leviosa")
    game.run(12.0)
    game.lost = True
    game.run(1.0)
    return game


def test_a_drone_whose_rigid_body_motive_loses_is_followed_by_its_loose_markers():
    game = up_and_lose_it(visible=2)
    status = game.fleet.snapshot()["spells"]
    assert status["seen"] and status["by"] == "markers"
    assert "following its 2 markers" in status["note"]
    perf, track, misses = game.fly(action="cast", shapes=["hline"], players=1)  # Steered all through it.
    assert perf is not None and perf.motion.name == "Grand Sway"
    assert np.median(misses) < 0.06
    game.lost = False
    game.run(0.5)
    assert game.fleet.snapshot()["spells"]["by"] == "body"


def test_a_wand_passing_close_is_not_taken_for_the_lost_drone():
    game = up_and_lose_it(visible=1)
    unit = game.fleet.units[0]
    game.casters.append(np.array((unit.link.x + 0.12, unit.link.y, unit.link.z)))  # A wand right beside it.
    game.run(2.0)
    fix = game.fleet.fix(unit, game.t)
    assert np.linalg.norm(fix.pos - np.array((unit.link.x, unit.link.y + 0.03, unit.link.z))) < 0.08


def test_a_spell_is_dropped_when_the_drone_is_unseen_too_long_and_the_next_one_flies_when_it_is_back():
    game = up_and_lose_it(visible=0)  # Nothing of it in view at all.
    game.lost = False
    game.run(1.0)
    game.say(action="cast", shapes=["hline", "hline"], players=2)
    game.run(1.0)
    assert game.fleet._spell_now is not None
    game.lost = True
    game.run(4.0)
    assert game.fleet._spell_now is None and "Grand Sway stopped: the mocap lost Red" in game.fleet.snapshot()["spells"]["note"]
    game.say(action="cast", shapes=["vline"], players=1)
    game.run(1.0)
    assert game.fleet._spell_now is None  # Waits while it is unseen...
    game.lost = False
    game.run(2.0)
    assert game.fleet._spell_now is not None and game.fleet._spell_now.motion.name == "Grand Bob"  # ...then flies.
