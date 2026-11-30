import math
import sys
import time
import types
from enum import Enum

import numpy as np
import pytest

from orchestra.conductor.gesture import WandFeatures
from orchestra.conductor.score import Music
from orchestra.config import Settings
from orchestra.robots import drones as drones_module
from orchestra.robots.formation import Fix, forward_of
from orchestra.robots.drones import (
    SIM_ROW_Z,
    COMMAND_TIMEOUT,
    MAX_POWER,
    DroneFleet,
    SimulatedDrone,
    Sticks,
    UsbDrone,
    wand_sticks,
)


def tracked(**fields):
    return WandFeatures(t=0.0, tracked=True, **fields)


def flying_fleet(count: int = 3) -> DroneFleet:
    fleet = DroneFleet(Settings(drone_count=count))
    fleet.set_auto_fly(False)  # Flown by hand: the tempo does not pick how many.
    fleet.takeoff()
    run(fleet, 3.0)
    assert all(u.link.state == "flight" for u in fleet.units)
    return fleet


def run(fleet: DroneFleet, seconds: float, start: float = 0.0, wand=None, music=None) -> float:
    dt = 0.01
    steps = int(seconds / dt)
    for i in range(steps):
        fleet.update(dt, start + i * dt, wand or WandFeatures(t=0.0), music or Music())
    return start + steps * dt


# The wand mapping.


def test_lost_wand_gives_no_command_so_the_drones_hover():
    assert wand_sticks(WandFeatures(t=0.0), Music(), "follow", 0, 3, 0.0) is None
    assert wand_sticks(WandFeatures(t=0.0), Music(playing=True), "dance", 0, 3, 0.0) is None


def test_follow_dead_zone_holds_the_formation_still():
    assert wand_sticks(tracked(lateral=0.1, height=-0.1, reach=0.2), Music(), "follow", 0, 3, 0.0) == Sticks()


def test_follow_moves_with_the_wand():
    sticks = wand_sticks(tracked(lateral=1.0, height=1.0, reach=-1.0), Music(), "follow", 0, 3, 0.0)
    assert sticks.roll == pytest.approx(1.0)  # Wand right: slide right.
    assert sticks.throttle == pytest.approx(1.0)  # Wand up: climb.
    assert sticks.pitch == pytest.approx(-1.0)  # Wand pulled in: back off.


def test_dance_is_still_until_the_music_plays():
    assert wand_sticks(tracked(), Music(playing=False), "dance", 0, 3, 1.0) == Sticks()


def beating(t: float, bpm: float = 120.0) -> Music:
    """The music as conduct() leaves it: last_beat and the count move every beat."""
    period = 60.0 / bpm
    count = int(t / period)
    return Music(playing=True, bpm=bpm, dynamics=1.0, last_beat=count * period, beats_heard=count)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_dance_bobs_in_time_and_stays_at_height(index):
    seconds, steps = 8.0, 4000  # Sixteen beats at 120 bpm.
    climb = peak = 0.0
    for i in range(steps):
        t = i * seconds / steps
        sticks = wand_sticks(tracked(intensity=0.8), beating(t), "dance", index, 3, t)
        climb += sticks.throttle * seconds / steps
        peak = max(peak, abs(sticks.throttle))
    assert climb == pytest.approx(0.0, abs=0.05)


def test_dancing_drones_stay_near_their_takeoff_height_for_a_whole_piece():
    fleet = flying_fleet(3)
    fleet.set_style("dance")  # The open-loop dance, not the mocap formation.
    fleet.set_mode("wand")
    dt, t = 0.01, 0.0
    for _ in range(int(60.0 / dt)):
        t += dt
        fleet.update(dt, t, tracked(intensity=0.5), beating(t))
    for unit in fleet.units:
        assert 0.4 < unit.link.y < 1.2
        assert abs(unit.link.x - SimulatedDrone(unit.index, 3).x) < 0.5


def test_dance_ripples_along_the_row():
    music = Music(playing=True, bpm=120.0, dynamics=1.0, last_beat=0.0)
    first, second = (wand_sticks(tracked(intensity=0.5), music, "dance", i, 3, 0.1) for i in (0, 1))
    assert first.throttle != pytest.approx(second.throttle)


def test_dance_grows_with_intensity():
    music = Music(playing=True, bpm=120.0, dynamics=0.0, last_beat=0.0)
    calm = wand_sticks(tracked(intensity=0.0), music, "dance", 0, 1, 0.25)
    wild = wand_sticks(tracked(intensity=1.0), music, "dance", 0, 1, 0.25)
    assert math.hypot(wild.roll, wild.pitch) > 1.3 * math.hypot(calm.roll, calm.pitch)


# Safety.


def test_power_ceiling_cannot_be_raised_past_the_hard_limit():
    fleet = DroneFleet(Settings())
    fleet.set_power(5.0)
    assert fleet.power == MAX_POWER
    assert fleet.power == 1.0  # Full stick is the most there is.
    assert Sticks(roll=1.0, throttle=-3.0).powers(fleet.power) == (100, 0, 0, -100)
    fleet.set_power(0.05)
    assert fleet.power == 0.1  # And it never goes below a tenth.


def test_nan_sticks_are_treated_as_centre():
    assert Sticks(roll=math.nan, yaw=math.inf).clamped() == Sticks()


def test_teleop_is_a_deadman_hold():
    fleet = flying_fleet(1)
    fleet.set_mode("teleop")
    fleet.teleop(Sticks(pitch=1.0), None, now=10.0)
    fleet.update(0.1, 10.1, WandFeatures(t=0.0), Music())
    assert fleet.units[0].gate.output.pitch > 0
    # No fresh command: the stick springs back and the drone hovers.
    for i in range(50):
        fleet.update(0.01, 10.1 + COMMAND_TIMEOUT + i * 0.01, WandFeatures(t=0.0), Music())
    assert fleet.units[0].gate.output == Sticks()


def test_teleop_only_counts_in_teleop_mode_and_reaches_only_the_chosen_drone():
    fleet = flying_fleet(3)
    fleet.teleop(Sticks(roll=1.0), None, now=10.0)
    fleet.update(0.1, 10.05, WandFeatures(t=0.0), Music())
    assert all(u.gate.output == Sticks() for u in fleet.units)

    fleet.set_mode("teleop")
    fleet.teleop(Sticks(roll=1.0), 1, now=10.0)
    fleet.update(0.1, 10.05, WandFeatures(t=0.0), Music())
    assert [u.gate.output.roll > 0 for u in fleet.units] == [False, True, False]


def test_stop_all_lands_rather_than_dropping_and_blocks_flying_until_cleared():
    fleet = flying_fleet(2)
    fleet.set_mode("wand")
    fleet.emergency_stop()
    assert fleet.mode == "off"
    assert all(u.link.state == "landing" for u in fleet.units)
    assert not fleet.set_mode("teleop")
    run(fleet, 3.0)
    assert all(u.link.state == "ready" for u in fleet.units)
    fleet.takeoff()
    assert all(u.link.state == "ready" for u in fleet.units)

    fleet.release()
    assert fleet.set_mode("teleop")
    fleet.takeoff()
    assert all(u.link.state == "takeoff" for u in fleet.units)


def test_kill_cuts_the_motors_at_once():
    fleet = flying_fleet(2)
    fleet.kill()
    assert all(u.link.state == "ready" and u.link.y == 0.0 for u in fleet.units)
    assert fleet.stopped


def test_flourish_twirls_each_drone_in_turn_only_when_following_the_wand():
    fleet = flying_fleet(3)
    fleet.set_choreography("dances")  # The twirl is part of the dances.
    fleet.set_style("dance")  # The open-loop dance, not the mocap formation.
    assert not fleet.flourish(5.0)  # Off: never surprise the operator.
    fleet.set_mode("wand")
    assert fleet.flourish(5.0)
    starts = [u.twirl_from for u in fleet.units]
    assert starts == sorted(starts) and starts[0] < starts[-1]

    music = Music(playing=True, bpm=100.0, dynamics=0.5, last_beat=5.0)
    heading = [u.link.heading for u in fleet.units]
    run(fleet, 3.0, start=5.0, wand=tracked(intensity=0.3), music=music)
    assert all(abs(u.link.heading - h) > 1.0 for u, h in zip(fleet.units, heading))
    assert not any(math.isfinite(u.twirl_from) for u in fleet.units)


def test_simulated_drone_takes_off_flies_and_lands():
    drone = SimulatedDrone(0, 1)
    drone.send((0, 100, 0, 0), 0.1)
    assert drone.z == SIM_ROW_Z  # On the ground, sticks do nothing.
    drone.takeoff()
    for _ in range(30):
        drone.send((0, 0, 0, 0), 0.1)
    assert drone.state == "flight" and drone.y == pytest.approx(0.8)
    drone.send((0, 100, 0, 0), 0.5)
    assert drone.z > SIM_ROW_Z  # Forward is away from the conductor.
    drone.send((100, 0, 0, 0), 0.5)
    assert drone.x < 0  # The conductor's right, which is -x.
    drone.land()
    for _ in range(30):
        drone.send((0, 0, 0, 0), 0.1)
    assert drone.state == "ready" and drone.y == 0.0


def test_simulator_count_is_bounded():
    fleet = DroneFleet(Settings())
    fleet.set_count(7)
    assert len(fleet.units) == 3
    fleet.set_count(0)
    assert len(fleet.units) == 1


def test_no_controllers_falls_back_to_the_simulator_and_says_why(monkeypatch):
    monkeypatch.setattr(drones_module, "find_controllers", lambda: [])
    fleet = DroneFleet(Settings())
    fleet.connect("usb")
    assert fleet.kind == "sim"
    assert "No CoDrone controller" in fleet.link_error


# The real link, against a stand-in for the codrone_edu library.


class FakeModeFlight(Enum):
    None_ = 0x00
    Ready = 0x10
    TakeOff = 0x12
    Flight = 0x13
    Landing = 0x14


class FakeDrone:
    instances: list["FakeDrone"] = []
    battery = 80

    def __init__(self, **_):
        self.calls: list[tuple] = []
        self.flight = FakeModeFlight.Ready
        self.timeStartProgram = time.time()
        self.silent = False  # True: the drone stops answering, as on a lost link.
        self.ignores_stop = 0  # Stop packets to lose before one gets through.
        self._stamp = 0.0
        self._thread = types.SimpleNamespace(is_alive=lambda: True)
        FakeDrone.instances.append(self)

    def open(self, port):
        self.calls.append(("open", port))

    def close(self):
        self.calls.append(("close",))

    def get_state_data(self, delay=0.01):
        # Like the library: the last state received, stamped when it arrived.
        if not self.silent:
            self._stamp = time.time() - self.timeStartProgram
        return [self._stamp, None, self.flight, None, None, None, self.battery]

    def get_height(self, unit="cm"):
        return 0.5

    def sendControl(self, *powers):
        self.calls.append(("control", powers))

    def sendTakeOff(self):
        self.calls.append(("takeoff",))
        self.flight = FakeModeFlight.Flight

    def sendLanding(self):
        self.calls.append(("land",))
        if not self.silent:  # A lost packet changes nothing.
            self.flight = FakeModeFlight.Landing

    def sendStop(self):
        self.calls.append(("stop",))
        if self.ignores_stop:
            self.ignores_stop -= 1
        elif not self.silent:
            self.flight = FakeModeFlight.Ready

    def set_drone_LED(self, *args):
        self.calls.append(("led", args))

    def set_controller_LED(self, *args):
        self.calls.append(("controller_led", args))

    def drone_buzzer(self, note, duration):
        self.calls.append(("buzz", note))

    def sendFlip(self, mode):
        self.calls.append(("flip", mode.name))

    def names(self):
        return [c[0] for c in self.calls]


@pytest.fixture
def fake_library(monkeypatch):
    FakeDrone.instances = []
    FakeDrone.battery = 80
    package = types.ModuleType("codrone_edu")
    drone = types.ModuleType("codrone_edu.drone")
    system = types.ModuleType("codrone_edu.system")
    drone.Drone = FakeDrone
    system.ModeFlight = FakeModeFlight
    system.FlightEvent = Enum("FlightEvent", {"FlipFront": 0x14, "FlipRear": 0x15, "FlipLeft": 0x16, "FlipRight": 0x17})
    monkeypatch.setitem(sys.modules, "codrone_edu", package)
    monkeypatch.setitem(sys.modules, "codrone_edu.drone", drone)
    monkeypatch.setitem(sys.modules, "codrone_edu.system", system)
    monkeypatch.setattr(drones_module, "find_controllers", lambda: ["/dev/a", "/dev/b", "/dev/c", "/dev/d"])
    monkeypatch.setattr(drones_module, "TAKEOFF_QUIET_SECONDS", 0.0)  # Tested on its own below.
    return FakeDrone


def test_loading_the_real_library_leaves_asyncio_sleep_alone(monkeypatch):
    """codrone_edu swaps asyncio.sleep for one that raises outside a browser."""
    import asyncio

    for name in [m for m in sys.modules if m.startswith("codrone_edu")]:
        monkeypatch.delitem(sys.modules, name)
    real_sleep = asyncio.sleep
    drones_module.load_library()
    assert asyncio.sleep is real_sleep
    asyncio.run(asyncio.sleep(0.01))  # The crash the dashboard hit.


def test_choosing_real_drones_keeps_the_event_loop_working(monkeypatch):
    import asyncio

    for name in [m for m in sys.modules if m.startswith("codrone_edu")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(drones_module, "find_controllers", lambda: [])

    async def press_real_drones_then_keep_running():
        DroneFleet(Settings()).connect("usb")
        await asyncio.sleep(0.15)  # Longer than the library's 0.1 s interval.

    asyncio.run(press_real_drones_then_keep_running())


def wait_for(condition, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_real_fleet_uses_at_most_three_controllers_each_lit_its_own_colour(fake_library):
    fleet = DroneFleet(Settings())
    fleet.connect("usb")
    try:
        assert fleet.kind == "usb"
        assert [u.link.port for u in fleet.units] == ["/dev/a", "/dev/b", "/dev/c"]
        assert "first 3" in fleet.message
        wait_for(lambda: len(fake_library.instances) == 3 and all(
            "led" in d.names() for d in fake_library.instances))
        colours = {d.calls[1][1][:3] for d in fake_library.instances}
        assert len(colours) == 3
        wait_for(lambda: all(u.link.state == "ready" for u in fleet.units))
    finally:
        fleet.close(wait=2.0)


def test_real_drone_streams_sticks_only_while_flying_and_lands_on_close(fake_library):
    link = UsbDrone("/dev/a", 0)
    wait_for(lambda: link.state == "ready")
    drone = fake_library.instances[0]
    link.send((10, 0, 0, 0), 0.01)
    time.sleep(0.15)
    assert "control" not in drone.names()

    link.takeoff()
    wait_for(lambda: link.state == "flight")
    wait_for(lambda: ("control", (10, 0, 0, 0)) in drone.calls)

    link.close()
    link.join(2.0)
    assert "land" in drone.names()
    assert drone.names()[-1] == "close"


def test_real_kill_wins_over_a_takeoff_asked_for_at_the_same_moment(fake_library):
    link = UsbDrone("/dev/a", 0)
    wait_for(lambda: link.state == "ready")
    drone = fake_library.instances[0]
    link.takeoff()
    link.kill()
    wait_for(lambda: "stop" in drone.names())
    assert "takeoff" not in drone.names()
    link.close()
    link.join(2.0)


def flying_link(fake_library) -> tuple[UsbDrone, FakeDrone]:
    link = UsbDrone("/dev/a", 0)
    wait_for(lambda: link.state == "ready")
    link.takeoff()
    wait_for(lambda: link.state == "flight")
    return link, fake_library.instances[0]


def test_kill_keeps_sending_stop_until_the_drone_confirms_it(fake_library):
    link, drone = flying_link(fake_library)
    drone.ignores_stop = 12  # The first dozen stops are lost on the radio.
    link.kill()
    wait_for(lambda: drone.flight is FakeModeFlight.Ready and link.state == "ready")
    sent = drone.names().count("stop")
    assert sent > 12
    time.sleep(0.3)
    assert drone.names().count("stop") == sent  # Confirmed, so it stops repeating.
    link.close()
    link.join(2.0)


def test_kill_keeps_trying_a_drone_that_has_gone_quiet(fake_library):
    link, drone = flying_link(fake_library)
    drone.silent = True
    link.kill()
    time.sleep(1.0)
    assert drone.names().count("stop") > 10
    link.close()
    link.join(6.0)


def test_land_is_repeated_until_the_drone_starts_landing(fake_library):
    link, drone = flying_link(fake_library)
    drone.silent = True  # Landings sent now are lost...
    link.land()
    wait_for(lambda: drone.names().count("land") >= 3)
    drone.silent = False  # ...until the link comes back.
    wait_for(lambda: link.state == "landing")
    sent = drone.names().count("land")
    time.sleep(0.5)
    assert drone.names().count("land") == sent
    link.close()
    link.join(2.0)


def test_a_drone_that_stops_answering_is_not_shown_as_connected(fake_library):
    link, drone = flying_link(fake_library)
    assert link.status()["ok"]
    link.send((40, 0, 0, 0), 0.01)
    wait_for(lambda: ("control", (40, 0, 0, 0)) in drone.calls)
    drone.silent = True
    wait_for(lambda: not link.status()["ok"], timeout=4.0)
    status = link.status()
    assert "No reply" in status["detail"] and status["state"] == "flight"
    # It cannot be seen, so it is not steered: the sticks go to centre.
    drone.calls.clear()
    time.sleep(0.2)
    assert {c[1] for c in drone.calls if c[0] == "control"} == {(0, 0, 0, 0)}
    link.close()
    link.join(2.0)


def test_a_dead_receive_thread_is_reported(fake_library):
    link = UsbDrone("/dev/a", 0)
    wait_for(lambda: link.state == "ready")
    fake_library.instances[0]._thread = types.SimpleNamespace(is_alive=lambda: False)
    wait_for(lambda: not link.status()["ok"])
    assert "stopped reading" in link.status()["detail"]
    link.close()
    link.join(2.0)


def test_a_bad_packet_does_not_end_the_receive_loop(monkeypatch):
    """The library's loop dies on the first decoding error; ours carries on."""
    drones_module.load_library()
    from codrone_edu.protocol import DataType

    class Port:
        def read(self):
            return b"x"

    errors = []
    drone = types.SimpleNamespace(
        _flagThreadRun=True, _flagCheckBackground=True, _serialport=Port(), _bufferQueue=None
    )
    reads = []
    drone._bufferQueue = types.SimpleNamespace(put=reads.append)
    checks = iter([ValueError("bad enum"), DataType.None_, DataType.State, DataType.None_])

    def check():
        result = next(checks)
        if isinstance(result, Exception):
            raise result
        if result is DataType.None_ and len(reads) >= 2:
            drone._flagThreadRun = False
        return result

    drone.check = check
    drones_module.safe_receive(drone, errors.append)
    assert len(errors) == 1 and len(reads) >= 2


def test_low_battery_refuses_takeoff(fake_library):
    fake_library.battery = 12
    fleet = DroneFleet(Settings())
    fleet.connect("usb")
    try:
        wait_for(lambda: all(u.link.battery == 12 for u in fleet.units))
        fleet.takeoff()
        time.sleep(0.15)
        assert all("takeoff" not in d.names() for d in fake_library.instances)
        assert "battery" in fleet.message
    finally:
        fleet.close(wait=2.0)


def test_a_port_that_will_not_open_is_reported_not_raised(fake_library, monkeypatch):
    def refuse(self, port):
        raise SystemExit  # What the library does when the port will not open.

    monkeypatch.setattr(FakeDrone, "open", refuse)
    link = UsbDrone("/dev/a", 0)
    link.join(2.0)
    status = link.status()
    assert not status["ok"] and "/dev/a" in status["detail"]


# Through the engine.


@pytest.fixture
def engine():
    from pathlib import Path

    from orchestra.conductor.sounds import SoundBank
    from orchestra.engine import Engine

    sounds = Path(__file__).resolve().parent.parent / "sounds"
    return Engine(Settings(), SoundBank(sounds), persist=False)


def test_stop_all_reaches_the_drones(engine):
    engine.drones.takeoff()
    engine.emergency_stop()
    assert engine.drones.stopped
    # A takeoff under way turns into a landing.
    assert all(u.link.state == "landing" for u in engine.drones.units)
    engine.clear_stop()
    assert not engine.drones.stopped


def test_closing_the_last_tab_lands_the_drones(engine):
    fleet = engine.drones
    fleet.takeoff()
    run(fleet, 3.0)
    fleet.set_mode("teleop")
    engine.clients_gone()
    assert fleet.mode == "off"
    assert all(u.link.state == "landing" for u in fleet.units)


def test_snapshot_includes_every_drone(engine):
    import json

    snapshot = json.loads(json.dumps(engine.snapshot(0.0)))
    assert [d["color"] for d in snapshot["drones"]["drones"]] == ["Red", "Blue", "Orange"]


def test_one_switch_sets_every_robots_mode_and_link(engine, monkeypatch):
    engine.set_all_modes("wand")
    assert engine.gita.mode == engine.drones.mode == "wand"
    engine.set_all_modes("off")
    assert engine.gita.mode == engine.drones.mode == "off"
    # Real links: Gita's opens, the drones find no controller here and say so.
    monkeypatch.setattr(drones_module, "find_controllers", lambda: [])
    opened = []
    monkeypatch.setattr(engine.gita, "connect", lambda kind: opened.append(kind))
    engine.set_all_links(real=True)
    assert opened == ["dds"] and "No CoDrone controller" in engine.drones.link_error
    engine.set_all_links(real=False)
    assert opened[-1] == "sim" and engine.drones.kind == "sim"


def test_all_modes_refuse_while_stopped(engine):
    engine.emergency_stop()
    assert not engine.set_all_modes("wand")
    assert engine.gita.mode == engine.drones.mode == "off"


def test_takeoff_is_refused_from_inside_gitas_keep_out():
    fleet = DroneFleet(Settings(drone_count=2))
    fleet.world(None, lambda: (np.array((fleet.units[0].link.x + 0.3, 0.3, SIM_ROW_Z)), 0.5))
    fleet.takeoff()
    assert all(u.link.state == "ready" for u in fleet.units)
    assert "from Gita" in fleet.message


# Conducting launches the drones, and each tempo has its own dance.

from orchestra.robots.drones import AUTO_LAND_SECONDS, dance_for, dance_sticks


def music_at(t: float, bpm: float = 100.0, playing: bool = True) -> Music:
    period = 60.0 / bpm
    count = int(t / period)
    return Music(playing=playing, bpm=bpm, dynamics=0.8, last_beat=count * period, beats_heard=count)


def conduct(fleet, seconds, start=0.0, bpm=100.0, playing=True, intensity=0.5):
    dt, t = 0.01, start
    for _ in range(int(seconds / dt)):
        t += dt
        fleet.update(dt, t, tracked(intensity=intensity), music_at(t, bpm, playing))
    return t


def up(fleet):
    return [u.link.state in ("takeoff", "flight") for u in fleet.units]


def test_conducting_speed_picks_the_dance_with_hysteresis():
    assert dance_for(70) == "carousel" and dance_for(100) == "weave" and dance_for(140) == "helix"
    assert dance_for(88, "carousel") == "carousel" and dance_for(122, "helix") == "helix"


def test_every_dance_moves_sideways_and_boldly_even_when_quiet():
    """Regression: quiet conducting once scaled the sticks into the drone's dead band."""
    quiet = Music(playing=True, bpm=100.0, dynamics=0.0, last_beat=0.0, beats_heard=0)
    for name in ("carousel", "weave", "helix"):
        peak = max(
            math.hypot(st.roll, st.pitch)
            for st in (dance_sticks(name, tracked(intensity=0.0), quiet, 0, 3, k * 0.05) for k in range(200))
        )
        assert peak >= 0.6, name


def test_fast_conducting_circles_quicker_than_slow():
    def turn_seconds(name, bpm):
        music = music_at(0.0, bpm)
        start = dance_sticks(name, tracked(), music, 0, 1, 0.0)
        for k in range(1, 4000):
            t = k * 0.005
            st = dance_sticks(name, tracked(), music_at(t, bpm), 0, 1, t)
            if k > 50 and abs(st.roll - start.roll) < 0.02 and abs(st.pitch - start.pitch) < 0.02:
                return t
        return math.inf

    assert turn_seconds("helix", 140) < 0.5 * turn_seconds("carousel", 70)


@pytest.mark.parametrize("bpm", [70, 100, 140])
def test_every_dance_stays_where_it_started(bpm):
    fleet = DroneFleet(Settings(drone_count=3, drone_power=0.4))
    fleet.set_style("dance")  # The open-loop dance, not the mocap formation.
    fleet.set_choreography("dances")
    fleet.set_auto_fly(False)
    fleet.set_mode("wand")
    fleet.takeoff()
    t = conduct(fleet, 3.0, bpm=bpm)
    takeoff = {u.index: (u.link.x, u.link.y, u.link.z) for u in fleet.units}
    dt = 0.01
    for _ in range(int(40.0 / dt)):
        t += dt
        fleet.update(dt, t, tracked(intensity=0.6), music_at(t, bpm))
    assert fleet.dance == dance_for(bpm)
    path = {u.index: [] for u in fleet.units}
    for _ in range(int(20.0 / dt)):
        t += dt
        fleet.update(dt, t, tracked(intensity=0.6), music_at(t, bpm))
        for u in fleet.units:
            path[u.index].append((u.link.x, u.link.y, u.link.z))
    # Each loop reaches out, but the drones' average place stays put.
    for unit in fleet.units:
        x, y, z = takeoff[unit.index]
        a = np.array(path[unit.index])
        centre = a.mean(axis=0)
        assert math.hypot(centre[0] - x, centre[2] - z) < 0.35
        assert np.ptp(a[:, 0]) > 0.1 or np.ptp(a[:, 2]) > 0.1  # It really dances sideways.
        assert np.max(np.hypot(a[:, 0] - x, a[:, 2] - z)) < 0.9


# Conducting flies all three.


def test_starting_to_conduct_flies_every_landed_drone():
    fleet = DroneFleet(Settings(drone_count=3))
    fleet.set_mode("wand")
    t = conduct(fleet, 1.0, playing=False)
    assert all(u.link.state == "ready" for u in fleet.units)
    t = conduct(fleet, 3.0, start=t, bpm=70)  # Slow or fast, all of them.
    assert all(u.link.state == "flight" for u in fleet.units)
    assert "You started conducting" in fleet.message


def test_a_quiet_piece_lands_the_drones_it_launched():
    fleet = DroneFleet(Settings(drone_count=2))
    fleet.set_mode("wand")
    t = conduct(fleet, 3.0)
    t = conduct(fleet, AUTO_LAND_SECONDS - 1.0, start=t, playing=False)
    assert all(u.link.state == "flight" for u in fleet.units)  # A pause is not the end.
    t = conduct(fleet, 2.0, start=t, playing=False)
    assert all(u.link.state in ("landing", "ready") for u in fleet.units)


def test_a_drone_as_near_gita_as_in_the_recording_takes_off():
    """Regression (session 20261108-022151): Red, 0.58 m from Gita, was
    refused under a 0.8 m keep-out and never flew. 0.5 m is near enough."""
    fleet = DroneFleet(Settings(drone_count=1))
    fleet.set_mode("wand")
    fleet.world(None, lambda: (np.array((fleet.units[0].link.x + 0.58, 0.3, SIM_ROW_Z)), 0.5))
    conduct(fleet, 3.0)
    assert fleet.units[0].link.state in ("takeoff", "flight")


def test_a_drone_kept_down_by_gita_says_so_once_and_goes_when_gita_moves_off():
    """Regression: conducting tried once, as the music started, and a drone
    refused then stayed down however long the conductor went on."""
    fleet = DroneFleet(Settings(drone_count=1))
    fleet.set_mode("wand")
    gita = {"x": fleet.units[0].link.x + 0.35}
    fleet.world(None, lambda: (np.array((gita["x"], 0.3, SIM_ROW_Z)), 0.5))
    t = conduct(fleet, 4.0)
    assert fleet.units[0].link.state == "ready"
    assert len(fleet.notices) == 1 and "from Gita" in fleet.notices[0]  # Once, not every second.
    gita["x"] += 0.4  # Gita drives off.
    conduct(fleet, 1.5, start=t)
    assert fleet.units[0].link.state in ("takeoff", "flight")


def test_a_drone_landed_by_hand_mid_piece_stays_down():
    fleet = DroneFleet(Settings(drone_count=2))
    fleet.set_mode("wand")
    t = conduct(fleet, 3.0)
    fleet.land(0)
    t = conduct(fleet, 5.0, start=t)
    assert fleet.units[0].link.state == "ready" and fleet.units[1].link.state == "flight"


@pytest.mark.parametrize("mode, auto, stop", [("off", True, False), ("wand", False, False), ("wand", True, True)])
def test_conducting_does_not_launch_when_it_should_not(mode, auto, stop):
    fleet = DroneFleet(Settings(drone_count=1))
    fleet.set_mode(mode)
    fleet.set_auto_fly(auto)
    if stop:
        fleet.emergency_stop()
    conduct(fleet, 3.0)
    assert fleet.units[0].link.state == "ready"


def test_with_height_only_an_open_loop_drone_just_rises_and_falls_with_the_wand():
    fleet = DroneFleet(Settings(drone_count=1, drone_power=0.4))
    fleet.set_style("dance")
    fleet.set_choreography("height")
    fleet.set_auto_fly(False)
    fleet.set_mode("wand")
    fleet.takeoff()
    t = conduct(fleet, 12.0)  # Past takeoff and its heading test.
    assert fleet._holds[0].phase == "flying"
    x, z = fleet.units[0].link.x, fleet.units[0].link.z
    start_y = fleet.units[0].link.y
    dt, y = 0.01, 1.3
    for _ in range(100):  # The wand rising for a second.
        t += dt
        y += 0.5 * dt
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, y, -1.5)), music_at(t))
    link = fleet.units[0].link
    assert link.y - start_y > 0.15
    assert math.hypot(link.x - x, link.z - z) < 0.02  # No sideways dancing.



# Height mode: the drones fly at the wand tip's height, from the mocap.


def height_fleet(style):
    fleet = DroneFleet(Settings(drone_count=3, drone_power=0.4))
    fleet.set_style(style)
    fleet.set_choreography("height")
    fleet.set_auto_fly(False)
    fleet.set_mode("wand")
    fleet.takeoff()
    return fleet


def hold_wand(fleet, t, tip_height, seconds, playing=False):
    dt = 0.01
    music = Music(playing=playing, bpm=100.0)
    for _ in range(int(seconds / dt)):
        t += dt
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, tip_height, -1.5)), music)
    return t


def sweep_wand(fleet, t, seconds, low=0.9, high=1.4, period=14.0):
    """Wave the tip slowly between two heights; returns time and drone heights."""
    dt, heights = 0.01, []
    for _ in range(int(seconds / dt)):
        t += dt
        tip = low + (high - low) * (0.5 - 0.5 * math.cos(2 * math.pi * t / period))
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, tip, -1.5)), Music())
        heights.append([u.link.y for u in fleet.units])
    return t, np.array(heights)


@pytest.mark.parametrize("style", ["dance", "formation"])
def test_the_wands_range_sweeps_the_drones_through_the_height_band(style):
    """Regression: in the Dance style, with no beat detected, they never moved."""
    fleet = height_fleet(style)
    fleet.set_height_range(0.5, 1.3)
    spots = [(u.link.x, u.link.z) for u in fleet.units]  # Where each took off from.
    t = hold_wand(fleet, 0.0, 1.0, 3.0)
    t, heights = sweep_wand(fleet, t, 42.0)
    settled = heights[len(heights) // 3:]
    assert settled.min() == pytest.approx(0.5, abs=0.08)  # Wand at the bottom: the band's lowest.
    assert settled.max() == pytest.approx(1.3, abs=0.08)  # Wand at the top: its highest.
    # And only up and down: after its heading test's nudges, each is back over its spot.
    assert all(math.hypot(u.link.x - x, u.link.z - z) < 0.06 for u, (x, z) in zip(fleet.units, spots))


def test_a_small_wave_still_uses_the_whole_band():
    fleet = height_fleet("dance")
    fleet.set_height_range(0.3, 0.7)  # A low band, like 0.1-0.5 m scaled to what is safe.
    t = hold_wand(fleet, 0.0, 1.0, 3.0)
    t, heights = sweep_wand(fleet, t, 42.0, low=1.05, high=1.30)  # Only 25 cm of wand.
    settled = heights[len(heights) // 3:]
    assert settled.min() == pytest.approx(0.3, abs=0.06) and settled.max() == pytest.approx(0.7, abs=0.06)


def test_a_held_wand_keeps_the_drones_mid_band():
    fleet = height_fleet("dance")
    fleet.set_height_range(0.5, 1.3)
    hold_wand(fleet, 0.0, 1.7, 12.0)  # Held still, wherever it is.
    assert all(u.link.y == pytest.approx(0.9, abs=0.06) for u in fleet.units)


def test_the_height_band_is_kept_safe():
    fleet = DroneFleet(Settings())
    fleet.set_height_range(0.0, 5.0)
    assert fleet.height_range == (0.3, 1.8)  # Never down where the downwash pushes it about.
    fleet.set_height_range(1.0, 0.5)  # Upside down: kept at least 10 cm wide.
    assert fleet.height_range[1] - fleet.height_range[0] >= 0.1 - 1e-9


def test_a_waved_wand_is_followed_up_and_down():
    fleet = height_fleet("dance")
    t = hold_wand(fleet, 0.0, 1.1, 3.0)
    dt, tips, heights = 0.01, [], []
    for k in range(int(16.0 / dt)):
        t += dt
        tip = 1.1 + 0.35 * math.sin(2 * math.pi * 0.12 * t)  # A sweep a drone can keep up with.
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, tip, -1.5)), Music())
        tips.append(tip)
        heights.append(fleet.units[0].link.y)
    tips, heights = np.array(tips[200:]), np.array(heights[200:])
    best = max(np.corrcoef(tips[: len(tips) - lag], heights[lag:])[0, 1] for lag in range(0, 120, 5))
    assert best > 0.9 and np.ptp(heights) > 0.4


def test_height_stays_in_the_band_however_wildly_the_wand_moves():
    fleet = height_fleet("dance")
    fleet.set_height_range(0.5, 1.3)
    t = hold_wand(fleet, 0.0, 1.0, 3.0)
    t, heights = sweep_wand(fleet, t, 12.0, low=0.0, high=2.8, period=2.0)
    assert heights.max() < 1.35 and heights.min() > 0.45


def test_a_drone_without_a_mocap_position_follows_the_wands_rise():
    fleet = height_fleet("dance")
    t = hold_wand(fleet, 0.0, 1.0, 3.0)
    fleet.fix = lambda unit, now: None  # As a real drone not matched to its markers.
    start = fleet.units[0].link.y
    dt, y = 0.01, 1.0
    for _ in range(100):
        t += dt
        y += 0.5 * dt
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, y, -1.5)), Music())
    assert fleet.units[0].link.y - start > 0.15


def test_height_is_the_default_choreography():
    assert Settings().drone_choreography == "height"
    assert DroneFleet(Settings()).choreography == "height"
    assert DroneFleet(Settings(drone_choreography="nonsense")).choreography == "height"



@pytest.mark.parametrize("choreography, takes_off", [("height", True), ("dances", False)])
def test_height_mode_lets_drones_start_closer_than_dances_do(choreography, takes_off):
    """Regression: two drones 0.54 m apart were refused takeoff in Height mode."""
    fleet = DroneFleet(Settings(drone_count=2))
    fleet.set_choreography(choreography)
    fleet.units[0].link.x, fleet.units[1].link.x = 0.0, 0.54
    fleet.takeoff()
    assert (fleet.units[0].link.state == "takeoff") is takes_off
    if not takes_off:
        assert "Red and Blue are 0.54 m apart" in fleet.message


def test_drones_too_close_even_for_height_mode_are_refused_by_name():
    fleet = DroneFleet(Settings(drone_count=2))
    fleet.units[0].link.x, fleet.units[1].link.x = 0.0, 0.3
    fleet.takeoff()
    assert all(u.link.state == "ready" for u in fleet.units)
    assert "Red and Blue are 0.30 m apart" in fleet.message



def test_nothing_is_sent_while_a_drone_runs_its_own_takeoff(fake_library, monkeypatch):
    """Regression: streaming during takeoff cut every real drone's replies off."""
    monkeypatch.setattr(drones_module, "TAKEOFF_QUIET_SECONDS", 0.6)
    link = UsbDrone("/dev/a", 0)
    wait_for(lambda: link.state == "ready")
    drone = fake_library.instances[0]
    link.send((0, 0, 0, 30), 0.01)
    link.takeoff()
    wait_for(lambda: "takeoff" in drone.names())
    drone.calls.clear()
    time.sleep(0.4)
    assert "control" not in drone.names()  # Quiet while it takes off...
    wait_for(lambda: ("control", (0, 0, 0, 30)) in drone.calls)  # ...then steered.
    link.close()
    link.join(2.0)


def test_a_drone_whose_radio_is_quiet_but_the_mocap_sees_is_still_steered(fake_library):
    link, drone = flying_link(fake_library)
    drone.silent = True
    wait_for(lambda: not link.replying, timeout=4.0)
    link.mocap_alive = True
    link.send((0, 0, 0, 25), 0.01)
    drone.calls.clear()
    wait_for(lambda: ("control", (0, 0, 0, 25)) in drone.calls)
    assert link.status()["ok"] and "mocap sees it" in link.status()["detail"]
    link.mocap_alive = False  # Neither heard nor seen: hold.
    drone.calls.clear()
    time.sleep(0.2)
    assert {c[1] for c in drone.calls if c[0] == "control"} == {(0, 0, 0, 0)}
    link.close()
    link.join(2.0)


def still_height_fleet(count=1):
    fleet = DroneFleet(Settings(drone_count=count, drone_power=0.4))
    fleet.set_style("dance")
    fleet.set_choreography("height")
    fleet.set_auto_fly(False)
    fleet.set_mode("wand")
    return fleet


def test_in_height_mode_a_drifting_drone_is_pulled_back_over_its_spot():
    fleet = still_height_fleet()
    link = fleet.units[0].link
    home = (link.x, link.z)
    fleet.takeoff()
    t = conduct(fleet, 12.0)
    assert fleet._holds[0].phase == "flying" and fleet._holds[0].heading is not None
    # A steady breeze, as a real drone's own position hold drifts.
    dt = 0.01
    for _ in range(1500):
        t += dt
        link.z -= 0.03 * dt
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, 1.3, -1.5)), music_at(t))
    # Without the hold it would be 0.45 m off by now.
    assert math.hypot(link.x - home[0], link.z - home[1]) < 0.1


def test_in_height_mode_the_hold_aims_right_whichever_way_the_drone_faces():
    fleet = still_height_fleet()
    link = fleet.units[0].link
    link.heading = 2.0  # Turned well away from the room's axes.
    link.roll_sign = -1.0  # And a reversed roll stick, as some drones have.
    home = (link.x, link.z)
    fleet.takeoff()
    t = conduct(fleet, 12.0)
    link.x += 0.3  # Knocked sideways.
    dt = 0.01
    for _ in range(600):
        t += dt
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, 1.3, -1.5)), music_at(t))
    assert math.hypot(link.x - home[0], link.z - home[1]) < 0.08


def test_real_drones_wait_for_the_mocap_before_following_the_wand_height():
    fleet = DroneFleet(Settings(drone_count=1))
    fleet.set_choreography("height")
    fleet.mode = "wand"
    fleet.kind = "usb"  # As if connected, with no scene captured.
    reason = fleet._crowded_start()
    assert reason and "Capture scene" in reason


class CoastingDrone(SimulatedDrone):
    """Sideways like the real CoDrones in the Kitchen (session 093518): the
    stick sets the speed it heads for, reached with a 0.5 s lag after a 0.2 s
    delay, and it coasts on after the stick is centred."""

    GAIN, LAG, DELAY = 1.3, 0.5, 0.2

    def __init__(self, index, count):
        super().__init__(index, count)
        self.vx = self.vz = 0.0
        self.queue = []

    def send(self, powers, dt):
        roll, pitch, yaw, throttle = powers
        self.queue.append((roll, pitch))
        delayed = self.queue.pop(0) if len(self.queue) > int(self.DELAY / dt) else (0, 0)
        x, z = self.x, self.z
        super().send((0, 0, yaw, throttle), dt)  # Height and turning as before.
        if self.state != "flight":
            return
        r, p = delayed[0] / 100.0 * self.roll_sign, delayed[1] / 100.0
        forward = (math.sin(self.heading), math.cos(self.heading))
        right = (-math.cos(self.heading), math.sin(self.heading))
        want_x = self.GAIN * (p * forward[0] + r * right[0])
        want_z = self.GAIN * (p * forward[1] + r * right[1])
        mix = dt / self.LAG
        self.vx += (want_x - self.vx) * mix
        self.vz += (want_z - self.vz) * mix
        self.x, self.z = x + self.vx * dt, z + self.vz * dt


@pytest.mark.parametrize("heading, roll_sign", [(0.0, 1.0), (2.0, -1.0), (-2.6, 1.0)])
def test_a_coasting_drone_learns_its_heading_and_is_held_over_its_spot(heading, roll_sign):
    fleet = still_height_fleet()
    fleet.set_power(1.0)
    link = CoastingDrone(0, 1)
    link.heading, link.roll_sign = heading, roll_sign
    fleet.units[0].link = link
    home = (link.x, link.z)
    fleet.takeoff()
    t = conduct(fleet, 12.0)
    hold = fleet._holds[0]
    assert hold.phase == "flying", hold.status
    assert math.hypot(link.x - home[0], link.z - home[1]) < 0.12  # The test's nudges stay small.
    dt, worst = 0.01, 0.0
    for k in range(3000):  # 30 s of a steady breeze, and a shove halfway.
        t += dt
        link.vz -= 0.02 * dt / link.LAG
        if k == 1500:
            link.vx += 0.4
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, 1.3, -1.5)), music_at(t))
        if k > 2500:
            worst = max(worst, math.hypot(link.x - home[0], link.z - home[1]))
    assert hold.phase == "flying"
    assert worst < 0.1  # Settled back over its spot.


def coasting_fleet(heading=1.0, roll_sign=1.0):
    fleet = still_height_fleet()
    fleet.set_power(1.0)
    link = CoastingDrone(0, 1)
    link.heading, link.roll_sign = heading, roll_sign
    fleet.units[0].link = link
    return fleet, link, (link.x, link.z)


def fly_for(fleet, link, t, seconds, breeze=0.0, each=None):
    dt = 0.01
    for k in range(int(seconds / dt)):
        t += dt
        link.vz -= breeze * dt / link.LAG
        if each:
            each(k)
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, 1.3, -1.5)), music_at(t))
    return t


@pytest.mark.parametrize("heading", [0.0, -2.0, 2.6])
def test_a_drone_still_sliding_from_its_takeoff_still_learns_the_right_heading(heading):
    """Regression: Red was sliding 0.14 m/s as its test began, the slide was
    read as both nudges, and the hold then pushed it the wrong way. (Before
    the fix these headings came out unusable, 149 degrees off, and 50 off.)"""
    fleet, link, home = coasting_fleet(heading=heading)
    fleet.takeoff()
    began = []

    def slide(k):  # A steady slide for its first 3 s of flight, as Red had.
        if link.state == "flight":
            began.append(k)
            if len(began) < 300:
                link.vx += 0.14 * 0.01 / link.LAG
    t = fly_for(fleet, link, 0.0, 16.0, each=slide)
    hold = fleet._holds[0]
    assert hold.phase == "flying", hold.status
    assert abs(math.remainder(hold.heading - heading, 2 * math.pi)) < math.radians(15)
    assert hold.roll_sign == 1.0


def test_a_steady_drift_is_taken_out_not_just_resisted():
    fleet, link, home = coasting_fleet()
    fleet.takeoff()
    t = fly_for(fleet, link, 0.0, 12.0)
    t = fly_for(fleet, link, t, 25.0, breeze=0.03)
    # Proportional alone would lean ~4 cm off against this; the integral closes it.
    assert math.hypot(link.x - home[0], link.z - home[1]) < 0.025


def test_flipping_marker_yaw_does_not_turn_the_holds_aim():
    """Regression: the marker fit flipped Blue's yaw by 90-180 degrees, the
    hold turned its aim with it, and pushed Blue away from its spot."""
    import random
    fleet, link, home = coasting_fleet(heading=-0.7)
    real_fix = fleet.fix
    rng = random.Random(3)
    fleet.fix = lambda unit, now: (lambda f: Fix(f.pos, f.vel, f.age, rng.uniform(-math.pi, math.pi)))(real_fix(unit, now))
    fleet.takeoff()
    t = fly_for(fleet, link, 0.0, 12.0)
    worst = []
    t = fly_for(fleet, link, t, 20.0, breeze=0.02,
                each=lambda k: worst.append(math.hypot(link.x - home[0], link.z - home[1])) if k > 1000 else None)
    assert fleet._holds[0].phase == "flying" and max(worst) < 0.08


def turn_models(fleet, radians, index=0):
    """As if the controller had learnt a heading this far wrong."""
    c, s = math.cos(radians), math.sin(radians)
    for model in fleet._pilots[index].side.models.values():
        for sign in (1, -1):
            A, S = model.theta[sign][:2]
            model.theta[sign][:2] = (A * c - S * s, A * s + S * c)


@pytest.mark.parametrize("wrong_by", [150, 180])
def test_a_model_gone_wrong_is_put_right_before_the_drone_goes_far(wrong_by):
    """Regression: on a wrong heading Blue was pushed 0.8 m in 2 s before the
    hold noticed. A model this wrong misses what the drone does on every push,
    and is relearnt."""
    fleet, link, home = coasting_fleet(heading=0.4)
    fleet.takeoff()
    t = fly_for(fleet, link, 0.0, 12.0)
    assert fleet._holds[0].phase == "flying"
    turn_models(fleet, math.radians(wrong_by))
    link.vx += 0.15  # Off its spot, so the hold pushes.
    start = (link.x, link.z)
    far = []
    t = fly_for(fleet, link, t, 10.0, each=lambda k: far.append(math.hypot(link.x - start[0], link.z - start[1])))
    assert max(far) < 0.45  # A fraction of the 0.8 m...
    assert fleet._holds[0].phase == "flying"
    assert abs(math.remainder(fleet._holds[0].heading - 0.4, 2 * math.pi)) < math.radians(10)
    assert math.hypot(link.x - home[0], link.z - home[1]) < 0.05  # ...and back over its spot.



# Circles: backflips.


def flying_height_fleet(count=3, band=(1.1, 1.5)):
    fleet = still_height_fleet(count)
    fleet.set_height_range(*band)
    fleet.takeoff()
    t = conduct(fleet, 16.0)  # Up, tested, and holding.
    assert all(fleet._holds[u.index].phase == "flying" for u in fleet.units)
    return fleet, t


def fly_still(fleet, t, seconds, each=None):
    dt = 0.01
    for k in range(int(seconds / dt)):
        t += dt
        if each:
            each(t)
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, 1.3, -1.5)), music_at(t))
    return t


def test_circles_backflip_the_drones_one_after_another_and_they_come_home():
    fleet, t = flying_height_fleet()
    homes = {u.index: fleet._holds[u.index].home.copy() for u in fleet.units}
    names = fleet.backflip(t, np.array((0.0, 1.3, -1.5)))
    assert names == ["Red", "Blue", "Orange"]
    began = {}
    start = t
    t = fly_still(fleet, t, 8.0, each=lambda now: [began.setdefault(u.index, now) for u in fleet.units if u.link.state == "flip"])
    assert sorted(began) == [0, 1, 2]
    order = [began[i] for i in range(3)]
    assert all(b - a >= 0.45 for a, b in zip(order, order[1:]))  # One after another.
    for u in fleet.units:
        assert u.link.state == "flight"
        assert math.hypot(u.link.x - homes[u.index][0], u.link.z - homes[u.index][2]) < 0.1  # Back over its spot.
    # Each drone waits FLIP_COOLDOWN after its flip; circling on flips it again then.
    assert "flipped a moment ago" in (fleet._why_not_flip(fleet.units[0], fleet._flipped[0] + 2.0, None) or "")
    assert fleet._why_not_flip(fleet.units[0], t, None) is None


def test_a_drone_below_flip_height_climbs_first_then_flips():
    """Regression: Blue, at 0.84 m, was simply left out."""
    fleet, t = flying_height_fleet(count=1, band=(0.5, 0.7))
    link = fleet.units[0].link
    assert link.y < 0.9
    assert fleet.backflip(t, None) == ["Red"]
    flipped_at = []
    t = fly_still(fleet, t, 6.0, each=lambda now: flipped_at.append(link.y) if link.state == "flip" and not flipped_at else None)
    assert flipped_at and flipped_at[0] >= 0.9  # It climbed to flip height, then flipped.
    assert link.y < 0.8  # And went back down to the band afterwards.


def test_no_backflip_without_a_known_heading_and_the_page_says_why():
    fleet, t = flying_height_fleet(count=1)
    fleet._holds[0].phase, fleet._holds[0].heading = "nohold", None
    assert fleet.backflip(t, None) == []
    assert "heading is not known" in fleet.message


def test_no_backflip_into_a_neighbour_or_the_conductor():
    fleet, t = flying_height_fleet(count=2)
    a, b = fleet.units
    # Put Blue where Red would land: Red flips back, along -forward.
    heading = fleet._holds[0].heading
    b.link.x, b.link.z = a.link.x - 0.4 * math.sin(heading), a.link.z - 0.4 * math.cos(heading)
    assert "Red" not in fleet.backflip(t, None)
    fleet, t = flying_height_fleet(count=1)
    behind = np.array((fleet.units[0].link.x, 1.3, fleet.units[0].link.z)) - 0.4 * forward_of(fleet._holds[0].heading)
    assert fleet.backflip(t, behind) == []


def test_the_real_link_sends_a_backflip_and_leaves_the_drone_alone_through_it(fake_library):
    link = UsbDrone("/dev/a", 0)
    try:
        wait_for(lambda: link.state == "ready")
        link.takeoff()
        wait_for(lambda: link.state == "flight")
        link.send((0, 0, 0, 30), 0.05)
        drone = fake_library.instances[-1]
        link.flip()
        wait_for(lambda: "flip" in drone.names())
        assert ("flip", "FlipRear") in drone.calls
        flipped = len(drone.calls)
        time.sleep(0.3)
        assert not [c for c in drone.calls[flipped:] if c[0] == "control" and c[1] != (0, 0, 0, 0)]
    finally:
        link.close()
        link.join(2)


def test_a_low_battery_still_tries_its_flip_and_the_page_warns(fake_library):
    """The drone itself may refuse below 50%; the dashboard leaves that to it."""
    fake_library.battery = 46
    link = UsbDrone("/dev/a", 0)
    try:
        wait_for(lambda: link.state == "ready")
        link.takeoff()
        wait_for(lambda: link.state == "flight")
        link.flip()
        wait_for(lambda: "flip" in fake_library.instances[-1].names())
    finally:
        link.close()
        link.join(2)
    fleet, t = flying_height_fleet(count=1)
    fleet.units[0].link.battery = 46
    assert fleet.backflip(t, None) == ["Red"]
    assert "46%" in fleet.message and "may refuse" in fleet.message


@pytest.mark.parametrize("heading", [0.0, -2.0])
def test_a_heading_test_while_sliding_and_chasing_the_wand_still_works(heading):
    """Regression: Red slid 0.15 m/s for its whole test while climbing at full
    throttle after the wand, failed it, and never held its spot."""
    fleet, link, home = coasting_fleet(heading=heading)
    fleet.set_height_range(0.4, 1.7)
    fleet.takeoff()
    dt, t = 0.01, 0.0
    for k in range(int(18.0 / dt)):
        t += dt
        if link.state == "flight" and t < 10.0:
            link.vx += 0.15 * dt / link.LAG  # A slide that does not settle in time.
        tip = 1.3 + 0.35 * math.sin(2 * math.pi * 0.5 * t)  # The wand sweeping meanwhile.
        fleet.update(dt, t, WandFeatures(t=t, tracked=True, tip=(0.0, tip, -1.5)), music_at(t))
    hold = fleet._holds[0]
    assert hold.phase == "flying", hold.status
    assert abs(math.remainder(hold.heading - heading, 2 * math.pi)) < math.radians(15)



def test_a_drone_still_climbing_waits_until_steady_to_flip():
    """Regression: Blue flipped while still climbing to flip height, rose, fell
    0.9 m to just off the floor and ended 1.4 m away."""
    fleet, t = flying_height_fleet(count=1, band=(0.5, 0.7))
    link = fleet.units[0].link
    assert fleet.backflip(t, None) == ["Red"]
    seen = []
    t = fly_still(fleet, t, 6.0, each=lambda now: seen.append((link.state, fleet.fix(fleet.units[0], now).vel.copy())))
    first = next(i for i, (state, _) in enumerate(seen) if state == "flip")  # It flipped...
    assert np.linalg.norm(seen[first - 1][1]) <= 0.25 + 1e-6  # ...from a steady hover.


@pytest.mark.parametrize("heading", [0.0, 2.0])
def test_holding_through_slides_and_shoves_never_mistakes_braking_for_a_wrong_heading(heading):
    fleet, link, home = coasting_fleet(heading=heading)
    fleet.takeoff()
    t = fly_for(fleet, link, 0.0, 12.0)
    phases = set()

    def shove(k):
        phases.add(fleet._holds[0].phase)
        if k % 400 == 0:
            link.vx += 0.3 * (1 if (k // 400) % 2 else -1)
            link.vz += 0.2
    t = fly_for(fleet, link, t, 20.0, breeze=0.02, each=shove)
    assert phases == {"flying"}  # Never sent back to learn its sticks again.
    assert math.hypot(link.x - home[0], link.z - home[1]) < 0.05


def test_the_real_link_sends_a_side_flip_when_asked(fake_library):
    link = UsbDrone("/dev/a", 0)
    try:
        wait_for(lambda: link.state == "ready")
        link.takeoff()
        wait_for(lambda: link.state == "flight")
        drone = fake_library.instances[-1]
        link.flip("right")
        wait_for(lambda: "flip" in drone.names())
        assert ("flip", "FlipRight") in drone.calls
    finally:
        link.close()
        link.join(2)


def test_reachys_motor_board_is_never_taken_for_a_drone_controller(monkeypatch):
    """2026-11-29: Reachy Mini Lite's board (1a86:55d3) shares a vendor id with
    CoDrone controllers. The dashboard opened it as one and held it, so Reachy's
    daemon could not reach its motors ("Invalid argument")."""
    from types import SimpleNamespace

    ports = [
        SimpleNamespace(device="/dev/cu.usbmodem5B7B0101971", vid=0x1A86, pid=0x55D3),  # Reachy Mini Lite.
        SimpleNamespace(device="/dev/cu.usbmodem395A376531341", vid=0x0483, pid=0x5740),  # A CoDrone EDU controller.
        SimpleNamespace(device="/dev/cu.usbserial-1", vid=0x1A86, pid=0x7523),  # Some other 1a86 serial chip.
    ]
    monkeypatch.setattr("serial.tools.list_ports.comports", lambda: ports)
    assert drones_module.find_controllers() == ["/dev/cu.usbmodem395A376531341", "/dev/cu.usbserial-1"]
