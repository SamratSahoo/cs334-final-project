import math

import pytest

from orchestra.conductor.gesture import Beat, WandFeatures
from orchestra.conductor.score import Music
from orchestra.conductor.sequencer import Note
from orchestra.config import Settings
from orchestra.robots.gita import Gita, SimulatedGita, wand_drive
from orchestra.robots.reachy import (
    MAX_PITCH,
    Expression,
    Pose,
    aim_at,
    find_daemon,
    http_json,
    wand_pose,
)
from orchestra.robots.safety import DriveLimits

LIMITS = DriveLimits(max_linear=0.5, max_angular=1.0)


def tracked(**fields):
    return WandFeatures(t=0.0, tracked=True, **fields)


def test_lost_wand_gives_no_drive_command():
    assert wand_drive(WandFeatures(t=0.0), Music(), "steer", LIMITS, 0.0) is None
    assert wand_drive(WandFeatures(t=0.0), Music(playing=True), "dance", LIMITS, 0.0) is None


def test_steering_dead_zone_holds_the_robot_still():
    assert wand_drive(tracked(reach=0.1, lateral=-0.1), Music(), "steer", LIMITS, 0.0) == (0.0, 0.0)


def test_steering_directions_follow_ros_conventions():
    linear, angular = wand_drive(tracked(reach=1.0, lateral=1.0), Music(), "steer", LIMITS, 0.0)
    assert linear == pytest.approx(0.5)
    assert angular == pytest.approx(-1.0)  # Wand right means turn right.


def test_dance_is_still_until_the_music_plays():
    assert wand_drive(tracked(), Music(playing=False), "dance", LIMITS, 1.0) == (0.0, 0.0)


def beating(t: float, bpm: float = 120.0, **fields) -> Music:
    """The music as conduct() leaves it: last_beat and the count move every beat."""
    period = 60.0 / bpm
    count = int(t / period)
    fields.setdefault("dynamics", 1.0)
    return Music(playing=True, bpm=bpm, last_beat=count * period, beats_heard=count, **fields)


def test_dance_sways_in_time_and_returns_to_centre():
    total_turn = total_drive = 0.0
    peak = 0.0
    steps = 800
    span = 8 * 60.0 / 120.0  # Two bars, so the slower forward-back sway completes.
    for i in range(steps):
        t = i * span / steps
        # Below the spin threshold, so the sway still averages to zero.
        linear, angular = wand_drive(tracked(intensity=0.8), beating(t, balance=1.0), "dance", LIMITS, t)
        total_turn += angular * span / steps
        total_drive += linear * span / steps
        peak = max(peak, abs(angular))
    assert peak > 0.8
    assert total_turn == pytest.approx(0.0, abs=0.02)
    assert total_drive == pytest.approx(0.0, abs=0.02)


def test_dancing_gita_stays_where_it_started_over_a_whole_piece():
    gita = make_gita()
    gita.set_mode("wand")
    dt = 0.01
    for i in range(int(60.0 / dt)):
        t = i * dt
        gita.update(dt, t, tracked(intensity=0.6), beating(t, balance=1.0))
    link = gita.link
    assert math.hypot(link.x + 0.8, link.z - 2.0) < 0.3


def test_dance_amplitude_grows_with_intensity():
    def peak(intensity):
        return max(
            abs(wand_drive(tracked(intensity=intensity), beating(i * 0.005, balance=1.0), "dance", LIMITS, i * 0.005)[1])
            for i in range(200)
        )

    assert peak(0.1) < 0.4 < peak(0.9)


def test_dance_tips_into_a_spin_at_the_top_of_the_dial():
    bar = 4 * 60.0 / 120.0
    net = sum(
        wand_drive(tracked(intensity=1.0), beating(i * bar / 400, balance=0.0), "dance", LIMITS, i * bar / 400)[1] * bar / 400
        for i in range(400)
    )
    assert abs(net) > 0.3  # a net rotation, not a zero-mean sway


def test_gita_leads_harder_when_its_section_is_featured():
    def peak(balance):
        return max(
            abs(wand_drive(tracked(), beating(i * 0.01, balance=balance), "dance", LIMITS, i * 0.01)[1])
            for i in range(200)
        )

    assert peak(1.0) > 2 * peak(-1.0)


def make_gita():
    return Gita(Settings(gita_max_speed=0.5))


def drive(gita, seconds, wand=None, music=None, start=0.0, feed=None):
    wand = wand or WandFeatures(t=0.0)
    music = music or Music()
    dt = 0.01
    steps = int(seconds / dt)
    for i in range(steps):
        now = start + i * dt
        if feed:
            feed(now)
        gita.update(dt, now, wand, music)
    return start + steps * dt


def test_teleop_only_counts_in_teleop_mode():
    gita = make_gita()
    drive(gita, 0.5, feed=lambda now: gita.gate.command(0, 0, now=now) or gita.teleop(1.0, 0.0))
    assert gita.gate.output == (0.0, 0.0)


def test_steer_mode_stops_when_the_wand_disappears():
    gita = make_gita()
    gita.set_style("steer")
    gita.set_mode("wand")
    now = drive(gita, 1.5, wand=tracked(reach=1.0))
    assert gita.gate.moving
    drive(gita, 1.5, wand=WandFeatures(t=0.0), start=now)
    assert gita.gate.output == (0.0, 0.0)


def test_emergency_stop_blocks_every_mode_until_cleared():
    gita = make_gita()
    gita.set_mode("wand")
    gita.emergency_stop()
    assert gita.mode == "off"
    assert not gita.set_mode("teleop")
    assert gita.mode == "off"
    gita.release()
    assert gita.set_mode("teleop")


def test_speed_ceiling_cannot_be_raised_past_the_hard_limit():
    gita = make_gita()
    gita.set_max_speed(50.0)
    assert gita.gate.limits.max_linear == 1.0


def test_switching_links_always_drops_to_off():
    gita = make_gita()
    gita.set_mode("teleop")
    gita.connect("sim")
    assert gita.mode == "off"


def test_failed_real_link_falls_back_to_sim_and_says_why(monkeypatch):
    import orchestra.robots.gita as module

    def explode(_settings):
        raise OSError("no such interface")

    monkeypatch.setattr(module, "DdsGita", explode)
    gita = make_gita()
    gita.connect("dds")
    assert gita.link.kind == "sim"
    assert "no such interface" in gita.link_error


def test_invalid_mode_is_refused():
    with pytest.raises(ValueError):
        make_gita().set_mode("ludicrous")


def spin_to_completion(gita, dt=0.02):
    turned, t = 0.0, 0.0
    for _ in range(4000):
        gita.update(dt, t, WandFeatures(t=0.0), Music())
        turned += abs(gita.gate.output[1]) * dt
        t += dt
        if not gita.spinning:
            break
    return turned


def test_flourish_spins_about_the_requested_number_of_turns():
    gita = Gita(Settings(gita_spin_rotations=5))
    gita.set_mode("wand")
    assert gita.flourish_spin() is True
    turned = spin_to_completion(gita)
    assert turned == pytest.approx(5 * 2 * math.pi, rel=0.1)
    assert not gita.spinning
    # It then decelerates to a stop over the next moment.
    for _ in range(60):
        gita.update(0.02, 0.0, WandFeatures(t=0.0), Music())
    assert gita.gate.output == pytest.approx((0.0, 0.0), abs=0.05)


def test_flourish_spin_turns_faster_than_driving_but_within_the_spin_cap():
    gita = Gita(Settings())
    gita.set_mode("wand")
    gita.flourish_spin()
    t = 0.0
    for _ in range(200):  # let it reach cruising spin speed
        gita.update(0.02, t, WandFeatures(t=0.0), Music())
        t += 0.02
    assert gita.gate.output[1] > gita.gate.limits.max_angular
    assert gita.gate.output[1] <= gita.gate.limits.max_spin_angular + 1e-6


def test_emergency_stop_cancels_a_spin():
    gita = Gita(Settings())
    gita.set_mode("wand")
    gita.flourish_spin()
    gita.update(0.02, 0.0, WandFeatures(t=0.0), Music())
    gita.emergency_stop()
    assert not gita.spinning
    assert gita.gate.output == (0.0, 0.0)


def test_flourish_spin_is_refused_when_off_or_stopped():
    assert make_gita().flourish_spin() is False  # mode off
    gita = make_gita()
    gita.set_mode("wand")
    gita.emergency_stop()
    assert gita.flourish_spin() is False


def test_simulated_gita_moves_along_its_heading_and_sits_still():
    robot = SimulatedGita()
    robot.heading = 0.0
    z = robot.z
    robot.drive(1.0, 0.0, 1.0)
    assert robot.z == pytest.approx(z + 1.0)
    robot.action("sit")
    robot.drive(1.0, 0.0, 1.0)
    assert robot.z == pytest.approx(z + 1.0)


def test_real_link_with_no_listener_says_so(monkeypatch):
    from orchestra.robots.gita import DdsGita

    robot = DdsGita(Settings(gita_domain=91, gita_velocity_topic="/gita_{id}/twist_cmd", gita_robot=3))
    status = robot.status()
    robot.close()
    assert status["topic"] == "/gita_3/twist_cmd"
    assert status["ok"] is False
    assert "Nothing is listening" in status["detail"]
    # The namespace is a Gita one, so the stand/pair buttons are offered.
    assert status["actions"] == ["stand", "sit", "pair", "unpair"]


def test_a_bare_velocity_topic_offers_no_stand_or_pair():
    from orchestra.robots.gita import DdsGita

    robot = DdsGita(Settings(gita_domain=96, gita_velocity_topic="/cmd_vel"))
    status = robot.status()
    assert robot.action("stand") == "stand: no Gita namespace on /cmd_vel"
    assert status["actions"] == []
    robot.close()


def test_stand_and_pair_reach_the_robots_command_topics():
    """The confirmed Gita interface: Bool commands beside the twist topic."""
    import time
    from dataclasses import dataclass

    from cyclonedds.domain import DomainParticipant
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.annotations import final
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from cyclonedds.util import duration

    from orchestra.robots.gita import DdsGita

    @dataclass
    @final
    class Bool(IdlStruct, typename="example_interfaces::msg::dds_::Bool_"):
        data: bool = False

    qos = Qos(
        Policy.Reliability.Reliable(duration(milliseconds=100)),
        Policy.History.KeepLast(10),
        Policy.DataRepresentation(use_cdrv0_representation=True),
    )
    participant = DomainParticipant(97)
    standing = DataReader(participant, Topic(participant, "rt/gita_1/standing_cmd", Bool), qos=qos)
    pairing = DataReader(participant, Topic(participant, "rt/gita_1/pairing_cmd", Bool), qos=qos)

    robot = DdsGita(Settings(gita_domain=97, gita_velocity_topic="/gita_{id}/twist_cmd", gita_robot=1))
    # Let discovery match the readers before the discrete commands go out.
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and robot.ros.subscriber_count(
        "/gita_1/standing_cmd", "example_interfaces/msg/Bool"
    ) < 1:
        time.sleep(0.02)

    robot.action("stand")
    robot.action("pair")
    robot.action("sit")
    time.sleep(0.2)
    standings = [m.data for m in standing.take(N=50)]
    pairings = [m.data for m in pairing.take(N=50)]
    robot.close()

    assert True in standings and False in standings  # stand then sit
    assert pairings and all(pairings)  # pair is True


def read_twists(domain, topic):
    """A listener standing in for the robot, using the real DDS wire format."""
    from dataclasses import dataclass, field

    from cyclonedds.domain import DomainParticipant
    from cyclonedds.idl import IdlStruct
    from cyclonedds.idl.annotations import final
    from cyclonedds.idl.types import float64
    from cyclonedds.qos import Policy, Qos
    from cyclonedds.sub import DataReader
    from cyclonedds.topic import Topic
    from cyclonedds.util import duration

    @dataclass
    @final
    class Vector3(IdlStruct, typename="geometry_msgs::msg::dds_::Vector3_"):
        x: float64 = 0.0
        y: float64 = 0.0
        z: float64 = 0.0

    @dataclass
    @final
    class Twist(IdlStruct, typename="geometry_msgs::msg::dds_::Twist_"):
        linear: Vector3 = field(default_factory=Vector3)
        angular: Vector3 = field(default_factory=Vector3)

    participant = DomainParticipant(domain)
    qos = Qos(
        Policy.Reliability.Reliable(duration(milliseconds=100)),
        Policy.History.KeepLast(1000),
        Policy.DataRepresentation(use_cdrv0_representation=True),
    )
    return DataReader(participant, Topic(participant, "rt" + topic, Twist), qos=qos)


def real_gita(domain):
    import time

    gita = Gita(Settings(gita_domain=domain, gita_velocity_topic="/gita/cmd_vel"))
    gita.connect("dds")
    assert gita.link.kind == "dds", gita.link_error
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if gita.link.ros.subscriber_count("/gita/cmd_vel", "geometry_msgs/msg/Twist"):
            return gita
        time.sleep(0.02)
    raise AssertionError("listener never matched")


def test_teleop_reaches_the_wire_limited_and_then_stops():
    """The whole path: UI command, safety gate, real DDS message."""
    import time

    reader = read_twists(93, "/gita/cmd_vel")
    gita = real_gita(93)
    gita.set_mode("teleop")
    now = time.monotonic()
    for i in range(150):  # 1.5 s of holding full forward and left.
        gita.teleop(1.0, 1.0)
        gita.update(0.01, time.monotonic(), WandFeatures(t=0.0), Music())
        time.sleep(0.001)
    for i in range(160):  # Then the operator lets go.
        gita.update(0.01, time.monotonic(), WandFeatures(t=0.0), Music())
        time.sleep(0.005)
    time.sleep(0.1)
    sent = reader.take(N=2000)
    gita.close()

    speeds = [m.linear.x for m in sent]
    turns = [m.angular.z for m in sent]
    assert max(speeds) == pytest.approx(0.5, abs=1e-6)
    assert max(turns) == pytest.approx(1.0, abs=1e-6)
    assert speeds[0] < 0.05  # It ramps; it does not leap.
    assert speeds[-1] == 0.0
    assert turns[-1] == 0.0


def test_idle_dashboard_publishes_nothing_to_the_robot():
    """Connected but Off must stay silent, so it never competes with other control."""
    import time

    reader = read_twists(94, "/gita/cmd_vel")
    gita = real_gita(94)
    for _ in range(100):
        gita.update(0.01, time.monotonic(), WandFeatures(t=0.0), Music())
    time.sleep(0.2)
    sent = reader.take(N=100)
    gita.close()
    assert sent == []


def test_emergency_stop_sends_zero_over_the_wire():
    import time

    reader = read_twists(95, "/gita/cmd_vel")
    gita = real_gita(95)
    gita.set_mode("teleop")
    for _ in range(80):
        gita.teleop(1.0, 0.0)
        gita.update(0.01, time.monotonic(), WandFeatures(t=0.0), Music())
    gita.emergency_stop()
    time.sleep(0.15)
    sent = reader.take(N=500)
    gita.close()
    assert sent[-2].linear.x > 0.1 or sent[-3].linear.x > 0.1
    assert sent[-1].linear.x == 0.0


# Reachy looks at the conductor from (0, 1, 2), so its forward is -z.
HEAD = (0.0, 1.0, 2.0)
AUDIENCE = (0.0, 1.0, 0.0)


def test_straight_ahead_needs_no_aim():
    assert aim_at((0.0, 1.0, 0.0), HEAD, AUDIENCE) == pytest.approx((0.0, 0.0))


def test_target_on_reachys_left_gives_positive_yaw():
    # Facing -z with +y up, its left is +x... so the robot's left is the room's -x.
    yaw, _ = aim_at((-1.0, 1.0, 1.0), HEAD, AUDIENCE)
    assert yaw == pytest.approx(math.radians(45))


def test_target_above_looks_up_with_negative_pitch():
    _, pitch = aim_at((0.0, 2.0, 1.0), HEAD, AUDIENCE)
    assert pitch == pytest.approx(math.radians(-45))


def test_pose_clamps_keep_inside_the_robot_limits():
    pose = Pose(pitch=9.0, yaw=9.0, body_yaw=-9.0, antenna_left=9.0).clamped()
    assert pose.pitch == MAX_PITCH
    assert abs(pose.yaw) < math.radians(65)
    assert abs(pose.yaw) + abs(pose.body_yaw) < math.radians(135)


def test_beats_nod_and_notes_flick_then_both_settle():
    expression = Expression()
    music = Music(dynamics=1.0)
    expression.on_beat(Beat(0.0, 0.1, 1), music)
    note = Note("x", "drones", "rhythm", 0.0, 0.5, 1.0, 0.0, 0.0)
    expression.hear_notes([note])
    expression.advance(0.0, 0.01)
    assert expression.nod > 0.5
    assert expression.flick > 0.2
    for i in range(200):
        expression.advance(i * 0.01, 0.01)
    assert expression.nod < 0.01
    assert expression.flick < 0.01


def test_other_sections_notes_do_not_flick_reachys_antennas():
    expression = Expression()
    expression.hear_notes([Note("x", "gita", "pulse", 0.0, 0.5, 1.0, 0.0, 0.0)])
    expression.advance(0.0, 0.01)
    assert expression.flick == 0.0


def test_wand_pose_is_neutral_when_the_wand_is_lost():
    pose = wand_pose(WandFeatures(t=0.0), Music(), Expression(), HEAD, AUDIENCE)
    assert pose.yaw == 0.0
    assert pose.pitch == 0.0


def test_reachy_grows_more_animated_with_intensity():
    calm = wand_pose(tracked(intensity=0.0), Music(), Expression(), HEAD, AUDIENCE)
    lively = wand_pose(tracked(intensity=1.0), Music(), Expression(), HEAD, AUDIENCE)
    # Antennas perk up and the head lifts as the conductor gets more vigorous.
    assert lively.antenna_right > calm.antenna_right
    assert lively.antenna_left > calm.antenna_left
    assert lively.lift > calm.lift


def test_a_server_that_is_not_a_daemon_is_not_mistaken_for_one(monkeypatch):
    """Another local app answering on the port must not look like a robot."""
    import orchestra.robots.reachy as module

    monkeypatch.setattr(module, "http_json", lambda *_a, **_k: {"detail": "Not Found"})
    assert find_daemon() is None


def test_http_json_returns_none_when_nothing_is_listening():
    assert http_json("http://127.0.0.1:9/nothing", timeout=0.05) is None


class _FakeMini:
    def __init__(self) -> None:
        self.enabled: bool | None = None
        self.enable_calls = 0
        self.disable_calls = 0

    def enable_motors(self) -> None:
        self.enabled = True
        self.enable_calls += 1

    def disable_motors(self) -> None:
        self.enabled = False
        self.disable_calls += 1


def test_torque_is_enabled_once_and_not_re_sent():
    """Without this the robot stays limp: the daemon accepts poses and never moves."""
    from orchestra.robots.reachy import Reachy

    reachy = Reachy()
    fake = _FakeMini()
    reachy._mini = fake

    reachy._set_torque(True)
    assert fake.enabled is True and fake.enable_calls == 1
    reachy._set_torque(True)  # Already on: must not re-send every tick.
    assert fake.enable_calls == 1

    reachy._set_torque(False)
    assert fake.enabled is False and fake.disable_calls == 1


def test_enabling_torque_reseeds_the_smoother():
    """enable_motors pins the target to the present pose, so smoothing must reset."""
    from orchestra.robots.reachy import Reachy

    reachy = Reachy()
    reachy._mini = _FakeMini()
    reachy._seeded = True
    reachy._set_torque(True)
    assert reachy._seeded is False


def test_find_daemon_honors_an_overridden_port_list(monkeypatch):
    """Regression: the default must not bind at import, or tests hit a real robot."""
    import orchestra.robots.reachy as module

    monkeypatch.setattr(module, "DAEMON_PORTS", (8123,))
    monkeypatch.setattr(module, "http_json", lambda url, **k: {"type": "daemon_status"} if ":8123/" in url else None)
    found = module.find_daemon()
    assert found and found[0] == 8123


def test_real_daemon_keeps_media_so_dances_have_sound(monkeypatch):
    """Recorded moves play audio through the daemon, which --no-media would mute."""
    import orchestra.robots.reachy as module

    captured: dict = {}

    class FakePopen:
        def __init__(self, command, **kwargs):
            captured["cmd"] = command

        def poll(self):
            return None

    monkeypatch.setattr(module.subprocess, "Popen", FakePopen)
    daemon = module.DaemonProcess()

    daemon.start(simulate=False)
    assert "--no-media" not in captured["cmd"]  # real robot: speaker stays on
    assert "--headless" in captured["cmd"] and "--no-wake-up-on-start" in captured["cmd"]

    daemon.process = None  # let it "start" again
    daemon.start(simulate=True)
    assert "--no-media" in captured["cmd"] and "--mockup-sim" in captured["cmd"]


class _SleepyMini(_FakeMini):
    def __init__(self) -> None:
        super().__init__()
        self.woken = 0

    def wake_up(self) -> None:
        self.woken += 1

    def goto_sleep(self) -> None:
        pass


def _control_only(reachy):
    """Run just Reachy's control loop (the telemetry loop would look for a real daemon)."""
    import threading

    thread = threading.Thread(target=reachy._control_loop, daemon=True)
    thread.start()
    return thread


def _until(condition, seconds=2.0):
    import time

    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        time.sleep(0.02)
    return condition()


def test_start_wakes_reachy_only_if_it_is_asleep():
    """2026-11-29: the user had to go to Perform and press Wake before each game.
    Start on the Spells page now wakes Reachy, unless it is awake already."""
    from orchestra.robots.reachy import Reachy

    reachy = Reachy()
    reachy.status, reachy.port = {"state": "running"}, 1
    reachy._mini = fake = _SleepyMini()
    reachy.connected = True
    thread = _control_only(reachy)
    try:
        reachy.present = {"control_mode": "enabled"}  # Awake already: left alone.
        reachy.wake_if_asleep()
        assert _until(lambda: reachy._wake_wanted_until == 0.0)
        assert fake.woken == 0

        reachy.present = {"control_mode": "disabled"}  # Asleep: woken, torque on first.
        reachy.wake_if_asleep()
        assert _until(lambda: fake.woken == 1)
        assert fake.enabled is True
    finally:
        reachy._stop.set()
        thread.join(timeout=2)


def test_start_before_reachy_is_connected_wakes_it_once_it_is():
    from orchestra.robots.reachy import Reachy

    reachy = Reachy()
    reachy.status, reachy.port = {"state": "running"}, 1
    reachy._mini = fake = _SleepyMini()
    reachy.connected = True
    reachy.present = None  # Its state not known yet.
    reachy.wake_if_asleep()
    thread = _control_only(reachy)
    try:
        import time

        time.sleep(0.2)
        assert fake.woken == 0  # Waits to know whether it is asleep...
        reachy.present = {"control_mode": "disabled"}
        assert _until(lambda: fake.woken == 1)  # ...then wakes it.
        reachy.sleep()  # Sleep, by hand, cancels any wake still wanted.
        assert reachy._wake_wanted_until == 0.0
    finally:
        reachy._stop.set()
        thread.join(timeout=2)
