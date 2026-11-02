import math

import pytest

from orchestra.robots.safety import DriveGate, DriveLimits

DT = 0.02


def run(gate, seconds, now=0.0, command=None):
    steps = int(seconds / DT)
    for i in range(steps):
        t = now + i * DT
        if command:
            gate.command(*command, now=t)
        gate.step(DT, now=t)
    return now + steps * DT


def test_output_is_clamped_to_the_limits():
    gate = DriveGate(DriveLimits(max_linear=0.5, max_angular=1.0))
    run(gate, 3.0, command=(99.0, -99.0))
    assert gate.output == pytest.approx((0.5, -1.0))


def test_speed_ramps_rather_than_jumps():
    gate = DriveGate(DriveLimits(linear_accel=1.0))
    gate.command(0.5, 0.0, now=0.0)
    assert gate.step(DT, now=0.0)[0] == pytest.approx(0.02)


def test_commands_expire_and_the_robot_stops_by_itself():
    """The core failsafe: silence from any source means stop."""
    gate = DriveGate()
    now = run(gate, 2.0, command=(0.5, 0.0))
    assert gate.moving
    run(gate, 1.5, now=now)
    assert gate.output == (0.0, 0.0)
    assert gate.stale


def test_stopping_is_faster_than_starting():
    limits = DriveLimits()
    gate = DriveGate(limits)
    now = run(gate, 2.0, command=(0.5, 0.0))
    speed = gate.output[0]
    gate.command(0.0, 0.0, now=now)
    assert gate.step(DT, now=now)[0] == pytest.approx(speed - limits.linear_decel * DT)


def test_emergency_stop_is_immediate_and_ignores_later_commands():
    gate = DriveGate()
    now = run(gate, 2.0, command=(0.5, 0.5))
    gate.emergency_stop()
    assert gate.output == (0.0, 0.0)
    run(gate, 1.0, now=now, command=(0.5, 0.5))
    assert gate.output == (0.0, 0.0)


def test_release_does_not_resume_the_old_command():
    gate = DriveGate()
    now = run(gate, 1.0, command=(0.5, 0.0))
    gate.emergency_stop()
    gate.release()
    gate.step(DT, now=now)
    assert gate.output == (0.0, 0.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_commands_cannot_reach_the_wheels(bad):
    gate = DriveGate()
    now = run(gate, 1.0, command=(0.3, 0.0))
    gate.command(bad, bad, now=now)
    for i in range(100):
        output = gate.step(DT, now=now + i * DT * 0.1)
        assert math.isfinite(output[0]) and math.isfinite(output[1])
    assert gate.output == (0.0, 0.0)


def test_reversing_slows_at_the_deceleration_rate():
    limits = DriveLimits()
    gate = DriveGate(limits)
    now = run(gate, 2.0, command=(0.5, 0.0))
    gate.command(-0.5, 0.0, now=now)
    before = gate.output[0]
    assert gate.step(DT, now=now)[0] == pytest.approx(before - limits.linear_decel * DT)
