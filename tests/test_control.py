"""Height mode's flight controller (orchestra/robots/control.py), against a
drone that moves the way the recorded CoDrones did: sideways, a stick sets the
speed it heads for, after a delay and with a lag; up and down, the throttle
sets a climb rate past a dead band."""

import math

import numpy as np
import pytest

from orchestra.robots import control as C
from orchestra.robots.control import ClimbModel, FlightController

DT = 0.01


class Drone:
    """Sideways and up-and-down as fitted to the recorded flights, unless told otherwise."""

    def __init__(self, heading=0.0, gain=1.0, roll_sign=1, lag=0.35, delay=0.2, drift=(0.0, 0.0),
                 band_up=0.25, band_down=0.15, climb_gain=1.0, climb_max=0.7, climb_lag=0.15, noise=0.001, seed=0):
        self.heading, self.gain, self.roll_sign, self.lag, self.delay = heading, gain, roll_sign, lag, delay
        self.drift = np.array(drift, float)
        self.band_up, self.band_down, self.climb_gain, self.climb_max, self.climb_lag = (
            band_up, band_down, climb_gain, climb_max, climb_lag)
        self.pos = np.array((0.0, 1.0, 0.0))
        self.vel = np.zeros(2)
        self.vy = 0.0
        self.queue = []
        self.felt = (0.0, 0.0, 0.0)
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.t = 0.0

    def climb_of(self, throttle):
        if throttle > self.band_up:
            return min(self.climb_max, self.climb_gain * (throttle - self.band_up))
        if throttle < -self.band_down:
            return -min(self.climb_max, self.climb_gain * (-throttle - self.band_down))
        return 0.0

    def step(self, roll, pitch, throttle):
        self.t += DT
        self.queue.append((self.t + self.delay, (roll, pitch, throttle)))
        while self.queue and self.queue[0][0] <= self.t + 1e-9:
            self.felt = self.queue.pop(0)[1]
        r, p, th = self.felt
        forward = np.array((math.sin(self.heading), math.cos(self.heading)))
        right = np.array((-math.cos(self.heading), math.sin(self.heading)))
        heads_for = self.gain * (p * forward + self.roll_sign * r * right)
        self.vel += ((heads_for - self.vel) / max(self.lag, DT) + self.drift) * DT
        self.vy += (self.climb_of(th) - self.vy) / max(self.climb_lag, DT) * DT
        self.pos += np.array((self.vel[0], self.vy, self.vel[1])) * DT

    def seen(self):
        return self.pos + self.rng.normal(0.0, self.noise, 3)


def fly(drone, seconds, target=lambda t: 1.0, rate=lambda t: 0.0, home=np.zeros(3), pilot=None, each=None):
    pilot = pilot or FlightController()
    start = drone.t  # Carry on from where an earlier flight left off.
    for k in range(int(seconds / DT)):
        t = start + k * DT
        pilot.observe(t, drone.seen())
        pilot.learn(t)
        roll, pitch = pilot.sideways(t, home)
        throttle = pilot.climb(t, target(t), rate(t), DT)
        pilot.record(t, roll, pitch, throttle)
        drone.step(roll, pitch, throttle)
        if each:
            each(t, pilot)
    return pilot


@pytest.mark.parametrize("heading, gain, roll_sign", [(-2.0, 1.2, 1), (0.5, 0.8, 1), (2.8, 1.0, 1), (1.0, 1.0, -1)])
def test_it_learns_which_way_and_how_hard_the_sticks_push(heading, gain, roll_sign):
    pilot = fly(Drone(heading=heading, gain=gain, roll_sign=roll_sign), 5.0)
    assert pilot.phase == "flying"
    model = pilot.model
    assert abs(math.remainder(model.heading - heading, 2 * math.pi)) < math.radians(4)
    assert model.gain == pytest.approx(gain, rel=0.05)
    assert model.roll_sign == roll_sign


def test_it_learns_the_drift_and_holds_against_it():
    drone = Drone(heading=1.1, drift=(0.15, -0.1))
    pilot = fly(drone, 20.0)
    assert pilot.model.drift == pytest.approx([0.15, -0.1], abs=0.02)
    assert math.hypot(drone.pos[0], drone.pos[2]) < 0.02


def test_a_delay_is_not_mistaken_for_a_turned_heading():
    """Circling the sticks one way only, a delay looks just like a turned
    heading, so every model agreed with the motion, each with its own heading.
    Sweeping back the other way tells them apart."""
    pilot = fly(Drone(heading=-2.0, gain=1.2), 5.0)
    assert pilot.side.active == (C.LAG, C.DELAY)
    assert pilot.side.heading_spread() < math.radians(10)


def test_a_drone_that_answers_at_once_gets_the_quick_model_and_is_held():
    """Regression: the simulator answers its sticks at once. A model with a
    fixed 0.35 s lag and 0.2 s delay put its heading 53 degrees out, and it
    wandered 1.2 m."""
    drone = Drone(heading=0.0, lag=0.0, delay=0.0, climb_lag=0.0)
    far = []
    pilot = fly(drone, 20.0, each=lambda t, p: far.append(math.hypot(drone.pos[0], drone.pos[2])))
    assert pilot.side.active == C.SIDE_MODELS[0]
    assert max(far) < 0.25
    assert far[-1] < 0.03


def test_a_hold_that_keeps_losing_ground_learns_its_sticks_again():
    drone = Drone(heading=0.7)
    pilot = fly(drone, 6.0)
    assert pilot.phase == "flying"
    for model in pilot.side.models.values():  # As if it had learnt the heading back to front.
        for sign in (1, -1):
            model.theta[sign][:2] *= -1
    drone.vel += (0.15, 0.0)
    far = []
    fly(drone, 10.0, pilot=pilot, each=lambda t, p: far.append(math.hypot(drone.pos[0], drone.pos[2])))
    assert max(far) < 0.45
    assert far[-1] < 0.03
    assert abs(math.remainder(pilot.model.heading - 0.7, 2 * math.pi)) < math.radians(8)


def test_the_throttles_curve_always_stays_one_a_drone_can_have():
    """Regression: learning from a drone whose delay was twice the model's, it
    decided full-down climbed, and the drone could not be brought down."""
    climber = ClimbModel()
    full_down = ClimbModel.features(np.full(15, -1.0), np.ones(15))
    for k in range(300):  # Told over and over that full-down climbs.
        climber.update(k * 0.05, 0.3, full_down, 0.03)
    assert climber.climb_of(-1.0) <= -C.CLIMB_FULL_LEAST
    assert climber.climb_of(0.0) == 0.0
    curve = climber.climb_of(C.CLIMB_KNOTS)
    assert np.all(np.diff(curve) >= -1e-9)  # More throttle never climbs less.
    assert climber.bottom <= -C.CLIMB_FULL_LEAST and climber.top >= C.CLIMB_FULL_LEAST


def test_it_learns_a_stiffer_throttle_than_the_one_fitted():
    """A drone with a wider dead band and a weaker climb, as a tired battery might give."""
    drone = Drone(band_up=0.4, band_down=0.25, climb_gain=0.7, climb_max=0.6, climb_lag=0.25)
    target = lambda t: 1.0 + 0.4 * math.sin(2 * math.pi * t / 6)
    rate = lambda t: 0.4 * 2 * math.pi / 6 * math.cos(2 * math.pi * t / 6)
    pilot = fly(drone, 40.0, target=target, rate=rate)
    learnt = pilot.climber
    for throttle in (-0.7, 0.7):
        assert learnt.climb_of(throttle) == pytest.approx(drone.climb_of(throttle), abs=0.08)


def test_height_follows_a_moving_target_through_the_dead_band():
    drone = Drone()
    target = lambda t: 1.0 + 0.3 * math.sin(2 * math.pi * t / 4)
    rate = lambda t: 0.3 * 2 * math.pi / 4 * math.cos(2 * math.pi * t / 4)
    errors = []
    fly(drone, 30.0, target=target, rate=rate,
        each=lambda t, p: errors.append(drone.pos[1] - target(t)) if t > 10 else None)
    assert math.sqrt(np.mean(np.square(errors))) < 0.06


def test_a_flip_is_neither_steered_nor_learnt_from():
    drone = Drone(heading=0.3)
    pilot = fly(drone, 6.0)
    heading, gain = pilot.model.heading, pilot.model.gain
    pilot.pause(6.0 + 1.2)
    sticks = []

    def tumble(t, p):
        if 6.0 <= t + 6.0 < 7.2:
            drone.pos += np.array((0.004, -0.003, -0.004))  # Thrown about by the flip.
        sticks.append(p.sideways(t + 6.0, np.zeros(3)))
    for k in range(int(1.0 / DT)):
        t = 6.0 + k * DT
        pilot.observe(t, drone.seen())
        pilot.learn(t)
        sticks.append(pilot.sideways(t, np.zeros(3)))
        drone.step(0.0, 0.0, 0.0)
    assert all(s == (0.0, 0.0) for s in sticks)
    assert pilot.model.heading == heading and pilot.model.gain == gain
