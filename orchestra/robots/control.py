"""Height mode's flight controller, built on a model of each drone that it
learns as the drone flies.

What every real flight recorded so far shows (Kitchen 2026-11-04, Dance Studio
2026-11-07, fitted offline):

Sideways, a stick sets the speed a drone heads for. The drone follows about
0.2 s after the command is sent, with a 0.35 s lag, at roughly 1 m/s per full
stick (0.8-1.3, by drone and battery). Its own position hold drifts with a push
of 0.05-0.2 m/s². Which way a stick moves it depends on which way it faces,
which nothing reports. The old once-per-flight heading test often came out
20-50 degrees wrong, and while it ran (two thirds of one flight) nothing held
the drone at all. Fitted over slices of each flight, a drone's heading stays
within about 15 degrees, and every roll stick worked the normal way round.

Up and down, the throttle sets a climb rate. Nothing happens inside a dead band
(about +0.25 up, -0.15 down); past it, roughly 1 m/s per unit of stick, topping
out near 0.7 m/s. It acts about 0.16 s after it is sent, with a 0.15 s lag.

The fits vary by drone and battery, and a controller tuned to one set of
numbers misjudges a drone that differs: on the simulator, which answers its
sticks at once, a fixed 0.35 s lag and 0.2 s delay put the heading 53 degrees
out. So each drone gets:

  MotionFilter      a Kalman filter on the mocap, for position and velocity.
  StickModel        which way and how hard the sticks push the drone, and its
                    drift. A Kalman filter on those few numbers updates them
                    from every stick sent and every move seen, for both ways
                    the roll stick could work at once.
  ClimbModel        the throttle's whole curve: dead band, slope, top speed.
  ModelBank         one of each model for a quick drone, the fitted one and a
                    sluggish one, all learning side by side. Whichever has
                    been predicting the drone's motion best lately is the one
                    steered by.
  FlightController  holds the drone over its spot. A short circle of the sticks
                    after takeoff gives the models a first look in every
                    direction; after that the hold's own corrections keep them
                    current. It predicts where the drone will be once a
                    command takes effect, asks for the acceleration a
                    well-damped pull would want, and turns that into sticks
                    through the model, cancelling the lag and the drift.
                    Height works the same way through the throttle's curve,
                    with the target's own speed fed forward.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

# Sideways, as fitted: the middle of the grid each drone's model is chosen from.
LAG = 0.35  # Seconds for the speed to follow the stick.
DELAY = 0.2  # Seconds from sending a stick to the drone acting on it.
# The models a drone's are chosen from, (lag, delay): one that answers at
# once, as the simulator does, the fitted one, and a sluggish one. Only these:
# a shorter lag with a longer delay moves a drone almost the same as the
# reverse, so a finer grid wandered between near-equals. Within the spread the
# real drones showed (lag 0.2-0.55 s, delay 0.1-0.3 s) the fitted model alone
# held them to 2-4 cm in simulation.
SIDE_MODELS = ((0.05, 0.02), (LAG, DELAY), (0.6, 0.32))
# Up and down, as fitted.
CLIMB_DELAY = 0.16
CLIMB_LAG = 0.15
CLIMB_MODELS = ((0.04, 0.02), (CLIMB_LAG, CLIMB_DELAY), (CLIMB_LAG, 0.3))  # The climb's lag was tightly fitted; its delay less so.
DEADBAND_UP = 0.25  # Throttle that does nothing yet...
DEADBAND_DOWN = 0.15
CLIMB_GAIN = 1.0  # ...then m/s of climb per unit of throttle past it...
CLIMB_MAX = 0.7  # ...up to this.

# Choosing among the models.
BANK_MEMORY = 20.0  # Seconds of recent predictions a model is judged on.
BANK_PRIOR = 3.0  # Head start, in log-likelihood, for the fitted lag and delay.
BANK_SWITCH = 2.0  # A rival must be this much better to take over...
SWITCH_SURE = math.radians(10)  # ...and know its heading this well. (Holding still,
# the scores close up, and a model that had learnt little once took over.)

# The mocap filter, for steering. Its speed is what the hold brakes on, so
# it is smooth (2 cm/s of noise at 1 mm of mocap noise) more than quick.
MOCAP_NOISE = 0.002  # Metres.
ACCEL_NOISE = 0.7  # m/s² per root-hertz: how hard a drone may be shoved.
FILTER_GAP = 0.5  # Seconds unseen after which the filter starts afresh.

# The models learn a moment behind, from speeds taken as the slope of the mocap
# positions either side of each moment: no lag, and about 1 cm/s of noise.
# (Learning from the steering filter's speeds, ten times noisier, once put the
# heading 58 degrees out.)
LEARN_EVERY = 0.05  # Seconds between updates...
LEARN_SPAN = 0.2  # ...each comparing the speed at one moment with this long before.
CLIMB_SPAN = 0.15  # The same for the climb rate.
SLOPE_WINDOW = 0.1  # Seconds of positions each speed is fitted to.
SLOPE_COVER = 0.8  # Positions must reach this far towards each end of it.
# How far a speed may miss its prediction for reasons the models lack (m/s).
# Every model is judged on the same thing, the speed it predicts against the
# speed measured: comparing each on its own rearranged form flattered the
# short lags, whose rearranging magnifies noise least, and a 0.1 s lag was
# chosen nearly all the time for a drone with 0.35 s.
SPEED_NOISE = 0.023
CLIMB_SPEED_NOISE = 0.03
GAIN_PRIOR = 1.0  # Spread of the first guess at the two stick numbers (m/s per stick).
DRIFT_PRIOR = 0.3  # m/s²: a takeoff slide is the drift at its largest.
STICK_WANDER = 0.03  # m/s per stick per root-second: the heading may turn slowly...
DRIFT_WANDER = 0.06  # m/s² per root-second: ...and the drift changes faster.
ROLL_NORMAL = 0.97  # Prior belief the roll stick works the normal way round.
MIN_GAIN = 0.3  # m/s per stick: sticks that seem to do less than this are not known.
OUTLIER = 4.0  # Standard deviations: a moment the model misses by more counts for less...
WRONG = 0.6  # ...and a model missing by that much this often lately is wrong: learn again.
WRONG_MEMORY = 0.4  # Seconds over which "lately" is judged.
LEARN_AFTER = 1.0  # Seconds of steering before learning the climb: takeoff's own climb is dying away.

# The first look: the push turned slowly through a full circle one way, then
# back the other way. (One way only, a delay looks just like a turned heading.)
ID_STICK = 0.3
ID_PERIOD = 1.6  # Seconds per turn.
ID_MIN = 1.0  # Seconds before it may finish...
ID_SURE = math.radians(6)  # ...once the heading is known this well...
ID_GOOD_ENOUGH = math.radians(15)  # ...or, after two turns, this well.
ID_TRIES = 3  # The circle grows each try.

# Holding the spot (on the predicted state).
PULL = 1.0  # m/s wanted back per metre off...
CHASE_PULL = 2.0  # ...and following a moving spot: riding on Gita, 1.0 trailed it by 11 cm, 2.0 by 7.
PULL_SPEED = 0.4  # The most speed wanted back, m/s.
BRAKE = 3.0  # 1/s: how quickly the speed is brought to what is wanted.
HOLD_STICK = 0.5  # The most stick the hold uses...
CHASE_STICK = 0.8  # ...and following something that moves (Gita), which may outpace that.
UNSURE = math.radians(30)  # A heading this uncertain pulls gently...
SURE = math.radians(10)  # ...and one this sure pulls fully.
LOST_MODEL = math.radians(45)  # More uncertain than this: learn the sticks again.
# A hold that keeps losing ground means the model is wrong: look again.
LOST_GROUND = 0.5  # Metres off...
LOST_GROUND_SPEED = 0.1  # ...and still going away this fast (m/s)...
LOST_GROUND_SECONDS = 1.5  # ...for this long.

# Height.
CLIMB_PULL = 3.5  # m/s of climb wanted per metre of height error.
CLIMB_TRIM = 0.6  # m/s per metre-second: a slow integral for what the model misses...
CLIMB_TRIM_MAX = 0.2  # ...capped (m/s)...
CLIMB_TRIM_ZONE = 0.3  # ...and gathered only this close.
CLIMB_WANT_MAX = 0.65  # m/s: a little inside what the drones can do.
CLIMB_STILL = 0.02  # m/s: less than this is left to the drone's own height hold.
TARGET_ACCEL_SMOOTHING = 0.1  # Seconds.
TARGET_ACCEL_MAX = 3.0  # m/s².
# Learning the throttle's curve.
CLIMB_KNOTS = np.array([-1.0, -0.7, -0.45, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.45, 0.7, 1.0])
CLIMB_PRIOR = 0.12  # m/s: spread of the first guess at each knot...
CLIMB_REACH = 0.12  # ...and how far (in throttle) what is learnt at one carries.
CLIMB_WANDER = 0.01  # m/s per root-second: a battery running down.
CLIMB_FULL_LEAST = 0.35  # m/s every drone manages at full throttle, either way.

HISTORY = 1.5  # Seconds of sent sticks and mocap positions kept.


def _fitted_climb(throttle: float) -> float:
    """The throttle's curve as fitted to every recorded flight."""
    if throttle > DEADBAND_UP:
        return min(CLIMB_MAX, CLIMB_GAIN * (throttle - DEADBAND_UP))
    if throttle < -DEADBAND_DOWN:
        return -min(CLIMB_MAX, CLIMB_GAIN * (-throttle - DEADBAND_DOWN))
    return 0.0


FITTED_CURVE = np.array([_fitted_climb(k) for k in CLIMB_KNOTS])
# Bounds a learnt curve must stay within at each knot.
CURVE_LOW = np.where(CLIMB_KNOTS > 0, 0.5 * FITTED_CURVE - 0.05, 1.6 * FITTED_CURVE - 0.1)
CURVE_HIGH = np.where(CLIMB_KNOTS > 0, 1.6 * FITTED_CURVE + 0.1, 0.5 * FITTED_CURVE + 0.05)


class StickModel:
    """How a drone's roll and pitch sticks move it in the room:

        v' = (B u(t - delay) - v) / lag + c

    where u is (roll, pitch), v is the velocity along room x and z, and c is
    the drift. B is a turn by the drone's heading times a gain, mirrored if
    the roll stick works backwards: with the roll stick the normal way,
    B = [[-A, S], [S, A]], reversed B = [[A, S], [-S, A]], where
    A = gain cos(heading) and S = gain sin(heading). Two numbers say all of
    it. A Kalman filter estimates them and the drift, for each roll direction
    at once, and the one that explains the motion better is believed.
    """

    def __init__(self, lag: float = LAG) -> None:
        self.lag = lag
        self.theta = {s: np.zeros(4) for s in (1, -1)}
        self.P = {s: self._prior() for s in (1, -1)}
        self.score = {1: math.log(ROLL_NORMAL), -1: math.log(1 - ROLL_NORMAL)}
        self.t: float | None = None
        self.updates = 0
        self.surprised = 0.0  # How often it has missed badly lately, 0..1.

    @staticmethod
    def _prior() -> np.ndarray:
        return np.diag([GAIN_PRIOR ** 2, GAIN_PRIOR ** 2, DRIFT_PRIOR ** 2, DRIFT_PRIOR ** 2])

    def forget(self) -> None:
        """Start the stick numbers again from scratch (the drift is kept)."""
        self.surprised = 0.0
        for s in (1, -1):
            self.theta[s][:2] = 0.0
            self.P[s][:2, :] = 0.0
            self.P[s][:, :2] = 0.0
            self.P[s][:2, :2] = np.eye(2) * GAIN_PRIOR ** 2

    @property
    def roll_sign(self) -> int:
        """The roll direction that explains the motion better. One whose
        sticks seem to do next to nothing explains it only by calling it all
        drift, so it is not taken over one that does."""
        weak = {s: math.hypot(*self.theta[s][:2]) < MIN_GAIN for s in (1, -1)}
        if weak[1] != weak[-1]:
            return -1 if weak[1] else 1
        return 1 if self.score[1] >= self.score[-1] else -1

    def matrix(self, sign: int | None = None) -> np.ndarray:
        s = self.roll_sign if sign is None else sign
        A, S = self.theta[s][:2]
        return np.array([[-A, S], [S, A]]) if s == 1 else np.array([[A, S], [-S, A]])

    @property
    def drift(self) -> np.ndarray:
        return self.theta[self.roll_sign][2:].copy()

    @property
    def gain(self) -> float:
        return float(math.hypot(*self.theta[self.roll_sign][:2]))

    @property
    def heading(self) -> float:
        """The way pushing the pitch stick forward moves it, as a heading."""
        A, S = self.theta[self.roll_sign][:2]
        return math.atan2(S, A)

    @property
    def heading_sd(self) -> float:
        """How uncertain the heading still is (radians)."""
        s = self.roll_sign
        A, S = self.theta[s][:2]
        gain = math.hypot(A, S)
        if gain < 1e-6:
            return math.pi
        across = np.array((-S, A)) / gain
        return float(math.sqrt(max(0.0, across @ self.P[s][:2, :2] @ across)) / gain)

    def update(self, t: float, measured: np.ndarray, stick: np.ndarray, noise: float) -> float:
        """measured = B stick + lag c (+ noise of that size), with stick the
        weighted average of the sticks sent over the span, as the drone felt
        them. Returns how likely the measurement was under the roll direction
        believed (log)."""
        dt = 0.0 if self.t is None else min(1.0, t - self.t)
        self.t = t
        r, p = float(stick[0]), float(stick[1])
        logs = {}
        believed = self.roll_sign
        for s in (1, -1):
            P = self.P[s].copy()
            # The numbers may wander, but never to more unsure than at the
            # start, however long the drone goes unexcited.
            wander = np.array([STICK_WANDER, STICK_WANDER, DRIFT_WANDER, DRIFT_WANDER]) ** 2 * dt
            ceiling = np.array([GAIN_PRIOR, GAIN_PRIOR, DRIFT_PRIOR, DRIFT_PRIOR]) ** 2
            P[np.diag_indices(4)] += np.where(np.diag(P) < ceiling, wander, 0.0)
            H = np.array([[-s * r, p, self.lag, 0.0], [p, s * r, 0.0, self.lag]])
            innovation = measured - H @ self.theta[s]
            Sm = H @ P @ H.T + np.eye(2) * noise ** 2
            surprise = float(innovation @ np.linalg.solve(Sm, innovation))
            logs[s] = -0.5 * (min(surprise, 2 * OUTLIER ** 2) + math.log(np.linalg.det(Sm)))
            missed = surprise > 2 * OUTLIER ** 2
            if s == believed:
                mix = 1 - math.exp(-dt / WRONG_MEMORY) if dt > 0 else 0.0
                self.surprised += (float(missed) - self.surprised) * mix
            if missed:
                # A knock or a gust, or a model gone wrong: learn from it, but
                # only as much as from a moment missed by OUTLIER deviations.
                Sm = H @ P @ H.T + np.eye(2) * noise ** 2 * surprise / (2 * OUTLIER ** 2)
            K = P @ H.T @ np.linalg.inv(Sm)
            self.theta[s] = self.theta[s] + K @ innovation
            self.P[s] = (np.eye(4) - K @ H) @ P
        for s in (1, -1):
            self.score[s] += logs[s]
        # Keep the two beliefs within reach of each other, so a drone that
        # turns out to be the other kind can still win the argument.
        top = max(self.score.values())
        for s in (1, -1):
            self.score[s] = max(self.score[s], top - 30.0)
        self.updates += 1
        return logs[believed]


class ClimbModel:
    """How a drone's throttle sets its climb rate, learnt as it flies.

    The curve is kept as its climb rate at a few throttles (CLIMB_KNOTS), with
    straight lines between: dead band, slope and top speed all come out of
    it. A Kalman filter estimates those climb rates from each moment of
    flight, starting from the curve fitted to every recorded flight, and what
    it learns at one throttle carries a little to its neighbours. The
    curves differ by drone and battery: a drone with a wider band or a weaker
    climb than assumed lagged the target by 27 cm rather than 18 (in
    simulation). (A form with a gain and a band, learnt the same way, talked
    itself into a weak gain: a lower gain sends higher throttles, where the
    climb tops out and looks weaker still.)
    """

    GRID = np.linspace(-1.0, 1.0, 201)

    def __init__(self) -> None:
        self.theta = FITTED_CURVE.copy()
        gap = CLIMB_KNOTS[:, None] - CLIMB_KNOTS[None, :]
        self.P = CLIMB_PRIOR ** 2 * np.exp(-0.5 * (gap / CLIMB_REACH) ** 2)
        self.t: float | None = None
        self._curve()

    def _curve(self) -> None:
        """The curve on a fine grid, made monotone (more throttle never
        climbs less), for turning a climb rate back into a throttle."""
        c = np.interp(self.GRID, CLIMB_KNOTS, self.theta)
        mid = len(self.GRID) // 2
        self.up = np.maximum.accumulate(np.maximum(c[mid:], 0.0))
        self.down = np.minimum.accumulate(np.minimum(c[:mid + 1][::-1], 0.0))[::-1]
        self.top, self.bottom = float(self.up[-1]), float(self.down[0])

    def climb_of(self, throttle):
        """The climb rate a throttle asks the drone for (m/s); takes arrays too."""
        return np.interp(throttle, CLIMB_KNOTS, self.theta)

    def throttle_for(self, climb: float) -> float:
        """The least throttle that asks for a climb rate."""
        if abs(climb) < CLIMB_STILL:
            return 0.0
        mid = len(self.GRID) // 2
        if climb > 0:
            i = int(np.searchsorted(self.up, climb))
            return float(self.GRID[mid + min(i, len(self.up) - 1)])
        i = int(np.searchsorted(-self.down[::-1], -climb))
        return float(self.GRID[mid - min(i, mid)])

    @staticmethod
    def features(throttles: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """How much each knot's climb rate counts towards the weighted average
        climb over a span of throttles."""
        u = np.clip(throttles, -1.0, 1.0)
        j = np.clip(np.searchsorted(CLIMB_KNOTS, u) - 1, 0, len(CLIMB_KNOTS) - 2)
        share = (u - CLIMB_KNOTS[j]) / (CLIMB_KNOTS[j + 1] - CLIMB_KNOTS[j])
        f = np.zeros(len(CLIMB_KNOTS))
        np.add.at(f, j, weights * (1 - share))
        np.add.at(f, j + 1, weights * share)
        return f / weights.sum()

    def update(self, t: float, measured: float, f: np.ndarray, noise: float) -> float:
        """Learn from one moment; returns how likely it was (log)."""
        dt = 0.0 if self.t is None else min(1.0, t - self.t)
        self.t = t
        P = self.P + np.eye(len(f)) * CLIMB_WANDER ** 2 * dt
        S = float(f @ P @ f) + noise ** 2
        innovation = measured - float(f @ self.theta)
        surprise = innovation ** 2 / S
        likelihood = -0.5 * (min(surprise, OUTLIER ** 2) + math.log(S))
        if surprise > OUTLIER ** 2:
            self.P = P
            return likelihood  # Something the model cannot be asked to explain (a knock, a gust).
        K = P @ f / S
        self.theta = self.theta + K * innovation
        self.P = P - np.outer(K, f @ P)
        self._keep_physical()
        self._curve()
        return likelihood

    def _keep_physical(self) -> None:
        """Whatever the data say, the curve stays one a drone can have: at
        zero throttle it holds its height, more throttle never climbs less,
        each point stays near the fitted curve, and full throttle always moves
        it. (Learning without these, from a drone whose delay was twice the
        model's, decided full-down climbed; the drone could not be brought
        down and sat at 2 m.)"""
        theta = np.clip(self.theta, CURVE_LOW, CURVE_HIGH)
        mid = int(np.argmin(np.abs(CLIMB_KNOTS)))
        theta[mid] = 0.0
        theta[mid:] = np.maximum.accumulate(np.maximum(theta[mid:], 0.0))
        theta[:mid + 1] = np.minimum.accumulate(np.minimum(theta[:mid + 1], 0.0)[::-1])[::-1]
        theta[-1] = max(theta[-1], CLIMB_FULL_LEAST)
        theta[0] = min(theta[0], -CLIMB_FULL_LEAST)
        self.theta = theta


class ModelBank:
    """One model for each (lag, delay) in a grid, all learning at once, each
    judged on how well it has been predicting lately. The one judged best is
    the one steered by; a rival takes over only when clearly better."""

    def __init__(self, keys: tuple[tuple[float, float], ...], make, fitted: tuple[float, float],
                 credible=lambda model: True) -> None:
        self.models = {(lag, delay): make(lag) for lag, delay in keys}
        self.score = {key: (BANK_PRIOR if key == fitted else 0.0) for key in self.models}
        self.active = fitted
        self.credible = credible

    def learnt(self, key: tuple[float, float], likelihood: float, dt: float) -> None:
        self.score[key] = self.score[key] * math.exp(-dt / BANK_MEMORY) + likelihood

    def choose(self) -> None:
        rivals = [key for key in self.models if self.credible(self.models[key])]
        if not rivals:
            return
        best = max(rivals, key=self.score.get)
        if self.score[best] > self.score[self.active] + BANK_SWITCH:
            self.active = best

    @property
    def model(self):
        return self.models[self.active]

    def heading_spread(self) -> float:
        """How far apart the models' headings are, each weighted by how well
        it has been predicting (radians). A steady circle of the sticks cannot
        tell a delay from a turned heading: every model then agrees with the
        motion, each with its own heading."""
        top = max(self.score.values())
        active = self.model.heading
        total = weight = 0.0
        for key, model in self.models.items():
            w = math.exp(self.score[key] - top)
            total += w * math.remainder(model.heading - active, 2 * math.pi) ** 2
            weight += w
        return math.sqrt(total / weight)

    @property
    def lag(self) -> float:
        return self.active[0]

    @property
    def delay(self) -> float:
        return self.active[1]


class MotionFilter:
    """Position and velocity from the mocap: a constant-velocity Kalman filter
    on each axis, driven by white acceleration."""

    def __init__(self) -> None:
        self.x: np.ndarray | None = None  # Per axis: position, velocity.
        self.P: np.ndarray | None = None
        self.t = 0.0

    def reset(self) -> None:
        self.x = self.P = None

    @property
    def ready(self) -> bool:
        return self.x is not None

    @staticmethod
    def _predict(x: np.ndarray, P: np.ndarray, dt: float, accel: np.ndarray | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = ACCEL_NOISE ** 2 * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        x = x @ F.T
        if accel is not None:
            # What the models expect the sticks already sent to be doing, so
            # the filter need not choose between noise and lag.
            x = x + np.outer(accel, (dt ** 2 / 2, dt))
        return x, F @ P @ F.T + Q

    def update(self, t: float, pos: np.ndarray, accel: np.ndarray | None = None) -> None:
        if self.x is None or t - self.t > FILTER_GAP:
            self.x = np.stack([np.asarray(pos, float), np.zeros(3)], axis=1)
            self.P = np.tile(np.diag([MOCAP_NOISE ** 2, 1.0]), (3, 1, 1))
            self.t = t
            return
        if t > self.t:
            self.x, self.P = self._predict(self.x, self.P, t - self.t, accel)
            self.t = t
        S = self.P[:, 0, 0] + MOCAP_NOISE ** 2
        K = self.P[:, :, 0] / S[:, None]
        innovation = np.asarray(pos, float) - self.x[:, 0]
        self.x = self.x + K * innovation[:, None]
        self.P = self.P - K[:, :, None] * self.P[:, 0, None, :]

    def state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity at t, carried forward from the last fix."""
        assert self.x is not None and self.P is not None
        x = self.x
        if t > self.t:
            x, _ = self._predict(self.x, self.P, t - self.t)
        return x[:, 0].copy(), x[:, 1].copy()


class FlightController:
    """One drone's sideways hold and height, from the mocap and its models."""

    def __init__(self) -> None:
        self.filter = MotionFilter()
        self.side = ModelBank(SIDE_MODELS, StickModel, (LAG, DELAY),
                              credible=lambda m: m.gain >= MIN_GAIN and m.heading_sd < SWITCH_SURE)
        self.rise = ModelBank(CLIMB_MODELS, lambda lag: ClimbModel(), (CLIMB_LAG, CLIMB_DELAY))
        self.sent: deque[tuple[float, float, float, float]] = deque()  # (t, roll, pitch, throttle)
        self._sent_array: np.ndarray | None = None
        self.trail: deque[tuple[float, float, float, float]] = deque()  # (t, x, y, z) as the mocap saw it
        self.phase = "waiting"  # waiting, identifying, flying, nohold
        self.status = "Waiting for takeoff"
        self.note = ""
        self.tries = 0
        self.started = 0.0
        self.steering_since: float | None = None  # When it was first steered this flight.
        self.paused_until = -math.inf
        self.learn_at = -math.inf
        self.losing_since: float | None = None
        self.trim = 0.0
        self.last_rate = 0.0
        self.target_accel = 0.0  # How fast the target's climb rate is changing, smoothed.

    @property
    def model(self) -> StickModel:
        return self.side.model

    @property
    def climber(self) -> ClimbModel:
        return self.rise.model

    # What it hears.

    def observe(self, t: float, pos: np.ndarray) -> None:
        """A mocap position, taken at t. One already taken in is ignored: the
        scene hands on the same fix until the next frame arrives."""
        if t < self.paused_until or (self.filter.ready and t <= self.filter.t):
            return
        self.filter.update(t, pos, self._expected_accel(self.filter.t) if self.filter.ready else None)
        self.trail.append((t, float(pos[0]), float(pos[1]), float(pos[2])))
        while self.trail and t - self.trail[0][0] > HISTORY:
            self.trail.popleft()

    def record(self, t: float, roll: float, pitch: float, throttle: float) -> None:
        """What was sent to the drone this tick."""
        self.sent.append((t, roll, pitch, throttle))
        while len(self.sent) > 2 and t - self.sent[1][0] > HISTORY:
            self.sent.popleft()
        self._sent_array = None

    def pause(self, until: float) -> None:
        """A manoeuvre of its own (a flip): neither learn from it nor steer it,
        and start the filter afresh after."""
        self.paused_until = until
        self.filter.reset()
        self.trail.clear()
        self.losing_since = None

    def _expected_accel(self, t: float) -> np.ndarray:
        """The acceleration the models expect at t from the sticks already
        sent: sideways once the stick model is trusted, and always up and down."""
        _, vel = self.filter.state(t)
        accel = np.zeros(3)
        if self.phase == "flying":
            lag, delay = self.side.lag, self.side.delay
            roll, pitch, _ = self._sticks_at(np.array([t - delay]))[0]
            accel[[0, 2]] = (self.model.matrix() @ np.array((roll, pitch)) - vel[[0, 2]]) / lag + self.model.drift
        if self.steering_since is not None:
            lag, delay = self.rise.lag, self.rise.delay
            throttle = self._sticks_at(np.array([t - delay]))[0, 2]
            accel[1] = (float(self.climber.climb_of(throttle)) - vel[1]) / lag
        return accel

    # Inputs, as the drone felt them.

    def _sticks_at(self, times: np.ndarray) -> np.ndarray:
        """Roll, pitch and throttle sent as of each time (zero before any)."""
        if self._sent_array is None:
            self._sent_array = np.array(self.sent) if self.sent else np.zeros((0, 4))
        sent = self._sent_array
        if not len(sent):
            return np.zeros((len(times), 3))
        i = np.searchsorted(sent[:, 0], times, side="right") - 1
        return np.where((i >= 0)[:, None], sent[np.maximum(i, 0), 1:], 0.0)

    def _covered(self, t: float) -> bool:
        """Whether the sticks sent as far back as t are still known."""
        return bool(self.sent) and self.sent[0][0] <= t

    @staticmethod
    def _span(t0: float, t1: float) -> np.ndarray:
        steps = max(2, int(round((t1 - t0) / 0.01)))
        return t0 + (np.arange(steps) + 0.5) * (t1 - t0) / steps

    def _speed_at(self, t: float) -> np.ndarray | None:
        """Velocity at t: the slope of a straight line through the positions
        either side of t. Centred, so a steady acceleration does not shift it."""
        half = SLOPE_WINDOW / 2
        near = [(when - t, x, y, z) for when, x, y, z in self.trail if abs(when - t) <= half + 1e-9]
        if len(near) < 5 or min(n[0] for n in near) > -SLOPE_COVER * half or max(n[0] for n in near) < SLOPE_COVER * half:
            return None  # Too few positions, or not on both sides.
        d = np.array(near)
        dt = d[:, 0] - d[:, 0].mean()
        return (dt @ d[:, 1:]) / float(dt @ dt)

    def learn(self, t: float) -> None:
        """Update every model from a moment of flight just gone: a moment
        back, so its speed can be fitted from positions on both sides."""
        if t - self.learn_at < LEARN_EVERY:
            return
        step = min(1.0, t - self.learn_at)
        self.learn_at = t
        end = t - SLOPE_WINDOW / 2 - 0.01
        start = end - LEARN_SPAN
        if start - SLOPE_WINDOW < self.paused_until + 0.3:
            return  # Not across a flip, nor the moment after one.
        now, before = self._speed_at(end), self._speed_at(start)
        if now is None or before is None or not self._covered(start - max(d for _, d in SIDE_MODELS)):
            return
        times = self._span(start, end)
        for (lag, delay), model in self.side.models.items():
            weights = np.exp(-(end - times) / lag)
            felt = weights @ self._sticks_at(times - delay)[:, :2] / weights.sum()
            a = math.exp(-LEARN_SPAN / lag)
            noise = SPEED_NOISE * math.hypot(1.0, a) / (1 - a)
            likelihood = model.update(end, (now[[0, 2]] - a * before[[0, 2]]) / (1 - a), felt, noise)
            # As a likelihood of the speed itself, so all models are judged alike.
            self.side.learnt((lag, delay), likelihood - 2 * math.log(1 - a), step)
        self.side.choose()
        # And the throttle's curve, over a span its shorter lag suits, once
        # the drone's own takeoff climb has died away.
        rise_start = end - CLIMB_SPAN
        if self.steering_since is None or rise_start < self.steering_since + LEARN_AFTER:
            return
        rose_before = self._speed_at(rise_start)
        if rose_before is None:
            return
        times = self._span(rise_start, end)
        for (lag, delay), climber in self.rise.models.items():
            weights = np.exp(-(end - times) / lag)
            throttles = self._sticks_at(times - delay)[:, 2]
            a = math.exp(-CLIMB_SPAN / lag)
            noise = CLIMB_SPEED_NOISE * math.hypot(1.0, a) / (1 - a)
            likelihood = climber.update(end, (now[1] - a * rose_before[1]) / (1 - a),
                                        ClimbModel.features(throttles, weights), noise)
            self.rise.learnt((lag, delay), likelihood - math.log(1 - a), step)
        self.rise.choose()

    # What it asks for.

    def _predicted(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the drone will be, and how fast it will be going, once a
        stick sent now takes effect: the sticks already on their way still
        act first."""
        pos, vel = self.filter.state(t)
        p, v = pos[[0, 2]].copy(), vel[[0, 2]].copy()
        lag, delay = self.side.lag, self.side.delay
        B, c = self.model.matrix(), self.model.drift
        times = self._span(t - delay, t)
        h = delay / len(times)
        for roll, pitch, _ in self._sticks_at(times):
            v = v + ((B @ np.array((roll, pitch)) - v) / lag + c) * h
            p = p + v * h
        return p, v

    def sideways(self, t: float, home: np.ndarray, moving: np.ndarray | None = None,
                 turning: np.ndarray | None = None) -> tuple[float, float]:
        """Roll and pitch for this tick: the first look, or the hold. The
        spot held may be moving (following Gita), at the given velocity and
        acceleration, along x and z."""
        if not self.filter.ready or t < self.paused_until:
            return 0.0, 0.0
        if self.phase == "waiting":
            self.phase, self.started, self.tries = "identifying", t, 0
            self.steering_since = t
        if self.phase == "identifying":
            return self._identify(t)
        if self.phase == "flying":
            return self._hold(t, home, moving, turning)
        return 0.0, 0.0

    def _identify(self, t: float) -> tuple[float, float]:
        model = self.model
        spent = t - self.started
        sure = self._heading_sd()
        plausible = MIN_GAIN <= model.gain <= 3.0
        if spent >= ID_MIN and plausible and (sure < ID_SURE or (spent >= 2 * ID_PERIOD and sure < ID_GOOD_ENOUGH)):
            self.phase = "flying"
            self.note = "roll stick reversed on this drone, corrected" if model.roll_sign < 0 else ""
            self.status = "Holding its spot" + (f"; {self.note}" if self.note else "")
            self.losing_since = None
            return 0.0, 0.0
        if spent >= 2 * ID_PERIOD:
            self.tries += 1
            if self.tries >= ID_TRIES:
                self.phase = "nohold"
                self.status = "No position hold: its sticks' effect could not be told apart from its drift"
                return 0.0, 0.0
            self.started = t
            spent = 0.0
        self.status = "Learning which way its sticks move it"
        size = ID_STICK * (1.0 + 0.5 * self.tries)
        turn = spent / ID_PERIOD
        angle = 2 * math.pi * (turn if turn < 1 else 2 - turn)
        return size * math.sin(angle), size * math.cos(angle)

    def _heading_sd(self) -> float:
        """How uncertain the heading is: the model's own doubt, and how far
        the other models in the bank disagree with it."""
        return math.hypot(self.model.heading_sd, self.side.heading_spread())

    def _hold(self, t: float, home: np.ndarray, moving: np.ndarray | None = None,
              turning: np.ndarray | None = None) -> tuple[float, float]:
        p, v = self._predicted(t)
        # A moving spot is aimed at where it will be when the stick acts, and
        # its own speed and acceleration are added to the pull. (Without the
        # acceleration, a drone riding on Gita round a curve trailed it by 20 cm.)
        along = np.zeros(2) if moving is None else np.asarray(moving, float)
        bend = np.zeros(2) if turning is None else np.asarray(turning, float)
        delay = self.side.delay
        off = np.asarray(home, float)[[0, 2]] + along * delay + bend * delay ** 2 / 2 - p
        distance = float(np.hypot(*off))
        # Pull back at a speed that grows with the distance, up to a limit,
        # and ask for the acceleration that brings the speed there.
        want = off * (PULL if moving is None else CHASE_PULL)
        speed = float(np.hypot(*want))
        if speed > PULL_SPEED:
            want *= PULL_SPEED / speed
        accel = BRAKE * (want + along - v) + bend
        model = self.model
        self._watch(t, distance, v, off)
        if model.surprised > WRONG:
            # It keeps missing what the drone does: the sticks are not doing
            # what it thinks. Stop pushing on its say-so and look again.
            self._relearn(t, "Learning its sticks again (they were not doing what it thought)")
        # The model's own doubt. (Not the bank's spread, which is for the first
        # look: holding still, all the models predict nothing happening equally
        # well, their scores close up, and the spread rises with nothing wrong.)
        doubt = model.heading_sd
        if self.phase != "flying" or model.gain < MIN_GAIN or doubt > LOST_MODEL:
            if self.phase == "flying":
                # Never just stop holding: look again.
                self.phase, self.started, self.tries = "identifying", t, 0
            self.status = "Learning its sticks again (it had lost track of them)"
            return self._identify(t)
        # Through the model: the speed to head for, less the drift, as sticks.
        sure = min(1.0, max(0.3, (UNSURE - doubt) / (UNSURE - SURE)))
        head_for = v + self.side.lag * (sure * accel - model.drift)
        stick = np.linalg.solve(model.matrix(), head_for)
        size = float(np.hypot(*stick))
        most = HOLD_STICK if moving is None else CHASE_STICK
        if size > most:
            stick *= most / size
        return float(stick[0]), float(stick[1])

    def _watch(self, t: float, distance: float, velocity: np.ndarray, off: np.ndarray) -> None:
        """A hold that keeps flying away from where it is pulled has a wrong
        model: look again. Judged on its own motion, so a moving spot that
        outruns it (Gita driving off) is not taken for one."""
        if distance > LOST_GROUND:
            going = -float(velocity @ off) / distance
            if going > LOST_GROUND_SPEED:
                self.losing_since = self.losing_since or t
            else:
                self.losing_since = None
        else:
            self.losing_since = None
        if self.losing_since is not None and t - self.losing_since > LOST_GROUND_SECONDS:
            self._relearn(t, "Learning its sticks again (it was drifting off)")

    def _relearn(self, t: float, why: str) -> None:
        for model in self.side.models.values():
            model.forget()
        self.phase, self.started, self.tries = "identifying", t, 0
        self.losing_since = None
        self.status = why

    def climb(self, t: float, target: float, rate: float, dt: float) -> float:
        """Throttle for this tick, to fly at target height, rising at rate."""
        if not self.filter.ready or t < self.paused_until:
            return 0.0
        pos, vel = self.filter.state(t)
        y, vy = float(pos[1]), float(vel[1])
        lag, delay = self.rise.lag, self.rise.delay
        climber = self.climber
        times = self._span(t - delay, t)
        h = delay / len(times)
        for climb in climber.climb_of(self._sticks_at(times)[:, 2]):
            vy += (climb - vy) / lag * h
            y += vy * h
        # Where the target will be when a throttle sent now takes effect,
        # against where the drone will be then.
        error = target + rate * delay - y
        if abs(error) < CLIMB_TRIM_ZONE and dt > 0:
            self.trim = max(-CLIMB_TRIM_MAX, min(CLIMB_TRIM_MAX, self.trim + CLIMB_TRIM * error * dt))
        # The target's own speed, and (to make up for the lag) its change.
        # (Aiming the target further ahead than the drone instead asked for
        # 37% too much climb, and it overshot every peak by 17 cm.)
        if dt > 0:
            mix = 1 - math.exp(-dt / TARGET_ACCEL_SMOOTHING)
            change = max(-TARGET_ACCEL_MAX, min(TARGET_ACCEL_MAX, (rate - self.last_rate) / dt))
            self.target_accel += (change - self.target_accel) * mix
        self.last_rate = rate
        want = rate + lag * self.target_accel + CLIMB_PULL * error + self.trim
        want = max(max(-CLIMB_WANT_MAX, 0.95 * climber.bottom), min(CLIMB_WANT_MAX, 0.95 * climber.top, want))
        return climber.throttle_for(want)
