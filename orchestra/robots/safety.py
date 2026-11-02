"""Everything that stands between a command and Gita's wheels.

All drive commands, from any source, pass through DriveGate. It fails toward
stopped: if nothing fresh has arrived, the output decays to zero. That covers
every way a controller can vanish, such as a closed tab, a crashed page or a
lost wand, without each one needing its own handling.

This is a software stop. It depends on this laptop, the network and the robot's
software all working, so it does not replace staying within reach of the robot's
physical controls.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(slots=True)
class DriveLimits:
    max_linear: float = 0.5  # m/s. Well below Gita's top speed, for indoor use.
    max_angular: float = 1.0  # rad/s.
    # A spin flourish turns in place (no translation), so it is allowed to be
    # brisker than ordinary turning while driving.
    max_spin_angular: float = 2.5  # rad/s.
    linear_accel: float = 0.8  # m/s².
    angular_accel: float = 2.5  # rad/s².
    # A stop should be sharper than a start.
    linear_decel: float = 2.0
    angular_decel: float = 5.0
    command_timeout: float = 0.3  # Seconds a command stays valid.


def _approach(current: float, target: float, rise: float, fall: float, dt: float) -> float:
    slowing = abs(target) < abs(current) or current * target < 0
    step = (fall if slowing else rise) * dt
    if target > current:
        return min(target, current + step)
    return max(target, current - step)


class DriveGate:
    def __init__(self, limits: DriveLimits | None = None) -> None:
        self.limits = limits or DriveLimits()
        self.stopped = False  # Latched by the emergency stop.
        self._target = (0.0, 0.0)
        self._spin = False
        self._stamp = -math.inf
        self.output = (0.0, 0.0)
        self.stale = True

    def command(self, linear: float, angular: float, now: float | None = None, spin: bool = False) -> None:
        if not (math.isfinite(linear) and math.isfinite(angular)):
            # NaN slips through comparisons, so it would pass every clamp below.
            linear = angular = 0.0
        self._target = (linear, angular)
        # A spin command may turn faster, but never translates faster.
        self._spin = spin
        self._stamp = time.monotonic() if now is None else now

    def emergency_stop(self) -> None:
        self.stopped = True
        self._target = (0.0, 0.0)
        self.output = (0.0, 0.0)

    def release(self) -> None:
        """Clear the latch. The robot stays still until a new command arrives."""
        self.stopped = False
        self._target = (0.0, 0.0)
        self._stamp = -math.inf

    def step(self, dt: float, now: float | None = None) -> tuple[float, float]:
        now = time.monotonic() if now is None else now
        limits = self.limits
        self.stale = now - self._stamp > limits.command_timeout

        if self.stopped:
            self.output = (0.0, 0.0)
            return self.output

        linear, angular = (0.0, 0.0) if self.stale else self._target
        angular_limit = limits.max_spin_angular if self._spin else limits.max_angular
        linear = max(-limits.max_linear, min(limits.max_linear, linear))
        angular = max(-angular_limit, min(angular_limit, angular))
        self.output = (
            _approach(self.output[0], linear, limits.linear_accel, limits.linear_decel, dt),
            _approach(self.output[1], angular, limits.angular_accel, limits.angular_decel, dt),
        )
        return self.output

    @property
    def moving(self) -> bool:
        return abs(self.output[0]) > 1e-3 or abs(self.output[1]) > 1e-3
