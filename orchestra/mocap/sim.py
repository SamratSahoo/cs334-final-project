"""A stand-in for Motive, so the whole pipeline runs without the capture room.

It traces a real 4/4 conducting pattern (down, left, right, up) through the same
marker pipeline that live data uses, and swells through phrases so tempo,
dynamics and balance all change. Moving the pointer on the dashboard's stage
takes over the wand by hand.
"""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Callable

from .natnet import Marker, MocapFrame

RATE_HZ = 120.0
WAND_LENGTH = 0.32

# (lateral, height) of each beat's ictus, then where the rebound rises to.
# Lateral is from the conductor's own view: positive is to their right.
_PATTERN = (
    ((0.00, -0.26), (0.05, 0.10)),  # 1: straight down.
    ((-0.20, -0.20), (-0.24, -0.02)),  # 2: to the left.
    ((0.26, -0.20), (0.30, -0.02)),  # 3: across to the right.
    ((0.04, -0.14), (0.00, 0.22)),  # 4: up, the preparation for 1.
)


def _lerp(a: tuple[float, float], b: tuple[float, float], u: float) -> tuple[float, float]:
    return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u


def _smooth(u: float) -> float:
    return u * u * (3.0 - 2.0 * u)


def pattern_position(beat_phase: float) -> tuple[float, float]:
    """Wand tip (lateral, height) at a position in the bar, 0 <= phase < 4."""
    index = int(beat_phase) % 4
    u = beat_phase - int(beat_phase)
    ictus, rebound = _PATTERN[index]
    next_ictus = _PATTERN[(index + 1) % 4][0]
    # Quick rebound, then a fall that accelerates into the next ictus.
    if u < 0.4:
        return _lerp(ictus, rebound, _smooth(u / 0.4))
    fall = (u - 0.4) / 0.6
    return _lerp(rebound, next_ictus, fall * fall)


class SimulatedConductor:
    def __init__(self, on_frame: Callable[[MocapFrame], None], seed: int | None = None) -> None:
        self.on_frame = on_frame
        self.rng = random.Random(seed)
        self.bpm = 96.0
        self.playing = True
        self._phase = 0.0
        self._frame = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pointer: tuple[float, float] | None = None
        self._pointer_time = 0.0

    def set_pointer(self, lateral: float, height: float) -> None:
        self._pointer = (lateral, height)
        self._pointer_time = time.monotonic()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="sim-mocap", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None

    def markers_at(self, t: float, dt: float) -> list[Marker]:
        """One frame of markers. Separate from the loop so tests can drive it."""
        # Slow phrases: the gesture swells and sweeps between the two sections.
        swell = 0.55 + 0.45 * math.sin(t * 2 * math.pi / 24.0)
        sweep = 0.34 * math.sin(t * 2 * math.pi / 37.0)
        lift = 0.10 * math.sin(t * 2 * math.pi / 53.0)

        pointer_fresh = self._pointer and time.monotonic() - self._pointer_time < 0.4
        if pointer_fresh:
            assert self._pointer is not None
            lateral, height = self._pointer
        elif self.playing:
            self._phase = (self._phase + dt * self.bpm / 60.0) % 4.0
            lateral, height = pattern_position(self._phase)
            lateral = lateral * (0.5 + swell) + sweep
            height = height * (0.5 + swell) + lift
        else:
            lateral, height = 0.0, 0.0

        # Facing +z with Y up, the conductor's right is room -x.
        lateral = -lateral
        tip = (lateral, 1.3 + height, 0.5)
        # The hand stays nearer the body and moves less, so the wand has a
        # realistic changing tilt rather than sliding rigidly.
        butt = (lateral * 0.55, 1.3 + height * 0.55 - 0.10, 0.5 - WAND_LENGTH * 0.92)
        length = math.dist(tip, butt)
        scale = WAND_LENGTH / length
        butt = tuple(t_ + (b - t_) * scale for t_, b in zip(tip, butt))

        noise = lambda: self.rng.gauss(0.0, 0.0004)  # noqa: E731 - sub-mm, like a good solve.
        return [
            Marker(1, tip[0] + noise(), tip[1] + noise(), tip[2] + noise()),
            Marker(2, butt[0] + noise(), butt[1] + noise(), butt[2] + noise()),
        ]

    def _run(self) -> None:
        period = 1.0 / RATE_HZ
        deadline = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            self._frame += 1
            frame = MocapFrame(self._frame, self.markers_at(now, period), received_at=now)
            self.on_frame(frame)
            deadline += period
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                deadline = time.monotonic()
