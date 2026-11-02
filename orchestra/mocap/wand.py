"""Find the conductor's wand in Motive's marker cloud.

Motive cannot solve a two-marker wand as a rigid body, so these are anonymous
points: strays can appear, IDs are not stable, and either marker can drop out
for a few frames. This module turns that cloud into a stable (tip, butt) pair.

Which marker is the tip cannot be seen from the data, because a wand's roll and
end-swap are unobservable with two identical markers. So the higher marker is
taken as the tip on first acquisition, continuity keeps it there, and the
dashboard has a Swap Ends control for when that guess is wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from statistics import median
from typing import Iterable

import numpy as np

from .natnet import Marker

# A wand's two markers can sit as close as a few centimetres; keep the floor low
# so a small wand is accepted without having to set its length by hand.
MIN_SPACING = 0.03
MAX_SPACING = 1.5
# Between frames even a fast flick stays well under this, so a bigger jump means
# the track latched onto a different point.
MAX_FRAME_JUMP = 0.45
# How long a track may coast on one marker, or on none, before it is declared lost.
HOLD_SECONDS = 0.25


@dataclass(slots=True)
class WandPose:
    t: float
    tip: np.ndarray
    butt: np.ndarray
    # 2 = both markers seen, 1 = one seen and the other inferred, 0 = coasting.
    visible: int

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.tip - self.butt))


def to_room(marker: Marker, up_axis: str) -> np.ndarray:
    """Convert a Motive position to the Y-up room frame used everywhere else."""
    if up_axis == "z":
        return np.array((marker.x, marker.z, -marker.y))
    return np.array((marker.x, marker.y, marker.z))


@dataclass
class WandTracker:
    up_axis: str = "y"
    # Spacing between the markers in metres. None means "learn it from the
    # frames where exactly two markers are visible".
    length: float | None = None
    tolerance: float = 0.05
    last: WandPose | None = None
    _samples: list[float] = field(default_factory=list)
    _last_seen: float = 0.0

    def swap_ends(self) -> None:
        if self.last:
            self.last.tip, self.last.butt = self.last.butt, self.last.tip

    def reset(self) -> None:
        self.last = None
        self._samples.clear()

    def calibrate_length(self, positions: Iterable[np.ndarray]) -> float | None:
        points = list(positions)
        if len(points) != 2:
            return None
        self.length = float(np.linalg.norm(points[0] - points[1]))
        return self.length

    def _spacing_ok(self, spacing: float) -> bool:
        if self.length is None:
            return MIN_SPACING <= spacing <= MAX_SPACING
        return abs(spacing - self.length) <= self.tolerance

    def _learn_spacing(self, spacing: float) -> None:
        if self.length is not None:
            return
        self._samples.append(spacing)
        # A median of recent frames shrugs off the odd mis-triangulated marker.
        del self._samples[:-120]

    def expected_spacing(self) -> float | None:
        if self.length is not None:
            return self.length
        return median(self._samples) if len(self._samples) >= 10 else None

    def _candidate_pairs(self, points: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        expected = self.expected_spacing()
        pairs = []
        for a, b in combinations(points, 2):
            spacing = float(np.linalg.norm(a - b))
            if not self._spacing_ok(spacing):
                continue
            if expected is not None and abs(spacing - expected) > self.tolerance:
                continue
            pairs.append((a, b))
        return pairs

    def _acquire(self, t: float, points: list[np.ndarray]) -> WandPose | None:
        pairs = self._candidate_pairs(points)
        if not pairs:
            return None
        expected = self.expected_spacing()
        if expected is None:
            a, b = pairs[0] if len(pairs) == 1 else (None, None)
            if a is None:
                return None  # Several plausible pairs and no length to choose by.
        else:
            a, b = min(pairs, key=lambda p: abs(float(np.linalg.norm(p[0] - p[1])) - expected))
        tip, butt = (a, b) if a[1] >= b[1] else (b, a)
        return WandPose(t, tip, butt, 2)

    def _follow(self, t: float, points: list[np.ndarray]) -> WandPose | None:
        previous = self.last
        assert previous is not None

        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for a, b in self._candidate_pairs(points):
            for tip, butt in ((a, b), (b, a)):
                tip_move = float(np.linalg.norm(tip - previous.tip))
                butt_move = float(np.linalg.norm(butt - previous.butt))
                if tip_move > MAX_FRAME_JUMP or butt_move > MAX_FRAME_JUMP:
                    continue
                cost = tip_move + butt_move
                if best is None or cost < best[0]:
                    best = (cost, tip, butt)
        if best:
            return WandPose(t, best[1], best[2], 2)

        # One marker occluded: move the wand with the visible end.
        single: tuple[float, np.ndarray, bool] | None = None
        for point in points:
            for is_tip, reference in ((True, previous.tip), (False, previous.butt)):
                distance = float(np.linalg.norm(point - reference))
                if distance <= MAX_FRAME_JUMP and (single is None or distance < single[0]):
                    single = (distance, point, is_tip)
        if single:
            _, point, is_tip = single
            if is_tip:
                return WandPose(t, point, previous.butt + (point - previous.tip), 1)
            return WandPose(t, previous.tip + (point - previous.butt), point, 1)
        return None

    def update(self, t: float, markers: Iterable[Marker]) -> WandPose | None:
        """Consume one frame. Returns the pose, or None once the wand is lost."""
        points = [to_room(m, self.up_axis) for m in markers]
        if len(points) == 2:
            self._learn_spacing(float(np.linalg.norm(points[0] - points[1])))

        pose = None
        if self.last is not None and t - self._last_seen <= HOLD_SECONDS:
            pose = self._follow(t, points)
            if pose is None:
                self.last.visible = 0
                return self.last
        else:
            self.last = None

        if pose is None:
            pose = self._acquire(t, points)
        if pose is None:
            return None
        self.last = pose
        self._last_seen = t
        return pose
