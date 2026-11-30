"""What shape each rigid body's markers make: the Spells page's wands are the straight ones.

Motive labels every marker it fits to a rigid body with that body's Streaming
ID (the high 16 bits of the marker's ID), so each frame says where a body's
markers are. A wand's markers run along a stick; a drone's, a robot's or a
table's spread out. A rigid body never changes shape, so it is judged at the
most markers seen at once (an occluded marker can make a spread look like a
line), by a vote over frames so one mislabelled frame does not flip it.

Measured on the Dance Studio's two wands (2026-11-28): 4 markers over
14-15 cm, every marker within 9 mm of the line through them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_MARKERS = 3  # Two markers always make a line, so say nothing about shape.
MIN_LENGTH = 0.03  # Metres, end marker to end marker.
MAX_LENGTH = 1.5
# How far a marker may sit off the line through them all: this share of the
# length, plus a little for Motive's noise.
SPREAD_SHARE = 0.15
SPREAD_NOISE = 0.004


def body_markers(markers, body_ids) -> dict[int, list[tuple[float, float, float]]]:
    """The labeled markers of each of `body_ids`, by Streaming ID."""
    out: dict[int, list[tuple[float, float, float]]] = {}
    for m in markers:
        owner = (m.id >> 16) & 0xFFFF
        if owner and owner in body_ids:
            out.setdefault(owner, []).append((m.x, m.y, m.z))
    return out


def measure(points) -> tuple[float, float]:
    """(length, spread): the markers' extent along their main line, and the
    farthest any marker sits off that line. Metres."""
    p = np.asarray(points, dtype=float)
    centred = p - p.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    along = centred @ axis
    off = np.linalg.norm(centred - np.outer(along, axis), axis=1)
    return float(along.max() - along.min()), float(off.max())


def plane(points) -> tuple[np.ndarray, np.ndarray]:
    """(centre, normal): the markers' middle, and the direction square to the
    plane they lie in (a hoop's markers, round its ring: the way through it)."""
    p = np.asarray(points, dtype=float)
    centre = p.mean(axis=0)
    normal = np.linalg.svd(p - centre, full_matrices=False)[2][-1]
    return centre, normal / max(1e-12, float(np.linalg.norm(normal)))


def is_line(length: float, spread: float) -> bool:
    return MIN_LENGTH <= length <= MAX_LENGTH and spread <= SPREAD_SHARE * length + SPREAD_NOISE


VOTES = 50  # Frames running (at most) that it takes to change a body's judgement.


@dataclass(slots=True)
class BodyShape:
    markers: int = 0  # The most markers seen at once.
    length: float = 0.0  # Metres, at that many markers (latest).
    spread: float = 0.0
    score: int = 0  # Straight frames minus the others, at that many markers, within +-VOTES.
    centre: np.ndarray | None = None  # The markers' middle, and the normal to their plane (latest; raw frame).
    normal: np.ndarray | None = None

    @property
    def line(self) -> bool | None:
        """Straight, not, or not known (fewer than three markers seen)."""
        if self.markers < MIN_MARKERS:
            return None
        return self.score >= 0

    def add(self, points) -> None:
        n = len(points)
        if n < MIN_MARKERS or n < self.markers:
            return
        if n > self.markers:
            self.markers, self.score = n, 0
        self.length, self.spread = measure(points)
        self.centre, self.normal = plane(points)
        step = 1 if is_line(self.length, self.spread) else -1
        self.score = max(-VOTES, min(VOTES, self.score + step))
