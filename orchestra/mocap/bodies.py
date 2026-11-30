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

import math
from dataclasses import dataclass, field

import numpy as np

MIN_MARKERS = 3  # Two markers always make a line, so say nothing about shape.
MIN_LENGTH = 0.03  # Metres, end marker to end marker.
MAX_LENGTH = 1.5
# How far a marker may sit off the line through them all: this share of the
# length, plus a little for Motive's noise.
SPREAD_SHARE = 0.15
SPREAD_NOISE = 0.004


def body_markers(markers, body_ids) -> dict[int, list[tuple[int, tuple[float, float, float]]]]:
    """The labeled markers of each of `body_ids`, by Streaming ID: each
    marker's number within its body, and where it is."""
    out: dict[int, list[tuple[int, tuple[float, float, float]]]] = {}
    for m in markers:
        owner = (m.id >> 16) & 0xFFFF
        if owner and owner in body_ids:
            out.setdefault(owner, []).append((m.id & 0xFFFF, (m.x, m.y, m.z)))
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


def circle(points) -> tuple[np.ndarray, np.ndarray, float]:
    """(centre, normal, radius): the circle through markers round a ring, in
    the plane they lie in (exact for three; least squares for more). Not
    their middle: three of a ring's four markers have their middle well off
    its centre (17-18 cm, on hoop 58, 2026-11-29)."""
    p = np.asarray(points, dtype=float)
    middle = p.mean(axis=0)
    a, b, normal = np.linalg.svd(p - middle, full_matrices=False)[2]
    uv = np.stack(((p - middle) @ a, (p - middle) @ b), axis=1)
    fit = np.linalg.lstsq(np.c_[2 * uv, np.ones(len(uv))], (uv ** 2).sum(axis=1), rcond=None)[0]
    u, v = fit[0], fit[1]
    radius = math.sqrt(max(0.0, fit[2] + u * u + v * v))
    return middle + u * a + v * b, normal / max(1e-12, float(np.linalg.norm(normal))), radius


class Ring:
    """A hoop: the circle its markers lie on, learnt whenever all of them are
    seen, as where each marker sits round it. Any three of them then place
    the ring (Motive saw only three of hoop 58's four in 94% of frames)."""

    def __init__(self) -> None:
        self.local: dict[int, np.ndarray] = {}  # Each marker, in the ring's own frame (centre 0, normal +z).
        self.radius: float | None = None
        self.learnt = 0  # How many times it has been learnt (so a caller knows to save it).

    def to_json(self) -> dict:
        return {"radius": self.radius, "markers": {str(i): [round(float(v), 5) for v in q] for i, q in self.local.items()}}

    def load(self, saved: dict) -> None:
        """A ring learnt in an earlier session (the markers stay put on the hoop)."""
        self.local = {int(i): np.asarray(q, float) for i, q in saved.get("markers", {}).items()}
        self.radius = saved.get("radius")

    def place(self, ids, points) -> tuple[np.ndarray, np.ndarray] | None:
        """(centre, normal) of the ring now, from its markers seen; or None."""
        p = np.asarray(points, dtype=float)
        if len(p) < MIN_MARKERS:
            return None
        known = [k for k, i in enumerate(ids) if i in self.local]
        if len(ids) >= max(len(self.local), MIN_MARKERS) and len(set(ids)) == len(ids) and (
                len(ids) > len(self.local) or len(known) == len(ids)):
            centre, normal, self.radius = circle(p)  # All of it in view: learn it (again).
            a = np.cross(normal, (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0))
            a /= np.linalg.norm(a)
            basis = np.stack((a, np.cross(normal, a), normal))
            self.local = {i: basis @ (q - centre) for i, q in zip(ids, p)}
            self.learnt += 1
            return centre, normal
        if len(known) >= MIN_MARKERS:
            # Fit the learnt ring to the markers seen (a rigid turn and shift).
            src = np.array([self.local[ids[k]] for k in known])
            dst = p[known]
            sm, dm = src.mean(axis=0), dst.mean(axis=0)
            u, _, vt = np.linalg.svd((src - sm).T @ (dst - dm))
            turn = vt.T @ np.diag((1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T))))) @ u.T
            return dm - turn @ sm, turn @ np.array((0.0, 0.0, 1.0))
        centre, normal, _ = circle(p)  # Not learnt yet: these markers' own circle.
        return centre, normal


def is_line(length: float, spread: float) -> bool:
    return MIN_LENGTH <= length <= MAX_LENGTH and spread <= SPREAD_SHARE * length + SPREAD_NOISE


VOTES = 50  # Frames running (at most) that it takes to change a body's judgement.


@dataclass(slots=True)
class BodyShape:
    markers: int = 0  # The most markers seen at once.
    length: float = 0.0  # Metres, at that many markers (latest).
    spread: float = 0.0
    score: int = 0  # Straight frames minus the others, at that many markers, within +-VOTES.
    # A hoop's centre, and the normal to its plane (latest; raw frame): from
    # the ring its markers lie on, whichever three or more are in view.
    centre: np.ndarray | None = None
    normal: np.ndarray | None = None
    ring: Ring = field(default_factory=Ring)

    @property
    def line(self) -> bool | None:
        """Straight, not, or not known (fewer than three markers seen)."""
        if self.markers < MIN_MARKERS:
            return None
        return self.score >= 0

    def add(self, points, ids=None) -> None:
        n = len(points)
        if n >= MIN_MARKERS:
            # Every frame (not only those with all its markers): Gita turns the hoop.
            placed = self.ring.place(list(range(n)) if ids is None else list(ids), points)
            if placed is not None:
                self.centre, self.normal = placed
        if n < MIN_MARKERS or n < self.markers:
            return
        if n > self.markers:
            self.markers, self.score = n, 0
        self.length, self.spread = measure(points)
        step = 1 if is_line(self.length, self.spread) else -1
        self.score = max(-VOTES, min(VOTES, self.score + step))
