"""Who is where: the drones, Gita and the wand, picked out of the marker cloud.

None of them are Motive rigid bodies, so they arrive as anonymous markers among
the room's clutter. A capture, taken while the drones sit on the floor and the
conductor waves the wand, sorts the cloud once:

    wand        the one pair of markers that moves while keeping its spacing
    drones      tight clusters of 3-6 markers lying on the floor
    Gita        a looser cluster between knee and table height
    background  everything else that stayed still, such as tables

After that each robot is followed frame to frame by gating markers around where
it was, and the wand tracker is handed only the markers that belong to nothing
else, so table clutter can no longer pass for the wand.

Positions are in the Y-up room frame the rest of the dashboard uses.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .natnet import Marker
from .wand import to_room

CAPTURE_SECONDS = 2.0
WAND_MIN_TRAVEL = 0.08  # A wand marker must move this far during the capture.
STILL = 0.05  # Anything that moved less than this counts as standing still.

DRONE_LINK = 0.06  # Markers this close belong to the same drone.
DRONE_MAX_HEIGHT = 0.2
DRONE_MAX_EXTENT = 0.12
GITA_LINK = 0.25
GITA_HEIGHT = (0.2, 0.85)
GITA_MAX_EXTENT = 0.5
# A pair is what the wand is. In the Dance Studio's recording it was held
# still at 0.67 m, inside Gita's height band, and a capture took it for Gita,
# which then claimed its markers so the wand was never tracked. The Kitchen's
# Gita showed 5.
GITA_MIN_MARKERS = 3

DRONE_GATE = 0.12  # How far a drone's markers may be from where it was expected.
GITA_GATE = 0.3
BACKGROUND_RADIUS = 0.02
WAND_ISOLATION = 0.3  # A resting wand's two markers have nothing else this close.
# But a lone pair on the floor is more likely a drone with a marker hidden: one
# such pair, 4.2 cm apart, was taken for the wand, and the wand tracker
# followed it instead of the real wand. So a resting wand must be off the
# floor, and as long as the wand is known to be (within this).
RESTING_WAND_MIN_HEIGHT = DRONE_MAX_HEIGHT
RESTING_WAND_TOLERANCE = 0.015
LOST_SECONDS = 0.3

# Following a robot. Each is tracked as the shape its markers made at capture,
# fitted to whichever of them are visible, so a marker dropping out does not
# shift it and a stray reflection that fits no part of the shape is ignored.
MATCH_RADIUS = {"drone": 0.03, "gita": 0.06}  # Half the closest marker spacing, roughly.
# A robot not seen for a while is searched for again, over a growing area.
REACQUIRE_SPEED = 0.6  # m/s the search area grows by...
REACQUIRE_MAX = 2.0  # ...up to this radius.
AUTO_CAPTURE_EVERY = 3.0  # Seconds between automatic attempts until one succeeds.
DRONE_GROW_RADIUS = 0.07  # A new marker this close to a drone's centre may be one of its own...
GROW_FRAMES = 30  # ...once it has been seen there this many frames.


@dataclass
class Track:
    name: str
    kind: str  # "drone" or "gita"
    pos: np.ndarray
    gate: float
    floor: float = 0.0  # Height when captured, for spotting a takeoff.
    top: float = 0.0  # Highest marker, for Gita's keep-out height.
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    seen: float = -math.inf
    markers: int = 0
    # The markers' layout around the centre, as captured, at yaw 0.
    template: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    yaw: float = 0.0  # Turn about the vertical since the capture, radians.
    candidates: list = field(default_factory=list)  # Markers seen on it but not yet learnt.
    top_offset: float = 0.0  # Height of the top marker above the centre.

    def tracked(self, now: float) -> bool:
        return now - self.seen <= LOST_SECONDS

    def snapshot(self, now: float) -> dict:
        return {
            "name": self.name,
            "pos": [float(v) for v in self.pos],
            "yaw": float(self.yaw),
            "tracked": self.tracked(now),
            "lostFor": None if self.tracked(now) else (None if not math.isfinite(self.seen) else float(now - self.seen)),
            "markers": self.markers,
            "of": int(len(self.template)),
        }

    def placed(self, pos: np.ndarray | None = None, yaw: float | None = None) -> np.ndarray:
        """Where each template marker would be at a pose."""
        pos = self.pos if pos is None else pos
        yaw = self.yaw if yaw is None else yaw
        c, s = math.cos(yaw), math.sin(yaw)
        t = self.template
        # Turning about Y, the vertical: x' = c x + s z, z' = -s x + c z.
        return np.stack((c * t[:, 0] + s * t[:, 2], t[:, 1], -s * t[:, 0] + c * t[:, 2]), axis=1) + pos


def _fit(template: np.ndarray, observed: np.ndarray, yaw: float) -> tuple[np.ndarray, float]:
    """Best pose (centre, yaw) putting template points on the observed ones.

    Two or more matches give both turn and position (a 2D Kabsch fit in the
    horizontal plane); one gives position only, keeping the last turn.
    """
    if len(observed) >= 2:
        tc, oc = template.mean(axis=0), observed.mean(axis=0)
        a = template - tc
        b = observed - oc
        # Rotation about Y that best maps a onto b in x-z.
        sxx = float(np.sum(a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]))
        sxz = float(np.sum(a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]))
        spread = float(np.sum(a[:, 0] ** 2 + a[:, 2] ** 2))
        if spread > 1e-6:
            yaw = math.atan2(sxz, sxx)
        c, s = math.cos(yaw), math.sin(yaw)
        turned = np.array((c * tc[0] + s * tc[2], tc[1], -s * tc[0] + c * tc[2]))
        return oc - turned, yaw
    c, s = math.cos(yaw), math.sin(yaw)
    t = template[0]
    turned = np.array((c * t[0] + s * t[2], t[1], -s * t[0] + c * t[2]))
    return observed[0] - turned, yaw


def _clusters(points: list[np.ndarray], link: float) -> list[list[int]]:
    """Single-linkage groups: points chained together by gaps under ``link``."""
    groups: list[list[int]] = []
    unvisited = set(range(len(points)))
    while unvisited:
        stack = [unvisited.pop()]
        group = []
        while stack:
            i = stack.pop()
            group.append(i)
            near = [j for j in unvisited if np.linalg.norm(points[i] - points[j]) <= link]
            for j in near:
                unvisited.discard(j)
            stack.extend(near)
        groups.append(group)
    return groups


def _extent(points: list[np.ndarray]) -> float:
    if len(points) < 2:
        return 0.0
    return max(float(np.linalg.norm(a - b)) for a, b in combinations(points, 2))


class SceneTracker:
    def __init__(self, up_axis: str = "y") -> None:
        self.up_axis = up_axis
        self.drones: list[Track] = []
        self.gita: Track | None = None
        self.wand_length: float | None = None
        self.background: np.ndarray = np.zeros((0, 3))
        self.captured = False
        self.message = ""
        self._recent: deque[tuple[float, list[Marker]]] = deque()
        self._now = -math.inf
        self._auto_tried = -math.inf
        self.version = 0  # Bumped by every capture, so others can notice a new scene.
        self.expected_drones: int | None = None  # How many drones are connected, if known.
        self.expected_wand_length: float | None = None  # The wand's spacing, if known.
        # Which way Gita's front points, relative to its markers' turn. The
        # markers say how far it has turned, not where its front is, so this is
        # learnt the first time it drives forward (or set by hand).
        self.gita_front: float | None = None
        self._front_votes: list[float] = []

    # Capture.

    def capture(self, labeled_is_background: bool | None = None) -> dict:
        """Sort the last couple of seconds of markers into robots and clutter.

        Markers Motive has labeled are usually the room's own (calibration
        points, fixtures), so they are first taken as background. But Motive
        labels robots too once they have rigid bodies or a labeling pass: one
        session arrived with every marker labeled, and that rule threw away all
        three drones, which then flew unsteered. So when that first look finds
        fewer robots than expected, the labeled markers are looked at as well,
        and whichever finds more robots is kept.
        """
        if labeled_is_background is not None:
            return self._capture(labeled_is_background)
        strict = self._capture(True)
        found = len(self.drones) + (self.gita is not None)
        if len(self.drones) >= max(1, self.expected_drones or 0) and self.gita is not None:
            return strict
        lenient = self._capture(False)
        if len(self.drones) + (self.gita is not None) > found:
            self.message += " (using markers Motive has labeled)"
            return self.summary()
        return self._capture(True)

    def _capture(self, labeled_is_background: bool) -> dict:
        frames = list(self._recent)
        if len(frames) < 20:
            self.message = "Not enough mocap frames yet. Is the stream running?"
            return self.summary()
        # Unlabeled IDs stay put from frame to frame, which lets motion be read
        # per marker. Markers seen in under half the frames are too flaky to use.
        history: dict[int, list[np.ndarray]] = {}
        labeled: set[int] = set()
        for _, markers in frames:
            for m in markers:
                history.setdefault(m.id, []).append(to_room(m, self.up_axis))
                if m.labeled:
                    labeled.add(m.id)
        steady = {k: np.array(v) for k, v in history.items() if len(v) >= len(frames) / 2}
        travel = {k: float(np.ptp(v, axis=0).max()) for k, v in steady.items()}
        mean = {k: v.mean(axis=0) for k, v in steady.items()}

        # The wand: two moving markers whose spacing stays fixed.
        movers = [k for k, d in travel.items()
                  if d >= WAND_MIN_TRAVEL and not (labeled_is_background and k in labeled)]
        best = None
        for a, b in combinations(movers, 2):
            n = min(len(history[a]), len(history[b]))
            spacing = np.linalg.norm(np.array(history[a][-n:]) - np.array(history[b][-n:]), axis=1)
            if 0.03 <= spacing.mean() <= 0.5 and spacing.std() < 0.01:
                score = spacing.std()
                if best is None or score < best[0]:
                    best = (score, float(spacing.mean()))
        self.wand_length = best[1] if best else None

        still = [k for k, d in travel.items() if d < STILL]
        robot_candidates = [k for k in still if not (labeled_is_background and k in labeled)]
        points = [mean[k] for k in robot_candidates]

        drones: list[Track] = []
        used: set[int] = set()
        floor = []
        for group in _clusters(points, DRONE_LINK):
            members = [points[i] for i in group]
            centre = np.mean(members, axis=0)
            if len(members) <= 6 and centre[1] < DRONE_MAX_HEIGHT and _extent(members) < DRONE_MAX_EXTENT:
                floor.append((len(members), group, members, centre))
        # Clusters of three or more on the floor are drones. Markers drop out
        # of view, though (in one session two of three drones showed only one
        # or two), so when fewer drones are found than are connected, the
        # clearest smaller clusters make up the number.
        floor.sort(key=lambda f: -f[0])
        wanted = max(sum(1 for f in floor if f[0] >= 3), self.expected_drones or 0)
        for count, group, members, centre in floor[:wanted]:
            drones.append(Track(f"drone{len(drones)}", "drone", centre, DRONE_GATE, floor=float(centre[1]),
                                template=np.array(members) - centre))
            used.update(group)

        rest = [i for i in range(len(points)) if i not in used]
        gitas = []
        for group in _clusters([points[i] for i in rest], GITA_LINK):
            members = [points[rest[i]] for i in group]
            centre = np.mean(members, axis=0)
            low, high = GITA_HEIGHT
            if (GITA_MIN_MARKERS <= len(members) <= 8 and low <= centre[1] <= high
                    and _extent(members) < GITA_MAX_EXTENT):
                gitas.append((group, members, centre))
        # Several candidates means something else looks like Gita; take the one
        # with the most markers and say so.
        gitas.sort(key=lambda g: -len(g[1]))
        self.gita = None
        if gitas:
            group, members, centre = gitas[0]
            self.gita = Track("gita", "gita", centre, GITA_GATE, floor=0.0,
                              top=float(max(p[1] for p in members)),
                              template=np.array(members) - centre,
                              top_offset=float(max(p[1] for p in members) - centre[1]))
            used.update(rest[i] for i in group)

        # Drones listed left to right along x, so the order is predictable.
        drones.sort(key=lambda t: float(t.pos[0]))
        for i, track in enumerate(drones):
            track.name = f"drone{i}"
            track.seen = self._now
        if self.gita:
            self.gita.seen = self._now
        self.drones = drones
        background_points = [points[i] for i in range(len(points)) if i not in used]
        # A wand lying still during the capture would otherwise be filed as
        # clutter and never tracked. It looks like an isolated pair, two markers
        # with nothing else near them, which clutter never does, so keep such a
        # pair out of the background and take its spacing as the wand's.
        resting = None
        if self.wand_length is None:
            for i, a in enumerate(background_points):
                near = [j for j, b in enumerate(background_points)
                        if j != i and np.linalg.norm(a - b) <= WAND_ISOLATION]
                if len(near) == 1:
                    j = near[0]
                    partner = [k for k, c in enumerate(background_points)
                               if k != j and np.linalg.norm(background_points[j] - c) <= WAND_ISOLATION]
                    spacing = float(np.linalg.norm(a - background_points[j]))
                    known = self.expected_wand_length
                    if (partner == [i] and 0.03 <= spacing <= 0.3
                            and min(a[1], background_points[j][1]) >= RESTING_WAND_MIN_HEIGHT
                            and (known is None or abs(spacing - known) <= RESTING_WAND_TOLERANCE)):
                        resting = (i, j, spacing)
                        break
        if resting:
            i, j, spacing = resting
            self.wand_length = spacing
            background_points = [p for k, p in enumerate(background_points) if k not in (i, j)]
        background = background_points + ([mean[k] for k in still if k in labeled] if labeled_is_background else [])
        self.background = np.array(background) if background else np.zeros((0, 3))
        self.captured = True
        self.version += 1

        problems = []
        if self.wand_length is None:
            problems.append("no wand found: wave it while capturing")
        elif resting:
            problems.append("wand found lying still; wave it to confirm it tracks")
        if not drones:
            problems.append("no drones found on the floor")
        if self.gita is None:
            problems.append("Gita not found")
        if len(gitas) > 1:
            problems.append(f"{len(gitas)} Gita-like objects; took the one with most markers")
        found = f"Found {len(drones)} drone(s), {'Gita' if self.gita else 'no Gita'}" + (
            f", wand {self.wand_length * 100:.1f} cm" if self.wand_length else ""
        )
        self.message = found + (" — " + "; ".join(problems) if problems else "")
        return self.summary()

    # Every frame.

    def update(self, t: float, markers: list[Marker]) -> None:
        self._now = t
        self._recent.append((t, markers))
        while self._recent and t - self._recent[0][0] > CAPTURE_SECONDS:
            self._recent.popleft()
        if not self.captured:
            self._auto_capture(t)
            return
        tracks = self.drones + ([self.gita] if self.gita else [])
        if not tracks:
            return
        points = np.array([to_room(m, self.up_axis) for m in markers]) if markers else np.zeros((0, 3))
        free = np.ones(len(points), dtype=bool)
        # Robots seen last frame claim their markers first; the lost ones then
        # search what is left, so a lost robot never steals a tracked one's.
        for track in sorted(tracks, key=lambda tr: not tr.tracked(t)):
            if track.tracked(t):
                self._follow(track, t, points, free)
            else:
                self._reacquire(track, t, points, free)
        # Gita's height for the keep-out moves with it.
        if self.gita is not None:
            self.gita.top = float(self.gita.pos[1] + self.gita.top_offset)

    def _follow(self, track: Track, t: float, points: np.ndarray, free: np.ndarray) -> None:
        dt = min(0.1, max(0.0, t - track.seen))
        predicted = track.pos + track.vel * dt
        expected = track.placed(predicted)
        radius = MATCH_RADIUS[track.kind]
        # Greedy one-to-one matching of visible markers to template markers,
        # closest pairs first. A marker more than the radius from where any
        # part of the shape should be is a stray, and is left alone.
        pairs = []
        candidates = np.flatnonzero(free)
        if len(candidates):
            d = np.linalg.norm(points[candidates][:, None, :] - expected[None, :, :], axis=2)
            for flat in np.argsort(d, axis=None):
                i, k = np.unravel_index(flat, d.shape)
                if d[i, k] > radius:
                    break
                if any(pi == i or pk == k for pi, pk in pairs):
                    continue
                pairs.append((int(i), int(k)))
        track.markers = len(pairs)
        if not pairs:
            return  # Coast; it is declared lost after LOST_SECONDS.
        observed = points[[candidates[i] for i, _ in pairs]]
        pos, yaw = _fit(track.template[[k for _, k in pairs]], observed, track.yaw)
        for i, _ in pairs:
            free[candidates[i]] = False
        self._move(track, t, pos, yaw)
        if track.kind == "drone":
            self._grow(track, points, free)

    def _grow(self, track: Track, points: np.ndarray, free: np.ndarray) -> None:
        """Learn a drone's markers that were out of view at capture.

        A marker that keeps showing up at the same place on the drone, and
        matches none of its known ones, joins its layout, so a drone found on
        one or two markers is soon followed on all of them.
        """
        if len(track.template) >= 6:
            return
        c, s = math.cos(track.yaw), math.sin(track.yaw)
        for i in np.flatnonzero(free):
            offset = points[i] - track.pos
            if float(np.linalg.norm(offset)) > DRONE_GROW_RADIUS:
                continue
            # Into the drone's own frame (undo its turn about Y).
            local = np.array((c * offset[0] - s * offset[2], offset[1], s * offset[0] + c * offset[2]))
            for k, (seen_at, count) in enumerate(track.candidates):
                if float(np.linalg.norm(seen_at - local)) < 0.012:
                    track.candidates[k] = ((seen_at * count + local) / (count + 1), count + 1)
                    if count + 1 >= GROW_FRAMES:
                        track.template = np.vstack((track.template, track.candidates[k][0]))
                        track.candidates.pop(k)
                    break
            else:
                track.candidates.append((local, 1))
            free[i] = False
        del track.candidates[12:]

    def _reacquire(self, track: Track, t: float, points: np.ndarray, free: np.ndarray) -> None:
        """Look for a lost robot near where it was last, over a growing area."""
        track.markers = 0
        lost_for = t - track.seen if math.isfinite(track.seen) else REACQUIRE_MAX / REACQUIRE_SPEED
        reach = min(REACQUIRE_MAX, 0.15 + REACQUIRE_SPEED * lost_for)
        candidates = [i for i in np.flatnonzero(free) if np.linalg.norm(points[i] - track.pos) <= reach]
        if not candidates:
            return
        link = DRONE_LINK if track.kind == "drone" else GITA_LINK
        best = None
        for group in _clusters([points[i] for i in candidates], link):
            members = points[[candidates[i] for i in group]]
            centre = members.mean(axis=0)
            # It must look like this robot: about its size and at its height.
            if len(members) < min(2, len(track.template)) or len(members) > len(track.template) + 4:
                continue
            if _extent(list(members)) > _extent(list(track.template)) + 2 * MATCH_RADIUS[track.kind]:
                continue
            if track.kind == "gita" and not (GITA_HEIGHT[0] <= centre[1] <= GITA_HEIGHT[1]):
                continue
            gap = float(np.linalg.norm(centre - track.pos))
            if best is None or gap < best[0]:
                best = (gap, group, centre)
        if best is None:
            return
        _, group, centre = best
        # Put the shape's centre on the cluster's and let the next frames fit
        # it properly; mark its markers taken so nothing else grabs them.
        for i in group:
            free[candidates[i]] = False
        track.vel = np.zeros(3)
        track.pos = centre
        track.seen = t
        track.markers = len(group)

    def _move(self, track: Track, t: float, pos: np.ndarray, yaw: float) -> None:
        dt = t - track.seen
        if 0 < dt < 0.2:
            velocity = (pos - track.pos) / dt
            track.vel = 0.7 * track.vel + 0.3 * velocity
        track.pos = pos
        track.yaw = yaw
        track.seen = t

    def _auto_capture(self, t: float) -> None:
        """Find the robots without being asked, until a capture finds something."""
        if not self._recent or t - self._recent[0][0] < CAPTURE_SECONDS * 0.9:
            return
        if t - self._auto_tried < AUTO_CAPTURE_EVERY:
            return
        self._auto_tried = t
        self.capture()
        if not self.drones and self.gita is None:
            self.reset()  # Nothing yet; try again shortly.
        else:
            self.message = "Found automatically: " + self.message

    def wand_markers(self, markers: list[Marker]) -> list[Marker]:
        """The markers that belong to no robot and to nothing standing still."""
        if not self.captured:
            return markers
        tracks = self.drones + ([self.gita] if self.gita else [])
        keep = []
        for m in markers:
            p = to_room(m, self.up_axis)
            # Anything on or around a robot is the robot's (its ghosts included).
            if any(np.linalg.norm(p - tr.pos) <= tr.gate for tr in tracks):
                continue
            if len(self.background) and np.min(np.linalg.norm(self.background - p, axis=1)) <= BACKGROUND_RADIUS:
                continue
            keep.append(m)
        return keep

    def learn_gita_front(self, linear: float) -> None:
        """While Gita drives, the way its markers move is the way it faces."""
        track = self.gita
        if track is None or not track.tracked(self._now) or abs(linear) < 0.1:
            return
        speed = math.hypot(track.vel[0], track.vel[2])
        if speed < 0.08:
            return
        moving = math.atan2(track.vel[0], track.vel[2]) + (0.0 if linear > 0 else math.pi)
        self._front_votes.append(moving - track.yaw)
        del self._front_votes[:-120]
        if len(self._front_votes) >= 30:
            # A circular mean, so angles either side of +/-pi average properly.
            self.gita_front = math.atan2(
                sum(math.sin(a) for a in self._front_votes), sum(math.cos(a) for a in self._front_votes)
            )

    def turn_gita_front(self, radians: float) -> None:
        self.gita_front = (self.gita_front or 0.0) + radians
        self._front_votes.clear()

    def summary(self) -> dict:
        now = self._now
        return {
            "captured": self.captured,
            "message": self.message,
            "wandLength": self.wand_length,
            "drones": [t.snapshot(now) for t in self.drones],
            "gita": self.gita.snapshot(now) if self.gita else None,
            "gitaFront": self.gita_front,
            "background": int(len(self.background)),
        }

    def reset(self) -> None:
        self.drones = []
        self.gita = None
        self.background = np.zeros((0, 3))
        self.captured = False
        self.message = ""
