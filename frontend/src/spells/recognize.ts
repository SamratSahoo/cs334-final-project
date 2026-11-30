// Turns one wand stroke (the tip's path between two pauses) into the closest
// spell shape, or nothing when no shape is close enough.
//
// Lines are told apart by how thin the stroke is, twirls by how many times it
// turns round, and the closed shapes by matching against the drawn templates
// at any start point, in either direction, tilted up to 20 degrees, plus a
// count of sharp corners.

import {
  bounds,
  dist,
  pathLength,
  principalAxes,
  type Pt,
  resample,
  resampleClosed,
  rotate,
  TAU,
  toUnitBox,
  wrapAngle,
} from "./geometry";
import { CLOSED_SHAPES, CORNERS, type ClosedShape, type ShapeId, STROKES } from "./shapes";

export const RECOGNITION = {
  // A stroke whose spread across is under this fraction of its spread along is a line.
  lineThinness: 0.22,
  // Lines within this many degrees of level count as horizontal (of upright, vertical).
  lineTilt: 30,
  // Turning round this many times (with few corners) is a twirl.
  twirlTurns: 1.6,
  // Closed shapes need at least this match (0..1).
  accept: 0.78,
  // Score lost per corner more or fewer than the shape has.
  cornerPenalty: 0.07,
  // A star that crosses itself like one may match this much less well.
  starSlack: 0.08,
};

export interface Recognition {
  id: ShapeId | null;
  score: number; // 0..1
  // A few words on what was seen, for the operator.
  detail: string;
  // The closest shape even when nothing was accepted.
  closest?: ShapeId;
}

const N = 64;
const TILTS = [-20, -10, 0, 10, 20].map((d) => (d * Math.PI) / 180);

const TEMPLATES: { id: ClosedShape; points: Pt[] }[] = CLOSED_SHAPES.map((id) => ({
  id,
  points: toUnitBox(resampleClosed(STROKES[id], N)),
}));

function smooth(points: Pt[], radius: number): Pt[] {
  return points.map((_, i) => {
    let x = 0;
    let y = 0;
    let n = 0;
    for (let j = Math.max(0, i - radius); j <= Math.min(points.length - 1, i + radius); j++) {
      x += points[j].x;
      y += points[j].y;
      n++;
    }
    return { x: x / n, y: y / n };
  });
}

// Signed total turning along the path, in turns (one full loop is 1).
export function turns(points: Pt[]): number {
  const r = smooth(resample(points, 96), 2);
  let total = 0;
  let previous: number | null = null;
  for (let i = 1; i < r.length; i++) {
    const dx = r[i].x - r[i - 1].x;
    const dy = r[i].y - r[i - 1].y;
    if (dx === 0 && dy === 0) continue;
    const a = Math.atan2(dy, dx);
    if (previous !== null) total += wrapAngle(a - previous);
    previous = a;
  }
  return total / TAU;
}

// Sharp corners: places where the direction swings by more than 60 degrees
// over a short stretch, counted once each.
export const CORNER_OPTS = { k: 4, degrees: 60 };
export function countCorners(points: Pt[], closed: boolean, k = CORNER_OPTS.k, threshold = (CORNER_OPTS.degrees * Math.PI) / 180): number {
  const n = points.length;
  const turn = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (!closed && (i < k || i >= n - k)) continue;
    const a = points[(i - k + n) % n];
    const b = points[i];
    const c = points[(i + k) % n];
    turn[i] = Math.abs(wrapAngle(Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(b.y - a.y, b.x - a.x)));
  }
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (turn[i] < threshold) continue;
    let peak = true;
    for (let j = 1; j <= k && peak; j++) {
      const before = closed ? turn[(i - j + n) % n] : i - j >= 0 ? turn[i - j] : 0;
      const after = closed ? turn[(i + j) % n] : i + j < n ? turn[i + j] : 0;
      if (before >= turn[i] || after > turn[i]) peak = false;
    }
    if (peak) count++;
  }
  return count;
}

// How many times the path crosses itself.
export function selfCrossings(points: Pt[]): number {
  let count = 0;
  for (let i = 0; i < points.length - 1; i++) {
    const a = points[i];
    const b = points[i + 1];
    for (let j = i + 2; j < points.length - 1; j++) {
      const c = points[j];
      const d = points[j + 1];
      const d1 = (d.x - c.x) * (a.y - c.y) - (d.y - c.y) * (a.x - c.x);
      const d2 = (d.x - c.x) * (b.y - c.y) - (d.y - c.y) * (b.x - c.x);
      const d3 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
      const d4 = (b.x - a.x) * (d.y - a.y) - (b.y - a.y) * (d.x - a.x);
      if (d1 * d2 < 0 && d3 * d4 < 0) count++;
    }
  }
  return count;
}

// The closed part of a stroke: cuts off a lead-in, a trailing flick and an
// overshoot past the start, keeping as much of the loop as it can.
export function closedPart(points: Pt[]): Pt[] {
  const r = resample(points, 96);
  const b = bounds(r);
  const diag = Math.hypot(b.w, b.h) || 1;
  let best: [number, number] = [0, r.length - 1];
  let bestCost = Infinity;
  for (let i = 0; i <= 30; i++) {
    for (let j = i + 56; j < r.length; j++) {
      const cost = dist(r[i], r[j]) / diag + 0.003 * (r.length - 1 - (j - i));
      if (cost < bestCost) {
        bestCost = cost;
        best = [i, j];
      }
    }
  }
  return dist(r[best[0]], r[best[1]]) < 0.25 * diag ? r.slice(best[0], best[1] + 1) : r;
}

// Mean distance to each closed template, best over start point, direction and tilt.
function templateDistances(loop: Pt[]): Map<ClosedShape, number> {
  const best = new Map<ClosedShape, number>();
  for (const tilt of TILTS) {
    const c = toUnitBox(resampleClosed(tilt ? rotate(loop, tilt) : loop, N));
    for (const seq of [c, c.slice().reverse()]) {
      for (const template of TEMPLATES) {
        const t = template.points;
        let shapeBest = best.get(template.id) ?? Infinity;
        for (let s = 0; s < N; s++) {
          let d = 0;
          for (let k = 0; k < N && d < shapeBest * N; k++) {
            const a = seq[(k + s) % N];
            d += Math.hypot(a.x - t[k].x, a.y - t[k].y);
          }
          d /= N;
          if (d < shapeBest) shapeBest = d;
        }
        best.set(template.id, shapeBest);
      }
    }
  }
  return best;
}

const NAMES: Record<ShapeId, string> = {
  twirl: "twirl",
  hline: "horizontal line",
  vline: "vertical line",
  triangle: "triangle",
  circle: "circle",
  square: "square",
  heart: "heart",
  star: "star",
};

export function recognize(stroke: Pt[]): Recognition {
  const points = stroke.filter((p, i) => i === 0 || dist(p, stroke[i - 1]) > 1e-6);
  if (points.length < 2 || pathLength(points) <= 0) {
    return { id: null, score: 0, detail: "Too short to read" };
  }

  const axes = principalAxes(resample(points, N));
  const thinness = axes.minor / Math.max(axes.major, 1e-9);
  if (thinness < RECOGNITION.lineThinness) {
    const tilt = Math.abs((axes.angle * 180) / Math.PI);
    const score = 1 - 0.5 * (thinness / RECOGNITION.lineThinness);
    if (tilt <= RECOGNITION.lineTilt) return { id: "hline", score, detail: `Line, ${Math.round(tilt)}° from level` };
    if (tilt >= 90 - RECOGNITION.lineTilt) {
      return { id: "vline", score, detail: `Line, ${Math.round(90 - tilt)}° from upright` };
    }
    return {
      id: null,
      score: 0,
      detail: `Diagonal line (${Math.round(tilt)}°): make it flatter or more upright`,
      closest: tilt < 45 ? "hline" : "vline",
    };
  }

  const loop = closedPart(points);
  const corners = countCorners(resampleClosed(loop, N), true);
  const distances = templateDistances(loop);
  const ranked = CLOSED_SHAPES.map((id) => ({
    id,
    score: 1 - (distances.get(id) ?? 1) / 0.5 - RECOGNITION.cornerPenalty * Math.abs(corners - CORNERS[id]),
  })).sort((a, b) => b.score - a.score);
  const best = ranked[0];

  // A one-stroke star crosses itself five times and turns round twice. A
  // twirl turns as much but its loops barely cross, and tight loops look
  // cornered, so crossings decide between them rather than corners.
  const crossings = selfCrossings(resample(points, N));
  const starLike = best.id === "star" && crossings >= 4 && best.score >= RECOGNITION.accept - RECOGNITION.starSlack;
  const turned = Math.abs(turns(points));
  if (turned >= RECOGNITION.twirlTurns && !starLike && !(best.id === "star" && best.score >= RECOGNITION.accept)) {
    return { id: "twirl", score: Math.min(1, 0.85 + 0.1 * (turned - RECOGNITION.twirlTurns)), detail: `${turned.toFixed(1)} loops` };
  }

  if (best.score >= RECOGNITION.accept || starLike) {
    return { id: best.id, score: Math.min(1, best.score), detail: `${corners} corner${corners === 1 ? "" : "s"}, ${Math.round(best.score * 100)}% like a ${NAMES[best.id]}` };
  }
  return {
    id: null,
    score: Math.max(0, best.score),
    detail: `Unclear: closest is a ${NAMES[best.id]} (${Math.round(Math.max(0, best.score) * 100)}%)`,
    closest: best.id,
  };
}
