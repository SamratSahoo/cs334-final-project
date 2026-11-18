// The shapes a caster can draw, as the stroke a person would make (start
// point and direction included), in a box about 2 units wide, y down. The
// recogniser matches against these; the spellbook animates them.

import { bounds, type Pt, TAU } from "./geometry";

export type ShapeId = "twirl" | "hline" | "vline" | "triangle" | "circle" | "square" | "heart" | "star";

export const CLOSED_SHAPES = ["circle", "triangle", "square", "heart", "star"] as const;
export type ClosedShape = (typeof CLOSED_SHAPES)[number];

// Sharp corners each closed shape has, which separates look-alikes (a sloppy
// square and a circle fill the same box).
export const CORNERS: Record<ClosedShape, number> = {
  circle: 0,
  heart: 2,
  triangle: 3,
  square: 4,
  star: 5,
};

const deg = (d: number) => (d * Math.PI) / 180;
const onCircle = (d: number): Pt => ({ x: Math.cos(deg(d)), y: Math.sin(deg(d)) });

// A closed path through the corners, back to the first.
function polygon(corners: Pt[], perSide = 16): Pt[] {
  const out: Pt[] = [];
  for (let k = 0; k < corners.length; k++) {
    const a = corners[k];
    const b = corners[(k + 1) % corners.length];
    for (let j = 0; j < perSide; j++) {
      const t = j / perSide;
      out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
    }
  }
  out.push({ ...corners[0] });
  return out;
}

function circle(): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i <= 64; i++) {
    const a = -Math.PI / 2 + (TAU * i) / 64;
    out.push({ x: Math.cos(a), y: Math.sin(a) });
  }
  return out;
}

// The classic heart curve, starting in the dip between the lobes.
function heart(): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i <= 96; i++) {
    const t = (TAU * i) / 96;
    out.push({
      x: Math.sin(t) ** 3,
      y: -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) / 16,
    });
  }
  return out;
}

// Loops round and round, a little bigger each turn.
function spiral(): Pt[] {
  const out: Pt[] = [];
  const turns = 2.25;
  for (let i = 0; i <= 120; i++) {
    const f = i / 120;
    const a = -Math.PI / 2 + TAU * turns * f;
    const r = 0.3 + 0.7 * f;
    out.push({ x: r * Math.cos(a), y: r * Math.sin(a) });
  }
  return out;
}

// Centred, longest side 2.
function fit(points: Pt[]): Pt[] {
  const b = bounds(points);
  const s = 2 / Math.max(b.w, b.h, 1e-6);
  const cx = (b.x0 + b.x1) / 2;
  const cy = (b.y0 + b.y1) / 2;
  return points.map((p) => ({ x: (p.x - cx) * s, y: (p.y - cy) * s }));
}

export const STROKES: Record<ShapeId, Pt[]> = {
  twirl: fit(spiral()),
  hline: [
    { x: -1, y: 0 },
    { x: 1, y: 0 },
  ],
  vline: [
    { x: 0, y: -1 },
    { x: 0, y: 1 },
  ],
  triangle: fit(polygon([-90, 30, 150].map(onCircle))),
  circle: fit(circle()),
  square: fit(
    polygon([
      { x: -1, y: -1 },
      { x: 1, y: -1 },
      { x: 1, y: 1 },
      { x: -1, y: 1 },
    ]),
  ),
  heart: fit(heart()),
  star: fit(polygon([0, 1, 2, 3, 4].map((k) => onCircle(-90 + 144 * k)))),
};

// An SVG path for a stroke, fitted into a size x size box with padding.
export function strokePath(points: Pt[], size: number, pad: number): string {
  const b = bounds(points);
  const span = Math.max(b.w, b.h, 1e-6);
  const s = (size - 2 * pad) / span;
  const cx = (b.x0 + b.x1) / 2;
  const cy = (b.y0 + b.y1) / 2;
  return points
    .map((p, i) => `${i ? "L" : "M"}${(size / 2 + (p.x - cx) * s).toFixed(1)} ${(size / 2 + (p.y - cy) * s).toFixed(1)}`)
    .join(" ");
}
