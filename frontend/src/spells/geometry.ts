// Small 2-D helpers shared by the shape recogniser, the wand tracker and the
// drawings in the spellbook. Image coordinates: x right, y down.

export interface Pt {
  x: number;
  y: number;
}

export const TAU = Math.PI * 2;

export const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

export function wrapAngle(a: number): number {
  while (a > Math.PI) a -= TAU;
  while (a < -Math.PI) a += TAU;
  return a;
}

export function pathLength(points: Pt[]): number {
  let total = 0;
  for (let i = 1; i < points.length; i++) total += dist(points[i - 1], points[i]);
  return total;
}

// Evenly spaced points along an open path, by arc length.
export function resample(points: Pt[], n: number): Pt[] {
  if (points.length === 0) return [];
  const total = pathLength(points);
  if (total === 0 || points.length === 1) return Array.from({ length: n }, () => ({ ...points[0] }));
  const step = total / (n - 1);
  const out: Pt[] = [{ ...points[0] }];
  let carried = 0;
  for (let i = 1; i < points.length && out.length < n; i++) {
    let a = points[i - 1];
    const b = points[i];
    let d = dist(a, b);
    while (d > 0 && carried + d >= step && out.length < n) {
      const f = (step - carried) / d;
      const q = { x: a.x + f * (b.x - a.x), y: a.y + f * (b.y - a.y) };
      out.push(q);
      a = q;
      d = dist(a, b);
      carried = 0;
    }
    carried += d;
  }
  while (out.length < n) out.push({ ...points[points.length - 1] });
  return out;
}

// n evenly spaced points around a closed loop (the closing segment included,
// the repeated start point left out), so index arithmetic can wrap.
export function resampleClosed(points: Pt[], n: number): Pt[] {
  return resample([...points, points[0]], n + 1).slice(0, n);
}

export function centroid(points: Pt[]): Pt {
  let x = 0;
  let y = 0;
  for (const p of points) {
    x += p.x;
    y += p.y;
  }
  return { x: x / points.length, y: y / points.length };
}

export interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  w: number;
  h: number;
}

export function bounds(points: Pt[]): Box {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const p of points) {
    if (p.x < x0) x0 = p.x;
    if (p.x > x1) x1 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.y > y1) y1 = p.y;
  }
  return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0 };
}

export function rotate(points: Pt[], angle: number, about: Pt = centroid(points)): Pt[] {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return points.map((p) => {
    const x = p.x - about.x;
    const y = p.y - about.y;
    return { x: x * c - y * s + about.x, y: x * s + y * c + about.y };
  });
}

// Stretches into a unit box (each axis on its own, so a wide circle still
// reads as a circle), then moves the centroid to the origin.
export function toUnitBox(points: Pt[]): Pt[] {
  const b = bounds(points);
  const w = Math.max(b.w, 1e-6);
  const h = Math.max(b.h, 1e-6);
  const scaled = points.map((p) => ({ x: (p.x - b.x0) / w, y: (p.y - b.y0) / h }));
  const c = centroid(scaled);
  return scaled.map((p) => ({ x: p.x - c.x, y: p.y - c.y }));
}

// Principal axes: angle of the long axis (radians, -pi/2..pi/2] and the
// spread along each (standard deviations).
export function principalAxes(points: Pt[]): { angle: number; major: number; minor: number } {
  const c = centroid(points);
  let xx = 0;
  let yy = 0;
  let xy = 0;
  for (const p of points) {
    const dx = p.x - c.x;
    const dy = p.y - c.y;
    xx += dx * dx;
    yy += dy * dy;
    xy += dx * dy;
  }
  xx /= points.length;
  yy /= points.length;
  xy /= points.length;
  const mid = (xx + yy) / 2;
  const spread = Math.sqrt(((xx - yy) / 2) ** 2 + xy * xy);
  let angle = 0.5 * Math.atan2(2 * xy, xx - yy);
  if (angle <= -Math.PI / 2) angle += Math.PI;
  return { angle, major: Math.sqrt(Math.max(0, mid + spread)), minor: Math.sqrt(Math.max(0, mid - spread)) };
}

// Exponential smoothing that keeps its lag low when things move fast: the
// 1-euro filter (Casiez, Roussel & Vogel, 2012).
export class OneEuro {
  private x: number | null = null;
  private dx = 0;
  private t = 0;
  constructor(
    private minCutoff = 1.2,
    private beta = 0.02,
    private dCutoff = 1,
  ) {}
  reset() {
    this.x = null;
    this.dx = 0;
  }
  private alpha(cutoff: number, dt: number) {
    const r = TAU * cutoff * dt;
    return r / (r + 1);
  }
  filter(x: number, tMs: number): number {
    if (this.x === null) {
      this.x = x;
      this.t = tMs;
      return x;
    }
    const dt = Math.max(1e-3, (tMs - this.t) / 1000);
    this.t = tMs;
    const d = (x - this.x) / dt;
    this.dx += this.alpha(this.dCutoff, dt) * (d - this.dx);
    this.x += this.alpha(this.minCutoff + this.beta * Math.abs(this.dx), dt) * (x - this.x);
    return this.x;
  }
}
