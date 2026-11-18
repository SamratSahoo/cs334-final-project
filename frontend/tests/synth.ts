// Imitation hand-drawn strokes for testing the recogniser: the same kinds of
// mess a wand in the air makes (any start point and direction, a tilt, uneven
// sides, rounded corners, a wobble, a lead-in and a flick, an overshoot past
// the start, uneven speed and tracking jitter).

import { type Pt, resample, resampleClosed, rotate } from "../src/spells/geometry";
import { CLOSED_SHAPES, type ShapeId, STROKES } from "../src/spells/shapes";

export type Rand = () => number;

export function rng(seed: number): Rand {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const between = (r: Rand, lo: number, hi: number) => lo + (hi - lo) * r();
export const gauss = (r: Rand) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

export interface Mess {
  tilt: number; // Degrees, either way.
  stretch: number; // Each axis scaled by up to this fraction either way.
  wobble: number; // Fraction of size.
  jitter: number; // Fraction of size, per point.
  round: number; // Corner rounding, fraction of the path.
  tails: number; // Lead-in and flick, fraction of size.
  overshoot: number; // Closed shapes: extra fraction of the loop.
}

export const NORMAL: Mess = { tilt: 15, stretch: 0.25, wobble: 0.04, jitter: 0.012, round: 0.03, tails: 0.12, overshoot: 0.15 };

const isClosed = (shape: ShapeId) => (CLOSED_SHAPES as readonly string[]).includes(shape);

// The path a person might trace for this shape, in pixels about `size` across.
export function drawn(shape: ShapeId, r: Rand, mess: Mess = NORMAL, size = 120): Pt[] {
  let path: Pt[];
  if (isClosed(shape)) {
    const loop = resampleClosed(STROKES[shape], 240);
    const shift = Math.floor(r() * loop.length);
    let cyc = loop.slice(shift).concat(loop.slice(0, shift));
    if (r() < 0.5) cyc = cyc.reverse();
    const extra = Math.floor(r() * mess.overshoot * cyc.length);
    path = cyc.concat(cyc.slice(0, extra + 1));
  } else if (shape === "twirl") {
    if (r() < 0.5) {
      path = STROKES.twirl.slice();
    } else {
      // Loops in place, drifting a little.
      const loops = between(r, 2, 3);
      const drift = { x: between(r, -0.4, 0.4), y: between(r, -0.4, 0.4) };
      path = Array.from({ length: 160 }, (_, i) => {
        const f = i / 159;
        const a = 6.283 * loops * f;
        return { x: Math.cos(a) + drift.x * f, y: Math.sin(a) + drift.y * f };
      });
    }
    if (r() < 0.5) path = path.map((p) => ({ x: -p.x, y: p.y }));
  } else {
    path = resample(STROKES[shape], 60);
    if (r() < 0.5) path.reverse();
    // Sometimes back and forth.
    if (r() < 0.3) path = path.concat(path.slice().reverse());
  }
  path = resample(path, 300);

  // Rounded corners: a moving average along the path.
  const w = Math.max(1, Math.round(mess.round * r() * path.length));
  path = path.map((_, i) => {
    let x = 0;
    let y = 0;
    let n = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(path.length - 1, i + w); j++) {
      x += path[j].x;
      y += path[j].y;
      n++;
    }
    return { x: x / n, y: y / n };
  });

  const sx = (size / 2) * (1 + between(r, -mess.stretch, mess.stretch));
  const sy = (size / 2) * (1 + between(r, -mess.stretch, mess.stretch));
  path = path.map((p) => ({ x: p.x * sx, y: p.y * sy }));
  path = rotate(path, (between(r, -mess.tilt, mess.tilt) * Math.PI) / 180, { x: 0, y: 0 });

  // A slow wobble.
  const waves = [0, 1].map(() => ({ f: between(r, 0.5, 2.5), p: r() * 6.28, a: mess.wobble * size * r() }));
  path = path.map((p, i) => {
    const u = i / path.length;
    return {
      x: p.x + waves[0].a * Math.sin(6.28 * waves[0].f * u + waves[0].p),
      y: p.y + waves[1].a * Math.sin(6.28 * waves[1].f * u + waves[1].p),
    };
  });

  // A lead-in from somewhere near the start and a flick off the end.
  const lead = (from: Pt): Pt[] => {
    const a = r() * 6.28;
    const d = mess.tails * size * r();
    return resample([{ x: from.x + d * Math.cos(a), y: from.y + d * Math.sin(a) }, from], 8);
  };
  path = lead(path[0]).concat(path, lead(path[path.length - 1]).reverse());

  // Camera frames: 25 to 70 samples, unevenly spaced in time.
  const m = Math.floor(between(r, 25, 70));
  const warp = between(r, 0, 0.12);
  const cycles = Math.ceil(between(r, 1, 5));
  const dense = resample(path, 600);
  const out: Pt[] = [];
  for (let k = 0; k < m; k++) {
    const u = k / (m - 1);
    const f = Math.min(1, Math.max(0, u + (warp * Math.sin(6.28 * cycles * u)) / (6.28 * cycles)));
    const p = dense[Math.round(f * (dense.length - 1))];
    out.push({ x: p.x + gauss(r) * mess.jitter * size, y: p.y + gauss(r) * mess.jitter * size });
  }
  return out;
}

// Movements that should not count as any spell.
export function scribble(kind: number, r: Rand, size = 120): Pt[] {
  const s = size / 2;
  let path: Pt[];
  switch (kind % 5) {
    case 0: {
      // A wandering random walk.
      path = [{ x: 0, y: 0 }];
      let a = r() * 6.28;
      for (let i = 0; i < 40; i++) {
        a += gauss(r) * 0.6;
        const p = path[path.length - 1];
        path.push({ x: p.x + Math.cos(a) * s * 0.12, y: p.y + Math.sin(a) * s * 0.12 });
      }
      break;
    }
    case 1: {
      // A zigzag.
      const n = 3 + Math.floor(r() * 3);
      path = Array.from({ length: n + 1 }, (_, i) => ({ x: -s + (2 * s * i) / n, y: i % 2 ? s * 0.6 : -s * 0.6 }));
      break;
    }
    case 2: {
      // An S curve.
      path = Array.from({ length: 50 }, (_, i) => {
        const t = i / 49;
        return { x: s * 0.6 * Math.sin(6.28 * t), y: -s + 2 * s * t };
      });
      break;
    }
    case 3: {
      // A half-circle arc.
      path = Array.from({ length: 40 }, (_, i) => {
        const a = Math.PI + (Math.PI * i) / 39;
        return { x: s * Math.cos(a), y: s * Math.sin(a) };
      });
      break;
    }
    default: {
      // A diagonal line.
      const a = ((between(r, 40, 50) + (r() < 0.5 ? 0 : 90)) * Math.PI) / 180;
      path = [
        { x: -s * Math.cos(a), y: -s * Math.sin(a) },
        { x: s * Math.cos(a), y: s * Math.sin(a) },
      ];
    }
  }
  // Diagonals stay diagonal; everything else gets a random tilt.
  path = resample(path, 80);
  if (kind % 5 !== 4) path = rotate(path, between(r, -0.3, 0.3), { x: 0, y: 0 });
  return path.map((p) => ({ x: p.x + gauss(r) * 0.012 * size, y: p.y + gauss(r) * 0.012 * size }));
}
