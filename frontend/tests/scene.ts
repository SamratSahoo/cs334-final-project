// A synthetic camera feed for testing the wand finder: a cluttered room with
// thin static lines (a door gap, a cable, a picture frame, a shelf edge), two
// people whose arms move, and a thin wand in each casting hand that traces
// scripted shapes, with motion blur and sensor noise. Greyscale, 0-255.
//
// Optionally the hard cases: casters with no wand at all, wands lowered out
// of sight between spells, and moving things that look like wands (swaying
// bodies in striped shirts, a swinging lanyard, fingers, the camera's
// exposure jumping).

import { pathLength, type Pt, resample } from "../src/spells/geometry";
import type { ShapeId } from "../src/spells/shapes";
import { STROKES } from "../src/spells/shapes";
import { gauss, type Rand, rng } from "./synth";

export interface Step {
  caster: 0 | 1;
  shape: ShapeId;
  start: number; // Seconds.
  end: number;
}

export interface SceneOptions {
  w: number;
  h: number;
  seed: number;
  stickShade: [number, number]; // Grey level of each caster's wand.
  stickWidth: number; // Pixels.
  stickLength: number; // Fraction of frame height.
  noise: number; // Grey levels.
  blur: number; // Exposure as a fraction of the frame time.
  shapes: [ShapeId[], ShapeId[]];
  stagger: number; // Seconds Caster 2 starts after Caster 1.
  size: number; // How wide the hand draws, in stick lengths.
  speed: number; // Average drawing speed, stick lengths a second.
  wands: [boolean, boolean]; // Whether each caster holds a wand at all.
  lowered: boolean; // Wands are lowered out of sight between spells.
  clutter: boolean; // Moving wand-like things: stripes, a lanyard, fingers, exposure jumps.
}

export const SCENE: SceneOptions = {
  w: 480,
  h: 270,
  seed: 7,
  stickShade: [55, 60],
  stickWidth: 2.2,
  stickLength: 0.19,
  noise: 2.5,
  blur: 0.5,
  shapes: [
    ["twirl", "hline", "triangle", "circle", "square", "vline", "heart", "star"],
    ["twirl", "vline", "triangle", "hline", "square", "circle", "heart", "star"],
  ],
  stagger: 0.35,
  size: 1.8,
  speed: 3.5,
  wands: [true, true],
  lowered: false,
  clutter: false,
};

function line(img: Float32Array, w: number, h: number, a: Pt, b: Pt, width: number, value: number) {
  const x0 = Math.max(0, Math.floor(Math.min(a.x, b.x) - width - 1));
  const x1 = Math.min(w - 1, Math.ceil(Math.max(a.x, b.x) + width + 1));
  const y0 = Math.max(0, Math.floor(Math.min(a.y, b.y) - width - 1));
  const y1 = Math.min(h - 1, Math.ceil(Math.max(a.y, b.y) + width + 1));
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy || 1e-9;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const t = Math.max(0, Math.min(1, ((x - a.x) * dx + (y - a.y) * dy) / len2));
      const d = Math.hypot(x - (a.x + t * dx), y - (a.y + t * dy));
      const cover = Math.max(0, Math.min(1, width / 2 + 0.5 - d));
      if (cover > 0) img[y * w + x] = img[y * w + x] * (1 - cover) + value * cover;
    }
  }
}

function rect(img: Float32Array, w: number, x0: number, y0: number, x1: number, y1: number, value: number) {
  for (let y = Math.max(0, Math.round(y0)); y < Math.round(y1); y++)
    for (let x = Math.max(0, Math.round(x0)); x < Math.min(w, Math.round(x1)); x++) img[y * w + x] = value;
}

function disk(img: Float32Array, w: number, h: number, c: Pt, r: number, value: number) {
  for (let y = Math.max(0, Math.floor(c.y - r - 1)); y <= Math.min(h - 1, c.y + r + 1); y++)
    for (let x = Math.max(0, Math.floor(c.x - r - 1)); x <= Math.min(w - 1, c.x + r + 1); x++) {
      const cover = Math.max(0, Math.min(1, r + 0.5 - Math.hypot(x - c.x, y - c.y)));
      if (cover > 0) img[y * w + x] = img[y * w + x] * (1 - cover) + value * cover;
    }
}

// Share of the drawing time at which the hand reaches each point. People
// slow down in tight turns: speed goes as curvature to the power -1/3 (the
// "two-thirds power law" of drawing movements), so corners are near stops.
function pacing(points: Pt[]): number[] {
  const n = points.length;
  const speed: number[] = [];
  for (let i = 0; i < n; i++) {
    const a = points[Math.max(0, i - 1)];
    const b = points[i];
    const c = points[Math.min(n - 1, i + 1)];
    const turn = Math.abs(
      Math.atan2(Math.sin(Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(b.y - a.y, b.x - a.x)), Math.cos(Math.atan2(c.y - b.y, c.x - b.x) - Math.atan2(b.y - a.y, b.x - a.x))),
    );
    const ds = (Math.hypot(b.x - a.x, b.y - a.y) + Math.hypot(c.x - b.x, c.y - b.y)) / 2 || 1e-6;
    speed.push(Math.pow(turn / ds + 0.002, -1 / 3));
  }
  const smooth = speed.map((_, i) => {
    let sum = 0;
    let count = 0;
    for (let j = Math.max(0, i - 3); j <= Math.min(n - 1, i + 3); j++) {
      sum += speed[j];
      count++;
    }
    return sum / count;
  });
  const times = [0];
  for (let i = 1; i < n; i++) {
    const ds = Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
    times.push(times[i - 1] + ds / ((smooth[i] + smooth[i - 1]) / 2));
  }
  const total = times[n - 1] || 1;
  return times.map((t) => t / total);
}

function room(o: SceneOptions, r: Rand): Float32Array {
  const { w, h } = o;
  const img = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) img[y * w + x] = 150 + 30 * (y / h) - 10 * (x / w);
  for (let i = 0; i < 9; i++) {
    const x0 = r() * w;
    const y0 = h * (0.3 + 0.7 * r());
    rect(img, w, x0, y0, x0 + 30 + r() * 90, y0 + 20 + r() * 60, 70 + r() * 140);
  }
  line(img, w, h, { x: w * 0.47, y: 0 }, { x: w * 0.47, y: h * 0.8 }, 1.6, 60); // Door gap.
  line(img, w, h, { x: w * 0.05, y: h * 0.12 }, { x: w * 0.95, y: h * 0.12 }, 1.2, 215); // Shelf edge.
  const frame = [
    { x: w * 0.6, y: h * 0.05 },
    { x: w * 0.78, y: h * 0.05 },
    { x: w * 0.78, y: h * 0.22 },
    { x: w * 0.6, y: h * 0.22 },
  ];
  for (let k = 0; k < 4; k++) line(img, w, h, frame[k], frame[(k + 1) % 4], 1.8, 50); // Picture frame.
  const cable = Array.from({ length: 30 }, (_, i) => ({ x: w * 0.12 + 6 * Math.sin(i / 3), y: h * 0.2 + i * 5 }));
  for (let i = 1; i < cable.length; i++) line(img, w, h, cable[i - 1], cable[i], 1.1, 70); // Cable.
  for (let y = Math.round(h * 0.55); y < h * 0.75; y++) for (let x = Math.round(w * 0.86); x < w * 0.98; x++) img[y * w + x] += 25 * Math.sin(x * 1.3) * Math.sin(y * 0.9); // Texture.
  return img;
}

// Between shapes a caster holds still, moves to where the next one starts,
// and holds again before drawing it.
const HOLD_AFTER = 0.6;
const MOVE = 1.5;
const REST = 2.5;

interface Pose {
  shoulder: Pt;
  hand: Pt;
  tip: Pt;
}

// Each caster's script: rest, draw, rest, draw ... starting each shape where
// the hand is, and drifting slowly home while resting.
export class Scene {
  readonly o: SceneOptions;
  readonly steps: Step[] = [];
  readonly duration: number;
  private background: Float32Array;
  private r: Rand;
  private paths: { caster: 0 | 1; start: number; end: number; points: Pt[]; times: number[] }[] = [];
  private homes: Pt[];
  private lengthPx: number;

  constructor(options: Partial<SceneOptions> = {}) {
    this.o = { ...SCENE, ...options };
    const o = this.o;
    this.r = rng(o.seed);
    this.background = room(o, this.r);
    this.lengthPx = o.stickLength * o.h;
    this.homes = [
      { x: o.w * 0.3, y: o.h * 0.42 },
      { x: o.w * 0.7, y: o.h * 0.42 },
    ];
    let end = 0;
    for (const caster of [0, 1] as const) {
      let t = 1.2 + caster * o.stagger;
      let at = { ...this.homes[caster] };
      for (const shape of o.shapes[caster]) {
        const unit = resample(STROKES[shape], 200);
        const size = o.size * this.lengthPx * (0.85 + 0.3 * this.r());
        // Drawn in front of the body: the shape is centred a little off home.
        const home = this.homes[caster];
        const centre = { x: home.x + (this.r() - 0.5) * 0.4 * this.lengthPx, y: home.y + (this.r() - 0.5) * 0.4 * this.lengthPx };
        const points = unit.map((p) => ({ x: centre.x + p.x * size * 0.5, y: centre.y + p.y * size * 0.5 }));
        // A brisk hand: about 3.5 wand lengths a second on average.
        const seconds = Math.max(0.6, pathLength(points) / (o.speed * this.lengthPx));
        this.paths.push({ caster, start: t, end: t + seconds, points, times: pacing(points) });
        this.steps.push({ caster, shape, start: t, end: t + seconds });
        at = points[points.length - 1];
        t += seconds + REST;
      }
      end = Math.max(end, t);
    }
    this.duration = end;
  }

  // Hand position: on a path while drawing (eased in and out), otherwise
  // resting, gliding slowly back toward home.
  private hand(caster: 0 | 1, t: number): Pt {
    const mine = this.paths.filter((p) => p.caster === caster);
    let at = { ...this.homes[caster] };
    let restFrom = 0;
    for (const path of mine) {
      if (t < path.start) {
        // Between shapes: hold still, move to the next start, hold again.
        const f = Math.min(1, Math.max(0, (t - restFrom - HOLD_AFTER) / MOVE));
        const e = 0.5 - 0.5 * Math.cos(Math.PI * f);
        return { x: at.x + (path.points[0].x - at.x) * e, y: at.y + (path.points[0].y - at.y) * e };
      }
      if (t <= path.end) {
        const u = (t - path.start) / (path.end - path.start);
        const eased = u < 0.15 ? (u * u) / 0.3 : u > 0.85 ? 1 - ((1 - u) * (1 - u)) / 0.3 : (u - 0.075) / 0.85;
        // Find where the hand is at this share of the time.
        const times = path.times;
        let k = 0;
        while (k < times.length - 2 && times[k + 1] < eased) k++;
        const f = Math.max(0, Math.min(1, (eased - times[k]) / (times[k + 1] - times[k] || 1)));
        const a = path.points[k];
        const b = path.points[k + 1];
        return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f };
      }
      at = path.points[path.points.length - 1];
      restFrom = path.end;
    }
    return at;
  }

  pose(caster: 0 | 1, t: number): Pose {
    const hand = this.hand(caster, t);
    const home = this.homes[caster];
    const side = caster === 0 ? -1 : 1;
    const shoulder = { x: home.x + side * 0.05 * this.o.w, y: home.y + 0.1 * this.o.h };
    // The wand points up and out, tilting with the arm and a little wrist play.
    const tilt = (0.35 * (hand.x - home.x)) / this.lengthPx + 0.08 * Math.sin(t * 3.1 + caster);
    const angle = -Math.PI / 2 + side * 0.35 + tilt;
    return { shoulder, hand, tip: { x: hand.x + this.lengthPx * Math.cos(angle), y: hand.y + this.lengthPx * Math.sin(angle) } };
  }

  // The tip's true position, for checking.
  tip(caster: 0 | 1, t: number): Pt {
    return this.pose(caster, t).tip;
  }

  // Whether the caster's wand is in the picture: held, and (when wands are
  // lowered between spells) raised from shortly before a shape to shortly after.
  wandVisible(caster: 0 | 1, t: number): boolean {
    if (!this.o.wands[caster]) return false;
    if (!this.o.lowered) return true;
    return this.paths.some((p) => p.caster === caster && t >= p.start - 0.9 && t <= p.end + 0.6);
  }

  render(t: number, fps: number, out: Float32Array) {
    const { w, h } = this.o;
    const K = 5;
    out.fill(0);
    const layer = new Float32Array(w * h);
    for (let k = 0; k < K; k++) {
      const tk = t - ((this.o.blur / fps) * k) / (K - 1);
      layer.set(this.background);
      for (const caster of [0, 1] as const) {
        const home = this.homes[caster];
        const p = this.pose(caster, tk);
        // People sway a little as they move.
        const sway = this.o.clutter ? { x: 4 * Math.sin(tk * 1.7 + caster * 2), y: 2 * Math.sin(tk * 2.3 + caster) } : { x: 0, y: 0 };
        const cx = home.x + sway.x;
        const top = home.y + 0.08 * h + sway.y;
        // Body: legs, torso, head, then the casting arm and the wand.
        rect(layer, w, cx - 0.07 * w, top, cx + 0.07 * w, h, caster ? 95 : 120);
        disk(layer, w, h, { x: cx, y: home.y - 0.02 * h + sway.y }, 0.045 * h, 175);
        if (this.o.clutter) {
          // A striped shirt, and a lanyard swinging from the neck.
          for (let k = 1; k <= 4; k++) {
            const y = top + k * 0.05 * h;
            line(layer, w, h, { x: cx - 0.065 * w, y }, { x: cx + 0.065 * w, y: y + 2 * Math.sin(tk + k) }, 2, caster ? 60 : 75);
          }
          const swing = 0.25 * Math.sin(tk * 2.6 + caster);
          const neck = { x: cx, y: top };
          line(layer, w, h, neck, { x: neck.x + Math.sin(swing) * 0.16 * h, y: neck.y + Math.cos(swing) * 0.16 * h }, 1.6, 215);
        }
        line(layer, w, h, p.shoulder, p.hand, 9, 160);
        disk(layer, w, h, p.hand, 4.5, 172);
        if (this.o.clutter) {
          for (let k = -1; k <= 1; k++) {
            const a = -Math.PI / 2 + (caster ? 0.6 : -0.6) + k * 0.35;
            line(layer, w, h, p.hand, { x: p.hand.x + 8 * Math.cos(a), y: p.hand.y + 8 * Math.sin(a) }, 2.4, 168);
          }
        }
        if (this.wandVisible(caster, tk)) line(layer, w, h, p.hand, p.tip, this.o.stickWidth, this.o.stickShade[caster]);
      }
      for (let i = 0; i < out.length; i++) out[i] += layer[i] / K;
    }
    // The camera's exposure jumps now and then.
    const exposure = this.o.clutter && Math.floor(t / 3) % 3 === 1 ? 10 : 0;
    for (let i = 0; i < out.length; i++) {
      out[i] = Math.max(0, Math.min(255, out[i] + exposure + gauss(this.r) * this.o.noise));
    }
  }
}
