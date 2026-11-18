// Finds wand-like sticks in a camera frame: thin, straight bars that are
// darker or lighter than what is on both sides of them.
//
// 1. Ridges: the second derivative across a thin bar is large and along it is
//    small (Hessian eigenvalues at two blur scales, for thin and thicker or
//    motion-blurred sticks), thinned to their centre lines.
// 2. A bar test keeps a ridge pixel only when both sides differ from the
//    middle the same way. That throws out ordinary edges (a sleeve against a
//    wall, a table top), which have a different shade on each side.
// 3. A slowly updated picture of the empty room (the background) is kept.
//    Ridge pixels that match it are part of the room (door frames, cables,
//    shelf edges) and are ignored, even while a wand moves past them. The room
//    picture is not updated under a wand the tracker is following, so a wand
//    held still does not fade into it.
// 4. Neighbouring ridge pixels that run the same way are grown into regions
//    and fitted with straight segments; collinear pieces are joined.
//
// Everything runs on a small greyscale frame (480 x 270 by default).

export interface Segment {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  length: number;
  width: number; // Pixels across, at half contrast.
  contrast: number; // Mean bar contrast, grey levels (0-255).
  moving: number; // Fraction of its pixels that changed since the last frame.
  points: number;
  polarity: 1 | -1; // Lighter (1) or darker (-1) than its surroundings.
  fill: number; // Share of its length with bar pixels on it (a solid stick is near 1).
}

export interface FinderSettings {
  contrast: number; // Least bar contrast, in grey levels.
  minLength: number; // Shortest stick, as a fraction of the frame height.
  maxLength: number; // Longest stick, as a fraction of the frame height.
  maxWidth: number; // Widest stick, as a fraction of the frame height (an arm is wider).
  motion: number; // Grey-level change that counts as movement.
  ignoreRoom: boolean; // Ignore lines that belong to the room.
}

export const DEFAULT_FINDER: FinderSettings = {
  contrast: 9,
  minLength: 0.07,
  maxLength: 0.75,
  maxWidth: 0.026,
  motion: 10,
  ignoreRoom: true,
};

const SIGMAS = [1.0, 1.7];
const SIDES = [3.2, 4.8]; // How far out the bar test looks on each side, per scale.
const BACKGROUND_SECONDS = 4; // How fast the room picture takes in changes.
const FOREGROUND = 12; // Grey levels from the room picture that count as something new.
const MAX_POINTS = 40000;
const ANGLE_TOLERANCE = (22 * Math.PI) / 180;

function kernel(sigma: number): Float32Array {
  const r = Math.ceil(sigma * 3);
  const k = new Float32Array(2 * r + 1);
  let sum = 0;
  for (let i = -r; i <= r; i++) {
    k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma));
    sum += k[i + r];
  }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return k;
}

// Separable Gaussian blur, edges clamped.
function blur(src: Float32Array, dst: Float32Array, tmp: Float32Array, w: number, h: number, k: Float32Array) {
  const r = (k.length - 1) / 2;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) {
        let xx = x + i;
        if (xx < 0) xx = 0;
        else if (xx >= w) xx = w - 1;
        s += src[row + xx] * k[i + r];
      }
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -r; i <= r; i++) {
        let yy = y + i;
        if (yy < 0) yy = 0;
        else if (yy >= h) yy = h - 1;
        s += tmp[yy * w + x] * k[i + r];
      }
      dst[y * w + x] = s;
    }
  }
}

function sample(img: Float32Array, w: number, h: number, x: number, y: number): number {
  if (x < 0) x = 0;
  else if (x > w - 1.001) x = w - 1.001;
  if (y < 0) y = 0;
  else if (y > h - 1.001) y = h - 1.001;
  const x0 = x | 0;
  const y0 = y | 0;
  const fx = x - x0;
  const fy = y - y0;
  const p = y0 * w + x0;
  return (
    img[p] * (1 - fx) * (1 - fy) + img[p + 1] * fx * (1 - fy) + img[p + w] * (1 - fx) * fy + img[p + w + 1] * fx * fy
  );
}

const angleGap = (a: number, b: number) => {
  let d = Math.abs(a - b) % Math.PI;
  return d > Math.PI / 2 ? Math.PI - d : d;
};

export class StickFinder {
  readonly w: number;
  readonly h: number;
  settings: FinderSettings = { ...DEFAULT_FINDER };

  // Ridge pixels found in the last frame, for the debug view.
  ridgeX: Int16Array;
  ridgeY: Int16Array;
  ridgeMoving: Uint8Array;
  ridgeCount = 0;
  roomCount = 0;
  segments: Segment[] = [];
  millis = 0;
  // The last frame's grey image, for drawing a mask or sampling.
  readonly gray: Float32Array;

  private fine: Float32Array;
  private coarse: Float32Array;
  private previous: Float32Array;
  private tmp: Float32Array;
  private line: Float32Array;
  private along: Float32Array;
  private polarity: Int8Array;
  private scale: Uint8Array;
  private moved: Uint8Array;
  private movedWide: Uint8Array;
  private background: Float32Array;
  private mask: Uint8Array;
  private hasBackground = false;
  private index: Int32Array;
  private ridgeAngle: Float32Array;
  private ridgeBar: Float32Array;
  private ridgePolarity: Int8Array;
  private kernels = SIGMAS.map(kernel);
  // Wands being followed: the room picture is not updated under them.
  private held: { a: { x: number; y: number }; b: { x: number; y: number } }[] = [];
  private hasPrevious = false;
  private lastT = 0;

  constructor(w: number, h: number) {
    this.w = w;
    this.h = h;
    const n = w * h;
    this.gray = new Float32Array(n);
    this.fine = new Float32Array(n);
    this.coarse = new Float32Array(n);
    this.previous = new Float32Array(n);
    this.tmp = new Float32Array(n);
    this.line = new Float32Array(n);
    this.along = new Float32Array(n);
    this.polarity = new Int8Array(n);
    this.scale = new Uint8Array(n);
    this.moved = new Uint8Array(n);
    this.movedWide = new Uint8Array(n);
    this.background = new Float32Array(n);
    this.mask = new Uint8Array(n);
    this.index = new Int32Array(n).fill(-1);
    this.ridgeX = new Int16Array(MAX_POINTS);
    this.ridgeY = new Int16Array(MAX_POINTS);
    this.ridgeMoving = new Uint8Array(MAX_POINTS);
    this.ridgeAngle = new Float32Array(MAX_POINTS);
    this.ridgeBar = new Float32Array(MAX_POINTS);
    this.ridgePolarity = new Int8Array(MAX_POINTS);
  }

  // Sticks the tracker is following, so a resting wand does not fade away.
  hold(sticks: { a: { x: number; y: number }; b: { x: number; y: number } }[]) {
    this.held = sticks;
  }

  // Forget the background, e.g. after the camera moved.
  reset() {
    this.hasBackground = false;
    this.hasPrevious = false;
  }

  // RGBA pixels of a w x h frame, as from getImageData.
  processRGBA(rgba: Uint8ClampedArray, tMs: number): Segment[] {
    const g = this.gray;
    for (let p = 0, k = 0; p < g.length; p++, k += 4) g[p] = 0.299 * rgba[k] + 0.587 * rgba[k + 1] + 0.114 * rgba[k + 2];
    return this.process(tMs);
  }

  // Uses this.gray, already filled.
  process(tMs: number): Segment[] {
    const started = performance.now();
    const { w, h, settings } = this;
    const dt = this.lastT ? Math.min(0.5, Math.max(0.001, (tMs - this.lastT) / 1000)) : 1 / 30;
    this.lastT = tMs;

    blur(this.gray, this.fine, this.tmp, w, h, this.kernels[0]);
    blur(this.gray, this.coarse, this.tmp, w, h, this.kernels[1]);
    this.findMotion();
    this.findRidges();
    this.thinAndTest(dt);
    this.segments = this.group().filter(
      (s) => s.length >= settings.minLength * h && s.length <= settings.maxLength * h && s.width <= settings.maxWidth * h,
    );
    this.millis = performance.now() - started;
    return this.segments;
  }

  private findMotion() {
    const { w, h, fine, previous, moved, movedWide } = this;
    const n = w * h;
    if (!this.hasPrevious) {
      previous.set(fine);
      this.hasPrevious = true;
      moved.fill(0);
      movedWide.fill(0);
      return;
    }
    // Take out a whole-frame brightness change (auto exposure) first.
    let shift = 0;
    let count = 0;
    for (let p = 0; p < n; p += 7) {
      shift += fine[p] - previous[p];
      count++;
    }
    shift /= count;
    const threshold = this.settings.motion;
    for (let p = 0; p < n; p++) {
      moved[p] = Math.abs(fine[p] - previous[p] - shift) > threshold ? 1 : 0;
    }
    previous.set(fine);
    // Widen by 3 pixels each way: a stick's own pixels sit between where it was and is.
    const r = 3;
    const tmp = this.tmp;
    for (let y = 0; y < h; y++) {
      let run = -1e9;
      for (let x = 0; x < w; x++) {
        if (moved[y * w + x]) run = x;
        tmp[y * w + x] = x - run <= r ? 1 : 0;
      }
      run = 1e9;
      for (let x = w - 1; x >= 0; x--) {
        if (moved[y * w + x]) run = x;
        if (run - x <= r) tmp[y * w + x] = 1;
      }
    }
    for (let x = 0; x < w; x++) {
      let run = -1e9;
      for (let y = 0; y < h; y++) {
        if (tmp[y * w + x]) run = y;
        movedWide[y * w + x] = y - run <= r ? 1 : 0;
      }
      run = 1e9;
      for (let y = h - 1; y >= 0; y--) {
        if (tmp[y * w + x]) run = y;
        if (run - y <= r) movedWide[y * w + x] = 1;
      }
    }
  }

  private findRidges() {
    const { w, h, line, along, polarity, scale } = this;
    line.fill(0);
    const floor = 0.3 * this.settings.contrast;
    for (let s = 0; s < SIGMAS.length; s++) {
      const b = s === 0 ? this.fine : this.coarse;
      const norm = SIGMAS[s] * SIGMAS[s];
      for (let y = 2; y < h - 2; y++) {
        for (let x = 2; x < w - 2; x++) {
          const p = y * w + x;
          const c = b[p];
          const dxx = b[p - 1] - 2 * c + b[p + 1];
          const dyy = b[p - w] - 2 * c + b[p + w];
          const dxy = (b[p - w - 1] + b[p + w + 1] - b[p - w + 1] - b[p + w - 1]) / 4;
          const half = (dxx + dyy) / 2;
          const root = Math.sqrt(((dxx - dyy) / 2) ** 2 + dxy * dxy);
          const l1 = half + root;
          const l2 = half - root;
          const bigIsL1 = Math.abs(l1) >= Math.abs(l2);
          const big = bigIsL1 ? l1 : l2;
          const v = norm * (Math.abs(big) - Math.abs(bigIsL1 ? l2 : l1));
          if (v <= floor || v <= line[p]) continue;
          line[p] = v;
          // theta points across a dark line (l1 > 0) and along a bright one.
          const theta = 0.5 * Math.atan2(2 * dxy, dxx - dyy);
          along[p] = bigIsL1 ? theta + Math.PI / 2 : theta;
          polarity[p] = big > 0 ? -1 : 1;
          scale[p] = s;
        }
      }
    }
  }

  private thinAndTest(dt: number) {
    const { w, h, line, along, polarity, scale, movedWide, background, fine, settings } = this;
    // The room picture follows the frame slowly, after taking out any
    // whole-frame brightness change.
    if (!this.hasBackground) {
      background.set(fine);
      this.hasBackground = true;
    }
    let shift = 0;
    let samples = 0;
    for (let p = 0; p < fine.length; p += 7) {
      shift += fine[p] - background[p];
      samples++;
    }
    shift /= samples;
    const rate = Math.min(1, dt / BACKGROUND_SECONDS);
    const floor = 0.3 * settings.contrast;
    let count = 0;
    let roomCount = 0;
    for (let y = 4; y < h - 4; y++) {
      for (let x = 4; x < w - 4; x++) {
        const p = y * w + x;
        const v = line[p];
        if (v <= floor) continue;
        const a = along[p];
        const nx = -Math.sin(a);
        const ny = Math.cos(a);
        const ox = Math.round(nx);
        const oy = Math.round(ny);
        if (line[p + oy * w + ox] > v || line[p - oy * w - ox] >= v) continue;
        const s = scale[p];
        const b = s === 0 ? this.fine : this.coarse;
        const d = SIDES[s];
        const c = b[p];
        const left = sample(b, w, h, x + nx * d, y + ny * d);
        const right = sample(b, w, h, x - nx * d, y - ny * d);
        const bar = polarity[p] > 0 ? Math.min(c - left, c - right) : Math.min(left - c, right - c);
        if (bar < settings.contrast) continue;
        // Part of the room: it looks as the room always has here.
        const isRoom = settings.ignoreRoom && Math.abs(fine[p] - background[p] - shift) < FOREGROUND;
        if (isRoom) {
          roomCount++;
          continue;
        }
        if (count >= MAX_POINTS) continue;
        this.ridgeX[count] = x;
        this.ridgeY[count] = y;
        this.ridgeMoving[count] = movedWide[p];
        let ang = a % Math.PI;
        if (ang < 0) ang += Math.PI;
        this.ridgeAngle[count] = ang;
        this.ridgeBar[count] = bar;
        this.ridgePolarity[count] = polarity[p];
        count++;
      }
    }
    this.ridgeCount = count;
    this.roomCount = roomCount;
    const under = this.heldMask();
    for (let p = 0; p < fine.length; p++) {
      if (!under[p]) background[p] += rate * (fine[p] - shift - background[p]);
    }
  }

  // Pixels within a few of a wand being followed, where the room picture is
  // left alone.
  private heldMask(): Uint8Array {
    const { w, h } = this;
    const mask = this.mask;
    mask.fill(0);
    const r = 4;
    for (const { a, b } of this.held) {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len2 = dx * dx + dy * dy || 1;
      const x0 = Math.max(0, Math.floor(Math.min(a.x, b.x) - r));
      const x1 = Math.min(w - 1, Math.ceil(Math.max(a.x, b.x) + r));
      const y0 = Math.max(0, Math.floor(Math.min(a.y, b.y) - r));
      const y1 = Math.min(h - 1, Math.ceil(Math.max(a.y, b.y) + r));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const t = Math.max(0, Math.min(1, ((x - a.x) * dx + (y - a.y) * dy) / len2));
          if (Math.hypot(x - (a.x + t * dx), y - (a.y + t * dy)) <= r) mask[y * w + x] = 1;
        }
      }
    }
    return mask;
  }

  private group(): Segment[] {
    const { w, index, ridgeX, ridgeY, ridgeAngle, ridgeBar } = this;
    const count = this.ridgeCount;
    for (let i = 0; i < count; i++) index[ridgeY[i] * w + ridgeX[i]] = i;

    const order = Array.from({ length: count }, (_, i) => i).sort((a, b) => ridgeBar[b] - ridgeBar[a]);
    const used = new Uint8Array(count);
    const region: number[] = [];
    const pieces: Segment[] = [];
    for (const seed of order) {
      if (used[seed]) continue;
      used[seed] = 1;
      region.length = 0;
      region.push(seed);
      let sc = Math.cos(2 * ridgeAngle[seed]);
      let ss = Math.sin(2 * ridgeAngle[seed]);
      let regionAngle = ridgeAngle[seed];
      for (let head = 0; head < region.length; head++) {
        const q = region[head];
        const qx = ridgeX[q];
        const qy = ridgeY[q];
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            if (!dx && !dy) continue;
            const j = index[(qy + dy) * w + qx + dx];
            if (j < 0 || used[j]) continue;
            if (angleGap(ridgeAngle[j], regionAngle) > ANGLE_TOLERANCE) continue;
            used[j] = 1;
            region.push(j);
            sc += Math.cos(2 * ridgeAngle[j]);
            ss += Math.sin(2 * ridgeAngle[j]);
            regionAngle = 0.5 * Math.atan2(ss, sc);
          }
        }
      }
      if (region.length < 5) continue;
      const piece = this.fit(region);
      // Too wide is an arm or a table edge, not a wand.
      if (piece && piece.width <= this.settings.maxWidth * this.h) pieces.push(piece);
    }
    for (let i = 0; i < count; i++) index[ridgeY[i] * w + ridgeX[i]] = -1;
    return this.join(pieces);
  }

  // A straight segment through a region, if the region is thin and dense enough.
  private fit(region: number[]): Segment | null {
    const { ridgeX, ridgeY, ridgeBar, ridgeMoving, ridgePolarity } = this;
    let mx = 0;
    let my = 0;
    for (const i of region) {
      mx += ridgeX[i];
      my += ridgeY[i];
    }
    mx /= region.length;
    my /= region.length;
    let xx = 0;
    let yy = 0;
    let xy = 0;
    for (const i of region) {
      const dx = ridgeX[i] - mx;
      const dy = ridgeY[i] - my;
      xx += dx * dx;
      yy += dy * dy;
      xy += dx * dy;
    }
    xx /= region.length;
    yy /= region.length;
    xy /= region.length;
    const angle = 0.5 * Math.atan2(2 * xy, xx - yy);
    const ux = Math.cos(angle);
    const uy = Math.sin(angle);
    let lo = Infinity;
    let hi = -Infinity;
    let across = 0;
    let bar = 0;
    let moving = 0;
    let bright = 0;
    for (const i of region) {
      const dx = ridgeX[i] - mx;
      const dy = ridgeY[i] - my;
      const t = dx * ux + dy * uy;
      const o = -dx * uy + dy * ux;
      if (t < lo) lo = t;
      if (t > hi) hi = t;
      across += o * o;
      bar += ridgeBar[i];
      moving += ridgeMoving[i];
      bright += ridgePolarity[i];
    }
    const length = hi - lo + 1;
    const wobble = Math.sqrt(across / region.length);
    if (wobble > 1.6 || region.length < 0.35 * length) return null;
    const x1 = mx + ux * lo;
    const y1 = my + uy * lo;
    const x2 = mx + ux * hi;
    const y2 = my + uy * hi;
    const polarity = bright >= 0 ? 1 : -1;
    return {
      x1,
      y1,
      x2,
      y2,
      length,
      width: this.widthOf(x1, y1, x2, y2, polarity),
      contrast: bar / region.length,
      moving: moving / region.length,
      points: region.length,
      polarity,
      fill: Math.min(1, region.length / length),
    };
  }

  // How wide the bar is at half its contrast, the middle of a few cuts across it.
  private widthOf(x1: number, y1: number, x2: number, y2: number, polarity: number): number {
    const { w, h, fine } = this;
    const len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const nx = -(y2 - y1) / len;
    const ny = (x2 - x1) / len;
    const R = 9;
    const profile = new Float32Array(2 * R + 1);
    const widths: number[] = [];
    for (const f of [0.25, 0.5, 0.75]) {
      const cx = x1 + (x2 - x1) * f;
      const cy = y1 + (y2 - y1) * f;
      for (let o = -R; o <= R; o++) profile[o + R] = polarity * sample(fine, w, h, cx + nx * o, cy + ny * o);
      let peak = R;
      for (let o = R - 2; o <= R + 2; o++) if (profile[o] > profile[peak]) peak = o;
      const outside = Math.max(
        (profile[0] + profile[1] + profile[2]) / 3,
        (profile[2 * R] + profile[2 * R - 1] + profile[2 * R - 2]) / 3,
      );
      if (profile[peak] - outside < 3) continue;
      const half = (profile[peak] + outside) / 2;
      let left = peak;
      while (left > 0 && profile[left - 1] > half) left--;
      let right = peak;
      while (right < 2 * R && profile[right + 1] > half) right++;
      // Sub-pixel crossings on each side.
      const l = left > 0 ? left - (profile[left] - half) / (profile[left] - profile[left - 1] || 1) : left;
      const r = right < 2 * R ? right + (profile[right] - half) / (profile[right] - profile[right + 1] || 1) : right;
      widths.push(r - l);
    }
    if (!widths.length) return 0;
    widths.sort((a, b) => a - b);
    return widths[Math.floor(widths.length / 2)];
  }

  // Joins pieces of one stick broken by blur, a glint or a finger.
  private join(pieces: Segment[]): Segment[] {
    pieces.sort((a, b) => b.length - a.length);
    for (let i = 0; i < pieces.length; i++) {
      let j = i + 1;
      while (j < pieces.length) {
        const joined = joinPair(pieces[i], pieces[j]);
        if (joined) {
          pieces[i] = joined;
          pieces.splice(j, 1);
          j = i + 1;
        } else j++;
      }
    }
    return pieces;
  }
}

// One segment from two collinear pieces with a small gap, or null.
function joinPair(a: Segment, b: Segment): Segment | null {
  const ux = (a.x2 - a.x1) / a.length;
  const uy = (a.y2 - a.y1) / a.length;
  if (a.polarity !== b.polarity) return null;
  if (angleGap(Math.atan2(uy, ux), Math.atan2(b.y2 - b.y1, b.x2 - b.x1)) > (10 * Math.PI) / 180) return null;
  const off1 = Math.abs(-(b.x1 - a.x1) * uy + (b.y1 - a.y1) * ux);
  const off2 = Math.abs(-(b.x2 - a.x1) * uy + (b.y2 - a.y1) * ux);
  if (Math.max(off1, off2) > 3) return null;
  const t1 = (b.x1 - a.x1) * ux + (b.y1 - a.y1) * uy;
  const t2 = (b.x2 - a.x1) * ux + (b.y2 - a.y1) * uy;
  const bLo = Math.min(t1, t2);
  const bHi = Math.max(t1, t2);
  const gap = Math.max(bLo - a.length, -bHi, 0);
  if (gap > Math.max(6, 0.35 * (a.length + b.length))) return null;
  const lo = Math.min(0, bLo);
  const hi = Math.max(a.length, bHi);
  const points = a.points + b.points;
  return {
    x1: a.x1 + ux * lo,
    y1: a.y1 + uy * lo,
    x2: a.x1 + ux * hi,
    y2: a.y1 + uy * hi,
    length: hi - lo,
    width: Math.max(a.width, b.width),
    contrast: (a.contrast * a.points + b.contrast * b.points) / points,
    moving: (a.moving * a.points + b.moving * b.points) / points,
    points,
    polarity: a.polarity,
    fill: Math.min(1, points / (hi - lo)),
  };
}
