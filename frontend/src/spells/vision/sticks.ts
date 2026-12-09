// Finds wand-like sticks in a camera frame: straight bars that are darker or
// lighter than what is on both sides of them.
//
// The frame is looked at three sizes: full, half and quarter (a Gaussian
// pyramid). A thin stick at the back of the room shows at full size, and a
// thick or motion-blurred one held close to the camera at half or quarter
// size, where it is again a thin bar. The smaller sizes cost little. At each
// size:
//
// 1. Ridges: the second derivative across a bar is large and along it is
//    small (Hessian eigenvalues), thinned to the bar's centre line.
// 2. A bar test keeps a ridge pixel only when both sides differ from the
//    middle the same way. That throws out ordinary edges (a sleeve against a
//    wall, a table top), which have a different shade on each side.
// 3. A slowly updated picture of the empty room (the background) is kept.
//    Ridge pixels that match it are part of the room (door frames, cables,
//    shelf edges) and are ignored, even while a wand moves past them. The room
//    picture is not updated under a wand the tracker is following, so a wand
//    held still does not fade into it.
// 4. Neighbouring ridge pixels that run the same way are grown into regions
//    and fitted with straight segments.
//
// Then the same stick found at two sizes is kept once, and collinear pieces
// are joined: a stick broken by a glint or a finger, and a mid-grey stick that
// is lighter than a dark shirt and darker than the wall beside it.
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
  level: number; // The size it was found at: 0 full, 1 half, 2 quarter.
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
  maxWidth: 0.05,
  motion: 10,
  ignoreRoom: true,
};

const LEVELS = 3;
// At full size, ridges are looked for at two blurs (sigma 1 and sqrt 3), each
// pixel taking the stronger: thin sticks and slightly thicker or blurred ones.
// The smaller sizes look at one (sigma 1, in their own pixels).
const SIDES = [3.2, 4.8]; // How far out the bar test looks on each side, per blur.
const BACKGROUND_SECONDS = 4; // How fast the room picture takes in changes.
const FOREGROUND = 12; // Grey levels from the room picture that count as something new.
const MAX_POINTS = [40000, 10000, 3000]; // Ridge pixels kept, per level.
const ANGLE_TOLERANCE = (22 * Math.PI) / 180;

// Separable 5-tap binomial blur (1 4 6 4 1)/16: a Gaussian of sigma 1.
function blur5(src: Float32Array, dst: Float32Array, tmp: Float32Array, w: number, h: number) {
  const at = (row: number, x: number) => src[row + (x < 0 ? 0 : x >= w ? w - 1 : x)];
  for (let y = 0; y < h; y++) {
    const r = y * w;
    for (let x = 0; x < 2; x++) {
      tmp[r + x] = (at(r, x - 2) + at(r, x + 2) + 4 * (at(r, x - 1) + at(r, x + 1)) + 6 * src[r + x]) * 0.0625;
    }
    for (let p = r + 2, end = r + w - 2; p < end; p++) {
      tmp[p] = (src[p - 2] + src[p + 2] + 4 * (src[p - 1] + src[p + 1]) + 6 * src[p]) * 0.0625;
    }
    for (let x = w - 2; x < w; x++) {
      tmp[r + x] = (at(r, x - 2) + at(r, x + 2) + 4 * (at(r, x - 1) + at(r, x + 1)) + 6 * src[r + x]) * 0.0625;
    }
  }
  for (let y = 0; y < h; y++) {
    const m2 = Math.max(0, y - 2) * w;
    const m1 = Math.max(0, y - 1) * w;
    const c = y * w;
    const p1 = Math.min(h - 1, y + 1) * w;
    const p2 = Math.min(h - 1, y + 2) * w;
    for (let x = 0; x < w; x++) {
      dst[c + x] = (tmp[m2 + x] + tmp[p2 + x] + 4 * (tmp[m1 + x] + tmp[p1 + x]) + 6 * tmp[c + x]) * 0.0625;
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

// One size of the frame and what is worked out at it.
class Level {
  readonly w: number;
  readonly h: number;
  readonly scale: number; // Full-size pixels per pixel here.
  readonly input: Float32Array; // The frame at this size (full size: the grey frame itself).
  readonly image: Float32Array; // Blurred: what ridges are found in.
  readonly wider: Float32Array | null; // Blurred more (full size only).
  readonly which: Uint8Array; // Which blur each ridge pixel was found in.
  readonly tmp: Float32Array;
  readonly line: Float32Array; // Ridge strength.
  readonly nx: Float32Array; // Unit vector across the ridge.
  readonly ny: Float32Array;
  readonly polarity: Int8Array;
  readonly background: Float32Array;
  readonly mask: Uint8Array;
  readonly index: Int32Array;
  hasBackground = false;
  first = 0; // This level's ridge pixels, as a range in the finder's lists.
  count = 0;

  constructor(w: number, h: number, scale: number, input?: Float32Array) {
    const n = w * h;
    this.w = w;
    this.h = h;
    this.scale = scale;
    this.input = input ?? new Float32Array(n);
    this.image = new Float32Array(n);
    this.wider = scale === 1 ? new Float32Array(n) : null;
    this.which = new Uint8Array(n);
    this.tmp = new Float32Array(n);
    this.line = new Float32Array(n);
    this.nx = new Float32Array(n);
    this.ny = new Float32Array(n);
    this.polarity = new Int8Array(n);
    this.background = new Float32Array(n);
    this.mask = new Uint8Array(n);
    this.index = new Int32Array(n).fill(-1);
  }
}

export class StickFinder {
  readonly w: number;
  readonly h: number;
  settings: FinderSettings = { ...DEFAULT_FINDER };

  // Ridge pixels found in the last frame, in full-size pixels, for the debug view.
  ridgeX: Int16Array;
  ridgeY: Int16Array;
  ridgeCount = 0;
  roomCount = 0;
  segments: Segment[] = [];
  millis = 0;
  // The last frame's grey image, for drawing a mask or sampling.
  readonly gray: Float32Array;

  private levels: Level[] = [];
  private previous: Float32Array;
  private moved: Uint8Array;
  private movedWide: Uint8Array;
  private motionTmp: Uint8Array;
  // Each ridge pixel, in its own level's pixels.
  private px: Int16Array;
  private py: Int16Array;
  private ridgeMoving: Uint8Array;
  private ridgeAngle: Float32Array;
  private ridgeBar: Float32Array;
  private ridgePolarity: Int8Array;
  // Wands being followed: the room picture is not updated under them.
  private held: { a: { x: number; y: number }; b: { x: number; y: number } }[] = [];
  private hasPrevious = false;
  private lastT = 0;

  constructor(w: number, h: number) {
    this.w = w;
    this.h = h;
    const n = w * h;
    this.gray = new Float32Array(n);
    this.previous = new Float32Array(n);
    this.moved = new Uint8Array(n);
    this.movedWide = new Uint8Array(n);
    this.motionTmp = new Uint8Array(n);
    let lw = w;
    let lh = h;
    for (let k = 0; k < LEVELS; k++) {
      if (k > 0) {
        lw = Math.floor(lw / 2);
        lh = Math.floor(lh / 2);
        if (lw < 16 || lh < 16) break;
      }
      this.levels.push(new Level(lw, lh, 1 << k, k === 0 ? this.gray : undefined));
    }
    const total = MAX_POINTS.reduce((a, b) => a + b, 0);
    this.ridgeX = new Int16Array(total);
    this.ridgeY = new Int16Array(total);
    this.px = new Int16Array(total);
    this.py = new Int16Array(total);
    this.ridgeMoving = new Uint8Array(total);
    this.ridgeAngle = new Float32Array(total);
    this.ridgeBar = new Float32Array(total);
    this.ridgePolarity = new Int8Array(total);
  }

  // Sticks the tracker is following, so a resting wand does not fade away.
  hold(sticks: { a: { x: number; y: number }; b: { x: number; y: number } }[]) {
    this.held = sticks;
  }

  // Forget the background, e.g. after the camera moved.
  reset() {
    for (const level of this.levels) level.hasBackground = false;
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
    const { h, settings } = this;
    const dt = this.lastT ? Math.min(0.5, Math.max(0.001, (tMs - this.lastT) / 1000)) : 1 / 30;
    this.lastT = tMs;

    // The pyramid: each size is the one above, blurred, at every other pixel.
    for (let k = 0; k < this.levels.length; k++) {
      const level = this.levels[k];
      if (k > 0) {
        const above = this.levels[k - 1];
        const { w, h: lh, input } = level;
        for (let y = 0; y < lh; y++) {
          const from = 2 * y * above.w;
          for (let x = 0; x < w; x++) input[y * w + x] = above.image[from + 2 * x];
        }
      }
      blur5(level.input, level.image, level.tmp, level.w, level.h);
      if (level.wider) {
        // Two more passes: sigma sqrt(3).
        blur5(level.image, level.wider, level.tmp, level.w, level.h);
        blur5(level.wider, level.wider, level.tmp, level.w, level.h);
      }
    }
    this.findMotion();
    let total = 0;
    let room = 0;
    const pieces: Segment[] = [];
    for (let k = 0; k < this.levels.length; k++) {
      const level = this.levels[k];
      this.findRidges(level);
      level.first = total;
      room += this.thinAndTest(level, k, dt, total);
      total += level.count;
      for (const piece of this.group(level)) {
        // Too wide is an arm or a table edge, not a wand.
        if (piece.width <= settings.maxWidth * h) pieces.push(piece);
      }
    }
    this.ridgeCount = total;
    this.roomCount = room;
    this.segments = join(pieces).filter(
      (s) => s.length >= settings.minLength * h && s.length <= settings.maxLength * h && s.width <= settings.maxWidth * h,
    );
    this.millis = performance.now() - started;
    return this.segments;
  }

  private findMotion() {
    const { w, h, previous, moved, movedWide } = this;
    const fine = this.levels[0].image;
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
      const d = fine[p] - previous[p] - shift;
      moved[p] = d > threshold || d < -threshold ? 1 : 0;
    }
    previous.set(fine);
    // Widen by 3 pixels each way: a stick's own pixels sit between where it was and is.
    const r = 3;
    const tmp = this.motionTmp;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let run = -1e9;
      for (let x = 0; x < w; x++) {
        if (moved[row + x]) run = x;
        tmp[row + x] = x - run <= r ? 1 : 0;
      }
      run = 1e9;
      for (let x = w - 1; x >= 0; x--) {
        if (moved[row + x]) run = x;
        if (run - x <= r) tmp[row + x] = 1;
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

  private findRidges(level: Level) {
    const { w, h, line, nx, ny, polarity, which } = level;
    line.fill(0);
    const floor = 0.3 * this.settings.contrast;
    const images = level.wider ? [level.image, level.wider] : [level.image];
    for (let k = 0; k < images.length; k++) {
      const b = images[k];
      const norm = k === 0 ? 1 : 3; // Sigma squared, so the two blurs compare fairly.
      const least = floor / norm;
      for (let y = 2; y < h - 2; y++) {
        for (let x = 2, p = y * w + 2; x < w - 2; x++, p++) {
          const c = b[p];
          const dxx = b[p - 1] - 2 * c + b[p + 1];
          const dyy = b[p - w] - 2 * c + b[p + w];
          const dxy = (b[p - w - 1] + b[p + w + 1] - b[p - w + 1] - b[p + w - 1]) * 0.25;
          const d = dxx - dyy;
          // |l1| - |l2| is at most |l1 - l2| = sqrt(d² + 4 dxy²), itself at most
          // |d| + 2|dxy|: most of the picture is ruled out without a square root.
          if ((d < 0 ? -d : d) + 2 * (dxy < 0 ? -dxy : dxy) <= least) continue;
          const half = (dxx + dyy) / 2;
          const root = Math.sqrt(0.25 * d * d + dxy * dxy);
          const l1 = half + root;
          const l2 = half - root;
          const bigIsL1 = Math.abs(l1) >= Math.abs(l2);
          const big = bigIsL1 ? l1 : l2;
          const v = norm * (Math.abs(big) - Math.abs(bigIsL1 ? l2 : l1));
          if (v <= floor || v <= line[p]) continue;
          line[p] = v;
          which[p] = k;
          // Across the ridge is the eigenvector of the larger eigenvalue.
          let ex = dxy;
          let ey = big - dxx;
          const fx = big - dyy;
          if (ex * ex + ey * ey < fx * fx + dxy * dxy) {
            ex = fx;
            ey = dxy;
          }
          const length = Math.sqrt(ex * ex + ey * ey) || 1;
          nx[p] = ex / length;
          ny[p] = ey / length;
          polarity[p] = big > 0 ? -1 : 1;
        }
      }
    }
  }

  // Thins one level's ridges to centre lines, keeps the bar-like ones that are
  // not part of the room, and updates its room picture. Returns how many ridge
  // pixels were the room's.
  private thinAndTest(level: Level, k: number, dt: number, first: number): number {
    const { w, h, line, polarity, image, background, scale, which } = level;
    const { movedWide, settings } = this;
    const W = this.w;
    // The room picture follows the frame slowly, after taking out any
    // whole-frame brightness change.
    if (!level.hasBackground) {
      background.set(image);
      level.hasBackground = true;
    }
    let shift = 0;
    let samples = 0;
    for (let p = 0; p < image.length; p += 7) {
      shift += image[p] - background[p];
      samples++;
    }
    shift /= samples;
    const rate = Math.min(1, dt / BACKGROUND_SECONDS);
    const floor = 0.3 * settings.contrast;
    const limit = first + (MAX_POINTS[k] ?? 0);
    let count = first;
    let roomCount = 0;
    const edge = Math.ceil(SIDES[SIDES.length - 1]) + 1;
    for (let y = edge; y < h - edge; y++) {
      for (let x = edge, p = y * w + edge; x < w - edge; x++, p++) {
        const v = line[p];
        if (v <= floor) continue;
        const nx = level.nx[p];
        const ny = level.ny[p];
        const ox = Math.round(nx);
        const oy = Math.round(ny);
        if (line[p + oy * w + ox] > v || line[p - oy * w - ox] >= v) continue;
        const b = which[p] ? level.wider! : image;
        const side = SIDES[which[p]];
        const c = b[p];
        const left = sample(b, w, h, x + nx * side, y + ny * side);
        const right = sample(b, w, h, x - nx * side, y - ny * side);
        const bar = polarity[p] > 0 ? Math.min(c - left, c - right) : Math.min(left - c, right - c);
        if (bar < settings.contrast) continue;
        // Part of the room: it looks as the room always has here.
        if (settings.ignoreRoom && Math.abs(image[p] - background[p] - shift) < FOREGROUND) {
          roomCount++;
          continue;
        }
        if (count >= limit) continue;
        this.px[count] = x;
        this.py[count] = y;
        this.ridgeX[count] = x * scale;
        this.ridgeY[count] = y * scale;
        this.ridgeMoving[count] = movedWide[Math.min(this.h - 1, y * scale) * W + Math.min(W - 1, x * scale)];
        // The direction along the ridge, 0 to pi.
        let ang = Math.atan2(-nx, ny);
        if (ang < 0) ang += Math.PI;
        if (ang >= Math.PI) ang -= Math.PI;
        this.ridgeAngle[count] = ang;
        this.ridgeBar[count] = bar;
        this.ridgePolarity[count] = polarity[p];
        count++;
      }
    }
    level.count = count - first;
    const under = this.heldMask(level);
    for (let p = 0; p < image.length; p++) {
      if (!under[p]) background[p] += rate * (image[p] - shift - background[p]);
    }
    return roomCount;
  }

  // Pixels near a wand being followed, where the room picture is left alone.
  private heldMask(level: Level): Uint8Array {
    const { w, h, scale, mask } = level;
    mask.fill(0);
    const r = Math.max(2, 4 / scale + 1);
    for (const held of this.held) {
      const a = { x: held.a.x / scale, y: held.a.y / scale };
      const b = { x: held.b.x / scale, y: held.b.y / scale };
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

  private group(level: Level): Segment[] {
    const { w, index } = level;
    const { px, py, ridgeAngle, ridgeBar } = this;
    const first = level.first;
    const end = first + level.count;
    for (let i = first; i < end; i++) index[py[i] * w + px[i]] = i;

    const order = Array.from({ length: level.count }, (_, i) => first + i).sort((a, b) => ridgeBar[b] - ridgeBar[a]);
    const used = new Uint8Array(level.count);
    const region: number[] = [];
    const pieces: Segment[] = [];
    for (const seed of order) {
      if (used[seed - first]) continue;
      used[seed - first] = 1;
      region.length = 0;
      region.push(seed);
      let sc = Math.cos(2 * ridgeAngle[seed]);
      let ss = Math.sin(2 * ridgeAngle[seed]);
      let regionAngle = ridgeAngle[seed];
      for (let head = 0; head < region.length; head++) {
        const q = region[head];
        const qx = px[q];
        const qy = py[q];
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) {
            if (!dx && !dy) continue;
            const j = index[(qy + dy) * w + qx + dx];
            if (j < 0 || used[j - first]) continue;
            if (angleGap(ridgeAngle[j], regionAngle) > ANGLE_TOLERANCE) continue;
            used[j - first] = 1;
            region.push(j);
            sc += Math.cos(2 * ridgeAngle[j]);
            ss += Math.sin(2 * ridgeAngle[j]);
            regionAngle = 0.5 * Math.atan2(ss, sc);
          }
        }
      }
      if (region.length < 5) continue;
      const piece = this.fit(region, level);
      if (piece) pieces.push(piece);
    }
    for (let i = first; i < end; i++) index[py[i] * w + px[i]] = -1;
    return pieces;
  }

  // A straight segment through a region, if the region is thin and dense
  // enough, in full-size pixels.
  private fit(region: number[], level: Level): Segment | null {
    const { px, py, ridgeBar, ridgeMoving, ridgePolarity } = this;
    let mx = 0;
    let my = 0;
    for (const i of region) {
      mx += px[i];
      my += py[i];
    }
    mx /= region.length;
    my /= region.length;
    let xx = 0;
    let yy = 0;
    let xy = 0;
    for (const i of region) {
      const dx = px[i] - mx;
      const dy = py[i] - my;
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
      const dx = px[i] - mx;
      const dy = py[i] - my;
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
    const s = level.scale;
    const x1 = (mx + ux * lo) * s;
    const y1 = (my + uy * lo) * s;
    const x2 = (mx + ux * hi) * s;
    const y2 = (my + uy * hi) * s;
    const polarity = bright >= 0 ? 1 : -1;
    return {
      x1,
      y1,
      x2,
      y2,
      length: length * s,
      width: this.widthOf(x1, y1, x2, y2, polarity, Math.max(9, 6 * s)),
      contrast: bar / region.length,
      moving: moving / region.length,
      points: region.length * s,
      polarity,
      fill: Math.min(1, region.length / length),
      level: Math.log2(s),
    };
  }

  // How wide the bar is at half its contrast, the middle of a few cuts across
  // it, measured on the sharpest picture (full size).
  private widthOf(x1: number, y1: number, x2: number, y2: number, polarity: number, R: number): number {
    const { w, h } = this;
    const fine = this.levels[0].image;
    const len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const nx = -(y2 - y1) / len;
    const ny = (x2 - x1) / len;
    const profile = new Float32Array(2 * R + 1);
    const widths: number[] = [];
    const near = Math.max(2, Math.round(R / 4));
    for (const f of [0.25, 0.5, 0.75]) {
      const cx = x1 + (x2 - x1) * f;
      const cy = y1 + (y2 - y1) * f;
      for (let o = -R; o <= R; o++) profile[o + R] = polarity * sample(fine, w, h, cx + nx * o, cy + ny * o);
      let peak = R;
      for (let o = R - near; o <= R + near; o++) if (profile[o] > profile[peak]) peak = o;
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
}

// Joins pieces of one stick: found at two sizes, broken by blur, a glint or a
// finger, or lighter than one background and darker than the next.
function join(pieces: Segment[]): Segment[] {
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

// One segment from two collinear pieces (a the longer), or null.
function joinPair(a: Segment, b: Segment): Segment | null {
  const ux = (a.x2 - a.x1) / a.length;
  const uy = (a.y2 - a.y1) / a.length;
  if (angleGap(Math.atan2(uy, ux), Math.atan2(b.y2 - b.y1, b.x2 - b.x1)) > (10 * Math.PI) / 180) return null;
  const off1 = Math.abs(-(b.x1 - a.x1) * uy + (b.y1 - a.y1) * ux);
  const off2 = Math.abs(-(b.x2 - a.x1) * uy + (b.y2 - a.y1) * ux);
  // A thick stick's centre line, found at a small size, is a pixel or two out.
  const tolerance = Math.max(3, 0.4 * Math.max(a.width, b.width));
  if (Math.max(off1, off2) > tolerance) return null;
  const t1 = (b.x1 - a.x1) * ux + (b.y1 - a.y1) * uy;
  const t2 = (b.x2 - a.x1) * ux + (b.y2 - a.y1) * uy;
  const bLo = Math.min(t1, t2);
  const bHi = Math.max(t1, t2);
  const gap = Math.max(bLo - a.length, -bHi, 0);
  if (a.polarity !== b.polarity) {
    // Mostly on top of each other: one stick, and the shorter is a glint or a
    // seam on it. Keep the longer.
    const overlap = Math.min(a.length, bHi) - Math.max(0, bLo);
    if (overlap >= 0.6 * b.length) return a;
    // End to end: a mid-grey stick passing from a dark background to a light
    // one. Only when they line up closely.
    if (gap > Math.max(4, 0.1 * (a.length + b.length)) || Math.max(off1, off2) > Math.max(2.5, 0.25 * a.width)) return null;
  } else if (gap > Math.max(6, 0.35 * (a.length + b.length))) return null;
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
    level: a.level,
  };
}
