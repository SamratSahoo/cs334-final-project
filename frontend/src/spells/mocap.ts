// Wands from the motion capture: each caster's wand is a Motive rigid body.
// Its position (the rigid body's pivot) is followed in the room, in metres,
// and cut into strokes like the camera's wand tip: a stroke starts when a
// resting wand moves off quickly and ends when it rests again.
//
// Which rigid bodies are wands: those whose markers lie in a line, as a
// stick's do (a drone's, a robot's or a table's spread out), whatever their
// Streaming IDs; or the ones set in Settings. The backend judges the shape
// from the markers Motive labels with each body. A body whose shape is not
// known (Motive streaming no labeled markers) is a wand once moved like one.
// A wand stays its caster's while in view; at first Caster I has the lower
// Streaming ID. A wand counts as its caster being here while Motive tracks
// it. With one player, only Caster I plays, with whichever wand was waved
// last.
//
// A finished stroke is laid flat for reading: onto the upright plane it was
// drawn in (the plane through its widest sideways spread). Every shape in the
// spellbook reads the same mirrored, so which side the plane is seen from does
// not matter; up does, and stays up.
//
// For showing, everything is seen from behind the casters, facing the way
// they face: toward the robots, or, with none in view, toward the middle of
// the room (or as set in Settings).

import type { RigidBodyPose, Tick, Vec3 } from "../types";
import type { Pt } from "./geometry";
import type { Recognition } from "./recognize";
import { readStroke } from "./strokes";

export type Facing = "auto" | "+x" | "-x" | "+z" | "-z";

export interface MocapSettings {
  wands: [number | null, number | null]; // Streaming IDs set for Caster I and II; null: found by shape; -1: none.
  facing: Facing; // Which way the casters face, in the room (Y up).
}

export const DEFAULT_MOCAP: MocapSettings = { wands: [null, null], facing: "auto" };

const UNIT = 0.25; // Metres: "a wand length", for how big and brisk a stroke must be.
const START_SPEED = 0.5; // Metres a second that start a stroke (from rest).
const STOP_SPEED = 0.17; // Under this the wand is resting.
const PAUSE_SECONDS = 0.3; // Resting this long ends a stroke.
const READY_SECONDS = 0.15; // Resting this long arms the next stroke.
const MAX_SECONDS = 6; // A stroke is cut off after this long.
const SPEED_WINDOW_MS = 100; // Speed is measured over this long.
const LOST_MS = 300; // Mid-stroke, out of Motive's view this long ends the stroke.
const GONE_MS = 1000; // Out of view this long, the caster has gone.
const WAVED_SPEED = 0.8; // A rigid body moved this fast (twice running) is a wand.
const TRAIL_MS = 1200;
const PRE_MS = 400;

// How the room is drawn on the glass (FRAME_W x FRAME_H pixels): each
// caster's half, this many pixels a metre, around where their wand has been.
const PIXELS_PER_METRE = 190;
const FOLLOW_SECONDS = 2.5;

type Sample = { p: Vec3; t: number };

export interface MocapStroke {
  caster: 0 | 1;
  points: Vec3[]; // In the room, metres.
  flat: Pt[]; // As read: laid flat, metres, x right, y down.
  startedAt: number; // ms, on the tick clock.
  endedAt: number;
  reason: "pause" | "lost" | "long";
  result: Recognition | null; // null when too small to be meant.
}

// What is known of each rigid body seen.
export interface BodyInfo {
  id: number;
  p: Vec3;
  tracked: boolean;
  seenAt: number; // ms, tick clock: last tracked.
  speed: number; // Metres a second.
  waved: boolean; // Has moved like a wand.
  wavedAt: number; // ms, tick clock: when it last did.
  line: boolean | null; // Its markers lie in a line; null: not known.
  markers: number; // The most markers Motive has fitted to it at once.
  length: number | null; // Metres along its line of markers.
  caster: 0 | 1 | null;
}

// A rigid body that is a wand, by its shape, or by how it has moved when its
// shape is not known.
export const isWand = (b: BodyInfo) => b.line === true || (b.line === null && b.waved);

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len3 = (a: Vec3) => Math.hypot(a[0], a[1], a[2]);

// One caster's wand, cut into strokes.
export class MocapCaster {
  readonly caster: 0 | 1;
  id: number | null = null;
  present = false;
  tip: Vec3 | null = null; // Last tracked position.
  speed = 0;
  armed = false;
  drawing = false;
  stroke: Vec3[] = [];
  trail: Sample[] = [];
  lastSeen = -1e12; // ms, tick clock.

  private times: number[] = [];
  private recent: Sample[] = [];
  private pre: (Sample & { slow: boolean })[] = [];
  private lastT = -1e12;
  private restFor = 0;
  private sinceRest = 1e9;
  private slowFor = 0;
  private fast = 0;
  private startedAt = 0;

  constructor(caster: 0 | 1) {
    this.caster = caster;
  }

  // A new wand (or none): start afresh.
  assign(id: number | null) {
    if (id === this.id) return;
    this.id = id;
    this.reset();
  }

  reset() {
    this.present = false;
    this.tip = null;
    this.speed = 0;
    this.armed = false;
    this.drawing = false;
    this.stroke = [];
    this.times = [];
    this.trail = [];
    this.recent = [];
    this.pre = [];
    this.restFor = 0;
    this.sinceRest = 1e9;
    this.slowFor = 0;
    this.fast = 0;
    this.lastT = -1e12;
  }

  // One tick: the wand's latest pose if Motive sent one, `now` on the tick clock (ms).
  update(body: RigidBodyPose | null, now: number, right: Vec3): MocapStroke | null {
    let done: MocapStroke | null = null;
    if (body && body.tracked && body.t * 1000 > this.lastT) done = this.move(body.p, body.t * 1000, right);
    if (this.drawing && now - this.lastSeen > LOST_MS) done = this.finish(now, "lost", right);
    this.present = this.id !== null && now - this.lastSeen < GONE_MS;
    if (!this.present) {
      this.trail = [];
      this.armed = false;
    }
    while (this.trail.length && now - this.trail[0].t > TRAIL_MS) this.trail.shift();
    return done;
  }

  private move(p: Vec3, t: number, right: Vec3): MocapStroke | null {
    const gap = t - this.lastT;
    if (gap > LOST_MS) {
      this.recent = [];
      this.pre = [];
      this.speed = 0;
    }
    this.lastT = t;
    this.lastSeen = t;
    this.tip = p;
    this.recent.push({ p, t });
    while (this.recent.length > 2 && t - this.recent[1].t >= SPEED_WINDOW_MS) this.recent.shift();
    const first = this.recent[0];
    this.speed = t > first.t ? len3(sub(p, first.p)) / ((t - first.t) / 1000) : 0;
    this.trail.push({ p, t });

    // After a gap (or at the first sighting), nothing is known of how long it rested.
    const dt = gap > LOST_MS ? 0 : Math.min(0.2, Math.max(0, gap / 1000));
    const slow = this.speed < STOP_SPEED;
    const fast = this.speed > START_SPEED;
    this.pre.push({ p, t, slow });
    while (this.pre.length && t - this.pre[0].t > PRE_MS) this.pre.shift();

    if (!this.drawing) {
      // Armed after a short rest, and for a moment after the rest ends.
      if (slow) {
        this.restFor += dt;
        this.sinceRest = 0;
        this.armed = this.restFor >= READY_SECONDS;
      } else {
        this.sinceRest += dt;
        if (this.sinceRest > 0.6) {
          this.armed = false;
          this.restFor = 0;
        }
      }
      this.fast = fast ? this.fast + 1 : 0;
      if (this.fast >= 2 && this.armed) {
        // Begin from the last resting point, so the start of the move is kept.
        let from = this.pre.length - 1;
        while (from > 0 && !this.pre[from - 1].slow) from--;
        from = Math.max(0, from - 1);
        this.stroke = this.pre.slice(from).map((q) => q.p);
        this.times = this.pre.slice(from).map((q) => q.t);
        this.startedAt = this.pre[from].t;
        this.drawing = true;
        this.slowFor = 0;
      }
      return null;
    }

    this.stroke.push(p);
    this.times.push(t);
    if (slow) {
      this.slowFor += dt;
      if (this.slowFor >= PAUSE_SECONDS) return this.finish(t, "pause", right);
    } else this.slowFor = 0;
    if ((t - this.startedAt) / 1000 > MAX_SECONDS) return this.finish(t, "long", right);
    return null;
  }

  private finish(now: number, reason: MocapStroke["reason"], right: Vec3): MocapStroke {
    const points = this.stroke;
    const times = this.times;
    this.drawing = false;
    this.stroke = [];
    this.times = [];
    this.restFor = reason === "pause" ? this.slowFor : 0;
    this.armed = reason === "pause" && this.restFor >= READY_SECONDS;
    this.fast = 0;
    const flat = layFlat(points, right);
    let result = readStroke(flat, times, UNIT, STOP_SPEED);
    if (result && reason === "lost") {
      result = {
        id: null,
        score: 0,
        detail: "The wand went out of the mocap's view mid-stroke",
        closest: result.id ?? result.closest,
      };
    }
    return { caster: this.caster, points, flat, startedAt: this.startedAt, endedAt: now, reason, result };
  }
}

// A stroke laid flat for reading: onto the upright plane through its widest
// sideways spread, x along it (turned to agree with `right` where it can),
// y down. Metres, about the stroke's middle.
export function layFlat(points: Vec3[], right: Vec3): Pt[] {
  if (!points.length) return [];
  let mx = 0;
  let my = 0;
  let mz = 0;
  for (const p of points) {
    mx += p[0];
    my += p[1];
    mz += p[2];
  }
  mx /= points.length;
  my /= points.length;
  mz /= points.length;
  let xx = 0;
  let zz = 0;
  let xz = 0;
  for (const p of points) {
    const dx = p[0] - mx;
    const dz = p[2] - mz;
    xx += dx * dx;
    zz += dz * dz;
    xz += dx * dz;
  }
  // The widest sideways direction (main axis of the spread across the floor).
  // A stroke with hardly any (a vertical line) is seen from the casters' side.
  let ax = right[0];
  let az = right[2];
  if (xx + zz > 1e-4 * points.length) {
    const angle = 0.5 * Math.atan2(2 * xz, xx - zz);
    ax = Math.cos(angle);
    az = Math.sin(angle);
    if (ax * right[0] + az * right[2] < 0) {
      ax = -ax;
      az = -az;
    }
  }
  return points.map((p) => ({ x: (p[0] - mx) * ax + (p[2] - mz) * az, y: -(p[1] - my) }));
}

// Both casters' wands, and every rigid body Motive sends.
export class MocapWands {
  settings: MocapSettings = { ...DEFAULT_MOCAP, wands: [null, null] };
  players: 1 | 2 = 2; // With one, Caster I plays alone and Caster II takes no wand.
  readonly casters: [MocapCaster, MocapCaster] = [new MocapCaster(0), new MocapCaster(1)];
  bodies = new Map<number, BodyInfo>();
  // Seen from behind the casters: the way they face, and their right (Y up, unit, level).
  forward: Vec3 = [0, 0, -1];
  right: Vec3 = [1, 0, 0];
  receiving = false;
  // Where each caster's wand is drawn around on the glass (metres: sideways, up).
  private anchors: ({ u: number; v: number } | null)[] = [null, null];
  private lastTick = 0;

  // One tick from the backend. Returns the strokes that just finished.
  update(state: Tick): MocapStroke[] {
    const now = state.t * 1000;
    const dt = this.lastTick ? Math.min(0.5, Math.max(0, (now - this.lastTick) / 1000)) : 0;
    this.lastTick = now;
    const poses = state.mocap.bodies ?? [];
    this.receiving = state.mocap.receiving;
    this.learn(poses);
    this.assign(now);
    this.face(state, dt);
    const done: MocapStroke[] = [];
    for (const caster of this.casters) {
      const pose = caster.id === null ? null : (poses.find((b) => b.id === caster.id) ?? null);
      const stroke = caster.update(pose, now, this.right);
      if (stroke) done.push(stroke);
      this.follow(caster, dt);
    }
    return done;
  }

  // How many casters are here (their wand in view).
  get present(): number {
    return this.casters.filter((c) => c.present).length;
  }

  // A point in the room as drawn on the glass, in a caster's half.
  toGlass(caster: 0 | 1, p: Vec3, frameW: number, frameH: number): Pt {
    const anchor = this.anchors[caster] ?? { u: 0, v: 1.2 };
    const u = p[0] * this.right[0] + p[2] * this.right[2];
    // Each caster in their half; one player in the middle.
    const cx = (this.players === 1 ? 0.5 : caster === 0 ? 0.25 : 0.75) * frameW;
    return { x: cx + (u - anchor.u) * PIXELS_PER_METRE, y: frameH * 0.5 - (p[1] - anchor.v) * PIXELS_PER_METRE };
  }

  reset() {
    this.bodies.clear();
    for (const caster of this.casters) caster.assign(null);
    this.anchors = [null, null];
  }

  // Each rigid body's speed, and whether it has been moved like a wand.
  private learn(poses: RigidBodyPose[]) {
    for (const pose of poses) {
      const t = pose.t * 1000;
      let info = this.bodies.get(pose.id);
      const first = !info;
      if (!info) {
        info = {
          id: pose.id,
          p: pose.p,
          tracked: pose.tracked,
          seenAt: pose.tracked ? t : -1e12,
          speed: 0,
          waved: false,
          wavedAt: -1e12,
          line: null,
          markers: 0,
          length: null,
          caster: null,
        };
        this.bodies.set(pose.id, info);
      }
      // What the backend has judged of its shape (kept while the stream lasts).
      if (pose.line !== undefined) {
        info.line = pose.line;
        info.markers = pose.markers ?? 0;
        info.length = pose.length ?? null;
      }
      if (first) continue;
      if (pose.tracked && info.tracked && t > info.seenAt) {
        const speed = len3(sub(pose.p, info.p)) / Math.max(0.005, (t - info.seenAt) / 1000);
        // Twice running, so one glitch in Motive's fit does not count.
        if (speed >= WAVED_SPEED && info.speed >= WAVED_SPEED) {
          info.waved = true;
          info.wavedAt = t;
        }
        info.speed = speed;
      }
      info.tracked = pose.tracked;
      if (pose.tracked) {
        info.p = pose.p;
        info.seenAt = t;
      }
    }
  }

  // The casters' wands: set in Settings, else found (see isWand). A caster
  // keeps their wand while it is in view and has been waved; otherwise a
  // better one is taken: one in view over one out of it, then a waved one
  // (so a stick lying on a shelf gives way to the one in a hand). At first,
  // the lower Streaming ID is Caster I's. With one player, Caster I takes
  // whichever wand in view was waved last, so either wand can be picked up.
  // Not changed mid-stroke.
  private assign(now: number) {
    if (this.casters.some((c) => c.drawing)) return;
    const solo = this.players === 1;
    const pinned: (number | null)[] = solo ? [this.settings.wands[0], -1] : [...this.settings.wands];
    const ids: (number | null)[] = pinned.map((id) => (id === null || id < 0 ? null : id));
    const taken = new Set(ids.filter((id): id is number => id !== null));
    const rank = (b: BodyInfo) => (b.tracked && now - b.seenAt < GONE_MS ? 0 : 2) + (b.waved ? 0 : 1);
    const pool = [...this.bodies.values()]
      .filter((b) => isWand(b) && !pinned.includes(b.id))
      .sort((a, b) => rank(a) - rank(b) || a.id - b.id);
    const found = ([0, 1] as const).filter((c) => pinned[c] === null);
    const current = (c: 0 | 1) => pool.find((b) => b.id === this.casters[c].id && !taken.has(b.id));
    if (solo && found.length) {
      const inHand = pool.filter((b) => rank(b) === 0).sort((a, b) => b.wavedAt - a.wavedAt)[0];
      if (inHand) {
        ids[0] = inHand.id;
        taken.add(inHand.id);
      }
    }
    for (const c of found) {
      if (ids[c] !== null) continue;
      const keep = current(c);
      if (keep && rank(keep) === 0) {
        ids[c] = keep.id;
        taken.add(keep.id);
      }
    }
    for (const c of found) {
      if (ids[c] !== null) continue;
      const keep = current(c);
      const best = pool.find((b) => !taken.has(b.id));
      const pick = keep && !(best && rank(best) < rank(keep)) ? keep : best;
      ids[c] = pick?.id ?? null;
      if (pick) taken.add(pick.id);
    }
    for (const caster of this.casters) caster.assign(ids[caster.caster]);
    for (const info of this.bodies.values()) {
      info.caster = ids[0] === info.id ? 0 : ids[1] === info.id ? 1 : null;
    }
  }

  // Which way the casters face. Only turned between strokes, slowly.
  private face(state: Tick, dt: number) {
    let target: Vec3 | null = null;
    const facing = this.settings.facing;
    if (facing !== "auto") {
      target = { "+x": [1, 0, 0], "-x": [-1, 0, 0], "+z": [0, 0, 1], "-z": [0, 0, -1] }[facing] as Vec3;
    } else {
      const wands = this.casters.filter((c) => c.present && c.tip).map((c) => c.tip!);
      if (wands.length) {
        const from = [0, 2].map((k) => wands.reduce((s, p) => s + p[k], 0) / wands.length);
        const robots = [...state.scene.drones.filter((d) => d.tracked), ...(state.scene.gita?.tracked ? [state.scene.gita] : [])];
        const to = robots.length
          ? [0, 2].map((k) => robots.reduce((s, r) => s + r.pos[k], 0) / robots.length)
          : [0, 0]; // The middle of the room.
        const dx = to[0] - from[0];
        const dz = to[1] - from[1];
        const d = Math.hypot(dx, dz);
        if (d > 0.5) target = [dx / d, 0, dz / d];
      }
    }
    if (!target || this.casters.some((c) => c.drawing)) return;
    const k = facing === "auto" ? Math.min(1, dt / 2) : 1;
    const fx = this.forward[0] + k * (target[0] - this.forward[0]);
    const fz = this.forward[2] + k * (target[2] - this.forward[2]);
    const n = Math.hypot(fx, fz) || 1;
    this.forward = [fx / n, 0, fz / n];
    // Right, seen from behind: forward x up.
    this.right = [-this.forward[2], 0, this.forward[0]];
  }

  // Keeps a caster's wand on their half of the glass, following it slowly
  // (and not at all mid-stroke, so a stroke is drawn where it was made).
  private follow(caster: MocapCaster, dt: number) {
    if (!caster.present || !caster.tip) return;
    const u = caster.tip[0] * this.right[0] + caster.tip[2] * this.right[2];
    const v = caster.tip[1];
    const anchor = this.anchors[caster.caster];
    if (!anchor) {
      this.anchors[caster.caster] = { u, v };
      return;
    }
    if (caster.drawing) return;
    const k = Math.min(1, dt / FOLLOW_SECONDS);
    anchor.u += k * (u - anchor.u);
    anchor.v += k * (v - anchor.v);
  }
}
