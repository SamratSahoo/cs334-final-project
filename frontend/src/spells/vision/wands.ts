// Follows each caster's wand from frame to frame and cuts its tip's path
// into strokes: a stroke starts when a resting wand moves off quickly and ends
// when it rests again. Each finished stroke goes to the shape recogniser.
//
// A wand has to earn its place. Each caster's side of the picture can hold
// several stick-like things at once (a wand, but also a lanyard, a stripe on
// a shirt, a strap), and each is followed on its own. Something new is only
// "tentative" until it has been seen in most of the next few frames, at a
// steady length and with the same look (darker or lighter than its
// surroundings, the same width). Of the confirmed ones, the caster's wand is
// the one that has been waved: moved faster than a lanyard swings or a
// person sways. It stays the wand, even when held still, until it is lost or
// something else is clearly being waved instead. Only that wand is shown and
// can cast; until one is waved, the caster has no wand in view.
//
// Which stick is whose: with body tracking, the stick that starts at that
// person's hand; without it, Caster 1 picks up sticks on the left half of the
// (mirrored) picture and Caster 2 on the right, and each then keeps its own.
// Which end is the tip: the end away from the hand, or, without body
// tracking, the end that swings further (a wand turns about its grip).

import { bounds, dist, OneEuro, type Pt } from "../geometry";
import { recognize, type Recognition } from "../recognize";
import type { Segment } from "./sticks";

export interface Hand {
  p: Pt;
  visibility: number;
}

// One person from body tracking, in frame pixels.
export interface Anchor {
  hands: Hand[];
  scale: number; // Shoulder width.
}

export interface TrackSettings {
  startSpeed: number; // Stick lengths a second that start a stroke.
  stopSpeed: number; // Under this the wand is resting.
  pauseSeconds: number; // Resting this long ends a stroke.
  readySeconds: number; // Resting this long arms the next stroke.
  maxSeconds: number; // A stroke is cut off after this long.
  handFallback: boolean; // Mid-stroke, bridge a blurred-out wand with the hand (needs body tracking).
  confirmFrames: number; // A new wand must be seen in this many of the next 8 frames.
  acquireLength: number; // A new wand must be at least this long, as a share of the frame height.
  minSeen: number; // A stroke counts only if the wand was seen in this share of its frames.
  waved: number; // Speed (stick lengths a second) that shows a stick is being used as a wand.
}

export const DEFAULT_TRACK: TrackSettings = {
  startSpeed: 2.0,
  stopSpeed: 0.7,
  pauseSeconds: 0.3,
  readySeconds: 0.15,
  maxSeconds: 6,
  handFallback: true,
  confirmFrames: 6,
  acquireLength: 0.1,
  minSeen: 0.6,
  waved: 2.5,
};

export type TrackState = "none" | "tentative" | "confirmed";

export interface StrokeDone {
  caster: 0 | 1;
  points: Pt[];
  startedAt: number; // ms
  endedAt: number; // ms
  reason: "pause" | "lost" | "long";
  result: Recognition | null; // null when the stroke was too small to be meant.
}

interface Choice {
  segment: Segment;
  score: number;
  tipFirst: boolean; // The segment's first end is the tip.
}

const LOST_MS = 350; // A confirmed wand unseen this long is gone.
const DRAW_LOST_MS = 800; // Mid-stroke a fast wand blurs out; the stroke bridges a gap this long.
const TENTATIVE_LOST_MS = 150; // A tentative wand must keep showing up.
const CONFIRM_WINDOW = 8; // Frames in which a new wand must keep showing up.
const SETTLE_MS = 250; // A wand must be confirmed this long before it can start a stroke.
const TRAIL_MS = 1200;
const SPEED_WINDOW_MS = 150; // Speed is measured over this long, so jitter averages out.
const HOLD_MS = 5000; // A wand resting longer than this may fade into the background.
const LINE_MIN = 1.1; // Shortest line spell, in stick lengths.
const LINE_SPEED = 3; // A line spell's top speed, in stick lengths a second.
const NEAR_STOP = 1.6; // Under this many times the resting speed counts as a near-stop.
const PER_CASTER = 8; // Stick-like things followed at once on each caster's side.
const PACE_WINDOW_MS = 200; // Movement is judged over this long: a real wave keeps going.
const ACTIVITY_SECONDS = 6; // How long a burst of waving is remembered.
const SWEEP_MS = 1500; // Waving must carry the stick most of its length within this long.

const mix = (a: Pt, b: Pt, f: number): Pt => ({ x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f });

export class WandTrack {
  readonly caster: 0 | 1;
  settings: TrackSettings;

  state: TrackState = "none";
  // The stick as last seen: tip, then grip.
  ends: [Pt, Pt] | null = null;
  lastSeen = -1e9;
  length = 0; // The stick's length in pixels, learnt from clear views of it.
  source: "stick" | "hand" | "none" = "none";
  quality = 0; // Share of recent frames the wand was seen in.
  activity = 0; // Fastest recent movement, stick lengths a second, fading over a few seconds.

  // The smoothed tip and its speed (pixels a second). Confirmed wands only.
  tip: Pt | null = null;
  speed = 0;
  armed = false;
  drawing = false;
  stroke: Pt[] = [];
  trail: { x: number; y: number; t: number }[] = [];

  // What this wand looks like, learnt while it is followed.
  private polarity = 0; // > 0 lighter than its surroundings, < 0 darker.
  private width = 0;
  private seen: number[] = []; // 1 or 0 for each recent frame.
  private lengths: number[] = []; // Lengths seen while tentative.
  private confirmedAt = 0;
  private velocity: Pt = { x: 0, y: 0 }; // Of the stick's middle.
  pace = 0; // True movement over the last moment, stick lengths a second.
  private history: { t: number; middle: Pt; dir: Pt; whole: boolean }[] = [];
  private fastRun = 0; // Sightings in a row moving at waving speed.
  private sweep: { x: number; y: number; t: number }[] = []; // Recent positions of the stick's middle.
  // Sideways swing of each end (along the stick is mostly detection jitter).
  private swing: [number, number] = [0, 0];
  private lengthVotes = 0; // Frames in a row the stick has looked longer than expected.
  private fx = new OneEuro(2.0, 0.015);
  private fy = new OneEuro(2.0, 0.015);
  private tipAt = -1e9;
  private handOffset: Pt | null = null;
  // Recent tip positions as seen (unsmoothed, so sharp corners stay sharp).
  private pre: { x: number; y: number; t: number; slow: boolean }[] = [];
  private recent: { x: number; y: number; t: number }[] = [];
  private times: number[] = [];
  private strokeFrames = 0;
  private strokeSeen = 0;
  private broken = false;
  private lastRaw: { p: Pt; t: number } | null = null;
  private fast = 0;
  private restFor = 0;
  private sinceRest = 1e9;
  private slowFor = 0;
  private startedAt = 0;
  private movedAt = -1e9;
  private restUnit = 30; // The stick-length unit last used for "resting", pixels.

  constructor(caster: 0 | 1, settings: TrackSettings) {
    this.caster = caster;
    this.settings = settings;
  }

  private lostMs() {
    if (this.state === "tentative") return TENTATIVE_LOST_MS;
    return this.drawing ? DRAW_LOST_MS : LOST_MS;
  }

  // Where the stick should be now: the last one slid along by its middle's
  // velocity (never turned, so a guess cannot flip tip and grip).
  private predicted(now: number): [Pt, Pt] | null {
    if (this.state === "none" || !this.ends || now - this.lastSeen > this.lostMs()) return null;
    const dt = Math.min(0.1, (now - this.lastSeen) / 1000);
    const [tip, grip] = this.ends;
    const dx = this.velocity.x * dt;
    const dy = this.velocity.y * dt;
    return [
      { x: tip.x + dx, y: tip.y + dy },
      { x: grip.x + dx, y: grip.y + dy },
    ];
  }

  // Candidate sticks for this caster, best first.
  candidates(segments: Segment[], now: number, frame: { w: number; h: number }, anchor: Anchor | null): Choice[] {
    const out: Choice[] = [];
    const guess = this.predicted(now);
    for (const segment of segments) {
      const a = { x: segment.x1, y: segment.y1 };
      const b = { x: segment.x2, y: segment.y2 };
      let tipFirst: boolean | null = null;

      if (!guess) {
        // Something new: it has to look clearly like a wand, and be moving.
        if (segment.moving < 0.3) continue;
        if (segment.length < this.settings.acquireLength * frame.h) continue;
        if (segment.length < 5 * Math.max(1.5, segment.width)) continue;
        if (segment.fill < 0.5) continue;
      }
      if (anchor) {
        let da = Infinity;
        let db = Infinity;
        for (const hand of anchor.hands) {
          if (hand.visibility < 0.4) continue;
          da = Math.min(da, dist(a, hand.p));
          db = Math.min(db, dist(b, hand.p));
        }
        const reach = 0.55 * anchor.scale + 8;
        if (Math.min(da, db) > reach) continue;
        if (Math.abs(da - db) < 0.4 * segment.length) continue;
        tipFirst = da > db;
      } else if (!guess) {
        const mid = (a.x + b.x) / 2;
        if ((mid < frame.w / 2) !== (this.caster === 0)) continue;
      }

      let score =
        Math.min(1.5, segment.contrast / 30) *
        Math.min(1, segment.length / (0.18 * frame.h)) *
        (0.35 + 0.65 * segment.moving);

      if (guess) {
        // Compare with the predicted stick as a whole, so a stick seen only in
        // part still matches. Its direction says which end is the tip.
        const [tip, grip] = guess;
        const along = { x: tip.x - grip.x, y: tip.y - grip.y };
        const span = Math.hypot(along.x, along.y) || 1;
        const v = { x: a.x - b.x, y: a.y - b.y };
        const cos = (v.x * along.x + v.y * along.y) / (span * (Math.hypot(v.x, v.y) || 1));
        const turn = Math.acos(Math.min(1, Math.abs(cos)));
        // Sideways from the predicted stick's line; along it, they need only
        // overlap, so a stick now seen longer or shorter (a hand over its grip,
        // a shelf edge across it) still matches.
        const ux = along.x / span;
        const uy = along.y / span;
        const off = (Math.abs(-(a.x - grip.x) * uy + (a.y - grip.y) * ux) + Math.abs(-(b.x - grip.x) * uy + (b.y - grip.y) * ux)) / 2;
        const ta = (a.x - grip.x) * ux + (a.y - grip.y) * uy;
        const tb = (b.x - grip.x) * ux + (b.y - grip.y) * uy;
        const slack = 0.5 * Math.max(this.length, 12);
        if (Math.min(Math.max(ta, tb), span + slack) - Math.max(Math.min(ta, tb), -slack) <= 0) continue;
        // How far it may have gone. A stick that has just moved shows as
        // changed pixels, and may have gone a fair way; one that has not may
        // only have shifted a little, so a still stripe cannot be mistaken
        // for its neighbour.
        const gap = Math.max(0, (now - this.lastSeen) / 1000 - 0.1);
        const still = Math.max(4, 0.08 * this.length);
        const gate =
          segment.moving >= 0.4
            ? Math.max(still, 0.35 * this.length) + 0.06 * this.speed + 0.6 * this.speed * gap
            : still;
        if (off > 2 * gate || turn > 0.9) continue;
        score *= Math.exp(-0.5 * ((off / gate) ** 2 + (turn / 0.4) ** 2));
        // The same wand keeps its look: one clearly darker than what is
        // behind it does not turn into one that is lighter.
        if (this.polarity * segment.polarity < 0) {
          if (Math.abs(this.polarity) > 0.6) continue;
          score *= 0.25;
        }
        if (this.width > 0 && segment.width > 0) {
          const ratio = Math.max(segment.width, this.width) / Math.min(segment.width, this.width);
          if (ratio > 2) score *= 0.4;
        }
        if (tipFirst === null) tipFirst = cos > 0;
      }
      if (tipFirst === null) tipFirst = a.y <= b.y; // A wand is usually held tip up.
      out.push({ segment, score, tipFirst });
    }
    return out.sort((x, y) => y.score - x.score);
  }

  // One frame: the chosen stick (or none), and this caster's body if known.
  observe(choice: Choice | null, now: number, frameH: number, anchor: Anchor | null): StrokeDone | null {
    // Gone for too long (checked before anything new is taken in, so a stick
    // that turns up later starts afresh as a new, tentative wand).
    let lost: StrokeDone | null = null;
    if (this.state !== "none" && now - this.lastSeen > this.lostMs()) {
      if (this.drawing) lost = this.finish(now, "lost", frameH);
      this.forget();
    }
    if (choice) this.see(choice, now, anchor);
    if (this.state === "none") return lost;
    this.seen.push(choice ? 1 : 0);
    if (this.seen.length > CONFIRM_WINDOW) this.seen.shift();
    this.quality += 0.1 * ((choice ? 1 : 0) - this.quality);

    if (this.state === "tentative") {
      if (this.seen.reduce((a, b) => a + b, 0) >= this.settings.confirmFrames && this.steadyLength()) {
        this.state = "confirmed";
        this.confirmedAt = now;
        this.quality = Math.max(this.quality, 0.8);
      }
      return lost;
    }
    // A wand that keeps vanishing is not being seen reliably: let it go.
    if (!this.drawing && this.quality < 0.3) {
      this.forget();
      return lost;
    }

    let raw: Pt | null = null;
    if (choice && this.ends) {
      raw = this.ends[0];
      this.source = "stick";
    } else if (this.drawing && anchor && this.settings.handFallback && now - this.lastSeen > 120 && this.handOffset && this.ends) {
      // A fast wand can blur out of sight for a moment: carry the stroke on
      // with the hand that held it, keeping the tip's offset.
      const hand = nearestHand(anchor, this.ends[1]);
      if (hand) {
        raw = { x: hand.p.x + this.handOffset.x, y: hand.p.y + this.handOffset.y };
        this.source = "hand";
      }
    } else if (now - this.lastSeen > 100) {
      this.source = "none";
    }
    if (this.drawing) {
      this.strokeFrames++;
      if (choice) this.strokeSeen++;
    }
    if (!raw) {
      return lost;
    }
    return this.move(raw, now, frameH) ?? lost;
  }

  // Takes in a sighting of the stick: its ends, length, look and motion.
  private see(choice: Choice, now: number, anchor: Anchor | null) {
    const s = choice.segment;
    const a = { x: s.x1, y: s.y1 };
    const b = { x: s.x2, y: s.y2 };
    let [tip, grip] = choice.tipFirst ? [a, b] : [b, a];
    const guess = this.predicted(now);
    const dt = Math.max(0.005, (now - this.lastSeen) / 1000);
    if (!guess || !this.ends) {
      this.state = "tentative";
      this.velocity = { x: 0, y: 0 };
      this.swing = [0, 0];
      this.length = s.length;
      this.lengths = [];
      this.seen = [];
      this.polarity = s.polarity;
      this.width = s.width;
      this.quality = 0;
      this.activity = 0;
      this.pace = 0;
      this.fastRun = 0;
      this.sweep = [mix(tip, grip, 0.5)].map((p) => ({ ...p, t: now }));
      this.history = [{ t: now, middle: mix(tip, grip, 0.5), dir: { x: (tip.x - grip.x) / (s.length || 1), y: (tip.y - grip.y) / (s.length || 1) }, whole: true }];
    } else {
      // Seen in part, or run together with a line behind it: keep the end
      // that matches, rebuild the other from the stick's known length. A new
      // length is believed only once it has been seen for a while.
      const ratio = s.length / (this.length || 1);
      const ux = (tip.x - grip.x) / (s.length || 1);
      const uy = (tip.y - grip.y) / (s.length || 1);
      const tipOk = dist(tip, guess[0]) < 0.35 * this.length;
      const gripOk = dist(grip, guess[1]) < 0.35 * this.length;
      const odd = ratio < 0.75 || ratio > 1.3;
      this.lengthVotes = odd && ratio > 1 ? this.lengthVotes + 1 : 0;
      if (odd && this.lengthVotes < 6) {
        if (gripOk && !tipOk) tip = { x: grip.x + ux * this.length, y: grip.y + uy * this.length };
        else if (tipOk && !gripOk) grip = { x: tip.x - ux * this.length, y: tip.y - uy * this.length };
      }
      const len = dist(tip, grip) || 1;
      const nx = -(tip.y - grip.y) / len;
      const ny = (tip.x - grip.x) / len;
      const moveTip = Math.abs((tip.x - this.ends[0].x) * nx + (tip.y - this.ends[0].y) * ny);
      const moveGrip = Math.abs((grip.x - this.ends[1].x) * nx + (grip.y - this.ends[1].y) * ny);
      const before = mix(this.ends[0], this.ends[1], 0.5);
      const middle = mix(tip, grip, 0.5);
      this.velocity = mix(this.velocity, { x: (middle.x - before.x) / dt, y: (middle.y - before.y) / dt }, 0.5);
      this.history.push({ t: now, middle, dir: { x: ux, y: uy }, whole: !odd && tipOk && gripOk });
      while (this.history.length > 2 && now - this.history[1].t >= PACE_WINDOW_MS) this.history.shift();
      this.pace = this.measurePace(now);
      const keep = Math.exp(-dt / 1.5);
      this.swing = [this.swing[0] * keep + moveTip, this.swing[1] * keep + moveGrip];
      if (!odd) this.length += 0.2 * (s.length - this.length);
      else if (this.lengthVotes >= 6) this.length = s.length;
      this.polarity += 0.2 * (s.polarity - this.polarity);
      if (s.width > 0) this.width += 0.2 * (s.width - this.width);
      // Waving is fast movement kept up for a few frames, that carries the
      // whole stick across most of its own length: a swinging lanyard or a
      // body's sway moves in place, and a glitch lasts one frame.
      this.fastRun = this.pace >= this.settings.waved ? this.fastRun + 1 : 0;
      this.sweep.push({ x: middle.x, y: middle.y, t: now });
      while (this.sweep.length && now - this.sweep[0].t > SWEEP_MS) this.sweep.shift();
      const box = bounds(this.sweep);
      const swept = Math.hypot(box.w, box.h) >= 0.8 * this.length;
      this.activity *= Math.exp(-dt / ACTIVITY_SECONDS);
      if (this.fastRun >= 3 && swept) this.activity = Math.max(this.activity, this.pace);
    }
    if (this.state === "tentative") this.lengths.push(s.length);
    this.ends = [tip, grip];
    this.lastSeen = now;
    // Without a hand to go by, the end that swings further sideways is the
    // tip. It takes clear evidence to switch.
    if (!anchor && !this.drawing && this.swing[1] > 1.6 * this.swing[0] + 0.6 * this.length) {
      this.ends = [grip, tip];
      this.swing = [this.swing[1], this.swing[0]];
      this.fx.reset();
      this.fy.reset();
      this.recent = [];
    }
    if (anchor) {
      const hand = nearestHand(anchor, this.ends[1]);
      if (hand) this.handOffset = { x: this.ends[0].x - hand.p.x, y: this.ends[0].y - hand.p.y };
    }
  }

  // How far the stick truly moved over the last moment: sideways and by
  // turning, which a stick seen only in part still shows truly, and along
  // itself only when seen whole both times (where the ends of a part-seen
  // stick land is mostly noise). Stick lengths a second.
  private measurePace(now: number): number {
    const then = this.history[0];
    const last = this.history[this.history.length - 1];
    const span = (now - then.t) / 1000;
    if (span < 0.08) return this.pace;
    const shift = { x: last.middle.x - then.middle.x, y: last.middle.y - then.middle.y };
    const sideways = Math.abs(-shift.x * then.dir.y + shift.y * then.dir.x);
    const lengthwise = then.whole && last.whole ? Math.abs(shift.x * then.dir.x + shift.y * then.dir.y) : 0;
    const turned = Math.acos(Math.min(1, Math.abs(last.dir.x * then.dir.x + last.dir.y * then.dir.y)));
    return (sideways + lengthwise + (turned * this.length) / 2) / span / Math.max(this.length, 12);
  }

  // Most of the tentative sightings agree on the length (a real stick does;
  // flickering bits of clutter do not).
  private steadyLength(): boolean {
    if (this.lengths.length < 4) return false;
    const sorted = this.lengths.slice().sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const close = this.lengths.filter((l) => Math.abs(l - median) <= 0.3 * median).length;
    return close >= 0.7 * this.lengths.length;
  }

  // Back to no wand at all.
  private forget() {
    this.state = "none";
    this.ends = null;
    this.source = "none";
    this.tip = null;
    this.speed = 0;
    this.armed = false;
    this.drawing = false;
    this.stroke = [];
    this.times = [];
    this.trail = [];
    this.seen = [];
    this.lengths = [];
    this.quality = 0;
    this.handOffset = null;
    this.lastRaw = null;
    this.fx.reset();
    this.fy.reset();
    this.recent = [];
    this.pre = [];
  }

  // The wand while it rests after moving lately, so the finder keeps it from
  // fading into the background. Not while it moves: a moving wand stands out
  // anyway, and room lines it passes over must stay ignored.
  held(now: number): [Pt, Pt] | null {
    const resting = !this.drawing && this.speed < this.settings.stopSpeed * this.restUnit;
    return this.state === "confirmed" && this.source === "stick" && resting && now - this.movedAt < HOLD_MS ? this.ends : null;
  }

  private move(raw: Pt, now: number, frameH: number): StrokeDone | null {
    const gap = now - this.tipAt;
    const stale = this.drawing ? DRAW_LOST_MS : LOST_MS;
    if (!this.tip || gap > stale) {
      this.fx.reset();
      this.fy.reset();
      this.speed = 0;
      this.recent = [];
    }
    // A tip cannot jump across the picture between two frames: if it seems
    // to, something else was taken for the wand, and this stroke is unsound.
    if (this.drawing && this.lastRaw && now - this.lastRaw.t < 120) {
      const leap = dist(raw, this.lastRaw.p);
      if (leap > 1.2 * this.length + 15) this.broken = true;
    }
    this.lastRaw = { p: raw, t: now };
    const p = { x: this.fx.filter(raw.x, now), y: this.fy.filter(raw.y, now) };
    this.recent.push({ x: p.x, y: p.y, t: now });
    while (this.recent.length > 2 && now - this.recent[1].t >= SPEED_WINDOW_MS) this.recent.shift();
    const first = this.recent[0];
    this.speed = now > first.t ? dist(p, first) / ((now - first.t) / 1000) : 0;
    this.tip = p;
    this.tipAt = now;
    this.trail.push({ x: p.x, y: p.y, t: now });
    while (this.trail.length && now - this.trail[0].t > TRAIL_MS) this.trail.shift();

    const dt = Math.min(0.2, Math.max(0, gap / 1000));
    const unit = this.unit(frameH);
    this.restUnit = unit;
    const slow = this.speed < this.settings.stopSpeed * unit;
    const fast = this.speed > this.settings.startSpeed * unit;

    if (!slow) this.movedAt = now;
    this.pre.push({ x: raw.x, y: raw.y, t: now, slow });
    while (this.pre.length && now - this.pre[0].t > 400) this.pre.shift();

    if (!this.drawing) {
      // Armed after a short rest, and for a moment after the rest ends.
      if (slow) {
        this.restFor += dt;
        this.sinceRest = 0;
        this.armed = this.restFor >= this.settings.readySeconds;
      } else {
        this.sinceRest += dt;
        if (this.sinceRest > 0.6) {
          this.armed = false;
          this.restFor = 0;
        }
      }
      this.fast = fast ? this.fast + 1 : 0;
      const settled = now - this.confirmedAt >= SETTLE_MS;
      if (this.fast >= 2 && this.armed && settled) {
        // Begin from the last resting point, so the start of the move is kept.
        let from = this.pre.length - 1;
        while (from > 0 && !this.pre[from - 1].slow) from--;
        from = Math.max(0, from - 1);
        this.stroke = this.pre.slice(from).map((q) => ({ x: q.x, y: q.y }));
        this.times = this.pre.slice(from).map((q) => q.t);
        this.startedAt = this.pre[from].t;
        this.drawing = true;
        this.slowFor = 0;
        this.strokeFrames = this.stroke.length;
        this.strokeSeen = this.stroke.length;
        this.broken = false;
      }
      return null;
    }

    this.stroke.push({ x: raw.x, y: raw.y });
    this.times.push(now);
    if (slow) {
      this.slowFor += dt;
      if (this.slowFor >= this.settings.pauseSeconds) return this.finish(now, "pause", frameH);
    } else this.slowFor = 0;
    if ((now - this.startedAt) / 1000 > this.settings.maxSeconds) return this.finish(now, "long", frameH);
    return null;
  }

  // The distance that sets how fast is fast: the stick's own length (with a
  // floor, so a stick seen end-on does not make every twitch "fast").
  private unit(frameH: number) {
    return Math.max(this.length, 0.08 * frameH);
  }

  private finish(now: number, reason: StrokeDone["reason"], frameH: number): StrokeDone {
    const points = median5(this.stroke);
    const times = this.times;
    const seenShare = this.strokeFrames ? this.strokeSeen / this.strokeFrames : 0;
    const broken = this.broken;
    this.drawing = false;
    this.stroke = [];
    this.times = [];
    this.broken = false;
    this.restFor = reason === "pause" ? this.slowFor : 0;
    this.armed = reason === "pause" && this.restFor >= this.settings.readySeconds;
    this.fast = 0;
    const unit = this.unit(frameH);
    let result = read(points, times, unit);
    // Not read reliably: the wand was mostly out of sight, or something else
    // was taken for it partway through.
    if (result && (broken || seenShare < this.settings.minSeen)) {
      result = {
        id: null,
        score: 0,
        detail: broken ? "The wand jumped: something else was taken for it" : "The wand was not seen clearly enough",
        closest: result.id ?? result.closest,
      };
      return { caster: this.caster, points, startedAt: this.startedAt, endedAt: now, reason, result };
    }
    // Not a shape as a whole: perhaps a move into place ran into the shape
    // (or a move away ran on after it) without a clear pause. Try the part
    // after, then before, each near-stop, longest first.
    if (result && !result.id && points.length >= 12) {
      const cuts = nearStops(points, times, NEAR_STOP * this.settings.stopSpeed * unit);
      const parts = [
        ...cuts.map((i) => [i, points.length] as const),
        ...cuts.map((i) => [0, i + 1] as const),
      ].sort((a, b) => b[1] - b[0] - (a[1] - a[0]));
      for (const [from, to] of parts) {
        const part = read(points.slice(from, to), times.slice(from, to), unit);
        if (part?.id) {
          result = { ...part, detail: `${part.detail} (part of a longer move)` };
          break;
        }
      }
    }
    return { caster: this.caster, points, startedAt: this.startedAt, endedAt: now, reason, result };
  }

}

// Reads one stroke, or null when it is too small to be a spell. A line spell
// is a long, brisk swipe; a short or calm straight move is just the wand
// being moved somewhere.
function read(points: Pt[], times: number[], unit: number): Recognition | null {
  const box = bounds(points);
  if (points.length < 4 || Math.hypot(box.w, box.h) < 0.9 * unit) return null;
  const result = recognize(points);
  if (result.id === "hline" || result.id === "vline") {
    if (Math.max(box.w, box.h) < LINE_MIN * unit) {
      return { id: null, score: 0, detail: "Too short for a line", closest: result.id };
    }
    if (peakSpeed(points, times) < LINE_SPEED * unit) {
      return { id: null, score: 0, detail: "Too slow for a line: swipe briskly", closest: result.id };
    }
  }
  return result;
}

// Places inside a stroke where the wand nearly stopped (slowest moments
// under the limit), away from its ends.
function nearStops(points: Pt[], times: number[], limit: number): number[] {
  const n = points.length;
  const speed = points.map((_, i) => {
    const a = Math.max(0, i - 1);
    const b = Math.min(n - 1, i + 1);
    const dt = (times[b] - times[a]) / 1000;
    return dt > 0 ? dist(points[a], points[b]) / dt : 0;
  });
  const cuts: number[] = [];
  for (let i = Math.floor(n * 0.15); i < Math.ceil(n * 0.85); i++) {
    if (speed[i] < limit && speed[i] <= speed[i - 1] && speed[i] <= speed[i + 1]) cuts.push(i);
  }
  return cuts;
}

// Each point replaced by the middle of it and its two neighbours each side,
// in x and y separately: drops one-frame glitches, keeps corners.
function median5(points: Pt[]): Pt[] {
  if (points.length < 5) return points.slice();
  const mid = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
  return points.map((_, i) => {
    const lo = Math.max(0, i - 2);
    const hi = Math.min(points.length - 1, i + 2);
    const xs: number[] = [];
    const ys: number[] = [];
    for (let j = lo; j <= hi; j++) {
      xs.push(points[j].x);
      ys.push(points[j].y);
    }
    return { x: mid(xs), y: mid(ys) };
  });
}

// Fastest movement over any tenth of a second, pixels a second.
function peakSpeed(points: Pt[], times: number[]): number {
  let best = 0;
  let j = 0;
  for (let i = 0; i < points.length; i++) {
    while (j < i && times[i] - times[j + 1] >= 100) j++;
    const dt = (times[i] - times[j]) / 1000;
    if (dt >= 0.09) best = Math.max(best, dist(points[i], points[j]) / dt);
  }
  return best;
}

function nearestHand(anchor: Anchor, to: Pt): Hand | null {
  let best: Hand | null = null;
  let bestD = Infinity;
  for (const hand of anchor.hands) {
    if (hand.visibility < 0.4) continue;
    const d = dist(hand.p, to);
    if (d < bestD) {
      bestD = d;
      best = hand;
    }
  }
  return best;
}

// Both casters' wands. Each caster's side keeps a few stick-like things in
// view; the one that has been waved is that caster's wand.
export class Wands {
  settings: TrackSettings = { ...DEFAULT_TRACK };
  private pools: [WandTrack[], WandTrack[]] = [[], []];
  private elected: [WandTrack | null, WandTrack | null] = [null, null];
  private idle: [WandTrack, WandTrack] = [new WandTrack(0, this.settings), new WandTrack(1, this.settings)];

  // The caster's wand, if one is in view.
  wand(caster: 0 | 1): WandTrack | null {
    return this.elected[caster];
  }

  // Everything else being followed on the caster's side (for the debug view).
  others(caster: 0 | 1): WandTrack[] {
    return this.pools[caster].filter((t) => t !== this.elected[caster]);
  }

  update(segments: Segment[], now: number, frame: { w: number; h: number }, anchors: [Anchor | null, Anchor | null]): StrokeDone[] {
    const all = [...this.pools[0], ...this.pools[1], ...this.idle];
    for (const track of all) track.settings = this.settings;

    // Things already followed claim their sticks first, best match first,
    // so each keeps its own: a wand passing a lanyard does not take it over.
    // A wand gets a slight preference when two match about as well.
    const claims: { track: WandTrack; choice: Choice; rank: number }[] = [];
    for (const caster of [0, 1] as const) {
      for (const track of this.pools[caster]) {
        const bonus = track === this.elected[caster] ? 1.25 : track.state === "confirmed" ? 1.1 : 1;
        for (const choice of track.candidates(segments, now, frame, anchors[caster])) {
          claims.push({ track, choice, rank: bonus * choice.score });
        }
      }
    }
    claims.sort((a, b) => b.rank - a.rank);
    const given = new Map<WandTrack, Choice>();
    const taken = new Set<Segment>();
    for (const { track, choice } of claims) {
      if (given.has(track) || taken.has(choice.segment)) continue;
      given.set(track, choice);
      taken.add(choice.segment);
    }
    // New stick-like things start being followed.
    for (const caster of [0, 1] as const) {
      const free = segments.filter((s) => !taken.has(s));
      for (const choice of this.idle[caster].candidates(free, now, frame, anchors[caster])) {
        if (this.pools[caster].length >= PER_CASTER) break;
        if (taken.has(choice.segment)) continue;
        const track = new WandTrack(caster, this.settings);
        this.pools[caster].push(track);
        given.set(track, choice);
        taken.add(choice.segment);
      }
    }

    const done: StrokeDone[] = [];
    for (const caster of [0, 1] as const) {
      for (const track of this.pools[caster]) {
        const stroke = track.observe(given.get(track) ?? null, now, frame.h, anchors[caster]);
        if (!stroke) continue;
        // Only the caster's wand casts. But drawing a clean, recognisable
        // spell is the best proof of being a wand (a lanyard cannot draw a
        // square): a stick that just did makes itself the wand, unless the
        // wand is busy drawing too.
        const wand = this.elected[caster];
        if (track !== wand && stroke.result?.id && track.state === "confirmed" && !wand?.drawing) {
          this.elected[caster] = track;
        }
        if (track === this.elected[caster]) done.push(stroke);
      }
      this.pools[caster] = this.pools[caster].filter((t) => t.state !== "none");
      if (this.elected[caster] && this.elected[caster]!.state !== "confirmed") this.elected[caster] = null;
      this.elect(caster, this.settings.acquireLength * frame.h);
    }
    return done;
  }

  // The caster's wand is the confirmed stick that has been waved. It keeps
  // the part until it is lost, or something else is being waved while it
  // rests.
  private elect(caster: 0 | 1, shortest: number) {
    const current = this.elected[caster];
    let best: WandTrack | null = null;
    for (const track of this.pools[caster]) {
      if (track === current || track.state !== "confirmed" || track.activity < this.settings.waved) continue;
      if (track.length < shortest) continue; // A short bit of clutter looks fast for its size.
      if (!best || track.activity > best.activity) best = track;
    }
    if (!best) return;
    const resting = current && !current.drawing && current.pace < 0.5;
    const wavedNow = best.pace >= this.settings.waved;
    if (!current || (resting && (wavedNow || best.activity > 1.5 * current.activity + 1))) {
      this.elected[caster] = best;
    }
  }

  // Sticks the finder should not let fade into the background.
  held(now: number): { a: Pt; b: Pt }[] {
    const out: { a: Pt; b: Pt }[] = [];
    for (const track of this.elected) {
      const ends = track?.held(now);
      if (ends) out.push({ a: ends[0], b: ends[1] });
    }
    return out;
  }

  reset() {
    this.pools = [[], []];
    this.elected = [null, null];
  }
}
