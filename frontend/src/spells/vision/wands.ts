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
// one that has been waved: moved faster than a lanyard swings or a person
// sways. Of several, the most prominent (the clearest and longest: a wand
// stands out more than a crease in a sleeve or between fingers). It stays the
// wand, even when held still, until it is lost or something clearly more
// wand-like is being waved instead. Only that wand is shown and can cast;
// until one is waved, the caster has no wand in view.
//
// Which stick is whose: with body tracking, the stick that starts at that
// person's hand; without it, Caster 1 picks up sticks on the left half of the
// (mirrored) picture and Caster 2 on the right, and each then keeps its own.
// Which end is the tip: the end away from the hand, or, without body
// tracking, the end that swings further (a wand turns about its grip).

import { bounds, dist, OneEuro, type Pt } from "../geometry";
import type { Recognition } from "../recognize";
import { median5, NEAR_STOP, nearStops, read } from "../strokes";
import type { Segment } from "./sticks";

export interface Hand {
  p: Pt;
  visibility: number;
}

// One person from body tracking, in frame pixels.
export interface Anchor {
  hands: Hand[];
  scale: number; // Shoulder width.
  centre?: Pt; // Between the shoulders.
}

const HAND_SEEN = 0.4; // Body tracking's confidence in a hand that counts as seen.
// How far a wand's grip may be from where body tracking puts the hand, in
// shoulder widths. Its point is at the back of the hand, and close to the
// camera a hand is large (or half out of the picture, and placed roughly).
const REACH = 0.9;
// With the person found but neither hand placed, a new wand must be this near
// them (shoulder widths from between the shoulders), and nearer than anyone else.
const AROUND = 1.5;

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
const PER_CASTER = 8; // Stick-like things followed at once on each caster's side.
const PACE_WINDOW_MS = 200; // Movement is judged over this long: a real wave keeps going.
const ACTIVITY_SECONDS = 6; // How long a burst of waving is remembered.
const SWEEP_MS = 1500; // Waving must carry the stick most of its length within this long.
const PART_SEEN = 0.4; // A followed stick seen shorter than this share of itself is something else.
const FAINTER = 0.45; // Or this much fainter than it has looked.
const STRONG_CONTRAST = 22; // A stick this clear and long is believed after a few frames.
const STRONG_LENGTH = 0.15; // (Share of the frame height.)
const SWITCH = 1.6; // How much more prominent a waved stick must be to take over a moving wand.
const SETTLE_FOR = 0.4; // A new wand must be at least this prominent, next to the wand a moment ago,
const PEAK_SECONDS = 3; // which is forgotten over a few seconds.
const SHOWN_MS = 150; // A wand unseen longer than this is not shown (and may be replaced).
// The widest a wand can be. With body tracking, a share of the person's
// shoulder width (an arm is far wider; a wand held close to the camera is
// wide in pixels but still narrow beside the person), plus some blur.
// Without it, a share of the frame height: a wand held far from the camera.
const BODY_WIDTH = 0.07;
const ALONE_WIDTH = 0.026;
// A stick at least this wide (pixels) may change from darker than what is
// behind it to lighter: a grey rod held close, passing from a light wall to a
// dark shirt. Thin things keep their look (a dark stripe is not a pale cord).
const GREY_WIDTH = 5;
const HANDOVER_MS = 400; // A follower found along where the wand was this lately is the wand.
const STROKE_GAP_MS = 250; // Mid-stroke, a wand unseen this long may be replaced,
const STROKE_SWITCH = 2.5; // or one this much less prominent than a waved stick.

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
  width = 0; // Pixels across, as it has looked.
  contrast = 0; // Grey levels.
  motion = 0; // Share of its pixels changing from frame to frame, lately.
  private run = 0; // Sightings in a row.
  readonly born: number;
  segment: Segment | null = null; // As last seen.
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

  constructor(caster: 0 | 1, settings: TrackSettings, born = 0) {
    this.caster = caster;
    this.settings = settings;
    this.born = born;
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

      if (segment.width > (anchor ? BODY_WIDTH * anchor.scale + 2 : ALONE_WIDTH * frame.h)) continue;
      if (!guess) {
        // Something new: it has to look clearly like a wand, and be moving.
        if (segment.moving < 0.3) continue;
        if (segment.length < this.settings.acquireLength * frame.h) continue;
        if (segment.length < 5 * Math.max(1.5, segment.width)) continue;
        if (segment.fill < 0.5) continue;
      }
      if (anchor) {
        const hands = anchor.hands.filter((hand) => hand.visibility >= HAND_SEEN);
        if (hands.length) {
          let da = Infinity;
          let db = Infinity;
          for (const hand of hands) {
            da = Math.min(da, dist(a, hand.p));
            db = Math.min(db, dist(b, hand.p));
          }
          if (Math.min(da, db) > REACH * anchor.scale + 8) continue;
          if (Math.abs(da - db) < 0.4 * segment.length) continue;
          tipFirst = da > db;
        } else if (!guess && anchor.centre && dist(mix(a, b, 0.5), anchor.centre) > AROUND * anchor.scale) {
          continue;
        }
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
        // A short piece along its line (a crease in the hand holding it, a
        // fold in a sleeve), or a far fainter line there, is not the stick,
        // once it is known.
        if (this.state === "confirmed" && segment.length < PART_SEEN * this.length) continue;
        if (this.state === "confirmed" && segment.contrast < FAINTER * this.contrast) continue;
        score *= Math.exp(-0.5 * ((off / gate) ** 2 + (turn / 0.4) ** 2));
        // The same wand mostly keeps its look. A mid-grey one is darker than
        // a wall and lighter than a dark shirt, and a shiny one turns light
        // when it catches a lamp, so a change is allowed, but a match that
        // keeps it counts for more. A thin one that changes must also be just
        // where it was expected, and as thin: a stripe next to it, a cord
        // crossing it or the arm holding it is not.
        if (this.polarity * segment.polarity < 0) {
          const strict = Math.abs(this.polarity) > 0.6 && this.width < GREY_WIDTH;
          const wider = Math.max(segment.width, this.width) / Math.max(1, Math.min(segment.width, this.width));
          if (strict && (off > 4 + 0.03 * this.length || turn > 0.12 || wider > 1.6)) continue;
          score *= Math.abs(this.polarity) > 0.6 ? 0.5 : 0.75;
        }
        if (segment.contrast < FAINTER * this.contrast) score *= 0.35;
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
    this.run = choice ? this.run + 1 : 0;
    if (this.state === "none") return lost;
    this.seen.push(choice ? 1 : 0);
    if (this.seen.length > CONFIRM_WINDOW) this.seen.shift();
    this.quality += 0.1 * ((choice ? 1 : 0) - this.quality);

    if (this.state === "tentative") {
      // A long, clear stick seen in each of the last few frames at a steady
      // length is believed sooner: a fast wave shows a wand only in bursts.
      const strong = this.run >= 3 && this.contrast >= STRONG_CONTRAST && this.length >= STRONG_LENGTH * frameH;
      const enough = this.seen.reduce((a, b) => a + b, 0) >= (strong ? 3 : this.settings.confirmFrames);
      if (enough && (strong ? this.steadyLength(3, 0.45) : this.steadyLength(4, 0.3))) {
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
    this.segment = s;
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
      this.contrast = s.contrast;
      this.motion = s.moving;
      this.run = 0;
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
      let ux = (tip.x - grip.x) / (s.length || 1);
      let uy = (tip.y - grip.y) / (s.length || 1);
      const tipOk = dist(tip, guess[0]) < 0.35 * this.length;
      const gripOk = dist(grip, guess[1]) < 0.35 * this.length;
      const odd = ratio < 0.75 || ratio > 1.3;
      this.lengthVotes = odd && ratio > 1 ? this.lengthVotes + 1 : 0;
      if (odd && this.lengthVotes < 6) {
        // A short piece's slant is a poor guide to the whole stick's: under
        // half of it seen, the rest is laid along the way it pointed before.
        if (ratio < 0.5) {
          const span = dist(guess[0], guess[1]) || 1;
          ux = (guess[0].x - guess[1].x) / span;
          uy = (guess[0].y - guess[1].y) / span;
        }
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
      // A stick seen only in part has its middle guessed: trust that less.
      const trust = odd ? 0.2 : 0.5;
      this.velocity = mix(this.velocity, { x: (middle.x - before.x) / dt, y: (middle.y - before.y) / dt }, trust);
      this.history.push({ t: now, middle, dir: { x: ux, y: uy }, whole: !odd && tipOk && gripOk });
      while (this.history.length > 2 && now - this.history[1].t >= PACE_WINDOW_MS) this.history.shift();
      this.pace = this.measurePace(now);
      const keep = Math.exp(-dt / 1.5);
      this.swing = [this.swing[0] * keep + moveTip, this.swing[1] * keep + moveGrip];
      if (!odd) this.length += 0.2 * (s.length - this.length);
      else if (this.lengthVotes >= 6) this.length = s.length;
      this.polarity += 0.2 * (s.polarity - this.polarity);
      if (s.width > 0) this.width += 0.2 * (s.width - this.width);
      this.contrast += 0.2 * (s.contrast - this.contrast);
      this.motion += 0.3 * (s.moving - this.motion);
      // Waving is fast movement kept up for a few frames, that carries the
      // whole stick across most of its own length: a swinging lanyard or a
      // body's sway moves in place, and a glitch lasts one frame.
      // Only while its own pixels change: following a still stripe to the
      // next one along (as an arm uncovers it) is not the stick moving.
      this.fastRun = this.pace >= this.settings.waved && s.moving >= 0.5 ? this.fastRun + 1 : 0;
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
  private steadyLength(least: number, spread: number): boolean {
    if (this.lengths.length < least) return false;
    const sorted = this.lengths.slice().sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const close = this.lengths.filter((l) => Math.abs(l - median) <= spread * median).length;
    return close >= 0.7 * this.lengths.length;
  }

  // Drops a stroke in progress, as it was not the wand drawing it.
  cancelStroke() {
    this.drawing = false;
    this.stroke = [];
    this.times = [];
    this.armed = false;
    this.restFor = 0;
    this.fast = 0;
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

  // How much it looks like a wand: clear, and long (up to a point).
  prominence(frameH: number): number {
    return this.contrast * Math.min(1.5, this.length / (0.15 * frameH));
  }

  // Whether a stick lies along this one, as last seen: the same thing.
  covers(segment: Segment, now: number): boolean {
    if (!this.ends || this.state === "none" || now - this.lastSeen > 100) return false;
    return liesAlong(segment, this.ends, this.width);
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

// Whether a stick lies along another (its ends, and width): close to its
// line, turned little, and overlapping it.
function liesAlong(segment: Segment, ends: [Pt, Pt], width: number): boolean {
  const [tip, grip] = ends;
  const span = dist(tip, grip) || 1;
  const ux = (tip.x - grip.x) / span;
  const uy = (tip.y - grip.y) / span;
  const sx = segment.x2 - segment.x1;
  const sy = segment.y2 - segment.y1;
  if (Math.abs(ux * sy - uy * sx) / (segment.length || 1) > 0.2) return false; // More than ~12 degrees apart.
  const near = 6 + 0.5 * Math.max(width, segment.width);
  const off = (x: number, y: number) => Math.abs(-(x - grip.x) * uy + (y - grip.y) * ux);
  if (off(segment.x1, segment.y1) > near || off(segment.x2, segment.y2) > near) return false;
  const ta = (segment.x1 - grip.x) * ux + (segment.y1 - grip.y) * uy;
  const tb = (segment.x2 - grip.x) * ux + (segment.y2 - grip.y) * uy;
  return Math.min(Math.max(ta, tb), span) - Math.max(Math.min(ta, tb), 0) > 0.3 * Math.min(span, segment.length);
}

function nearestHand(anchor: Anchor, to: Pt): Hand | null {
  let best: Hand | null = null;
  let bestD = Infinity;
  for (const hand of anchor.hands) {
    if (hand.visibility < HAND_SEEN) continue;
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
  private peak = [
    { value: 0, at: 0 },
    { value: 0, at: 0 },
  ];
  // Each caster's wand as last seen, to hand the part on to whatever follows
  // the same stick next.
  private lastWand: ({ ends: [Pt, Pt]; width: number; activity: number; at: number } | null)[] = [null, null];
  private idle: [WandTrack, WandTrack] = [new WandTrack(0, this.settings), new WandTrack(1, this.settings)];

  // The caster's wand, if one is in view.
  wand(caster: 0 | 1): WandTrack | null {
    return this.elected[caster];
  }

  // Everything else being followed on the caster's side (for the debug view).
  others(caster: 0 | 1): WandTrack[] {
    return this.pools[caster].filter((t) => t !== this.elected[caster]);
  }

  // `bodies`: body tracking is on, so a caster with no person found picks up
  // no new wands (one already followed carries on for its moment).
  update(
    segments: Segment[],
    now: number,
    frame: { w: number; h: number },
    anchors: [Anchor | null, Anchor | null],
    bodies = false,
  ): StrokeDone[] {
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
      const mine = anchors[caster];
      if (bodies && !mine) continue;
      // A person whose hands are not placed takes no stick nearer someone else.
      const other = anchors[caster === 0 ? 1 : 0];
      const handless = !!mine && !mine.hands.some((hand) => hand.visibility >= HAND_SEEN);
      const theirs = (s: Segment) => {
        if (!handless || !mine?.centre || !other?.centre) return false;
        const middle = { x: (s.x1 + s.x2) / 2, y: (s.y1 + s.y2) / 2 };
        return dist(middle, other.centre) < dist(middle, mine.centre);
      };
      const free = segments.filter((s) => !taken.has(s) && !theirs(s));
      for (const choice of this.idle[caster].candidates(free, now, frame, anchors[caster])) {
        if (this.pools[caster].length >= PER_CASTER) break;
        if (taken.has(choice.segment)) continue;
        // Something already followed, seen twice over (at two sizes, or in pieces).
        if (this.pools[caster].some((t) => t.covers(choice.segment, now))) continue;
        const track = new WandTrack(caster, this.settings, now);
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
      this.dropDoubles(caster, now);
      if (this.elected[caster] && this.elected[caster]!.state !== "confirmed") this.elected[caster] = null;
      this.elect(caster, now, frame.h);
    }
    return done;
  }

  // The caster's wand is a confirmed stick that has been waved, the most
  // prominent if several have. It keeps the part until it is lost, or
  // something else is waved while it rests, or something clearly more
  // wand-like is waved (not mid-stroke).
  private elect(caster: 0 | 1, now: number, frameH: number) {
    let current = this.elected[caster];
    // How clear the wand has been lately: what replaces it should not be far
    // less clear (when a wand turns end-on or blurs out, the crease in the
    // hand holding it is not the wand).
    const peak = this.peak[caster];
    const dt = Math.max(0, (now - peak.at) / 1000);
    peak.value *= Math.exp(-dt / PEAK_SECONDS);
    peak.at = now;
    if (current && now - current.lastSeen <= SHOWN_MS) peak.value = Math.max(peak.value, current.prominence(frameH));
    // The wand's stick, now followed by another follower (the wand lost it to
    // a double for a frame, or lost it in a blur and it was picked up afresh):
    // that one is the wand. Not mid-stroke, unless the stroke has lost it.
    if (current?.ends && now === current.lastSeen) {
      this.lastWand[caster] = { ends: current.ends, width: current.width, activity: current.activity, at: now };
    }
    const last = this.lastWand[caster];
    const missing = !current || (now !== current.lastSeen && (!current.drawing || now - current.lastSeen > STROKE_GAP_MS));
    if (last && missing && now - last.at <= HANDOVER_MS) {
      const heir = this.pools[caster].find(
        (t) => t !== current && t.state === "confirmed" && now === t.lastSeen && !!t.segment && liesAlong(t.segment, last.ends, last.width),
      );
      if (heir) {
        current?.cancelStroke();
        heir.activity = Math.max(heir.activity, last.activity);
        this.elected[caster] = heir;
        this.lastWand[caster] = { ...last, at: now };
        return;
      }
    }
    // A wand that has faded into something far less clear has been lost.
    if (current && !current.drawing && current.prominence(frameH) < SETTLE_FOR * peak.value) {
      this.elected[caster] = current = null;
    }
    const shortest = this.settings.acquireLength * frameH;
    // Waved: kept up fast movement that carried it across its own length
    // (a hand moving a crease or a fold past does not, for long).
    const waved = (t: WandTrack) => t.activity >= this.settings.waved;
    let best: WandTrack | null = null;
    for (const track of this.pools[caster]) {
      if (track === current || track.state !== "confirmed" || now !== track.lastSeen) continue;
      if (track.length < shortest) continue; // A short bit of clutter looks fast for its size.
      // A waved wand's own pixels change. A stripe that only seems to move
      // (followed from one stripe to the next as an arm covers them) does not.
      if (track.motion < 0.3) continue;
      const value = track.prominence(frameH);
      if (value < SETTLE_FOR * peak.value || !waved(track)) continue;
      if (!best || value > best.prominence(frameH)) best = track;
    }
    if (!best) return;
    const value = best.prominence(frameH);
    if (!current) {
      this.elected[caster] = best;
      return;
    }
    const gone = now - current.lastSeen;
    if (current.drawing) {
      // Mid-stroke a wand is kept through a blur, unless the stroke is
      // following something else by now.
      if (gone > STROKE_GAP_MS || (value > STROKE_SWITCH * current.prominence(frameH) && waved(best))) {
        current.cancelStroke();
        this.elected[caster] = best;
      }
      return;
    }
    const resting = current.pace < 0.5 && best.pace >= this.settings.waved;
    const clearer = value > SWITCH * current.prominence(frameH) && waved(best);
    if (gone > SHOWN_MS || (resting && value >= 0.7 * current.prominence(frameH)) || clearer) {
      this.elected[caster] = best;
    }
  }

  // Two followers on one stick (seen at two sizes, or in pieces, as it came
  // into view): the older keeps it, unless the newer is the wand.
  private dropDoubles(caster: 0 | 1, now: number) {
    const pool = this.pools[caster];
    const gone = new Set<WandTrack>();
    for (let i = 0; i < pool.length; i++) {
      for (let j = i + 1; j < pool.length; j++) {
        const [older, newer] = pool[i].born <= pool[j].born ? [pool[i], pool[j]] : [pool[j], pool[i]];
        if (gone.has(older) || gone.has(newer) || now !== older.lastSeen || now !== newer.lastSeen) continue;
        if (!newer.segment || !older.covers(newer.segment, now)) continue;
        gone.add(newer === this.elected[caster] ? older : newer);
      }
    }
    if (gone.size) this.pools[caster] = pool.filter((t) => !gone.has(t));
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
    this.peak = [
      { value: 0, at: 0 },
      { value: 0, at: 0 },
    ];
    this.lastWand = [null, null];
  }
}
