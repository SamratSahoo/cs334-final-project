// Runs the wand finder and tracker off the page's main thread, so the camera
// view and the page stay smooth. The page posts each small frame here and
// gets back where each wand is and any strokes that just finished.

import type { Pt } from "../geometry";
import { DEFAULT_FINDER, type FinderSettings, type Segment, StickFinder } from "./sticks";
import { type Anchor, DEFAULT_TRACK, type StrokeDone, type TrackSettings, type TrackState, Wands } from "./wands";

// A caster's wand. "none" when no wand is in view.
export interface TrackView {
  state: TrackState;
  source: "stick" | "hand" | "none";
  ends: [Pt, Pt] | null; // Tip, then grip.
  tip: Pt | null; // Smoothed.
  drawing: boolean;
  armed: boolean;
  stroke: Pt[];
  trail: Pt[];
  length: number;
}

// Other stick-like things being followed, not (yet) taken for a wand.
export interface Candidate {
  caster: 0 | 1;
  state: TrackState;
  ends: [Pt, Pt];
}

export type ToWorker =
  | {
      type: "frame";
      t: number;
      w: number;
      h: number;
      pixels: ArrayBuffer;
      anchors: [Anchor | null, Anchor | null];
      debug: boolean;
    }
  | { type: "settings"; finder: Partial<FinderSettings>; track: Partial<TrackSettings> }
  | { type: "reset"; room: boolean };

export interface WorkerResult {
  type: "result";
  t: number;
  ms: number;
  tracks: [TrackView, TrackView];
  strokes: StrokeDone[];
  // Debug view only: segments found, other sticks being followed, ridge
  // pixels as x,y pairs, room-line count.
  segments: Segment[] | null;
  candidates: Candidate[] | null;
  ridge: Int16Array | null;
  roomPixels: number;
  pixels: ArrayBuffer; // Handed back for reuse.
}

let finder: StickFinder | null = null;
const wands = new Wands();
let finderSettings: FinderSettings = { ...DEFAULT_FINDER };
wands.settings = { ...DEFAULT_TRACK };

const NO_WAND: TrackView = {
  state: "none",
  source: "none",
  ends: null,
  tip: null,
  drawing: false,
  armed: false,
  stroke: [],
  trail: [],
  length: 0,
};

function view(i: 0 | 1, now: number): TrackView {
  const track = wands.wand(i);
  // A wand unseen for a moment is still followed (it may come back from a
  // blur), but is not shown unless it is drawing.
  if (!track || (!track.drawing && now - track.lastSeen > 150)) return NO_WAND;
  return {
    state: track.state,
    source: track.source,
    ends: track.ends,
    tip: track.tip,
    drawing: track.drawing,
    armed: track.armed,
    stroke: track.drawing ? track.stroke.slice() : [],
    trail: track.trail.map((p) => ({ x: p.x, y: p.y })),
    length: track.length,
  };
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const message = event.data;
  if (message.type === "settings") {
    finderSettings = { ...finderSettings, ...message.finder };
    if (finder) finder.settings = finderSettings;
    wands.settings = { ...wands.settings, ...message.track };
    return;
  }
  if (message.type === "reset") {
    wands.reset();
    if (message.room) finder?.reset();
    return;
  }
  const started = performance.now();
  if (!finder || finder.w !== message.w || finder.h !== message.h) {
    finder = new StickFinder(message.w, message.h);
    finder.settings = finderSettings;
  }
  const segments = finder.processRGBA(new Uint8ClampedArray(message.pixels), message.t);
  const strokes = wands.update(segments, message.t, { w: message.w, h: message.h }, message.anchors);
  finder.hold(wands.held(message.t));
  let ridge: Int16Array | null = null;
  if (message.debug) {
    ridge = new Int16Array(finder.ridgeCount * 2);
    for (let i = 0; i < finder.ridgeCount; i++) {
      ridge[2 * i] = finder.ridgeX[i];
      ridge[2 * i + 1] = finder.ridgeY[i];
    }
  }
  const result: WorkerResult = {
    type: "result",
    t: message.t,
    ms: performance.now() - started,
    tracks: [view(0, message.t), view(1, message.t)],
    strokes,
    segments: message.debug ? segments : null,
    candidates: message.debug
      ? ([0, 1] as const).flatMap((caster) =>
          wands.others(caster).flatMap((t) => (t.ends ? [{ caster, state: t.state, ends: t.ends }] : [])),
        )
      : null,
    ridge,
    roomPixels: finder.roomCount,
    pixels: message.pixels,
  };
  const transfer: Transferable[] = [message.pixels];
  if (ridge) transfer.push(ridge.buffer);
  (self as unknown as Worker).postMessage(result, transfer);
};
