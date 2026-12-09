// Runs the wand finder and tracker off the page's main thread, so the camera
// view and the page stay smooth.
//
// Where the browser allows it (Chrome), the camera's frames come straight
// here as a stream, every one of them, and the page does nothing per frame
// but draw. Otherwise the page sends each frame as a small picture. Either
// way this worker shrinks it to the finder's size, mirrored as the casters
// see themselves, and sends back where each wand is and any strokes that just
// finished.
//
// With body tracking on, it also passes a frame to the body-tracking worker
// whenever that is free, and uses the people it finds.

import type { Pt } from "../geometry";
import type { Body } from "./bodies";
import type { PoseFrame, PoseResult } from "./pose-worker";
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
  // First: the finder's frame size, the page's clock and a line to body tracking.
  | { type: "init"; w: number; h: number; pageOrigin: number; pose: MessagePort }
  // The camera's own frames (Chrome).
  | { type: "stream"; frames: ReadableStream<VideoFrame> }
  // One frame from the page: the part shown, not mirrored, at about the finder's size.
  | { type: "bitmap"; image: ImageBitmap; t: number }
  // One frame from the page as pixels, already mirrored and at the finder's size
  // (for browsers that cannot draw in a worker).
  | { type: "pixels"; pixels: ArrayBuffer; t: number }
  | { type: "options"; debug: boolean; pose: boolean }
  | { type: "settings"; finder: Partial<FinderSettings>; track: Partial<TrackSettings> }
  | { type: "reset"; room: boolean };

export interface WorkerResult {
  type: "result";
  t: number;
  ms: number;
  tracks: [TrackView, TrackView];
  strokes: StrokeDone[];
  bodies: [Body | null, Body | null];
  poseMs: number;
  // Debug view only: segments found, other sticks being followed, ridge
  // pixels as x,y pairs, room-line count.
  segments: Segment[] | null;
  candidates: Candidate[] | null;
  ridge: Int16Array | null;
  roomPixels: number;
  pixels: ArrayBuffer | null; // Handed back for reuse ("pixels" frames only).
}

// The size of the picture body tracking is given.
const POSE_W = 640;
const POSE_H = 360;

const scope = self as unknown as {
  postMessage(message: WorkerResult, transfer: Transferable[]): void;
  onmessage: ((event: MessageEvent<ToWorker>) => void) | null;
};

let W = 480;
let H = 270;
let finder: StickFinder | null = null;
const wands = new Wands();
let finderSettings: FinderSettings = { ...DEFAULT_FINDER };
wands.settings = { ...DEFAULT_TRACK };
let debug = false;
let poseOn = false;
let posePort: MessagePort | null = null;
let poseBusy = false;
let bodies: [Body | null, Body | null] = [null, null];
let poseMs = 0;
// The page's clock is performance.now() there; this worker's starts elsewhere.
let toPage = 0;
let canvas: OffscreenCanvas | null = null;
let context: OffscreenCanvasRenderingContext2D | null = null;
let reader: ReadableStreamDefaultReader<VideoFrame> | null = null;
// Camera frame timestamps (microseconds, the camera's clock) to page time.
let stampOffset: number | null = null;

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

const pageNow = () => performance.now() + toPage;

function anchors(now: number): [Anchor | null, Anchor | null] {
  if (!poseOn) return [null, null];
  return bodies.map((body) => (body && now - body.seenAt < 500 ? body.anchor : null)) as [Anchor | null, Anchor | null];
}

// The finder's picture of a frame: the middle 16:9 of it, mirrored, small.
function draw(image: CanvasImageSource, sw: number, sh: number): Uint8ClampedArray | null {
  if (!context) {
    if (typeof OffscreenCanvas === "undefined") return null;
    canvas = new OffscreenCanvas(W, H);
    context = canvas.getContext("2d", { alpha: false });
    if (!context) return null;
    context.imageSmoothingQuality = "medium"; // Averages when shrinking, so thin sticks do not flicker.
  }
  const s = Math.max(W / sw, H / sh);
  const dw = sw * s;
  const dh = sh * s;
  context.setTransform(-1, 0, 0, 1, W, 0);
  context.drawImage(image, (W - dw) / 2, (H - dh) / 2, dw, dh);
  context.setTransform(1, 0, 0, 1, 0, 0);
  return context.getImageData(0, 0, W, H).data;
}

// Hands body tracking a copy of a frame, if it wants one: the part shown, not
// mirrored. The source is closed once the copy is made.
function feedPose(source: VideoFrame | ImageBitmap, sw: number, sh: number, t: number) {
  if (!poseOn || poseBusy || !posePort) {
    source.close();
    return;
  }
  poseBusy = true;
  const s = Math.max(W / sw, H / sh);
  const cw = W / s;
  const ch = H / s;
  createImageBitmap(source, (sw - cw) / 2, (sh - ch) / 2, cw, ch, {
    resizeWidth: Math.min(POSE_W, Math.round(cw)),
    resizeHeight: Math.min(POSE_H, Math.round(ch)),
  })
    .then((bitmap) => {
      const message: PoseFrame = { type: "frame", image: bitmap, t, w: W, h: H };
      posePort!.postMessage(message, [bitmap]);
    })
    .catch(() => {
      poseBusy = false;
    })
    .finally(() => source.close());
}

function track(rgba: Uint8ClampedArray, t: number, started: number, pixels: ArrayBuffer | null) {
  if (!finder || finder.w !== W || finder.h !== H) {
    finder = new StickFinder(W, H);
    finder.settings = finderSettings;
  }
  const segments = finder.processRGBA(rgba, t);
  const strokes = wands.update(segments, t, { w: W, h: H }, anchors(t), poseOn);
  finder.hold(wands.held(t));
  let ridge: Int16Array | null = null;
  if (debug) {
    ridge = new Int16Array(finder.ridgeCount * 2);
    for (let i = 0; i < finder.ridgeCount; i++) {
      ridge[2 * i] = finder.ridgeX[i];
      ridge[2 * i + 1] = finder.ridgeY[i];
    }
  }
  const result: WorkerResult = {
    type: "result",
    t,
    ms: performance.now() - started,
    tracks: [view(0, t), view(1, t)],
    strokes,
    bodies: poseOn ? bodies : [null, null],
    poseMs,
    segments: debug ? segments : null,
    candidates: debug
      ? ([0, 1] as const).flatMap((caster) =>
          wands.others(caster).flatMap((c) => (c.ends ? [{ caster, state: c.state, ends: c.ends }] : [])),
        )
      : null,
    ridge,
    roomPixels: finder.roomCount,
    pixels,
  };
  const transfer: Transferable[] = [];
  if (pixels) transfer.push(pixels);
  if (ridge) transfer.push(ridge.buffer);
  scope.postMessage(result, transfer);
}

// Page time of a camera frame. Its timestamp is when it was taken, on the
// camera's clock: the offset to the page's clock is the smallest seen, as
// frames can only reach here late, never early.
function frameTime(frame: VideoFrame): number {
  const now = pageNow();
  const offset = now - frame.timestamp / 1000;
  if (stampOffset === null || offset < stampOffset || offset - stampOffset > 1000) stampOffset = offset;
  return frame.timestamp / 1000 + stampOffset;
}

async function pump(frames: ReadableStream<VideoFrame>) {
  const mine = frames.getReader();
  reader = mine;
  stampOffset = null;
  for (;;) {
    let next: ReadableStreamReadResult<VideoFrame>;
    try {
      next = await mine.read();
    } catch {
      break;
    }
    if (next.done || reader !== mine) {
      next.value?.close();
      break;
    }
    const frame = next.value;
    const started = performance.now();
    try {
      const t = frameTime(frame);
      const rgba = draw(frame, frame.displayWidth, frame.displayHeight);
      if (rgba) {
        // Its own handle on the frame, as this one is closed below.
        if (poseOn && !poseBusy) feedPose(frame.clone(), frame.displayWidth, frame.displayHeight, t);
        track(rgba, t, started, null);
      }
    } finally {
      frame.close();
    }
  }
}

function onPose(event: MessageEvent<PoseResult>) {
  poseBusy = false;
  if (event.data.type !== "bodies") return;
  bodies = event.data.bodies;
  poseMs = event.data.millis;
}

scope.onmessage = (event) => {
  const message = event.data;
  switch (message.type) {
    case "init":
      W = message.w;
      H = message.h;
      toPage = performance.timeOrigin - message.pageOrigin;
      posePort = message.pose;
      posePort.onmessage = onPose;
      canvas = null;
      context = null;
      return;
    case "options":
      debug = message.debug;
      if (poseOn && !message.pose) bodies = [null, null];
      poseOn = message.pose;
      return;
    case "settings":
      finderSettings = { ...finderSettings, ...message.finder };
      if (finder) finder.settings = finderSettings;
      wands.settings = { ...wands.settings, ...message.track };
      return;
    case "reset":
      wands.reset();
      bodies = [null, null];
      if (message.room) finder?.reset();
      return;
    case "stream":
      void reader?.cancel().catch(() => {});
      void pump(message.frames);
      return;
    case "bitmap": {
      const started = performance.now();
      const { image, t } = message;
      const rgba = draw(image, image.width, image.height);
      if (!rgba) {
        image.close();
        // Cannot draw here: tell the page to send pixels instead.
        scope.postMessage({ ...emptyResult(t), ms: -1 }, []);
        return;
      }
      feedPose(image, image.width, image.height, t);
      track(rgba, t, started, null);
      return;
    }
    case "pixels":
      track(new Uint8ClampedArray(message.pixels), message.t, performance.now(), message.pixels);
      return;
  }
};

function emptyResult(t: number): WorkerResult {
  return {
    type: "result",
    t,
    ms: 0,
    tracks: [NO_WAND, NO_WAND],
    strokes: [],
    bodies: [null, null],
    poseMs: 0,
    segments: null,
    candidates: null,
    ridge: null,
    roomPixels: 0,
    pixels: null,
  };
}
