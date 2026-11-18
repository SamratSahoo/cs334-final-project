// The spellcasting page's engine: the camera, the wand tracker (in a worker),
// optional body tracking, mouse drawing for testing, and the game. Like
// live.ts it keeps fast-changing data in a plain object; the canvas reads it
// every frame and React panels poll it at a calmer rate.

import { useEffect, useReducer } from "react";
import { type Outcome, SpellGame } from "./game";
import { bounds, type Pt } from "./geometry";
import { recognize, type Recognition } from "./recognize";
import { PoseAssist } from "./vision/pose";
import { DEFAULT_FINDER, type FinderSettings, type Segment } from "./vision/sticks";
import { DEFAULT_TRACK, type StrokeDone, type TrackSettings } from "./vision/wands";
import type { Candidate, ToWorker, TrackView, WorkerResult } from "./vision/worker";

// The size the wand finder works at; everything is in these pixels.
export const FRAME_W = 480;
export const FRAME_H = 270;

export interface SpellSettings {
  deviceId: string;
  bodyTracking: boolean;
  practice: boolean; // One caster can play alone.
  window: number; // Seconds to cast together.
  debug: boolean; // Show what the wand finder sees.
  finder: FinderSettings;
  track: TrackSettings;
}

const DEFAULTS: SpellSettings = {
  deviceId: "",
  bodyTracking: true,
  practice: false,
  window: 3,
  debug: false,
  finder: { ...DEFAULT_FINDER },
  track: { ...DEFAULT_TRACK },
};

const STORAGE_KEY = "spells.settings";

function loadSettings(): SpellSettings {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    return {
      ...DEFAULTS,
      ...saved,
      finder: { ...DEFAULTS.finder, ...saved.finder },
      track: { ...DEFAULTS.track, ...saved.track },
    };
  } catch {
    return { ...DEFAULTS };
  }
}

export interface ShownStroke {
  caster: 0 | 1;
  points: Pt[];
  result: Recognition | null;
  at: number; // performance.now() ms
}

export type CameraState = "off" | "starting" | "on" | "error";

const IDLE_TRACK: TrackView = {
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

type Listener = (outcome: Outcome) => void;

class SpellEngine {
  settings = loadSettings();
  game = new SpellGame();
  pose = new PoseAssist();
  readonly video: HTMLVideoElement;

  camera: CameraState = "off";
  cameraError = "";
  devices: { id: string; label: string }[] = [];
  fps = 0;
  workerMs = 0;

  tracks: [TrackView, TrackView] = [IDLE_TRACK, IDLE_TRACK];
  seenAt: [number, number] = [-1e9, -1e9];
  last: [ShownStroke | null, ShownStroke | null] = [null, null];
  latest: { outcome: Outcome; at: number } | null = null;
  segments: Segment[] | null = null;
  candidates: Candidate[] | null = null;
  ridge: Int16Array | null = null;
  roomPixels = 0;
  // Mouse or touch strokes being drawn on the picture, for testing.
  drawn = new Map<number, { caster: 0 | 1; points: Pt[] }>();

  private worker: Worker | null = null;
  private busy = false;
  private spare: ArrayBuffer | null = null;
  private capture: HTMLCanvasElement;
  private captureContext: CanvasRenderingContext2D | null;
  private frame = 0;
  private lastVideoTime = -1;
  private results: number[] = [];
  private users = 0;
  private poseTurn = false;
  private listeners = new Set<Listener>();
  clip: { recorder: MediaRecorder; startedAt: number; seconds: number; timer: number } | null = null;

  constructor() {
    this.video = document.createElement("video");
    this.video.playsInline = true;
    this.video.muted = true;
    this.capture = document.createElement("canvas");
    this.capture.width = FRAME_W;
    this.capture.height = FRAME_H;
    this.captureContext = this.capture.getContext("2d", { willReadFrequently: true });
    this.applyGameOptions();
  }

  // Called by each mounted view. The camera runs while any view is open.
  attach() {
    this.users++;
    if (this.users === 1) {
      this.ensureWorker();
      this.frame = requestAnimationFrame(this.loop);
      if (this.camera === "off") void this.startCamera();
      if (this.settings.bodyTracking) void this.pose.load();
    }
  }

  detach() {
    this.users = Math.max(0, this.users - 1);
    if (this.users === 0) {
      cancelAnimationFrame(this.frame);
      this.stopCamera();
    }
  }

  // Something that will make the drone move later: told about every result.
  onOutcome(listener: Listener) {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      this.camera = "error";
      this.cameraError = "This browser cannot use a camera here. Open the dashboard at http://127.0.0.1 or localhost in Chrome.";
      return;
    }
    this.stopCamera();
    this.camera = "starting";
    const base = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } };
    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: this.settings.deviceId ? { ...base, deviceId: { exact: this.settings.deviceId } } : base,
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ video: base, audio: false });
      }
      this.video.srcObject = stream;
      await this.video.play();
      this.camera = "on";
      this.cameraError = "";
      this.worker?.postMessage({ type: "reset", room: true } satisfies ToWorker);
      await this.listDevices();
    } catch (error) {
      this.camera = "error";
      this.cameraError =
        error instanceof DOMException && error.name === "NotAllowedError"
          ? "Camera permission was refused. Allow the camera for this page in the browser's site settings."
          : `Could not start the camera: ${error instanceof Error ? error.message : String(error)}`;
    }
  }

  stopCamera() {
    this.stopClip();
    const stream = this.video.srcObject as MediaStream | null;
    stream?.getTracks().forEach((track) => track.stop());
    this.video.srcObject = null;
    if (this.camera !== "error") this.camera = "off";
    this.tracks = [IDLE_TRACK, IDLE_TRACK];
    this.pose.stop();
  }

  private async listDevices() {
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      this.devices = all
        .filter((d) => d.kind === "videoinput")
        .map((d, i) => ({ id: d.deviceId, label: d.label || `Camera ${i + 1}` }));
    } catch {
      this.devices = [];
    }
  }

  get activeDeviceId(): string {
    const stream = this.video.srcObject as MediaStream | null;
    return stream?.getVideoTracks()[0]?.getSettings().deviceId ?? "";
  }

  update(patch: Partial<SpellSettings>) {
    const before = this.settings;
    this.settings = {
      ...before,
      ...patch,
      finder: { ...before.finder, ...patch.finder },
      track: { ...before.track, ...patch.track },
    };
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.settings));
    } catch {
      // Private windows: settings last until the page closes.
    }
    this.applyGameOptions();
    this.worker?.postMessage({ type: "settings", finder: this.settings.finder, track: this.settings.track } satisfies ToWorker);
    if (patch.bodyTracking) void this.pose.load();
    if (patch.bodyTracking === false) this.pose.stop();
    if (patch.deviceId !== undefined && patch.deviceId !== before.deviceId) void this.startCamera();
  }

  restoreDefaults() {
    this.update({ finder: { ...DEFAULT_FINDER }, track: { ...DEFAULT_TRACK }, window: DEFAULTS.window });
  }

  newGame() {
    this.game.reset();
    this.latest = null;
    this.last = [null, null];
  }

  // Records the camera as it comes in (full size, before any processing) and
  // downloads it, to replay through the wand finder away from the room:
  // `npm run clip -- <file>` in frontend/.
  recordClip(seconds = 20) {
    const stream = this.video.srcObject as MediaStream | null;
    if (!stream || this.clip || typeof MediaRecorder === "undefined") return;
    const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find((t) =>
      MediaRecorder.isTypeSupported(t),
    );
    if (!type) return;
    const recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 12_000_000 });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => event.data.size && chunks.push(event.data);
    recorder.onstop = () => {
      clearTimeout(this.clip?.timer);
      this.clip = null;
      const d = new Date();
      const two = (n: number) => String(n).padStart(2, "0");
      const stamp = `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}${two(d.getSeconds())}`;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob(chunks, { type }));
      link.download = `wand-clip-${stamp}.${type.startsWith("video/mp4") ? "mp4" : "webm"}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
    };
    recorder.start(1000);
    this.clip = { recorder, startedAt: performance.now(), seconds, timer: window.setTimeout(() => recorder.stop(), seconds * 1000) };
  }

  stopClip() {
    if (this.clip && this.clip.recorder.state !== "inactive") this.clip.recorder.stop();
  }

  relearnRoom() {
    this.worker?.postMessage({ type: "reset", room: true } satisfies ToWorker);
  }

  present(caster: 0 | 1, now = performance.now()): boolean {
    return now - this.seenAt[caster] < 2000 || (this.settings.bodyTracking && !!this.pose.bodies[caster]);
  }

  // Mouse or touch drawing on the picture, in frame pixels.
  pointerDown(id: number, caster: 0 | 1, p: Pt) {
    if ([...this.drawn.values()].some((d) => d.caster === caster)) return;
    this.drawn.set(id, { caster, points: [p] });
  }

  pointerMove(id: number, p: Pt) {
    this.drawn.get(id)?.points.push(p);
  }

  pointerUp(id: number) {
    const drawing = this.drawn.get(id);
    this.drawn.delete(id);
    if (!drawing || drawing.points.length < 3) return;
    const box = bounds(drawing.points);
    if (Math.hypot(box.w, box.h) < 0.12 * FRAME_H) return;
    const now = performance.now();
    this.seenAt[drawing.caster] = now;
    this.finished(drawing.caster, drawing.points, recognize(drawing.points), now);
  }

  private applyGameOptions() {
    this.game.options = { window: this.settings.window, practice: this.settings.practice };
  }

  private ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(new URL("./vision/worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<WorkerResult>) => this.received(event.data);
    this.worker.postMessage({ type: "settings", finder: this.settings.finder, track: this.settings.track } satisfies ToWorker);
  }

  private loop = (now: number) => {
    this.frame = requestAnimationFrame(this.loop);
    if (this.camera === "on" && this.video.readyState >= 2 && this.video.currentTime !== this.lastVideoTime && !this.busy) {
      this.lastVideoTime = this.video.currentTime;
      this.send(now);
    }
    for (const outcome of this.game.update(now / 1000)) this.announce(outcome, now);
  };

  // Mirrored and cropped to 16:9, as the casters see themselves.
  private cover() {
    const vw = this.video.videoWidth || 16;
    const vh = this.video.videoHeight || 9;
    const s = Math.max(FRAME_W / vw, FRAME_H / vh);
    return { vw, vh, s, ox: (FRAME_W - vw * s) / 2, oy: (FRAME_H - vh * s) / 2 };
  }

  toFrame = (x: number, y: number): Pt => {
    const { vw, vh, s, ox, oy } = this.cover();
    return { x: FRAME_W - (ox + x * vw * s), y: oy + y * vh * s };
  };

  private send(now: number) {
    const context = this.captureContext;
    if (!context || !this.worker) return;
    const { vw, vh, s, ox, oy } = this.cover();
    context.setTransform(-1, 0, 0, 1, FRAME_W, 0);
    context.drawImage(this.video, ox, oy, vw * s, vh * s);
    context.setTransform(1, 0, 0, 1, 0, 0);
    const image = context.getImageData(0, 0, FRAME_W, FRAME_H);
    let pixels = this.spare;
    this.spare = null;
    if (!pixels || pixels.byteLength !== image.data.byteLength) pixels = new ArrayBuffer(image.data.byteLength);
    new Uint8ClampedArray(pixels).set(image.data);

    // Bodies move slowly next to a wand tip: every other frame is enough.
    this.poseTurn = !this.poseTurn;
    if (this.settings.bodyTracking && this.pose.status === "ready" && this.poseTurn) {
      this.pose.detect(this.video, now, this.toFrame, FRAME_W);
    }
    const anchors = this.settings.bodyTracking ? this.pose.anchors(now) : ([null, null] as [null, null]);

    this.busy = true;
    const message: ToWorker = { type: "frame", t: now, w: FRAME_W, h: FRAME_H, pixels, anchors, debug: this.settings.debug };
    this.worker.postMessage(message, [pixels]);
  }

  private received(result: WorkerResult) {
    this.busy = false;
    this.spare = result.pixels;
    this.tracks = result.tracks;
    this.workerMs = result.ms;
    this.segments = result.segments;
    this.candidates = result.candidates;
    this.ridge = result.ridge;
    this.roomPixels = result.roomPixels;
    const now = performance.now();
    this.results.push(now);
    while (this.results.length && now - this.results[0] > 1000) this.results.shift();
    this.fps = this.results.length;
    result.tracks.forEach((track, i) => {
      if (track.state === "confirmed") this.seenAt[i] = now;
    });
    for (const stroke of result.strokes) this.stroked(stroke);
  }

  private stroked(stroke: StrokeDone) {
    if (!stroke.result) return; // Too small to be meant.
    this.finished(stroke.caster, stroke.points, stroke.result, stroke.endedAt);
  }

  private finished(caster: 0 | 1, points: Pt[], result: Recognition, at: number) {
    this.last[caster] = { caster, points, result, at };
    if (!result.id) return;
    for (const outcome of this.game.cast({ caster, shape: result.id, at: at / 1000, score: result.score })) {
      this.announce(outcome, at);
    }
  }

  private announce(outcome: Outcome, at: number) {
    this.latest = { outcome, at };
    for (const listener of this.listeners) listener(outcome);
  }
}

export const spells = new SpellEngine();

// Re-renders the calling component at a human rate.
export function useSpells(hz = 8) {
  const [, refresh] = useReducer((count: number) => count + 1, 0);
  useEffect(() => {
    const timer = setInterval(refresh, 1000 / hz);
    return () => clearInterval(timer);
  }, [hz]);
  return spells;
}
