// The spellcasting page's engine: the wands, mouse drawing for testing, and
// the game. Like live.ts it keeps fast-changing data in a plain object; the
// canvas reads it every frame and React panels poll it at a calmer rate.
//
// The wands come from the motion capture (each a Motive rigid body, sent with
// every tick from the backend; see mocap.ts), or from a camera.
//
// With the camera, the page's own thread only draws: the wand finder runs in
// a worker, and body tracking in another. In Chrome the camera's frames go
// straight to the wand worker as a stream; elsewhere the page hands it each
// new frame as a small picture, which costs it next to nothing.

import { useEffect, useReducer } from "react";
import { audio } from "../audio";
import { live } from "../live";
import type { Tick } from "../types";
import { type Outcome, SpellGame } from "./game";
import { bounds, type Pt } from "./geometry";
import { DEFAULT_MOCAP, type MocapSettings, MocapWands } from "./mocap";
import { PhotoBooth, snap } from "./photo";
import { recognize, type Recognition } from "./recognize";
import { Round } from "./round";
import { SPELLS } from "./spellbook";
import { PoseAssist } from "./vision/pose";
import { DEFAULT_FINDER, type FinderSettings, type Segment } from "./vision/sticks";
import { type Anchor, DEFAULT_TRACK, type StrokeDone, type TrackSettings } from "./vision/wands";
import type { Candidate, ToWorker, TrackView, WorkerResult } from "./vision/worker";

// The size the wand finder works at; everything is in these pixels.
export const FRAME_W = 480;
export const FRAME_H = 270;

// Bumped when defaults change in a way saved settings should not hold back:
// from before 2, the wand finder's and tracker's saved numbers are dropped;
// from before 3, the mocap wands set by Streaming ID (wands are now found by
// their shape, and an ID set for one room's wand held back the other's).
const SETTINGS_VERSION = 4;
const REAL_RETRY_MS = 3000; // How often the page asks again for the real robots while any is missing.
// A round is recorded (the dashboard's flight recorder) from Start until its
// drone is down: on the ground this long, or at most RECORD_TAIL_MS after the round.
const RECORD_LANDED_MS = 2000;
const RECORD_TAIL_MS = 60_000;
const LOG_STATE_MS = 100; // The page's own state goes into the recording this often.
const FLYING = ["takeoff", "flight", "flip", "reverse", "landing"];

export type WandSource = "mocap" | "camera";

export type HoopFlip = "off" | "after" | "through";

export interface SpellSettings {
  version: number;
  source: WandSource; // Where the wands are followed.
  mocap: MocapSettings;
  deviceId: string;
  bodyTracking: boolean;
  players: 1 | 2; // With one, Caster I plays alone (Leviosa and the hoops too).
  drone: boolean; // A drone flies the spells (the dashboard's drones, real or simulated).
  // Each hoop's rigid body in Motive (Streaming ID). Hoop I's null: no hoop
  // body (a straight pass); hoop II's or III's null: the same as hoop I.
  hoops: [number | null, number | null, number | null];
  gitaSpin: boolean; // When the drone is back from a hoop, Gita does a little spin.
  // A flip at the hoop, battery allowing (50% or more): none, onward once
  // through it (then home), or through the hoop itself.
  hoopFlip: HoopFlip;
  // Gita turns in place while this page is open (the hoop rides on it, so the
  // drone has a turning hoop to fly through), this fast (degrees a second).
  // Off since 2026-11-29: the user wants the hoop still for the drone's two
  // passes (out and back), and Gita to spin only after them (gitaSpin).
  gitaTurn: boolean;
  gitaTurnRate: number;
  tutorial: boolean; // At Start, Reachy explains the game (about 30 s).
  // Start (and Free play) turn the sound on: the orchestra's music, as on the
  // Perform page, held while Reachy explains the game and fading in after.
  music: boolean;
  window: number; // Seconds to cast together.
  debug: boolean; // Show what the wand finder sees.
  finder: FinderSettings;
  track: TrackSettings;
}

const DEFAULTS: SpellSettings = {
  version: SETTINGS_VERSION,
  source: "mocap",
  mocap: { ...DEFAULT_MOCAP, wands: [null, null] },
  deviceId: "",
  bodyTracking: true,
  players: 2,
  drone: true,
  hoops: [null, null, null],
  gitaSpin: true,
  hoopFlip: "after",
  gitaTurn: false,
  gitaTurnRate: 15,
  tutorial: true,
  music: true,
  window: 3,
  debug: false,
  finder: { ...DEFAULT_FINDER },
  track: { ...DEFAULT_TRACK },
};

const STORAGE_KEY = "spells.settings";

function loadSettings(): SpellSettings {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "{}");
    const version = typeof saved.version === "number" ? saved.version : 0;
    const tuned = version >= 2;
    const mocap = { ...DEFAULTS.mocap, ...saved.mocap };
    if (version < 3) mocap.wands = [...DEFAULTS.mocap.wands];
    // (Saves from before version 4 had Gita turning all the time: off now.)
    if (version < 4) saved.gitaTurn = false;
    // (Saves from before the players button had a camera-only "practice"; it is dropped.)
    const { practice: _practice, ...kept } = saved;
    return {
      ...DEFAULTS,
      ...kept,
      version: SETTINGS_VERSION,
      players: saved.players === 1 ? 1 : 2,
      mocap,
      finder: { ...DEFAULTS.finder, ...(tuned ? saved.finder : {}) },
      track: { ...DEFAULTS.track, ...(tuned ? saved.track : {}) },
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

// How frames reach the wand worker: as a stream (Chrome), as small pictures
// the page makes, or (last resort) as pixels the page reads.
type FrameRoute = "stream" | "bitmap" | "pixels";

// Chrome's camera-frame stream, not yet in TypeScript's page types.
declare const MediaStreamTrackProcessor:
  | undefined
  | (new (init: { track: MediaStreamTrack; maxBufferSize?: number }) => { readable: ReadableStream<VideoFrame> });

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

  route: FrameRoute = "bitmap";
  readonly mocap = new MocapWands();
  // A timed round (Start), and the camera for its photo.
  readonly round = new Round();
  readonly booth = new PhotoBooth();
  // Playing without the clock (from the start screen's Free play).
  freePlay = false;
  private roundTimer = 0;
  private photoTries = 0;
  private realTimer = 0;
  private prepared = false; // Reachy's tutorial made ready (and its daemon started) since this page opened.
  // Recording a round: the page's state logged while it runs, and the stop
  // once the round is over and the drone down.
  private logTimer = 0;
  private stopTimer = 0;
  private logBodiesAt = 0;

  private unlisten: (() => void) | null = null;

  private worker: Worker | null = null;
  private posePort: MessagePort | null = null;
  private busy = false;
  private spare: ArrayBuffer | null = null;
  private capture: HTMLCanvasElement | null = null;
  private captureContext: CanvasRenderingContext2D | null = null;
  private frame = 0;
  private lastVideoTime = -1;
  // A new camera frame is ready (told by the video, where it can).
  private fresh = false;
  private frameCallbacks = false;
  private lastFrameCallback = 0;
  private streamTrack: MediaStreamTrack | null = null;
  private routeSince = 0;
  private lastResult = 0;
  private results: number[] = [];
  private users = 0;
  private listeners = new Set<Listener>();
  clip: {
    recorder: MediaRecorder;
    startedAt: number;
    seconds: number;
    timer: number;
    // Body tracking while recording, for the replay tool.
    bodies: { t: number; anchors: [Anchor | null, Anchor | null] }[];
  } | null = null;

  constructor() {
    this.video = document.createElement("video");
    this.video.playsInline = true;
    this.video.muted = true;
    this.pose.onStatus = () => this.sendOptions();
    this.applyGameOptions();
  }

  // Called by each mounted view. The wands are followed while any view is open.
  attach() {
    this.users++;
    if (this.users === 1) {
      this.frame = requestAnimationFrame(this.loop);
      this.startSource();
      // This page uses the real robots only, never a simulator: the drone, Gita
      // and Reachy, connected, and kept trying while it is open (a controller
      // plugged in later is found too).
      this.keepReal();
      this.realTimer = window.setInterval(() => this.keepReal(), REAL_RETRY_MS);
    }
  }

  detach() {
    this.users = Math.max(0, this.users - 1);
    if (this.users === 0) {
      cancelAnimationFrame(this.frame);
      clearInterval(this.realTimer);
      this.prepared = false;
      this.stopSource();
    }
  }

  // Asks the server to use the real robots whenever any is on a simulator
  // (the drone, Gita, Reachy), and (once a page visit) to have Reachy ready to
  // explain the game.
  private keepReal() {
    const state = live.state;
    const reachy = state?.reachy.daemon;
    const simulated =
      state?.drones.kind !== "usb" || state?.gita.link.kind === "sim" || !reachy?.found || !!reachy?.simulated;
    if (live.connected && state && simulated) live.send({ type: "spells.connect" });
    if (this.settings.tutorial && live.connected && !this.prepared) {
      this.prepared = true;
      live.send({ type: "spells.tutorial", action: "prepare" });
    }
  }

  // Reachy stops explaining (the Skip button, or the round called off).
  skipTutorial() {
    live.send({ type: "spells.tutorial", action: "stop" });
  }

  private startSource() {
    if (this.settings.source === "mocap") {
      this.mocap.settings = this.settings.mocap;
      this.mocap.players = this.settings.players;
      this.unlisten ??= live.onTick((state, receivedAt) => this.mocapTick(state, receivedAt));
      return;
    }
    this.ensureWorker();
    if (this.camera === "off") void this.startCamera();
    if (this.settings.bodyTracking) this.loadPose();
  }

  private stopSource() {
    this.unlisten?.();
    this.unlisten = null;
    this.mocap.reset();
    this.stopCamera();
    this.tracks = [IDLE_TRACK, IDLE_TRACK];
    this.applyGameOptions();
  }

  // One tick from the backend: the mocap wands move, and strokes finish.
  private mocapTick(state: Tick, receivedAt: number) {
    const mocap = this.mocap;
    const strokes = mocap.update(state);
    // The tick's clock (seconds) to the page's (performance.now()).
    const offset = receivedAt - state.t * 1000;
    const glass = (caster: 0 | 1, p: [number, number, number]) => mocap.toGlass(caster, p, FRAME_W, FRAME_H);
    this.tracks = mocap.casters.map((c): TrackView => {
      if (!c.present || !c.tip) return IDLE_TRACK;
      return {
        state: "confirmed",
        source: "stick",
        ends: null,
        tip: glass(c.caster, c.tip),
        drawing: c.drawing,
        armed: c.armed,
        stroke: c.drawing ? c.stroke.map((p) => glass(c.caster, p)) : [],
        trail: c.trail.map((s) => glass(c.caster, s.p)),
        length: 0,
      };
    }) as [TrackView, TrackView];
    for (const c of mocap.casters) if (c.present) this.seenAt[c.caster] = receivedAt;
    this.fps = state.mocap.receiving ? Math.round(state.mocap.fps) : 0;
    for (const stroke of strokes) {
      this.log("stroke", {
        source: "mocap",
        caster: stroke.caster,
        wand: mocap.casters[stroke.caster].id,
        reason: stroke.reason,
        startedAt: stroke.startedAt,
        endedAt: stroke.endedAt,
        result: stroke.result,
        points: stroke.points.map((p) => p.map((v) => Math.round(v * 1000) / 1000)),
        flat: stroke.flat.map((q) => [Math.round(q.x * 1000) / 1000, Math.round(q.y * 1000) / 1000]),
      });
      if (!stroke.result) continue; // Too small to be meant.
      const points = stroke.points.map((p) => glass(stroke.caster, p));
      this.finished(stroke.caster, points, stroke.result, stroke.endedAt + offset);
    }
  }

  // What the glass says when there is no picture to show, or null.
  glassText(): { title: string; lines: string[] } | null {
    if (this.settings.source === "mocap") {
      if (!live.connected) return { title: "The glass is dark", lines: ["The dashboard's server is not answering"] };
      if (!this.mocap.receiving) {
        return { title: "The glass is dark", lines: ["No motion capture: connect Motive in Setup,", "or trace spells here with the mouse"] };
      }
      if (!this.mocap.present) {
        const bodies = [...this.mocap.bodies.values()];
        // With no labeled markers streamed, no shape is known: waving finds a wand.
        const shapeless = bodies.some((b) => b.tracked && b.line === null);
        return {
          title: "Raise your wands",
          lines: !bodies.length
            ? ["No rigid bodies in the mocap: make each wand", "a rigid body in Motive, and stream them"]
            : shapeless
              ? ["Give each wand a wave to wake it", "(or stream Labeled Markers, to know wands by shape)"]
              : ["No wand in view: a wand is a rigid body", "with its markers in a line"],
        };
      }
      return null;
    }
    if (this.camera === "on") return null;
    return {
      title: this.camera === "starting" ? "The glass is clearing" : this.camera === "error" ? "The glass is clouded" : "The glass is dark",
      lines:
        this.camera === "starting"
          ? ["Waking the camera"]
          : this.camera === "error"
            ? [this.cameraError, "Trace spells here with the mouse meanwhile"]
            : ["Start the camera in Settings,", "or trace spells here with the mouse"],
    };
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
      this.pose.reset();
      this.startFrames();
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
    this.streamTrack?.stop();
    this.streamTrack = null;
    const stream = this.video.srcObject as MediaStream | null;
    stream?.getTracks().forEach((track) => track.stop());
    this.video.srcObject = null;
    if (this.camera !== "error") this.camera = "off";
    this.tracks = [IDLE_TRACK, IDLE_TRACK];
    this.pose.bodies = [null, null];
  }

  // Starts frames flowing to the wand worker, the best way this browser allows.
  private startFrames(route?: FrameRoute) {
    this.streamTrack?.stop();
    this.streamTrack = null;
    this.busy = false;
    this.routeSince = performance.now();
    const canDraw = typeof OffscreenCanvas !== "undefined" && typeof createImageBitmap !== "undefined";
    this.route = route ?? (canDraw ? (typeof MediaStreamTrackProcessor !== "undefined" ? "stream" : "bitmap") : "pixels");
    if (this.route === "stream") {
      const track = (this.video.srcObject as MediaStream | null)?.getVideoTracks()[0];
      try {
        if (!track || !this.worker || !MediaStreamTrackProcessor) throw new Error("no camera track");
        // A track of its own, so stopping it leaves the picture on the page alone.
        this.streamTrack = track.clone();
        const { readable } = new MediaStreamTrackProcessor({ track: this.streamTrack, maxBufferSize: 1 });
        this.worker.postMessage({ type: "stream", frames: readable } satisfies ToWorker, [readable as unknown as Transferable]);
        return;
      } catch {
        this.streamTrack?.stop();
        this.streamTrack = null;
        this.route = "bitmap";
      }
    }
    // Told of each new frame by the video, where it can.
    if ("requestVideoFrameCallback" in this.video && !this.frameCallbacks) {
      this.frameCallbacks = true;
      const onFrame = () => {
        this.fresh = true;
        this.lastFrameCallback = performance.now();
        if (this.video.srcObject) this.video.requestVideoFrameCallback(onFrame);
        else this.frameCallbacks = false;
      };
      this.video.requestVideoFrameCallback(onFrame);
    }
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
    if (patch.drone || patch.tutorial) this.keepReal();
    this.mocap.settings = this.settings.mocap;
    this.mocap.players = this.settings.players;
    if (patch.source && patch.source !== before.source && this.users > 0) {
      this.stopSource();
      this.startSource();
      return;
    }
    this.worker?.postMessage({ type: "settings", finder: this.settings.finder, track: this.settings.track } satisfies ToWorker);
    if (patch.bodyTracking && this.settings.source === "camera") this.loadPose();
    if (patch.bodyTracking === false) this.pose.bodies = [null, null];
    this.sendOptions();
    if (patch.deviceId !== undefined && patch.deviceId !== before.deviceId) void this.startCamera();
  }

  restoreDefaults() {
    this.update({ finder: { ...DEFAULT_FINDER }, track: { ...DEFAULT_TRACK }, window: DEFAULTS.window });
  }

  // One player or two. Switching drops anything Caster II had waiting.
  setPlayers(players: 1 | 2) {
    if (players === this.settings.players) return;
    this.update({ players });
    if (players === 1) {
      this.game.pending[1] = null;
      this.last[1] = null;
    }
  }

  newGame() {
    this.cancelRound();
    this.droneSay({ action: "land" }); // A new game starts with the drone asleep.
    this.game.reset();
    this.latest = null;
    this.last = [null, null];
  }

  // A timed round: a new game, the clock waiting for the first Leviosa (and
  // the camera woken for its photo).
  startRound() {
    this.newGame();
    this.freePlay = false;
    this.round.start();
    this.recordRound();
    live.send({ type: "reachy.wake", ifAsleep: true }); // Reachy speaks the tutorial, its head moving: awake, not slumped.
    // The tutorial first: the server holds the music until it has been said.
    if (this.settings.tutorial) live.send({ type: "spells.tutorial", action: "play", players: this.settings.players });
    this.soundOn();
    this.applyGameOptions();
    if (this.camera !== "on") void this.booth.open(this.settings.deviceId);
    clearInterval(this.roundTimer);
    this.roundTimer = window.setInterval(() => this.roundTick(), 200);
  }

  // The start screen shows while no round is under way, unless playing freely.
  get onStartScreen(): boolean {
    return this.round.state === "off" && !this.freePlay;
  }

  playFree() {
    this.newGame();
    this.freePlay = true;
    this.soundOn();
  }

  // The music, from a click (browsers allow sound to start only from one).
  private soundOn() {
    if (this.settings.music && !audio.enabled) void audio.enable();
  }

  // Back to the start screen.
  toStart() {
    this.cancelRound();
    this.freePlay = false;
  }

  // Ends a round without scoring it.
  cancelRound() {
    if (this.round.state === "off") return;
    this.log("round", { event: "cancelled", points: this.round.points, hoops: this.round.hoops });
    this.droneSay({ action: "land" });
    if (live.state?.speech?.speaking || live.state?.speech?.pending) this.skipTutorial();
    this.stopRecordingOnceDown();
    this.round.cancel();
    clearInterval(this.roundTimer);
    this.booth.close();
    this.applyGameOptions();
  }

  private roundTick() {
    if (!this.round.tick(performance.now())) return;
    // Time is up: what is still waiting for a partner no longer counts.
    clearInterval(this.roundTimer);
    this.booth.close();
    this.game.pending = [null, null];
    this.log("round", { event: "over", points: this.round.points, hoops: this.round.hoops, game: this.gameState() });
    this.droneSay({ action: "land", after: true }); // Once the spell it is flying is done.
    this.stopRecordingOnceDown();
    void this.saveRound();
  }

  // Puts the finished round on the leaderboard (kept by the dashboard's server).
  async saveRound() {
    const round = this.round;
    if (round.state !== "over" || round.save === "saving" || round.save === "saved") return;
    round.save = "saving";
    try {
      const response = await fetch("/api/leaderboard", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          points: round.points,
          hoops: round.hoops,
          mana: this.game.mana,
          players: this.settings.players,
          seconds: round.seconds,
          photo: round.photo ? round.photo.slice(round.photo.indexOf(",") + 1) : null,
        }),
      });
      if (!response.ok) throw new Error(`the server said ${response.status}`);
      round.save = "saved";
      round.saveError = "";
      this.log("round", { event: "saved", points: round.points });
    } catch (error) {
      round.save = "failed";
      round.saveError = error instanceof Error ? error.message : String(error);
      this.log("round", { event: "save failed", error: round.saveError });
    }
  }

  // The round's photo, from whichever camera is open; a camera still waking
  // gets a few more chances.
  private takePhoto() {
    const video = this.camera === "on" ? this.video : this.booth.state === "on" ? this.booth.video : null;
    const photo = video ? snap(video) : null;
    if (photo) {
      this.round.photo = photo;
      this.round.photoAt = performance.now();
      this.log("round", { event: "photo", bytes: photo.length, tries: this.photoTries });
      if (this.round.state === "running" || this.round.state === "over") this.booth.close();
      return;
    }
    if (this.booth.state === "starting" || this.booth.state === "on") {
      if (this.photoTries++ < 20) window.setTimeout(() => this.takePhoto(), 250);
    }
  }

  // Records the camera as it comes in (full size, before any processing) and
  // downloads it, to replay through the wand finder away from the room:
  // `npm run clip -- <file>` in frontend/. With body tracking on, what it
  // found is downloaded beside it (<clip>.bodies.json) for the replay to use.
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
      const bodies = this.clip?.bodies ?? [];
      clearTimeout(this.clip?.timer);
      this.clip = null;
      const d = new Date();
      const two = (n: number) => String(n).padStart(2, "0");
      const stamp = `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}-${two(d.getHours())}${two(d.getMinutes())}${two(d.getSeconds())}`;
      download(new Blob(chunks, { type }), `wand-clip-${stamp}.${type.startsWith("video/mp4") ? "mp4" : "webm"}`);
      if (bodies.some((b) => b.anchors[0] || b.anchors[1])) {
        const json = JSON.stringify(bodies, (_, v) => (typeof v === "number" ? Math.round(v * 10) / 10 : v));
        download(new Blob([json], { type: "application/json" }), `wand-clip-${stamp}.bodies.json`);
      }
    };
    recorder.start(1000);
    this.clip = {
      recorder,
      startedAt: performance.now(),
      seconds,
      timer: window.setTimeout(() => recorder.stop(), seconds * 1000),
      bodies: [],
    };
  }

  stopClip() {
    if (this.clip && this.clip.recorder.state !== "inactive") this.clip.recorder.stop();
  }

  relearnRoom() {
    this.worker?.postMessage({ type: "reset", room: true } satisfies ToWorker);
  }

  present(caster: 0 | 1, now = performance.now()): boolean {
    if (caster === 1 && this.settings.players === 1) return false;
    if (this.settings.source === "mocap") return this.mocap.casters[caster].present;
    return now - this.seenAt[caster] < 2000 || (this.settings.bodyTracking && !!this.pose.bodies[caster]);
  }

  // Mouse or touch drawing on the picture, in frame pixels.
  pointerDown(id: number, caster: 0 | 1, p: Pt) {
    if (this.settings.players === 1) caster = 0; // One player: the whole picture is theirs.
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
    this.game.options = {
      window: this.settings.window,
      practice: this.settings.players === 1,
      loop: this.round.state !== "off", // In a round, the hoops come round again.
    };
  }

  private ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(new URL("./vision/worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<WorkerResult>) => this.received(event.data);
    // The wand worker passes frames to body tracking along this line.
    const line = new MessageChannel();
    this.posePort = line.port2;
    this.worker.postMessage(
      { type: "init", w: FRAME_W, h: FRAME_H, pageOrigin: performance.timeOrigin, pose: line.port1 } satisfies ToWorker,
      [line.port1],
    );
    this.worker.postMessage({ type: "settings", finder: this.settings.finder, track: this.settings.track } satisfies ToWorker);
    this.sendOptions();
  }

  private loadPose() {
    this.ensureWorker();
    this.pose.load(this.posePort);
    this.posePort = null; // Handed over.
  }

  private sendOptions() {
    const pose = this.settings.bodyTracking && this.pose.status === "ready";
    this.worker?.postMessage({ type: "options", debug: this.settings.debug, pose } satisfies ToWorker);
  }

  private loop = (now: number) => {
    this.frame = requestAnimationFrame(this.loop);
    if (this.camera === "on" && this.video.readyState >= 2) {
      if (this.route === "stream") {
        // No frames from the stream: send them from here instead.
        if (now - Math.max(this.lastResult, this.routeSince) > 2000) this.startFrames("bitmap");
      } else if (!this.busy && this.newFrame(now)) {
        this.send(now);
      }
    }
    for (const outcome of this.game.update(now / 1000)) this.announce(outcome, now);
  };

  // Whether the camera has a frame not yet sent: as the video tells it, or, if
  // it does not (nothing heard in the first second), by its clock moving on.
  private newFrame(now: number): boolean {
    if (this.frameCallbacks && (this.lastFrameCallback >= this.routeSince || now - this.routeSince < 1000)) {
      const fresh = this.fresh;
      this.fresh = false;
      return fresh;
    }
    if (this.video.currentTime === this.lastVideoTime) return false;
    this.lastVideoTime = this.video.currentTime;
    return true;
  }

  // Mirrored and cropped to 16:9, as the casters see themselves.
  private cover() {
    const vw = this.video.videoWidth || 16;
    const vh = this.video.videoHeight || 9;
    const s = Math.max(FRAME_W / vw, FRAME_H / vh);
    return { vw, vh, s, ox: (FRAME_W - vw * s) / 2, oy: (FRAME_H - vh * s) / 2 };
  }

  private send(now: number) {
    const worker = this.worker;
    if (!worker) return;
    const { vw, vh, s, ox, oy } = this.cover();
    if (this.route === "bitmap") {
      // The part shown, at the finder's size; the worker mirrors it.
      this.busy = true;
      createImageBitmap(this.video, -ox / s, -oy / s, FRAME_W / s, FRAME_H / s, {
        resizeWidth: FRAME_W,
        resizeHeight: FRAME_H,
      })
        .then((image) => worker.postMessage({ type: "bitmap", image, t: now } satisfies ToWorker, [image]))
        .catch(() => {
          this.busy = false;
        });
      return;
    }
    if (!this.captureContext) {
      this.capture = document.createElement("canvas");
      this.capture.width = FRAME_W;
      this.capture.height = FRAME_H;
      this.captureContext = this.capture.getContext("2d", { willReadFrequently: true });
    }
    const context = this.captureContext;
    if (!context) return;
    context.setTransform(-1, 0, 0, 1, FRAME_W, 0);
    context.drawImage(this.video, ox, oy, vw * s, vh * s);
    context.setTransform(1, 0, 0, 1, 0, 0);
    const image = context.getImageData(0, 0, FRAME_W, FRAME_H);
    let pixels = this.spare;
    this.spare = null;
    if (!pixels || pixels.byteLength !== image.data.byteLength) pixels = new ArrayBuffer(image.data.byteLength);
    new Uint8ClampedArray(pixels).set(image.data);
    this.busy = true;
    worker.postMessage({ type: "pixels", t: now, pixels } satisfies ToWorker, [pixels]);
  }

  private received(result: WorkerResult) {
    this.busy = false;
    if (result.pixels) this.spare = result.pixels;
    if (result.ms < 0) {
      // The worker cannot draw pictures: send it pixels.
      this.startFrames("pixels");
      return;
    }
    this.lastResult = performance.now();
    if (this.clip) {
      const anchors = result.bodies.map((b) => (b && result.t - b.seenAt < 500 ? b.anchor : null)) as [Anchor | null, Anchor | null];
      this.clip.bodies.push({ t: result.t - this.clip.startedAt, anchors });
    }
    this.tracks = result.tracks;
    this.pose.bodies = result.bodies;
    this.pose.millis = result.poseMs;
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
    if (caster === 1 && this.settings.players === 1) return; // Not playing (a camera's other half).
    if (this.round.state === "over" && result.id) {
      result = { ...result, id: null, score: 0, closest: result.id, detail: "Time is up: start another round" };
    }
    this.last[caster] = { caster, points, result, at };
    this.log("cast", {
      caster,
      result,
      at,
      glass: points.map((q) => [Math.round(q.x * 10) / 10, Math.round(q.y * 10) / 10]),
    });
    if (!result.id) return;
    for (const outcome of this.game.cast({ caster, shape: result.id, at: at / 1000, score: result.score })) {
      this.announce(outcome, at);
    }
  }

  private announce(outcome: Outcome, at: number) {
    this.latest = { outcome, at };
    const began = this.round.outcome(outcome, performance.now());
    this.log("outcome", { outcome, game: this.gameState(), round: this.roundState() });
    if (began) {
      // The first Leviosa: the clock runs, and the photo is taken.
      this.log("round", { event: "clock started", seconds: this.round.seconds });
      this.photoTries = 0;
      this.takePhoto();
    }
    this.flyOutcome(outcome);
    for (const listener of this.listeners) listener(outcome);
  }

  // The drone's part in an outcome: Leviosa takes it off, a spell or a pair
  // flies its motion (with one player, the pair of two of it), a goal spell
  // flies through the hoop, and the last hoop of a game lands it after.
  private flyOutcome(outcome: Outcome) {
    const shapes = outcome.casts.map((c) => c.shape);
    if (outcome.kind === "leviosa") this.droneSay({ action: "leviosa" });
    else if (outcome.kind === "perform") this.droneSay({ action: "cast", shapes, players: this.settings.players });
    else if (outcome.kind === "goal" || outcome.kind === "victory") {
      const level = SPELLS[shapes[0]]?.level ?? 1;
      this.droneSay({ action: "hoop", level, body: this.hoopBody(level), spin: this.settings.gitaSpin, flip: this.settings.hoopFlip });
      if (outcome.kind === "victory") this.droneSay({ action: "land", after: true });
    }
  }

  // ---- Recording a round, for working out later what went wrong.

  // Starts the dashboard's flight recorder (unless it is already going), and
  // logs what the round starts with.
  private recordRound() {
    clearTimeout(this.stopTimer);
    this.stopTimer = 0;
    live.send({ type: "spells.record", on: true });
    clearInterval(this.logTimer);
    this.logTimer = window.setInterval(() => this.logState(), LOG_STATE_MS);
    // (Once the recorder has started: a moment for the server to open the file.)
    window.setTimeout(() => this.log("round", { event: "start", settings: this.settings, round: this.roundState() }), 300);
  }

  // Stops the recording once the round's drone is on the ground (or after
  // RECORD_TAIL_MS whatever happens), unless another round starts first.
  private stopRecordingOnceDown() {
    clearTimeout(this.stopTimer);
    const until = performance.now() + RECORD_TAIL_MS;
    let downSince: number | null = null;
    const check = () => {
      const now = performance.now();
      const state = live.state?.drones?.spells?.state ?? null;
      const down = state === null || !FLYING.includes(state);
      downSince = down ? (downSince ?? now) : null;
      if ((downSince !== null && now - downSince >= RECORD_LANDED_MS) || now >= until) {
        this.stopTimer = 0;
        clearInterval(this.logTimer);
        this.logTimer = 0;
        this.log("round", { event: "recording stopped", drone: state });
        live.send({ type: "spells.record", on: false });
        return;
      }
      this.stopTimer = window.setTimeout(check, 250);
    };
    this.stopTimer = window.setTimeout(check, 250);
  }

  // Into the recording (if one is going): the page's own events and state.
  private log(what: string, data: Record<string, unknown>) {
    if (!this.logTimer && !this.stopTimer && !live.state?.recording?.on) return;
    live.send({ type: "spells.log", what, page: Math.round(performance.now()), ...data });
  }

  private gameState() {
    const g = this.game;
    return { phase: g.phase, mana: g.mana, level: g.level, pending: g.pending, options: g.options };
  }

  private roundState() {
    const r = this.round;
    const now = performance.now();
    return { state: r.state, left: Math.round(r.left(now) * 10) / 10, points: r.points, hoops: r.hoops, photo: !!r.photo };
  }

  // The page's state, LOG_STATE_MS apart: the wands as each caster's is
  // followed, the game, the round; every rigid body once a second.
  private logState() {
    const now = performance.now();
    const m = this.mocap;
    const round = (v: number) => Math.round(v * 1000) / 1000;
    const data: Record<string, unknown> = {
      game: this.gameState(),
      round: this.roundState(),
      source: this.settings.source,
      players: this.settings.players,
      fps: this.fps,
      casters: m.casters.map((c) => ({
        wand: c.id,
        present: c.present,
        armed: c.armed,
        drawing: c.drawing,
        tip: c.tip ? c.tip.map(round) : null,
        speed: round(c.speed),
        strokePoints: c.stroke.length,
      })),
      forward: m.forward.map(round),
      tracks: this.settings.source === "camera" ? this.tracks.map((t) => ({ state: t.state, drawing: t.drawing, tip: t.tip })) : undefined,
    };
    if (now - this.logBodiesAt >= 1000) {
      this.logBodiesAt = now;
      data.bodies = [...m.bodies.values()].map((b) => ({
        id: b.id,
        tracked: b.tracked,
        p: b.p.map(round),
        line: b.line,
        markers: b.markers,
        length: b.length,
        waved: b.waved,
        caster: b.caster,
      }));
    }
    this.log("state", data);
  }

  // The rigid body of the hoop for this level (1-3): its own, else hoop I's.
  hoopBody(level: number): number | null {
    const hoops = this.settings.hoops ?? [null, null, null];
    return hoops[level - 1] ?? hoops[0] ?? null;
  }

  private droneSay(message: Record<string, unknown>) {
    if (this.settings.drone) live.send({ type: "spells.drone", ...message });
  }
}

function download(blob: Blob, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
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
