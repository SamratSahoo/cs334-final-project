// Optional body tracking (MediaPipe's pose model, run on the graphics card).
// It finds up to two people, keeps each caster attached to the same person,
// and hands the wand tracker each person's hands: a wand is then the stick
// that starts at a hand, and the hand is its grip end.
//
// It needs the model file and MediaPipe's WebAssembly runtime. Both are
// served with the page (the model from public/assets/vision); if they cannot
// load, wand tracking carries on without it.

import type { NormalizedLandmark, PoseLandmarker } from "@mediapipe/tasks-vision";
import wasmBinaryPath from "@mediapipe/tasks-vision/vision_wasm_internal.wasm?url";
import wasmLoaderPath from "@mediapipe/tasks-vision/vision_wasm_internal.js?url";
import { dist, type Pt } from "../geometry";
import type { Anchor } from "./wands";

const MODEL_LOCAL = "/assets/vision/pose_landmarker_full.task";
const MODEL_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

// Landmark numbers in MediaPipe's pose model.
const SHOULDERS = [11, 12];
const HANDS = [
  [15, 17, 19],
  [16, 18, 20],
]; // Wrist, pinky knuckle, index knuckle; left then right.
export const BONES: [number, number][] = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
];

export interface Body {
  points: (Pt & { v: number })[]; // All landmarks, in frame pixels.
  centre: Pt;
  anchor: Anchor;
  seenAt: number;
}

export type PoseStatus = "off" | "loading" | "ready" | "failed";

export class PoseAssist {
  status: PoseStatus = "off";
  error = "";
  bodies: [Body | null, Body | null] = [null, null];
  millis = 0;
  private landmarker: PoseLandmarker | null = null;
  private lastVideoTime = -1;

  async load() {
    if (this.status === "loading" || this.status === "ready") return;
    this.status = "loading";
    try {
      const vision = await import("@mediapipe/tasks-vision");
      const files = { wasmLoaderPath, wasmBinaryPath };
      const model = (await fetch(MODEL_LOCAL, { method: "HEAD" }).then((r) => r.ok).catch(() => false))
        ? MODEL_LOCAL
        : MODEL_REMOTE;
      const options = (delegate: "GPU" | "CPU") => ({
        baseOptions: { modelAssetPath: model, delegate },
        runningMode: "VIDEO" as const,
        numPoses: 2,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      try {
        this.landmarker = await vision.PoseLandmarker.createFromOptions(files, options("GPU"));
      } catch {
        this.landmarker = await vision.PoseLandmarker.createFromOptions(files, options("CPU"));
      }
      this.status = "ready";
    } catch (error) {
      this.status = "failed";
      this.error = error instanceof Error ? error.message : String(error);
    }
  }

  stop() {
    this.bodies = [null, null];
  }

  // Finds people in the newest video frame. `toFrame` maps the model's
  // 0..1 video coordinates to frame pixels (mirrored and cropped as shown).
  detect(video: HTMLVideoElement, now: number, toFrame: (x: number, y: number) => Pt, frameW: number) {
    if (!this.landmarker || video.readyState < 2 || video.currentTime === this.lastVideoTime) return;
    this.lastVideoTime = video.currentTime;
    const started = performance.now();
    let landmarks: NormalizedLandmark[][];
    try {
      landmarks = this.landmarker.detectForVideo(video, now).landmarks ?? [];
    } catch {
      return;
    }
    this.millis = performance.now() - started;

    const people = landmarks
      .map((marks) => {
        const points = marks.map((m) => ({ ...toFrame(m.x, m.y), v: m.visibility ?? 1 }));
        const [a, b] = SHOULDERS.map((i) => points[i]);
        return { points, a, b };
      })
      .filter((p) => p.a.v > 0.4 && p.b.v > 0.4)
      .map((p) => {
        const scale = Math.max(8, dist(p.a, p.b));
        const hands = HANDS.map((ids) => {
          let x = 0;
          let y = 0;
          let w = 0;
          for (const id of ids) {
            const q = p.points[id];
            x += q.x * q.v;
            y += q.y * q.v;
            w += q.v;
          }
          return { p: { x: x / (w || 1), y: y / (w || 1) }, visibility: p.points[ids[0]].v };
        });
        return {
          points: p.points,
          centre: { x: (p.a.x + p.b.x) / 2, y: (p.a.y + p.b.y) / 2 },
          anchor: { hands, scale },
        };
      });

    // Keep each caster on the same person: nearest first, then newcomers
    // take a free slot, the left one for whoever stands on the left.
    const next: [Body | null, Body | null] = [null, null];
    const taken = new Set<number>();
    const pairs: { slot: 0 | 1; j: number; d: number }[] = [];
    for (const slot of [0, 1] as const) {
      const known = this.bodies[slot];
      if (!known || now - known.seenAt > 1500) continue;
      people.forEach((person, j) => pairs.push({ slot, j, d: dist(known.centre, person.centre) }));
    }
    pairs.sort((a, b) => a.d - b.d);
    for (const pair of pairs) {
      if (next[pair.slot] || taken.has(pair.j) || pair.d > frameW * 0.3) continue;
      next[pair.slot] = { ...people[pair.j], seenAt: now };
      taken.add(pair.j);
    }
    people
      .map((person, j) => ({ person, j }))
      .filter(({ j }) => !taken.has(j))
      .sort((a, b) => a.person.centre.x - b.person.centre.x)
      .forEach(({ person }) => {
        const free = ([0, 1] as const).filter(
          (slot) => !next[slot] && !(this.bodies[slot] && now - this.bodies[slot]!.seenAt <= 1500),
        );
        if (!free.length) return;
        const slot = free.length === 2 ? (person.centre.x < frameW / 2 ? 0 : 1) : free[0];
        next[slot] = { ...person, seenAt: now };
      });
    // Someone briefly missed stays for a moment.
    for (const slot of [0, 1] as const) {
      const known = this.bodies[slot];
      if (!next[slot] && known && now - known.seenAt <= 500) next[slot] = known;
    }
    this.bodies = next;
  }

  anchors(now: number): [Anchor | null, Anchor | null] {
    return this.bodies.map((body) => (body && now - body.seenAt < 500 ? body.anchor : null)) as [
      Anchor | null,
      Anchor | null,
    ];
  }
}
