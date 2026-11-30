// Body tracking (MediaPipe's pose model, on the graphics card where it can)
// in a worker of its own, so it never holds up the page or the wand finder.
//
// The page hands it a message port to the wand worker. The wand worker sends
// frames through it (the camera picture, cropped as shown but not mirrored)
// one at a time, and gets back each caster's body: a wand is then the stick
// that starts at that person's hand. The page is told how loading went.
//
// It needs the model file and MediaPipe's WebAssembly runtime. Both are
// served with the page (the model from public/assets/vision); if they cannot
// load, wand tracking carries on without it.

import { PoseLandmarker } from "@mediapipe/tasks-vision";
import wasmLoaderPath from "@mediapipe/tasks-vision/vision_wasm_module_internal.js?url";
import wasmBinaryPath from "@mediapipe/tasks-vision/vision_wasm_module_internal.wasm?url";
import { type Body, BodyTracker, type Landmark } from "./bodies";

const MODEL_LOCAL = "/assets/vision/pose_landmarker_full.task";
const MODEL_REMOTE =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

export type PoseStatus = "off" | "loading" | "ready" | "failed";

// From the page.
export type ToPose = { type: "init"; port: MessagePort } | { type: "reset" };

// From the wand worker, through the port: a frame, `w` x `h` frame pixels.
export interface PoseFrame {
  type: "frame";
  image: ImageBitmap;
  t: number;
  w: number;
  h: number;
}

// To the wand worker, through the port.
export interface PoseResult {
  type: "bodies";
  bodies: [Body | null, Body | null];
  millis: number;
}

// To the page.
export interface PoseStatusMessage {
  type: "status";
  status: PoseStatus;
  error: string;
}

const scope = self as unknown as {
  postMessage(message: PoseStatusMessage): void;
  onmessage: ((event: MessageEvent<ToPose>) => void) | null;
};
const tracker = new BodyTracker();
let landmarker: PoseLandmarker | null = null;
let port: MessagePort | null = null;
let lastT = -1;

function status(value: PoseStatus, error = "") {
  scope.postMessage({ type: "status", status: value, error });
}

async function load() {
  status("loading");
  try {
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
      landmarker = await PoseLandmarker.createFromOptions(files, options("GPU"));
    } catch {
      landmarker = await PoseLandmarker.createFromOptions(files, options("CPU"));
    }
    status("ready");
  } catch (error) {
    status("failed", error instanceof Error ? error.message : String(error));
  }
}

function detect(frame: PoseFrame) {
  const started = performance.now();
  let found: Landmark[][] = [];
  try {
    if (landmarker) {
      // The model wants each frame later than the last.
      const t = Math.max(frame.t, lastT + 1);
      lastT = t;
      const result = landmarker.detectForVideo(frame.image, t);
      // Mirrored, as the casters see themselves.
      found = (result.landmarks ?? []).map((marks) =>
        marks.map((m) => ({ x: frame.w * (1 - m.x), y: frame.h * m.y, v: m.visibility ?? 1 })),
      );
    }
  } catch {
    // A frame the model could not take: nobody seen this time.
  } finally {
    frame.image.close();
  }
  const bodies = tracker.update(found, frame.t, frame.w);
  const reply: PoseResult = { type: "bodies", bodies, millis: performance.now() - started };
  port?.postMessage(reply);
}

scope.onmessage = (event) => {
  const message = event.data;
  if (message.type === "init") {
    port = message.port;
    port.onmessage = (e: MessageEvent<PoseFrame>) => {
      if (e.data.type === "frame") detect(e.data);
    };
    void load();
  } else if (message.type === "reset") {
    tracker.reset();
  }
};
