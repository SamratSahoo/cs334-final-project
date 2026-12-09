// Optional body tracking (MediaPipe's pose model). It runs in a worker of its
// own (pose-worker.ts), fed frames by the wand worker, so it never holds up
// the camera view. This side starts it and keeps what the page shows: whether
// it loaded, and the people last found (which come back with the wand
// finder's results).

import type { Body } from "./bodies";
import type { PoseStatus, PoseStatusMessage, ToPose } from "./pose-worker";

export { BONES } from "./bodies";
export type { PoseStatus };

export class PoseAssist {
  status: PoseStatus = "off";
  error = "";
  bodies: [Body | null, Body | null] = [null, null];
  millis = 0;
  // Told when the status changes.
  onStatus: (() => void) | null = null;
  private worker: Worker | null = null;

  // Starts body tracking, talking to the wand worker through `port`.
  load(port: MessagePort | null) {
    if (this.worker || !port) return;
    this.status = "loading";
    try {
      this.worker = new Worker(new URL("./pose-worker.ts", import.meta.url), { type: "module" });
    } catch (error) {
      this.fail(error);
      return;
    }
    this.worker.onmessage = (event: MessageEvent<PoseStatusMessage>) => {
      if (event.data.type !== "status") return;
      this.status = event.data.status;
      this.error = event.data.error;
      this.onStatus?.();
    };
    this.worker.onerror = (event) => this.fail(event.message || "the body-tracking worker stopped");
    this.worker.postMessage({ type: "init", port } satisfies ToPose, [port]);
  }

  reset() {
    this.bodies = [null, null];
    this.worker?.postMessage({ type: "reset" } satisfies ToPose);
  }

  private fail(error: unknown) {
    this.status = "failed";
    this.error = error instanceof Error ? error.message : String(error);
    this.bodies = [null, null];
    this.onStatus?.();
  }
}
