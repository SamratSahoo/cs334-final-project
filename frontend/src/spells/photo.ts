// The camera for a round's photo, taken at its first Leviosa. With mocap
// wands nothing else has the camera open, so it is opened when the round is
// started (a camera takes a moment to wake, and the photo must not wait).

export type BoothState = "off" | "starting" | "on" | "error";

export class PhotoBooth {
  readonly video: HTMLVideoElement;
  state: BoothState = "off";
  error = "";
  private opening = 0;

  constructor() {
    this.video = document.createElement("video");
    this.video.playsInline = true;
    this.video.muted = true;
  }

  async open(deviceId: string) {
    if (this.state === "on" || this.state === "starting") return;
    if (!navigator.mediaDevices?.getUserMedia) {
      this.state = "error";
      this.error = "This browser cannot use a camera here (open the dashboard at http://127.0.0.1 in Chrome)";
      return;
    }
    const ticket = ++this.opening;
    this.state = "starting";
    const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: deviceId ? { ...size, deviceId: { ideal: deviceId } } : size,
        audio: false,
      });
      if (ticket !== this.opening) {
        stream.getTracks().forEach((t) => t.stop()); // Closed while it opened.
        return;
      }
      this.video.srcObject = stream;
      await this.video.play();
      this.state = "on";
      this.error = "";
    } catch (error) {
      if (ticket !== this.opening) return;
      this.state = "error";
      this.error =
        error instanceof DOMException && error.name === "NotAllowedError"
          ? "Camera permission was refused, so there is no photo"
          : `No camera for the photo: ${error instanceof Error ? error.message : String(error)}`;
    }
  }

  close() {
    this.opening++;
    const stream = this.video.srcObject as MediaStream | null;
    stream?.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
    if (this.state !== "error") this.state = "off";
  }
}

// A still from a playing video, mirrored as the players see themselves, as a
// JPEG data URL; null when the video has no picture yet.
export function snap(video: HTMLVideoElement, maxWidth = 960): string | null {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh || video.readyState < 2) return null;
  const scale = Math.min(1, maxWidth / vw);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(vw * scale);
  canvas.height = Math.round(vh * scale);
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.85);
}
