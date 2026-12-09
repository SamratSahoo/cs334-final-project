// Replays a recorded camera clip through the wand finder and tracker, the
// same code the Spells page runs, and reports what it saw. Record a clip from
// the page (Settings > Record a 20 s test clip), then:
//
//   npm run clip -- ~/Downloads/wand-clip-....webm
//
// It prints a timeline, every stroke and what it read as, and a summary, and
// writes <clip>-tracked.mp4 beside the clip: each caster's wand in their
// colour, other stick-like things dashed, stick candidates in cyan, each
// person's hands as rings, and the strokes. Needs ffmpeg.
//
// Body tracking runs only in the browser. With it on, the page saves what it
// found beside the clip (<clip>.bodies.json), and the replay uses that, as the
// page did ("Stick + body"). Without that file it replays "Stick only".

import { spawn } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { dist, type Pt } from "../src/spells/geometry";
import { SPELLS } from "../src/spells/spellbook";
import { StickFinder } from "../src/spells/vision/sticks";
import { type Anchor, type StrokeDone, Wands } from "../src/spells/vision/wands";

const W = 480;
const H = 270;
const FPS = 30;
const SCALE = 2; // The annotated video is drawn at twice the working size.
const COLORS: [number, number, number][] = [
  [88, 169, 242],
  [240, 154, 74],
];

const args = process.argv.slice(2);
const file = args.find((a) => !a.startsWith("--"));
if (!file) {
  console.error("Usage: npm run clip -- <clip.webm> [--no-video]");
  process.exit(2);
}
const writeVideo = !args.includes("--no-video");
const out = file.replace(/\.[^.]+$/, "") + "-tracked.mp4";
// People found by body tracking while the clip was recorded: ms from its start.
const bodiesFile = file.replace(/\.[^.]+$/, "") + ".bodies.json";
const bodies: { t: number; anchors: [Anchor | null, Anchor | null] }[] = existsSync(bodiesFile)
  ? JSON.parse(readFileSync(bodiesFile, "utf8"))
  : [];
let bodyAt = 0;
function anchorsAt(now: number): [Anchor | null, Anchor | null] {
  while (bodyAt + 1 < bodies.length && bodies[bodyAt + 1].t <= now) bodyAt++;
  const entry = bodies[bodyAt];
  return entry && entry.t <= now && now - entry.t < 500 ? entry.anchors : [null, null];
}
console.log(bodies.length ? `Body tracking from ${bodiesFile}` : "No body tracking saved with this clip: replaying \"Stick only\".");

// Mirrored and cropped to 16:9 at the working size, as the page does.
const decoder = spawn("ffmpeg", [
  "-loglevel", "error",
  "-i", file,
  "-vf", `hflip,scale=${W}:${H}:force_original_aspect_ratio=increase,crop=${W}:${H},fps=${FPS}`,
  "-f", "rawvideo",
  "-pix_fmt", "rgba",
  "-",
]);
decoder.stderr.pipe(process.stderr);
const encoder = writeVideo
  ? spawn("ffmpeg", [
      "-loglevel", "error", "-y",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${W * SCALE}x${H * SCALE}`, "-r", String(FPS),
      "-i", "-",
      "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
      out,
    ])
  : null;
encoder?.stderr.pipe(process.stderr);

const finder = new StickFinder(W, H);
const wands = new Wands();
const strokes: StrokeDone[] = [];
const shown = [0, 0];
const switches = [0, 0];
const lastWand: unknown[] = [null, null];
let frames = 0;
let busyMs = 0;

// ---------------------------------------------------------------- drawing

function put(img: Uint8Array, x: number, y: number, c: [number, number, number]) {
  const xi = Math.round(x);
  const yi = Math.round(y);
  if (xi < 0 || yi < 0 || xi >= W * SCALE || yi >= H * SCALE) return;
  const p = (yi * W * SCALE + xi) * 3;
  img[p] = c[0];
  img[p + 1] = c[1];
  img[p + 2] = c[2];
}

function line(img: Uint8Array, a: Pt, b: Pt, c: [number, number, number], width = 2, dashed = false) {
  const steps = Math.max(1, Math.ceil(dist(a, b) * SCALE));
  for (let i = 0; i <= steps; i++) {
    if (dashed && Math.floor(i / 6) % 2) continue;
    const x = (a.x + ((b.x - a.x) * i) / steps) * SCALE;
    const y = (a.y + ((b.y - a.y) * i) / steps) * SCALE;
    for (let dx = 0; dx < width; dx++) for (let dy = 0; dy < width; dy++) put(img, x + dx, y + dy, c);
  }
}

function ring(img: Uint8Array, p: Pt, r: number, c: [number, number, number]) {
  for (let i = 0; i < 64; i++) {
    const a = (i / 64) * Math.PI * 2;
    put(img, p.x * SCALE + r * Math.cos(a), p.y * SCALE + r * Math.sin(a), c);
    put(img, p.x * SCALE + (r + 1) * Math.cos(a), p.y * SCALE + (r + 1) * Math.sin(a), c);
  }
}

function annotate(rgba: Uint8Array, now: number): Uint8Array {
  const img = new Uint8Array(W * SCALE * H * SCALE * 3);
  for (let y = 0; y < H * SCALE; y++) {
    for (let x = 0; x < W * SCALE; x++) {
      const s = (Math.floor(y / SCALE) * W + Math.floor(x / SCALE)) * 4;
      const d = (y * W * SCALE + x) * 3;
      // Dimmed, so the marks stand out.
      img[d] = rgba[s] * 0.6;
      img[d + 1] = rgba[s + 1] * 0.6;
      img[d + 2] = rgba[s + 2] * 0.6;
    }
  }
  for (const s of finder.segments) line(img, { x: s.x1, y: s.y1 }, { x: s.x2, y: s.y2 }, [90, 230, 220], 1);
  for (const caster of [0, 1] as const) {
    const color = COLORS[caster];
    for (const hand of anchorsAt(now)[caster]?.hands ?? []) if (hand.visibility >= 0.4) ring(img, hand.p, 6, color);
    for (const other of wands.others(caster)) {
      if (other.ends) line(img, other.ends[1], other.ends[0], color, 1, true);
    }
    const wand = wands.wand(caster);
    if (wand?.ends && (wand.drawing || now - wand.lastSeen <= 150)) {
      line(img, wand.ends[1], wand.ends[0], color, 3);
      if (wand.tip) ring(img, wand.tip, 9, color);
      for (let i = 1; i < wand.stroke.length; i++) line(img, wand.stroke[i - 1], wand.stroke[i], [255, 255, 255], 2);
    }
  }
  for (const stroke of strokes) {
    const age = now - stroke.endedAt;
    if (age < 0 || age > 1500) continue;
    const ok = !!stroke.result?.id;
    for (let i = 1; i < stroke.points.length; i++) {
      line(img, stroke.points[i - 1], stroke.points[i], ok ? [242, 205, 120] : [232, 107, 95], 3);
    }
  }
  return img;
}

// ---------------------------------------------------------------- main loop

const frameBytes = W * H * 4;
let pending = Buffer.alloc(0);
const queue: Buffer[] = [];

// Returns false when the video writer wants a pause.
function handle(frame: Buffer): boolean {
  const now = (frames * 1000) / FPS;
  const started = performance.now();
  const segments = finder.processRGBA(new Uint8ClampedArray(frame.buffer, frame.byteOffset, frameBytes), now);
  const done = wands.update(segments, now, { w: W, h: H }, anchorsAt(now), bodies.length > 0);
  finder.hold(wands.held(now));
  busyMs += performance.now() - started;
  for (const stroke of done) {
    strokes.push(stroke);
    const r = stroke.result;
    const name = r?.id ? SPELLS[r.id].name : "not a spell";
    console.log(
      `  ${(stroke.endedAt / 1000).toFixed(2)}s  Caster ${stroke.caster + 1}: ${name.padEnd(16)} ${r?.detail ?? "too small to count"} (${stroke.reason}, ${((stroke.endedAt - stroke.startedAt) / 1000).toFixed(1)} s)`,
    );
  }
  for (const caster of [0, 1] as const) {
    const wand = wands.wand(caster);
    if (wand && (wand.drawing || now - wand.lastSeen <= 150)) shown[caster]++;
    if (wand !== lastWand[caster]) {
      if (wand && lastWand[caster]) switches[caster]++;
      lastWand[caster] = wand;
    }
  }
  if (frames % FPS === 0) {
    const part = ([0, 1] as const).map((c) => {
      const wand = wands.wand(c);
      const n = wands.others(c).length;
      const state = wand ? `wand${wand.drawing ? ", drawing" : ""}` : "no wand";
      return `Caster ${c + 1}: ${state} (+${n} other)`;
    });
    console.log(`${String(Math.round(now / 1000)).padStart(4)}s  ${part.join("   ")}   ${finder.segments.length} candidates`);
  }
  frames++;
  return encoder ? encoder.stdin.write(annotate(new Uint8Array(frame.buffer, frame.byteOffset, frameBytes), now)) : true;
}

decoder.stdout.on("data", (chunk: Buffer) => {
  pending = Buffer.concat([pending, chunk]);
  while (pending.length >= frameBytes) {
    queue.push(pending.subarray(0, frameBytes));
    pending = pending.subarray(frameBytes);
  }
  let flowing = true;
  while (queue.length) flowing = handle(Buffer.from(queue.shift()!)) && flowing;
  // Let the video writer catch up rather than holding frames in memory.
  if (!flowing && encoder) {
    decoder.stdout.pause();
    encoder.stdin.once("drain", () => decoder.stdout.resume());
  }
});

decoder.on("close", (code) => {
  if (code) {
    console.error(`ffmpeg could not read ${file} (exit ${code}). Is ffmpeg installed? brew install ffmpeg`);
    process.exit(1);
  }
  encoder?.stdin.end();
  const seconds = frames / FPS;
  const spells = strokes.filter((s) => s.result?.id);
  console.log(`\n${seconds.toFixed(1)} s of video, ${(busyMs / Math.max(1, frames)).toFixed(1)} ms per frame`);
  for (const caster of [0, 1] as const) {
    console.log(
      `Caster ${caster + 1}: a wand was shown ${Math.round((100 * shown[caster]) / Math.max(1, frames))}% of the time, ` +
        `the wand changed to a different stick ${switches[caster]} times, ` +
        `${strokes.filter((s) => s.caster === caster).length} strokes, ${spells.filter((s) => s.caster === caster).length} spells`,
    );
  }
  if (encoder) encoder.on("close", () => console.log(`Annotated video: ${out}`));
});
