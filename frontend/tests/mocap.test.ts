// The mocap wands: rigid bodies from Motive, as the backend sends them with
// each tick (50 a second, Y up, metres), cut into strokes and read.
//
// Shapes are hand-drawn imitations (synth.ts) stood up in the air on upright
// planes facing every which way, drawn at a wand's speed between rests, with
// a little mocap noise.

import type { Pt } from "../src/spells/geometry";
import { MocapWands, type MocapStroke } from "../src/spells/mocap";
import type { ShapeId } from "../src/spells/shapes";
import type { RigidBodyPose, Tick, Vec3 } from "../src/types";
import { check, section } from "./check";
import { drawn, gauss, NORMAL, rng, type Rand } from "./synth";

const FRAME_HZ = 120; // Motive.
const TICK_MS = 20; // The backend's ticks.
const SHAPES: ShapeId[] = ["hline", "vline", "triangle", "circle", "square", "heart", "star", "twirl"];

// A body's path: where it is at time t (seconds), or null when out of view.
type Path = (t: number) => Vec3 | null;

function tickOf(t: number, bodies: RigidBodyPose[], receiving = true): Tick {
  return {
    t,
    mocap: { receiving, fps: FRAME_HZ, bodies },
    scene: { drones: [], gita: null },
  } as unknown as Tick;
}

// Plays bodies' paths through the wands, a tick at a time: each tick carries
// each body's latest frame. `lines` gives the shape the backend judged of a
// body's markers (in a line or not); a body not in it has no shape known.
function play(
  wands: MocapWands,
  paths: Map<number, Path>,
  seconds: number,
  start = 10,
  lines: Map<number, boolean> = new Map(),
): MocapStroke[] {
  const strokes: MocapStroke[] = [];
  for (let ms = 0; ms <= seconds * 1000; ms += TICK_MS) {
    const frame = Math.floor(((start * 1000 + ms) / 1000) * FRAME_HZ);
    const tFrame = frame / FRAME_HZ;
    const bodies: RigidBodyPose[] = [];
    for (const [id, path] of paths) {
      const p = path(tFrame - start);
      const line = lines.get(id);
      const shape = line === undefined ? {} : { line, markers: 4, length: 0.15 };
      bodies.push({ id, t: tFrame, p: p ?? [0, 0, 0], q: [0, 0, 0, 1], tracked: !!p, ...shape });
    }
    strokes.push(...wands.update(tickOf(start + ms / 1000, bodies)));
  }
  return strokes;
}

// A shape drawn in the air: a rest, the stroke at a wand's pace, a rest.
// `angle` turns the upright plane it is drawn on (degrees about the vertical).
function airStroke(shape: ShapeId, r: Rand, angle: number, centre: Vec3, size = 0.5): { path: Path; seconds: number; drawStart: number } {
  const flat = drawn(shape, r, NORMAL, 120);
  const scale = size / 120;
  const a = (angle * Math.PI) / 180;
  const along: Vec3 = [Math.cos(a), 0, Math.sin(a)];
  const lift = (q: Pt): Vec3 => [
    centre[0] + q.x * scale * along[0],
    centre[1] - q.y * scale,
    centre[2] + q.x * scale * along[2],
  ];
  const points = flat.map(lift);
  // Arc length along the stroke, to move along it at a pace.
  const cumulative = [0];
  for (let i = 1; i < points.length; i++) {
    const d = Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1], points[i][2] - points[i - 1][2]);
    cumulative.push(cumulative[i - 1] + d);
  }
  const total = cumulative[cumulative.length - 1];
  // Lines are swiped briskly; shapes drawn at about a metre a second.
  const pace = shape === "hline" || shape === "vline" ? 1.4 : 0.9 + 0.3 * r();
  const drawSeconds = Math.max(0.35, total / pace);
  const rest = 0.7;
  const noise = (): Vec3 => [0.001 * gauss(r), 0.001 * gauss(r), 0.001 * gauss(r)];
  const at = (s: number): Vec3 => {
    let i = 1;
    while (i < cumulative.length - 1 && cumulative[i] < s) i++;
    const span = cumulative[i] - cumulative[i - 1] || 1;
    const f = Math.max(0, Math.min(1, (s - cumulative[i - 1]) / span));
    const p = points[i - 1];
    const q = points[i];
    return [p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]), p[2] + f * (q[2] - p[2])];
  };
  const path: Path = (t) => {
    let p: Vec3;
    if (t < rest) p = points[0];
    else if (t > rest + drawSeconds) p = points[points.length - 1];
    else {
      // Easing in and out, as a hand does.
      const u = (t - rest) / drawSeconds;
      const eased = u - Math.sin(2 * Math.PI * u) / (2 * Math.PI);
      p = at(eased * total);
    }
    const n = noise();
    return [p[0] + n[0], p[1] + n[1], p[2] + n[2]];
  };
  return { path, seconds: rest + drawSeconds + rest + 0.4, drawStart: rest };
}

// The wand picked up and given a wave, so it counts as a wand.
function wave(centre: Vec3): Path {
  return (t) => [centre[0] + 0.25 * Math.sin(2 * Math.PI * 1.5 * t), centre[1], centre[2]];
}

function waveFirst(path: Path, centre: Vec3, waveSeconds = 1.2): Path {
  const w = wave(centre);
  return (t) => (t < waveSeconds ? w(t) : path(t - waveSeconds));
}

export function mocapTests() {
  section("Mocap wands (rigid bodies, 50 ticks a second)");

  // Every shape, on planes turned every which way, read right.
  const r = rng(7);
  const misses: string[] = [];
  let right = 0;
  let total = 0;
  for (const angle of [0, 35, 90, 160, 250, 320]) {
    for (const shape of SHAPES) {
      const wands = new MocapWands();
      const centre: Vec3 = [1.2, 1.3, -0.5];
      const stroke = airStroke(shape, r, angle, centre);
      const strokes = play(wands, new Map([[3, waveFirst(stroke.path, centre)]]), 1.2 + stroke.seconds);
      const read = strokes.filter((s) => s.result?.id).map((s) => s.result!.id);
      total++;
      if (read.includes(shape)) right++;
      else misses.push(`${shape}@${angle}°→${read.join("+") || strokes.map((s) => s.result?.detail ?? "small").join("/") || "nothing"}`);
    }
  }
  check(
    `shapes drawn on upright planes facing any way are read: ${right}/${total}`,
    right / total >= 0.9,
    misses.length ? `missed: ${misses.slice(0, 8).join(", ")}` : "",
  );

  // A small or calm move is not a spell.
  {
    const wands = new MocapWands();
    const centre: Vec3 = [0, 1.2, 0];
    const nudge: Path = (t) => [centre[0] + Math.min(0.08, Math.max(0, t - 0.7) * 0.6), centre[1], centre[2]];
    const strokes = play(wands, new Map([[1, waveFirst(nudge, centre)]]), 3);
    check("a small move casts nothing", !strokes.some((s) => s.result?.id), strokes.map((s) => s.result?.detail).join(", "));
  }

  // Waving a wand to and fro (as to wake it) is not a line spell.
  {
    const wands = new MocapWands();
    wands.settings = { wands: [1, null], facing: "auto" };
    const centre: Vec3 = [0, 1.2, 0];
    const waving: Path = (t) => (t < 0.6 || t > 2.0 ? centre : wave(centre)(t - 0.6));
    const strokes = play(wands, new Map([[1, waving]]), 3);
    check(
      "a wave to and fro casts nothing",
      strokes.length > 0 && !strokes.some((s) => s.result?.id),
      strokes.map((s) => s.result?.detail ?? "small").join(", "),
    );
  }

  // Which rigid bodies are wands, and whose.
  {
    const wands = new MocapWands();
    const still: Path = () => [3, 0.8, 3]; // A table Motive also knows.
    const a: Vec3 = [-0.6, 1.2, 0];
    const b: Vec3 = [0.6, 1.2, 0];
    play(wands, new Map([[25, still], [9, wave(b)], [4, wave(a)]]), 2);
    check("a rigid body that never moves is never a wand", wands.bodies.get(25)?.caster === null && !wands.bodies.get(25)?.waved);
    check("Caster I has the waved wand with the lower Streaming ID", wands.casters[0].id === 4 && wands.casters[1].id === 9);
    check("two wands in view: two casters", wands.present === 2);
  }
  {
    const wands = new MocapWands();
    const a: Vec3 = [0, 1.2, 0];
    play(wands, new Map([[2, wave(a)]]), 2);
    check("one wand in view: one caster", wands.present === 1 && wands.casters[0].id === 2 && wands.casters[1].id === null);
    // It goes out of view: no caster after a moment.
    play(wands, new Map([[2, () => null]]), 1.5, 12.1);
    check("a wand out of view for a second: its caster has gone", wands.present === 0);
  }
  {
    const wands = new MocapWands();
    wands.settings = { wands: [12, null], facing: "auto" };
    play(wands, new Map([[12, () => [0, 1, 0]], [5, wave([1, 1, 0])]]), 2);
    check("a wand set in Settings is that caster's without a wave", wands.casters[0].id === 12 && wands.casters[1].id === 5);
  }
  {
    const wands = new MocapWands();
    wands.settings = { wands: [54, -1], facing: "auto" };
    play(wands, new Map([[54, () => [0, 1, 0]], [7, wave([1, 1, 0])]]), 2);
    check("a caster set to no wand takes none, however much else is waved", wands.casters[0].id === 54 && wands.casters[1].id === null && wands.present === 1);
  }

  // Wands known by the shape of their markers (a line), whatever their IDs.
  {
    const wands = new MocapWands();
    const resting = (p: Vec3): Path => () => p;
    play(wands, new Map([[56, resting([0.6, 1.0, 0])], [55, resting([-0.6, 1.0, 0])], [7, wave([0, 0.3, 1])]]), 1, 10, new Map([[55, true], [56, true], [7, false]]));
    check("two rigid bodies with their markers in a line are both wands, unwaved", wands.casters[0].id === 55 && wands.casters[1].id === 56 && wands.present === 2);
    check("a rigid body with its markers spread out is no wand, however it moves", wands.bodies.get(7)?.caster === null && !!wands.bodies.get(7)?.waved);
  }
  {
    // The second wand comes into view later: the first keeps its caster.
    const wands = new MocapWands();
    const lines = new Map([[55, true], [56, true]]);
    play(wands, new Map([[56, wave([0.6, 1.2, 0])], [55, () => null]]), 1, 10, lines);
    check("one wand in view by its shape: one caster", wands.casters[0].id === 56 && wands.present === 1);
    play(wands, new Map([[56, wave([0.6, 1.2, 0])], [55, () => [-0.6, 1.0, 0]]]), 1, 11.1, lines);
    check("a wand coming into view takes the free caster, not the other's", wands.casters[0].id === 56 && wands.casters[1].id === 55 && wands.present === 2);
  }
  {
    // A stick lying on a shelf, also a line, gives way to a wand being waved.
    const wands = new MocapWands();
    const lines = new Map([[30, true], [55, true], [60, true]]);
    const shelf: Path = () => [2, 1.5, 2];
    play(wands, new Map([[30, shelf], [55, wave([-0.6, 1.2, 0])], [60, () => null]]), 1, 10, lines);
    check("a line on a shelf is a wand while nothing better is", wands.casters[0].id === 30 && wands.casters[1].id === 55);
    play(wands, new Map([[30, shelf], [55, wave([-0.6, 1.2, 0])], [60, wave([0.6, 1.2, 0])]]), 1, 11.1, lines);
    check("...and gives way to a waved one, which the other caster keeps theirs for", wands.casters[0].id === 60 && wands.casters[1].id === 55);
  }

  // One player: Caster I alone, with whichever wand was waved last.
  {
    const wands = new MocapWands();
    wands.players = 1;
    const lines = new Map([[55, true], [56, true]]);
    const resting = (p: Vec3): Path => () => p;
    play(wands, new Map([[55, resting([-0.6, 1.0, 0])], [56, resting([0.6, 1.0, 0])]]), 1, 10, lines);
    check("one player, two wands: only Caster I has one", wands.casters[0].id === 55 && wands.casters[1].id === null && wands.present === 1);
    play(wands, new Map([[55, resting([-0.6, 1.0, 0])], [56, wave([0.6, 1.2, 0])]]), 1, 11.1, lines);
    check("one player picks up the other wand and waves it: it is theirs", wands.casters[0].id === 56 && wands.casters[1].id === null);
    play(wands, new Map([[55, wave([-0.6, 1.2, 0])], [56, resting([0.6, 1.0, 0])]]), 1, 12.2, lines);
    check("...and back again", wands.casters[0].id === 55);
    // A wand drawn with is centred on the glass, not in a half.
    const p = wands.toGlass(0, wands.casters[0].tip!, 480, 270);
    check("one player's wand is drawn in the middle of the glass", Math.abs(p.x - 240) < 120, `x ${p.x.toFixed(0)}`);
    wands.players = 2;
    play(wands, new Map([[55, resting([-0.6, 1.0, 0])], [56, resting([0.6, 1.0, 0])]]), 0.2, 13.3, lines);
    check("back to two players: both wands have casters", wands.casters[0].id === 55 && wands.casters[1].id === 56 && wands.present === 2);
  }

  // Out of Motive's view mid-stroke: not read as a spell.
  {
    const wands = new MocapWands();
    const centre: Vec3 = [0, 1.3, 0];
    const stroke = airStroke("circle", rng(3), 0, centre);
    // Hidden for 0.6 s from well into the circle (it eases in from rest).
    const from = 1.2 + stroke.drawStart + 0.7;
    const path = waveFirst(stroke.path, centre);
    const hidden: Path = (t) => (t > from && t < from + 0.6 ? null : path(t));
    const strokes = play(wands, new Map([[1, hidden]]), 1.2 + stroke.seconds);
    const lost = strokes.find((s) => s.reason === "lost");
    check("a wand lost from view mid-stroke casts nothing", !!lost && !lost.result?.id, lost?.result?.detail ?? "no lost stroke");
  }

  // Two casters at once, each read as their own.
  {
    const wands = new MocapWands();
    const left: Vec3 = [-0.7, 1.3, 0];
    const rightAt: Vec3 = [0.7, 1.3, 0];
    const one = airStroke("triangle", rng(11), 10, left);
    const two = airStroke("square", rng(12), 350, rightAt);
    const strokes = play(wands, new Map([[1, waveFirst(one.path, left)], [2, waveFirst(two.path, rightAt)]]), 1.2 + Math.max(one.seconds, two.seconds));
    const got = strokes.filter((s) => s.result?.id).map((s) => `${s.caster}:${s.result!.id}`);
    check("two casters drawing at once are read apart", got.includes("0:triangle") && got.includes("1:square"), got.join(", "));
  }
}
