import { recognize } from "../src/spells/recognize";
import type { ShapeId } from "../src/spells/shapes";
import { STROKES } from "../src/spells/shapes";
import { check, section } from "./check";
import { drawn, rng, scribble } from "./synth";

const SHAPES: ShapeId[] = ["twirl", "hline", "vline", "triangle", "circle", "square", "heart", "star"];

export function recognizeTests(trials = 300) {
  section("Recogniser: the templates themselves");
  for (const shape of SHAPES) {
    const result = recognize(STROKES[shape].map((p) => ({ x: p.x * 60, y: p.y * 60 })));
    check(`${shape} template reads as ${shape}`, result.id === shape, result.detail);
  }

  section(`Recogniser: ${trials} hand-drawn strokes per shape`);
  const r = rng(1234);
  const header = ["drawn \\ read", ...SHAPES.map((s) => s.slice(0, 6)), "none"];
  const rows: string[][] = [];
  for (const shape of SHAPES) {
    const counts = new Map<string, number>();
    for (let i = 0; i < trials; i++) {
      const id = recognize(drawn(shape, r)).id ?? "none";
      counts.set(id, (counts.get(id) ?? 0) + 1);
    }
    const right = counts.get(shape) ?? 0;
    const wrong = trials - right - (counts.get("none") ?? 0);
    rows.push([shape, ...SHAPES.map((s) => String(counts.get(s) ?? 0)), String(counts.get("none") ?? 0)]);
    check(`${shape}: at least 90% read right, under 4% read as another spell`, right >= 0.9 * trials && wrong < 0.04 * trials, `${((100 * right) / trials).toFixed(1)}% right, ${((100 * wrong) / trials).toFixed(1)}% wrong`);
  }
  console.log("\n" + [header, ...rows].map((row) => row.map((c) => c.padStart(8)).join("")).join("\n"));

  section("Recogniser: movements that are not spells");
  const accepted = new Map<string, number>();
  const kinds = ["random walk", "zigzag", "S curve", "arc", "diagonal"];
  for (let kind = 0; kind < kinds.length; kind++) {
    let n = 0;
    for (let i = 0; i < 100; i++) {
      const id = recognize(scribble(kind, r)).id;
      if (id) {
        n++;
        accepted.set(id, (accepted.get(id) ?? 0) + 1);
      }
    }
    check(`${kinds[kind]}: mostly ignored`, n <= 25, `${n}% read as a spell`);
  }
  console.log(`  read as: ${[...accepted].map(([k, v]) => `${k} ${v}`).join(", ") || "nothing"}`);
}
