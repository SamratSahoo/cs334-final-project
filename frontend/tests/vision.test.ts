import { dist } from "../src/spells/geometry";
import { StickFinder } from "../src/spells/vision/sticks";
import { type StrokeDone, Wands } from "../src/spells/vision/wands";
import { check, section } from "./check";
import { Scene, type SceneOptions } from "./scene";

export interface SceneReport {
  steps: number; // Shapes drawn with a wand in hand.
  right: number;
  wrongOrMissed: string[];
  extra: string[]; // Spells cast that nobody drew with a wand.
  seen: [number, number]; // Share of wand-in-view frames each wand was confirmed in.
  ghost: [number, number]; // Share of no-wand frames a wand was wrongly confirmed in.
  tipError: [number, number]; // Median pixels from the true tip while confirmed.
  ms: number; // Mean finder time per frame.
}

export function runScene(options: Partial<SceneOptions>, fps = 30, verbose = false): SceneReport {
  const scene = new Scene(options);
  const { w, h } = scene.o;
  const finder = new StickFinder(w, h);
  const wands = new Wands();
  const strokes: StrokeDone[] = [];
  const found = [0, 0];
  const visible = [0, 0];
  const ghosts = [0, 0];
  const hidden = [0, 0];
  const goneSince = [0, 0];
  const errors: number[][] = [[], []];
  let frames = 0;
  let ms = 0;
  for (let i = 0; i * (1 / fps) < scene.duration; i++) {
    const t = i / fps;
    scene.render(t, fps, finder.gray);
    const segments = finder.process(t * 1000);
    ms += finder.millis;
    const done = wands.update(segments, t * 1000, { w, h }, [null, null]);
    finder.hold(wands.held(t * 1000));
    for (const stroke of done) {
      strokes.push(stroke);
      if (verbose) {
        console.log(
          `    t=${(stroke.endedAt / 1000).toFixed(2)} caster ${stroke.caster + 1}: ${stroke.result?.id ?? "-"} (${stroke.reason}, ${stroke.points.length} pts) ${stroke.result?.detail ?? "too small"}`,
        );
      }
    }
    for (const c of [0, 1] as const) {
      const track = wands.wand(c);
      // As the page shows it: a wand unseen for a moment is not drawn.
      const confirmed = !!track && (track.drawing || t * 1000 - track.lastSeen <= 150);
      if (scene.wandVisible(c, t)) {
        goneSince[c] = -1;
        visible[c]++;
        if (confirmed && track?.ends) {
          found[c]++;
          errors[c].push(dist(track.ends[0], scene.tip(c, t)));
        }
      } else if (goneSince[c] < 0 || t - goneSince[c] > 0.25) {
        // A wand that has only just gone is still shown for a moment.
        if (goneSince[c] < 0) goneSince[c] = t;
        else {
          hidden[c]++;
          if (confirmed) ghosts[c]++;
        }
      }
    }
    frames++;
  }

  const used = new Set<StrokeDone>();
  let right = 0;
  let steps = 0;
  const wrongOrMissed: string[] = [];
  for (const step of scene.steps) {
    if (!scene.o.wands[step.caster]) continue; // Drawn with an empty hand: should cast nothing.
    steps++;
    const mine = strokes.filter(
      (s) => s.caster === step.caster && s.result?.id && s.endedAt / 1000 >= step.start && s.endedAt / 1000 <= step.end + 1.2,
    );
    mine.forEach((s) => used.add(s));
    const ids = mine.map((s) => s.result!.id);
    if (ids.length === 1 && ids[0] === step.shape) right++;
    else wrongOrMissed.push(`C${step.caster + 1} ${step.shape}→${ids.join("+") || "nothing"}`);
  }
  const extra = strokes
    .filter((s) => s.result?.id && !used.has(s))
    .map((s) => `C${s.caster + 1} ${s.result!.id}@${(s.endedAt / 1000).toFixed(1)}s`);
  const median = (a: number[]) => (a.length ? a.slice().sort((x, y) => x - y)[Math.floor(a.length / 2)] : NaN);
  const share = (a: number, b: number) => (b ? a / b : 0);
  return {
    steps,
    right,
    wrongOrMissed,
    extra,
    seen: [share(found[0], visible[0]), share(found[1], visible[1])],
    ghost: [share(ghosts[0], hidden[0]), share(ghosts[1], hidden[1])],
    tipError: [median(errors[0]), median(errors[1])],
    ms: ms / frames,
  };
}

// Regression guards, set a little under what the finder reads today.
export const VARIANTS: { name: string; options: Partial<SceneOptions>; need: number }[] = [
  { name: "dark wands, room clutter", options: {}, need: 0.85 },
  { name: "light wands", options: { stickShade: [225, 230], seed: 11 }, need: 0.75 },
  { name: "thin wands (1.5 px)", options: { stickWidth: 1.5, seed: 12 }, need: 0.75 },
  { name: "heavy motion blur", options: { blur: 0.9, seed: 13 }, need: 0.7 },
  { name: "noisy, dim camera", options: { noise: 5, seed: 14 }, need: 0.7 },
  { name: "small shapes", options: { size: 1.2, seed: 15 }, need: 0.7 },
  { name: "striped shirts, lanyards, fingers, exposure jumps", options: { clutter: true, seed: 16 }, need: 0.75 },
  { name: "wands lowered out of sight between spells", options: { lowered: true, clutter: true, seed: 17 }, need: 0.7 },
  { name: "no wands: empty hands drawing, with clutter", options: { wands: [false, false], clutter: true, seed: 18 }, need: 1 },
  { name: "only Caster 1 has a wand", options: { wands: [true, false], clutter: true, seed: 19 }, need: 0.75 },
];

export function visionTests(verbose = false, only?: number) {
  section("Wand finder on a synthetic camera feed (480x270, 30 fps)");
  for (const [i, variant] of VARIANTS.entries()) {
    if (only !== undefined && i !== only) continue;
    const r = runScene(variant.options, 30, verbose);
    const share = r.steps ? r.right / r.steps : 1;
    // With no wand in view, a wand must almost never be "found".
    const ghostFree = r.ghost[0] < 0.03 && r.ghost[1] < 0.03;
    const pct = (x: number) => `${Math.round(x * 100)}%`;
    check(
      `${variant.name}: ${r.right}/${r.steps} spells read right, ${r.extra.length} stray`,
      share >= variant.need && r.extra.length <= (r.steps ? 3 : 0) && ghostFree,
      `wands found in ${pct(r.seen[0])}/${pct(r.seen[1])} of frames in view, wrongly in ${pct(r.ghost[0])}/${pct(r.ghost[1])} out of view, tip error ${r.tipError[0].toFixed(1)}/${r.tipError[1].toFixed(1)} px, ${r.ms.toFixed(1)} ms/frame` +
        (r.wrongOrMissed.length ? `; missed: ${r.wrongOrMissed.join(", ")}` : "") +
        (r.extra.length ? `; stray: ${r.extra.join(", ")}` : ""),
    );
  }
}
