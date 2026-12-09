// Every spell, what two casters' spells make together, and the mana rules.
// Change the game's numbers and names here; the guidebook reads from this too.

import type { ShapeId } from "./shapes";

export type SpellKind = "init" | "perform" | "goal";

export interface Spell {
  shape: ShapeId;
  name: string;
  kind: SpellKind;
  mana: number; // Gained by one caster alone; more when cast together.
  level?: 1 | 2 | 3; // Goal spells: the hoop this shape opens.
  drone: string; // What the drone will do.
  howTo: string; // How to draw it.
}

export const SPELLS: Record<ShapeId, Spell> = {
  twirl: {
    shape: "twirl",
    name: "Leviosa",
    kind: "init",
    mana: 0,
    drone: "Takes off and hovers",
    howTo: "Both casters loop the wand round and round, two or more times",
  },
  hline: {
    shape: "hline",
    name: "Horizontal line",
    kind: "perform",
    mana: 10,
    drone: "Moves left and right",
    howTo: "One level swipe, either way",
  },
  vline: {
    shape: "vline",
    name: "Vertical line",
    kind: "perform",
    mana: 10,
    drone: "Moves up and down",
    howTo: "One upright stroke, up or down",
  },
  triangle: {
    shape: "triangle",
    name: "Triangle",
    kind: "perform",
    mana: 20,
    drone: "Flies a triangle on the XZ plane",
    howTo: "Three straight sides, back to where you started",
  },
  circle: {
    shape: "circle",
    name: "Circle",
    kind: "perform",
    mana: 40,
    drone: "Loops the loop: a circle in the air",
    howTo: "Once around, then hold still",
  },
  square: {
    shape: "square",
    name: "Square",
    kind: "goal",
    mana: 0,
    level: 1,
    drone: "Flies through hoop 1",
    howTo: "Four straight sides with sharp corners",
  },
  heart: {
    shape: "heart",
    name: "Heart",
    kind: "goal",
    mana: 0,
    level: 2,
    drone: "Flies through hoop 2",
    howTo: "Start in the dip, round one side to the point, up the other side",
  },
  star: {
    shape: "star",
    name: "Star",
    kind: "goal",
    mana: 0,
    level: 3,
    drone: "Flies through hoop 3",
    howTo: "Five straight strokes from point to point, without lifting",
  },
};

export const INIT_SHAPES: ShapeId[] = ["twirl"];
export const PERFORM_SHAPES: ShapeId[] = ["hline", "vline", "triangle", "circle"];
export const GOAL_SHAPES: ShapeId[] = ["square", "heart", "star"];

export const goalFor = (level: number): ShapeId => GOAL_SHAPES[Math.min(Math.max(level, 1), 3) - 1];

export const MANA = {
  max: 100,
  duet: 1.25, // Both cast, different spells.
  harmony: 1.5, // Both cast the same spell.
  inSync: 2, // The same spell, finished within syncSeconds of each other.
  syncSeconds: 0.75,
  roundTo: 5,
};

// Timed rounds (the Start button): the clock starts at the first Leviosa,
// and each hoop flown (a goal spell: square, heart, star) scores.
export const ROUND = {
  seconds: 120,
  pointsPerHoop: 1,
};

export interface Combo {
  name: string;
  drone: string;
}

export const comboKey = (a: ShapeId, b: ShapeId) => [a, b].sort().join("+");

// What the drone does when both casters' spells land together.
export const COMBOS: Record<string, Combo> = {
  [comboKey("hline", "hline")]: { name: "Grand Sway", drone: "Sways wide, left and right" },
  [comboKey("vline", "vline")]: { name: "Grand Bob", drone: "Rises and dips, extra tall" },
  [comboKey("triangle", "triangle")]: { name: "Triangle Spin", drone: "Flies a big triangle on the XZ plane, then again upside down: a star" },
  [comboKey("circle", "circle")]: { name: "Double Loop", drone: "Loops the loop twice, bigger" },
  [comboKey("hline", "vline")]: { name: "Figure Eight", drone: "Sways and bobs at once, tracing a sideways 8" },
  [comboKey("hline", "triangle")]: { name: "Slalom", drone: "Weaves along a triangle on the XZ plane" },
  [comboKey("hline", "circle")]: { name: "Barrel Roll", drone: "Rolls sideways, looping the loop as it slides along" },
  [comboKey("vline", "triangle")]: { name: "Rising Triangle", drone: "Climbs a triangle on the YZ plane: up, away and back" },
  [comboKey("vline", "circle")]: { name: "Pop Loop", drone: "Hops up, then loops the loop" },
  [comboKey("triangle", "circle")]: { name: "Trick Triangle", drone: "Flies a triangle on the XZ plane, looping the loop at a corner" },
};

export type Teamwork = "solo" | "duet" | "harmony";

const rounded = (value: number) => Math.round(value / MANA.roundTo) * MANA.roundTo;

// Mana for one caster alone, or for both casters' spells landing together.
export function manaFor(a: ShapeId, b?: ShapeId, inSync = false): { mana: number; teamwork: Teamwork } {
  const base = SPELLS[a].mana;
  if (!b) return { mana: base, teamwork: "solo" };
  const both = base + SPELLS[b].mana;
  if (a !== b) return { mana: rounded(both * MANA.duet), teamwork: "duet" };
  return { mana: rounded(both * (inSync ? MANA.inSync : MANA.harmony)), teamwork: "harmony" };
}
