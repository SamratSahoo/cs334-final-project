// The rules: pairs up the two casters' spells, keeps the mana and the level,
// and says what the drone should do. It knows nothing about cameras.
//
// A spell waits up to `window` seconds for the other caster's. Two spells
// that land together make a duet (different) or a harmony (the same); a
// spell left alone counts as a solo once the window runs out.

import type { ShapeId } from "./shapes";
import { COMBOS, comboKey, goalFor, MANA, manaFor, SPELLS, type Teamwork } from "./spellbook";

export interface Cast {
  caster: 0 | 1;
  shape: ShapeId;
  at: number; // Seconds.
  score: number;
}

export type OutcomeKind = "leviosa" | "perform" | "goal" | "victory" | "fizzle";

export interface Outcome {
  id: number;
  at: number;
  kind: OutcomeKind;
  title: string;
  detail: string;
  drone: string | null; // What the drone should do, when it should do anything.
  mana: number; // Mana gained.
  casts: Cast[];
  teamwork: Teamwork;
  inSync: boolean;
}

export type Phase = "asleep" | "flying" | "won";

export interface GameOptions {
  window: number; // Seconds a spell waits for the other caster's.
  practice: boolean; // One caster can play alone: no waiting, Leviosa and hoops alone.
  loop?: boolean; // After the last hoop, start over at the first (timed rounds), rather than win.
}

const LEVELS = 3;

export class SpellGame {
  phase: Phase = "asleep";
  mana = 0;
  level = 1;
  pending: [Cast | null, Cast | null] = [null, null];
  log: Outcome[] = [];
  options: GameOptions = { window: 3, practice: false };
  private nextId = 1;

  reset() {
    this.phase = "asleep";
    this.mana = 0;
    this.level = 1;
    this.pending = [null, null];
    this.log = [];
  }

  // A recognised spell from one caster. Returns whatever it resolved.
  cast(cast: Cast): Outcome[] {
    const out: Outcome[] = [];
    if (this.options.practice) {
      out.push(this.resolve([cast]));
      return out;
    }
    const other = this.pending[1 - cast.caster];
    if (other && cast.at - other.at <= this.options.window) {
      this.pending[1 - cast.caster] = null;
      out.push(this.resolve(cast.caster === 0 ? [cast, other] : [other, cast]));
      return out;
    }
    const earlier = this.pending[cast.caster];
    if (earlier) out.push(this.resolve([earlier]));
    this.pending[cast.caster] = cast;
    return out;
  }

  // Lets lone spells count once the other caster has had their chance.
  update(now: number): Outcome[] {
    const out: Outcome[] = [];
    for (const i of [0, 1] as const) {
      const waiting = this.pending[i];
      if (waiting && now - waiting.at > this.options.window) {
        this.pending[i] = null;
        out.push(this.resolve([waiting]));
      }
    }
    return out;
  }

  // Seconds a caster's spell has left to wait for the other's, or null.
  waiting(caster: 0 | 1, now: number): number | null {
    const cast = this.pending[caster];
    return cast ? Math.max(0, this.options.window - (now - cast.at)) : null;
  }

  private outcome(casts: Cast[], fields: Partial<Outcome> & Pick<Outcome, "kind" | "title" | "detail">): Outcome {
    const together = casts.length === 2;
    const result: Outcome = {
      id: this.nextId++,
      at: Math.max(...casts.map((c) => c.at)),
      drone: null,
      mana: 0,
      casts,
      teamwork: together ? (casts[0].shape === casts[1].shape ? "harmony" : "duet") : "solo",
      inSync: together && Math.abs(casts[0].at - casts[1].at) <= MANA.syncSeconds,
      ...fields,
    };
    this.log.unshift(result);
    this.log.length = Math.min(this.log.length, 30);
    return result;
  }

  private fizzle(casts: Cast[], title: string, detail: string): Outcome {
    return this.outcome(casts, { kind: "fizzle", title, detail });
  }

  private resolve(casts: Cast[]): Outcome {
    const shapes = casts.map((c) => c.shape);
    const together = casts.length === 2;
    const alone = !together && !this.options.practice;
    const goal = goalFor(this.level);

    if (this.phase === "won") {
      return this.fizzle(casts, "The quest is complete", "Start a new game to play again");
    }

    // Leviosa: both casters twirl.
    if (shapes.includes("twirl")) {
      const allTwirl = shapes.every((s) => s === "twirl");
      if (allTwirl && !alone) {
        if (this.phase === "flying") {
          return this.fizzle(casts, "Already aloft", "The drone is flying. Cast a performance spell");
        }
        this.phase = "flying";
        return this.outcome(casts, {
          kind: "leviosa",
          title: "Leviosa!",
          detail: "The drone rises. Now perform to gather mana",
          drone: SPELLS.twirl.drone,
        });
      }
      if (this.phase === "asleep") {
        return this.fizzle(
          casts,
          "Leviosa needs both casters",
          alone ? "Twirl together, within a few seconds of each other" : "Both casters twirl to wake the drone",
        );
      }
      // Already flying: a stray twirl alongside another spell is ignored.
      const rest = casts.filter((c) => c.shape !== "twirl");
      if (!rest.length) return this.fizzle(casts, "Already aloft", "The drone is flying. Cast a performance spell");
      return this.resolve(rest);
    }

    if (this.phase === "asleep") {
      return this.fizzle(casts, "The drone is asleep", "Both casters twirl (Leviosa) to wake it first");
    }

    // Goal spells: both casters draw this level's shape with full mana.
    const goalShapes = shapes.filter((s) => SPELLS[s].kind === "goal");
    if (goalShapes.length) {
      const wrong = goalShapes.find((s) => s !== goal);
      if (wrong) {
        return this.fizzle(
          casts,
          `The ${SPELLS[wrong].name} opens hoop ${SPELLS[wrong].level}`,
          `Hoop ${this.level} needs the ${SPELLS[goal].name}`,
        );
      }
      if (alone || goalShapes.length !== shapes.length) {
        return this.fizzle(casts, `Both casters draw the ${SPELLS[goal].name}`, "Goal spells need you both, together");
      }
      if (this.mana < MANA.max) {
        return this.fizzle(casts, "Not enough mana", `Hoop ${this.level} needs ${MANA.max} mana. You have ${this.mana}`);
      }
      const cleared = this.level;
      this.mana = 0;
      this.level += 1;
      if (this.level > LEVELS && this.options.loop) {
        this.level = 1;
        return this.outcome(casts, {
          kind: "goal",
          title: `Through hoop ${cleared}!`,
          detail: `All three hoops flown. Round again: gather mana, then draw the ${SPELLS[goalFor(1)].name}`,
          drone: SPELLS[goal].drone,
        });
      }
      if (this.level > LEVELS) {
        this.phase = "won";
        this.level = LEVELS;
        return this.outcome(casts, {
          kind: "victory",
          title: "Through the last hoop!",
          detail: "All three hoops cleared. The quest is complete",
          drone: SPELLS[goal].drone,
        });
      }
      return this.outcome(casts, {
        kind: "goal",
        title: `Through hoop ${cleared}!`,
        detail: `On to hoop ${this.level}: gather mana, then draw the ${SPELLS[goalFor(this.level)].name}`,
        drone: SPELLS[goal].drone,
      });
    }

    // Performance spells.
    const inSync = together && Math.abs(casts[0].at - casts[1].at) <= MANA.syncSeconds;
    const { mana, teamwork } = manaFor(shapes[0], shapes[1], inSync);
    const before = this.mana;
    this.mana = Math.min(MANA.max, this.mana + mana);
    const gained = this.mana - before;
    // With one player, a spell makes the pair of two of it (the table's
    // diagonal), as the drone flies it; the mana stays a solo's.
    const pair = together ? comboKey(shapes[0], shapes[1]) : this.options.practice ? comboKey(shapes[0], shapes[0]) : null;
    const combo = pair ? COMBOS[pair] : null;
    const label = teamwork === "harmony" ? "Harmony" : teamwork === "duet" ? "Duet" : "Solo";
    const bonus = teamwork === "harmony" ? (inSync ? ` · in sync ×${MANA.inSync}` : ` · ×${MANA.harmony}`) : teamwork === "duet" ? ` · ×${MANA.duet}` : "";
    const full = this.mana >= MANA.max ? ` · Mana full: draw the ${SPELLS[goal].name}${this.options.practice ? "" : " together"}` : "";
    return this.outcome(casts, {
      kind: "perform",
      title: combo ? `${label}: ${combo.name}` : SPELLS[shapes[0]].name,
      detail: `+${gained} mana${bonus}${full}`,
      drone: combo ? combo.drone : SPELLS[shapes[0]].drone,
      mana: gained,
    });
  }
}
