// Timed rounds: the clock from the first Leviosa, a point for each hoop, and
// the hoops coming round again.

import { type Cast, SpellGame } from "../src/spells/game";
import { clock, Round } from "../src/spells/round";
import type { ShapeId } from "../src/spells/shapes";
import { ROUND } from "../src/spells/spellbook";
import { check, section } from "./check";

const cast = (caster: 0 | 1, shape: ShapeId, at: number): Cast => ({ caster, shape, at, score: 1 });

export function roundTests() {
  section("Timed rounds");

  check("the clock reads minutes and seconds", clock(120) === "2:00" && clock(65.2) === "1:06" && clock(0) === "0:00");

  const g = new SpellGame();
  g.options = { window: 3, practice: false, loop: true };
  const r = new Round(120);
  r.start();
  // Play a game through the round, at `at` seconds (the round's clock in ms).
  const both = (shape: ShapeId, at: number) => {
    g.cast(cast(0, shape, at));
    for (const o of g.cast(cast(1, shape, at + 0.2))) r.outcome(o, at * 1000);
  };

  both("circle", 1);
  check("before Leviosa the clock waits", r.state === "ready" && r.left(1000) === 120);
  g.cast(cast(0, "twirl", 5));
  const began = g.cast(cast(1, "twirl", 5.3)).map((o) => r.outcome(o, 5300));
  check("the first Leviosa starts the clock (the moment for the photo)", began[0] === true && r.state === "running" && r.endsAt === 5300 + 120_000);
  check("the clock counts down", Math.abs(r.left(65_300) - 60) < 1e-6);

  for (const [i, goal] of (["square", "heart", "star", "square"] as ShapeId[]).entries()) {
    g.mana = 100;
    both(goal, 10 + 10 * i);
  }
  check(
    "each hoop scores, and after the star the hoops come round again",
    r.hoops === 4 && r.points === 4 * ROUND.pointsPerHoop && g.phase === "flying" && g.level === 2,
    `hoops ${r.hoops}, level ${g.level}, phase ${g.phase}`,
  );
  g.mana = 50;
  both("heart", 60);
  check("a hoop without the mana scores nothing", r.hoops === 4);

  check("the round runs until the time is up", !r.tick(125_000) && r.state === "running");
  check("then it is over, once", r.tick(125_300) && r.state === "over" && !r.tick(126_000) && r.left(126_000) === 0);
  g.mana = 100;
  both("heart", 130);
  check("a hoop after the time is up scores nothing", r.hoops === 4);

  // Called off before Leviosa: nothing runs.
  const off = new Round(120);
  off.start();
  off.cancel();
  check("a cancelled round is off", off.state === "off" && !off.tick(1e9));

  // Free play still ends at the star.
  const free = new SpellGame();
  free.options = { window: 3, practice: true };
  free.cast(cast(0, "twirl", 0));
  for (const [i, goal] of (["square", "heart", "star"] as ShapeId[]).entries()) {
    free.mana = 100;
    free.cast(cast(0, goal, 5 + i));
  }
  check("outside a round the star still wins the game", free.phase === "won");
}
