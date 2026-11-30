import { type Cast, SpellGame } from "../src/spells/game";
import type { ShapeId } from "../src/spells/shapes";
import { manaFor } from "../src/spells/spellbook";
import { check, section } from "./check";

const cast = (caster: 0 | 1, shape: ShapeId, at: number): Cast => ({ caster, shape, at, score: 1 });

export function gameTests() {
  section("Game rules");

  check("solo line is 10", manaFor("hline").mana === 10);
  check("duet line + vertical is 25", manaFor("hline", "vline").mana === 25);
  check("harmony triangles are 60", manaFor("triangle", "triangle").mana === 60);
  check("in-sync triangles are 80", manaFor("triangle", "triangle", true).mana === 80);
  check("same spell beats different spells", manaFor("hline", "hline").mana > manaFor("hline", "vline").mana);

  const g = new SpellGame();
  let out = g.cast(cast(0, "hline", 0));
  out.push(...g.update(5));
  check("asleep: a performance spell fizzles", out.length === 1 && out[0].kind === "fizzle" && g.mana === 0);

  out = g.cast(cast(0, "twirl", 10));
  check("one twirl waits for the other caster", out.length === 0 && g.waiting(0, 11) !== null);
  out = g.update(14);
  check("a lone twirl fizzles after the window", out.length === 1 && out[0].kind === "fizzle" && g.phase === "asleep");

  g.cast(cast(0, "twirl", 20));
  out = g.cast(cast(1, "twirl", 21.5));
  check("both twirl: Leviosa", out[0]?.kind === "leviosa" && g.phase === "flying");

  g.cast(cast(0, "triangle", 30));
  out = g.cast(cast(1, "triangle", 30.4));
  check("in-sync harmony triangles: +80", out[0]?.mana === 80 && out[0].teamwork === "harmony" && out[0].inSync, out[0]?.detail);

  g.cast(cast(1, "hline", 40));
  out = g.cast(cast(0, "circle", 42));
  check("duet line + circle: +65 (capped at 100)", out[0]?.teamwork === "duet" && g.mana === 100, `${out[0]?.title} ${out[0]?.detail}`);

  g.cast(cast(0, "heart", 50));
  out = g.cast(cast(1, "heart", 50.5));
  check("wrong hoop's shape fizzles", out[0]?.kind === "fizzle" && g.level === 1, out[0]?.title);

  g.cast(cast(0, "square", 60));
  out = g.update(64);
  check("a lone goal spell fizzles", out[0]?.kind === "fizzle" && g.level === 1);

  g.cast(cast(0, "square", 70));
  out = g.cast(cast(1, "square", 71));
  check("both draw the square with full mana: level 2", out[0]?.kind === "goal" && g.level === 2 && g.mana === 0);

  g.cast(cast(0, "heart", 80));
  out = g.cast(cast(1, "heart", 80.2));
  check("goal without mana fizzles", out[0]?.kind === "fizzle" && g.level === 2, out[0]?.detail);

  g.mana = 100;
  g.cast(cast(0, "heart", 90));
  g.cast(cast(1, "heart", 90.2));
  g.mana = 100;
  g.cast(cast(0, "star", 100));
  out = g.cast(cast(1, "star", 100.3));
  check("star at level 3 wins", out[0]?.kind === "victory" && g.phase === "won");

  const p = new SpellGame();
  p.options.practice = true;
  out = p.cast(cast(0, "twirl", 0));
  check("practice: one caster's twirl is Leviosa at once", out[0]?.kind === "leviosa");
  out = p.cast(cast(1, "circle", 1));
  check("practice: solo circle is +40 at once", out[0]?.mana === 40);
  check(
    "practice: one caster's circle makes the Double Loop (the diagonal), as the drone flies it",
    out[0]?.title === "Solo: Double Loop" && out[0]?.drone === "Loops the loop twice, bigger",
    `${out[0]?.title} / ${out[0]?.drone}`,
  );

  const q = new SpellGame();
  q.cast(cast(0, "twirl", 0));
  q.cast(cast(1, "twirl", 0.5));
  q.cast(cast(0, "hline", 5));
  out = q.cast(cast(0, "vline", 6));
  check("re-casting before the partner answers counts the first as a solo", out.length === 1 && out[0].mana === 10 && q.waiting(0, 6) !== null);
}
