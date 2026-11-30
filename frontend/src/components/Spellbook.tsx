import { useState } from "react";
import type { ShapeId } from "../spells/shapes";
import { COMBOS, comboKey, GOAL_SHAPES, MANA, manaFor, PERFORM_SHAPES, SPELLS } from "../spells/spellbook";
import { Glyph } from "./Glyph";

function SpellCard({ shape, note }: { shape: ShapeId; note: string }) {
  const spell = SPELLS[shape];
  return (
    <article className="spell-card">
      <Glyph shape={shape} size={92} animate label={`How to draw: ${spell.name}`} />
      <div className="spell-card-text">
        <h4>
          {spell.name}
          {spell.kind === "init" && <span className="spell-alias"> · Twirl</span>}
        </h4>
        <div className="spell-note">{note}</div>
        <p className="spell-drone">
          <span className="label">Drone</span> {spell.drone}
        </p>
        <p className="spell-how">
          <span className="label">Draw</span> {spell.howTo}
        </p>
      </div>
    </article>
  );
}

const short: Record<ShapeId, string> = {
  twirl: "Twirl",
  hline: "Horizontal",
  vline: "Vertical",
  triangle: "Triangle",
  circle: "Circle",
  square: "Square",
  heart: "Heart",
  star: "Star",
};

function Combinations() {
  const [picked, setPicked] = useState<string>(comboKey("hline", "vline"));
  const combo = COMBOS[picked];
  const [a, b] = picked.split("+") as [ShapeId, ShapeId];
  const sync = a === b ? manaFor(a, b, true).mana : null;
  return (
    <div className="combo">
      <table className="combo-grid">
        <caption className="sr-only">What two spells make together</caption>
        <thead>
          <tr>
            <th scope="col">
              <span className="combo-axis">
                <span className="caster-chip c1">I</span> × <span className="caster-chip c2">II</span>
              </span>
            </th>
            {PERFORM_SHAPES.map((s) => (
              <th key={s} scope="col">
                <Glyph shape={s} size={26} />
                <span>{short[s]}</span>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {PERFORM_SHAPES.map((row) => (
            <tr key={row}>
              <th scope="row">
                <Glyph shape={row} size={26} />
                <span>{short[row]}</span>
              </th>
              {PERFORM_SHAPES.map((col) => {
                const key = comboKey(row, col);
                const { mana, teamwork } = manaFor(row, col);
                return (
                  <td key={col}>
                    <button
                      className={`combo-cell ${teamwork} ${picked === key ? "picked" : ""}`}
                      aria-pressed={picked === key}
                      onClick={() => setPicked(key)}
                    >
                      <span className="combo-name">{COMBOS[key].name}</span>
                      <span className="combo-mana">+{Math.min(MANA.max, mana)}</span>
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="combo-detail" aria-live="polite">
        <div className="combo-detail-glyphs">
          <Glyph shape={a} size={44} />
          <span>+</span>
          <Glyph shape={b} size={44} />
        </div>
        <h4>{combo.name}</h4>
        <p className="combo-kind">{a === b ? "Harmony: both cast the same spell" : "Duet: different spells together"}</p>
        <p>
          <span className="label">Drone</span> {combo.drone}
        </p>
        <p>
          <span className="label">Mana</span> +{Math.min(MANA.max, manaFor(a, b).mana)}
          {sync !== null && ` (+${Math.min(MANA.max, sync)} in sync)`}
        </p>
      </div>
    </div>
  );
}

export function Spellbook({ window }: { window: number }) {
  return (
    <div className="spellbook">
      <section className="book-section book-how">
        <h3>How to cast</h3>
        <ol className="steps">
          <li>
            <b>Raise your wand</b> where the camera can see it, give it a quick wave so the camera knows it is a
            wand, then hold it still for a moment.
          </li>
          <li>
            <b>Draw the shape</b> in the air in one smooth movement, with the wand's tip.
          </li>
          <li>
            <b>Hold still again</b> to finish. The shape is read when the wand stops.
          </li>
          <li>
            <b>Cast together.</b> When both casters finish within {window} seconds of each other, their spells
            combine. Between spells, move your wand slowly, or the move may read as a line.
          </li>
        </ol>
      </section>

      <section className="book-section">
        <h3>
          Wake the drone <span className="book-tag">0 mana</span>
        </h3>
        <div className="spell-cards one">
          <SpellCard shape="twirl" note="Both casters, together" />
        </div>
      </section>

      <section className="book-section">
        <h3>
          Perform to gather mana <span className="book-tag">up to {MANA.max}</span>
        </h3>
        <div className="spell-cards">
          {PERFORM_SHAPES.map((shape) => (
            <SpellCard key={shape} shape={shape} note={`+${SPELLS[shape].mana} mana alone, more together`} />
          ))}
        </div>
      </section>

      <section className="book-section">
        <h3>
          Fly through the hoops <span className="book-tag">needs {MANA.max} mana</span>
        </h3>
        <div className="spell-cards">
          {GOAL_SHAPES.map((shape) => (
            <SpellCard key={shape} shape={shape} note={`Hoop ${SPELLS[shape].level}: both casters, with full mana`} />
          ))}
        </div>
      </section>

      <section className="book-section">
        <h3>Casting together</h3>
        <div className="teamwork">
          <div className="teamwork-row">
            <b>Alone</b>
            <span>The spell's own mana</span>
            <span className="teamwork-x">×1</span>
          </div>
          <div className="teamwork-row duet">
            <b>Duet</b>
            <span>Different spells, cast together</span>
            <span className="teamwork-x">×{MANA.duet}</span>
          </div>
          <div className="teamwork-row harmony">
            <b>Harmony</b>
            <span>The same spell together</span>
            <span className="teamwork-x">×{MANA.harmony}</span>
          </div>
          <div className="teamwork-row sync">
            <b>In sync</b>
            <span>The same spell, finished within {MANA.syncSeconds} s of each other</span>
            <span className="teamwork-x">×{MANA.inSync}</span>
          </div>
        </div>
        <p className="hint">
          Mana is the two spells added up, times the bonus, rounded to {MANA.roundTo}. It stops at {MANA.max}.
        </p>
        <h3 className="combo-title">What two spells make</h3>
        <Combinations />
        <p className="hint">
          Playing alone (1 player), a spell makes the pair of two of it, down the table's diagonal: a line is the Grand
          Sway, a circle the Double Loop.
        </p>
      </section>

      <section className="book-section">
        <h3>Helping the camera see your wand</h3>
        <ul className="tips">
          <li>Use a straight stick that is clearly darker or lighter than what is behind it.</li>
          <li>Caster I stands on the left of the picture, Caster II on the right.</li>
          <li>Plain clothes help; stripes can look like wands.</li>
          <li>Good light keeps a fast wand sharp. In a dim room, draw a little slower.</li>
        </ul>
      </section>
    </div>
  );
}
