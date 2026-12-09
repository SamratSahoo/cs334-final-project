// People from body tracking, kept on the same caster from frame to frame.
// Plain logic with no browser parts, so it runs in the body-tracking worker
// and in the clip replay tool alike.

import { dist, type Pt } from "../geometry";
import type { Anchor } from "./wands";

// Landmark numbers in MediaPipe's pose model.
const SHOULDERS = [11, 12];
const HANDS = [
  [15, 17, 19],
  [16, 18, 20],
]; // Wrist, pinky knuckle, index knuckle; left then right.
export const BONES: [number, number][] = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
];

export type Landmark = Pt & { v: number }; // In frame pixels; v is visibility, 0-1.

export interface Body {
  points: Landmark[]; // All landmarks.
  centre: Pt;
  anchor: Anchor;
  seenAt: number;
}

export class BodyTracker {
  bodies: [Body | null, Body | null] = [null, null];

  // Takes the people found in one frame (each a list of landmarks) and keeps
  // each caster on the same person: nearest first, then newcomers take a free
  // slot, the left one for whoever stands on the left.
  update(found: Landmark[][], now: number, frameW: number): [Body | null, Body | null] {
    const people = found
      .map((points) => {
        const [a, b] = SHOULDERS.map((i) => points[i]);
        return { points, a, b };
      })
      .filter((p) => p.a && p.b && p.a.v > 0.4 && p.b.v > 0.4)
      .map((p) => {
        const scale = Math.max(8, dist(p.a, p.b));
        const hands = HANDS.map((ids) => {
          let x = 0;
          let y = 0;
          let w = 0;
          for (const id of ids) {
            const q = p.points[id];
            x += q.x * q.v;
            y += q.y * q.v;
            w += q.v;
          }
          return { p: { x: x / (w || 1), y: y / (w || 1) }, visibility: p.points[ids[0]].v };
        });
        return {
          points: p.points,
          centre: { x: (p.a.x + p.b.x) / 2, y: (p.a.y + p.b.y) / 2 },
          anchor: { hands, scale, centre: { x: (p.a.x + p.b.x) / 2, y: (p.a.y + p.b.y) / 2 } },
          clear: p.a.v + p.b.v,
        };
      })
      // The model now and then finds one person twice: keep the clearer.
      .sort((p, q) => q.clear - p.clear)
      .filter((p, i, all) => !all.slice(0, i).some((q) => dist(p.centre, q.centre) < 0.5 * Math.max(p.anchor.scale, q.anchor.scale)))
      .map(({ clear: _, ...person }) => person);

    const next: [Body | null, Body | null] = [null, null];
    const taken = new Set<number>();
    const pairs: { slot: 0 | 1; j: number; d: number }[] = [];
    for (const slot of [0, 1] as const) {
      const known = this.bodies[slot];
      if (!known || now - known.seenAt > 1500) continue;
      people.forEach((person, j) => pairs.push({ slot, j, d: dist(known.centre, person.centre) }));
    }
    pairs.sort((a, b) => a.d - b.d);
    for (const pair of pairs) {
      if (next[pair.slot] || taken.has(pair.j) || pair.d > frameW * 0.3) continue;
      next[pair.slot] = { ...people[pair.j], seenAt: now };
      taken.add(pair.j);
    }
    people
      .map((person, j) => ({ person, j }))
      .filter(({ j }) => !taken.has(j))
      .sort((a, b) => a.person.centre.x - b.person.centre.x)
      .forEach(({ person }) => {
        const free = ([0, 1] as const).filter(
          (slot) => !next[slot] && !(this.bodies[slot] && now - this.bodies[slot]!.seenAt <= 1500),
        );
        if (!free.length) return;
        const slot = free.length === 2 ? (person.centre.x < frameW / 2 ? 0 : 1) : free[0];
        next[slot] = { ...person, seenAt: now };
      });
    // Someone briefly missed stays for a moment.
    for (const slot of [0, 1] as const) {
      const known = this.bodies[slot];
      if (!next[slot] && known && now - known.seenAt <= 500) next[slot] = known;
    }
    this.bodies = next;
    return next;
  }

  anchors(now: number): [Anchor | null, Anchor | null] {
    return this.bodies.map((body) => (body && now - body.seenAt < 500 ? body.anchor : null)) as [
      Anchor | null,
      Anchor | null,
    ];
  }

  reset() {
    this.bodies = [null, null];
  }
}
