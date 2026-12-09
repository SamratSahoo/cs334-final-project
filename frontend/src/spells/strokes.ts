// Reading a finished wand stroke, the same whichever way the wand was
// followed (camera or mocap): too small to be meant, a line that was not
// brisk enough, or a shape, perhaps after cutting off a move into place.
//
// Distances are in a "unit": the wand's length for the camera, a fixed length
// in metres for mocap. Times are in milliseconds.

import { bounds, dist, type Pt } from "./geometry";
import { recognize, type Recognition } from "./recognize";

export const LINE_MIN = 1.1; // Shortest line spell, in units.
export const LINE_SPEED = 3; // A line spell's top speed, in units a second.
export const NEAR_STOP = 1.6; // Under this many times the resting speed counts as a near-stop.
export const WAVE_TURNS = 2; // A "line" that turns back this often (or more) was a wave to and fro.

// Reads one stroke, or null when it is too small to be a spell. A line spell
// is a long, brisk swipe; a short or calm straight move is just the wand
// being moved somewhere.
export function read(points: Pt[], times: number[], unit: number): Recognition | null {
  const box = bounds(points);
  if (points.length < 4 || Math.hypot(box.w, box.h) < 0.9 * unit) return null;
  const result = recognize(points);
  if (result.id === "hline" || result.id === "vline") {
    if (Math.max(box.w, box.h) < LINE_MIN * unit) {
      return { id: null, score: 0, detail: "Too short for a line", closest: result.id };
    }
    if (peakSpeed(points, times) < LINE_SPEED * unit) {
      return { id: null, score: 0, detail: "Too slow for a line: swipe briskly", closest: result.id };
    }
    // Waving a wand to and fro (to wake it, say) is not a line: a line goes
    // one way (perhaps after one move back into place).
    if (reversals(points) >= WAVE_TURNS) {
      return { id: null, score: 0, detail: "A wave, not a line: swipe one way", closest: result.id };
    }
  }
  return result;
}

// Places inside a stroke where the wand nearly stopped (slowest moments
// under the limit), away from its ends.
export function nearStops(points: Pt[], times: number[], limit: number): number[] {
  const n = points.length;
  const speed = points.map((_, i) => {
    const a = Math.max(0, i - 1);
    const b = Math.min(n - 1, i + 1);
    const dt = (times[b] - times[a]) / 1000;
    return dt > 0 ? dist(points[a], points[b]) / dt : 0;
  });
  const cuts: number[] = [];
  for (let i = Math.floor(n * 0.15); i < Math.ceil(n * 0.85); i++) {
    if (speed[i] < limit && speed[i] <= speed[i - 1] && speed[i] <= speed[i + 1]) cuts.push(i);
  }
  return cuts;
}

// Each point replaced by the middle of it and its two neighbours each side,
// in x and y separately: drops one-frame glitches, keeps corners.
export function median5(points: Pt[]): Pt[] {
  if (points.length < 5) return points.slice();
  const mid = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
  return points.map((_, i) => {
    const lo = Math.max(0, i - 2);
    const hi = Math.min(points.length - 1, i + 2);
    const xs: number[] = [];
    const ys: number[] = [];
    for (let j = lo; j <= hi; j++) {
      xs.push(points[j].x);
      ys.push(points[j].y);
    }
    return { x: mid(xs), y: mid(ys) };
  });
}

// Fastest movement over any tenth of a second, pixels a second.
export function peakSpeed(points: Pt[], times: number[]): number {
  let best = 0;
  let j = 0;
  for (let i = 0; i < points.length; i++) {
    while (j < i && times[i] - times[j + 1] >= 100) j++;
    const dt = (times[i] - times[j]) / 1000;
    if (dt >= 0.09) best = Math.max(best, dist(points[i], points[j]) / dt);
  }
  return best;
}

// A whole stroke read, and if it is no shape as a whole, the part after or
// before each near-stop, longest first: a move into place that ran into the
// shape (or a move away that ran on after it) without a clear pause.
export function readStroke(points: Pt[], times: number[], unit: number, restSpeed: number): Recognition | null {
  let result = read(points, times, unit);
  // Each swing of a wave is a line on its own: a wave is not searched for one.
  const wave = result?.closest && (result.closest === "hline" || result.closest === "vline") && reversals(points) >= WAVE_TURNS;
  if (result && !result.id && !wave && points.length >= 12) {
    const cuts = nearStops(points, times, NEAR_STOP * restSpeed);
    const parts = [...cuts.map((i) => [i, points.length] as const), ...cuts.map((i) => [0, i + 1] as const)].sort(
      (a, b) => b[1] - b[0] - (a[1] - a[0]),
    );
    for (const [from, to] of parts) {
      const part = read(points.slice(from, to), times.slice(from, to), unit);
      if (part?.id) {
        result = { ...part, detail: `${part.detail} (part of a longer move)` };
        break;
      }
    }
  }
  return result;
}

// How many times a stroke turned back along its longer side, each time by at
// least a fifth of its length (smaller wiggles do not count).
export function reversals(points: Pt[]): number {
  if (points.length < 3) return 0;
  const box = bounds(points);
  const along = (p: Pt) => (box.w >= box.h ? p.x : p.y);
  const least = 0.2 * Math.max(box.w, box.h);
  let direction = 0;
  let extreme = along(points[0]);
  let count = 0;
  for (const p of points) {
    const v = along(p);
    if (direction <= 0 && v - extreme > least) {
      if (direction < 0) count++;
      direction = 1;
      extreme = v;
    } else if (direction >= 0 && extreme - v > least) {
      if (direction > 0) count++;
      direction = -1;
      extreme = v;
    } else if ((direction > 0 && v > extreme) || (direction < 0 && v < extreme)) {
      extreme = v;
    }
  }
  return count;
}
