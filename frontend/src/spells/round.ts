// A timed round (the Start button): ready, then the clock runs from the first
// Leviosa for ROUND.seconds, and each hoop flown in that time scores. When the
// time is up the round is over, and its points go on the leaderboard.
//
// It knows only outcomes and the time (ms, any steady clock); the engine
// takes the photo and saves the result.

import type { Outcome } from "./game";
import { ROUND } from "./spellbook";

export type RoundState = "off" | "ready" | "running" | "over";
export type SaveState = "idle" | "saving" | "saved" | "failed";

export class Round {
  state: RoundState = "off";
  startedAt = 0;
  endsAt = 0;
  points = 0;
  hoops = 0;
  photo: string | null = null; // A JPEG data URL, taken at the first Leviosa.
  photoAt = 0;
  save: SaveState = "idle";
  saveError = "";
  readonly seconds: number;

  constructor(seconds = ROUND.seconds) {
    this.seconds = seconds;
  }

  start() {
    this.state = "ready";
    this.startedAt = 0;
    this.endsAt = 0;
    this.points = 0;
    this.hoops = 0;
    this.photo = null;
    this.photoAt = 0;
    this.save = "idle";
    this.saveError = "";
  }

  cancel() {
    this.state = "off";
  }

  // An outcome from the game. Returns true when it started the clock (the
  // first Leviosa: the moment for the photo).
  outcome(outcome: Outcome, now: number): boolean {
    if (this.state === "ready" && outcome.kind === "leviosa") {
      this.state = "running";
      this.startedAt = now;
      this.endsAt = now + this.seconds * 1000;
      return true;
    }
    if (this.state === "running" && now < this.endsAt && (outcome.kind === "goal" || outcome.kind === "victory")) {
      this.hoops += 1;
      this.points += ROUND.pointsPerHoop;
    }
    return false;
  }

  // Time passing. Returns true when the time has just run out.
  tick(now: number): boolean {
    if (this.state !== "running" || now < this.endsAt) return false;
    this.state = "over";
    return true;
  }

  // Seconds left on the clock (the whole round before it starts).
  left(now: number): number {
    if (this.state === "ready" || this.state === "off") return this.seconds;
    if (this.state === "over") return 0;
    return Math.max(0, (this.endsAt - now) / 1000);
  }
}

// 1:05, for the clock.
export const clock = (seconds: number) => {
  const whole = Math.ceil(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
};
