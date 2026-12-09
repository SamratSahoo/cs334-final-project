// The Spells leaderboard: every timed round's photo (taken at its first
// Leviosa) and its points, best first. Kept by the dashboard's server, and
// fetched again every few seconds, so a round just finished shows up here on
// a second screen too.

import "@fontsource/cinzel/latin-600.css";
import "@fontsource/cinzel/latin-700.css";
import "@fontsource/cormorant-garamond/latin-500-italic.css";
import { useCallback, useEffect, useRef, useState } from "react";
import { clock } from "../spells/round";
import { ROUND } from "../spells/spellbook";
import { Starfield } from "./Starfield";
import { Confirm } from "./ui";

interface Entry {
  id: string;
  points: number;
  photo: boolean;
  at: number; // Seconds since 1970.
}

const REFRESH_MS = 4000;

export function Leaderboard({ onPlay }: { onPlay: () => void }) {
  const [entries, setEntries] = useState<Entry[] | null>(null);
  const [error, setError] = useState("");
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  const load = useCallback(async () => {
    try {
      const response = await fetch("/api/leaderboard");
      if (!response.ok) throw new Error(`the server said ${response.status}`);
      setEntries((await response.json()).entries);
      setError("");
    } catch (e) {
      setError(`Could not load the leaderboard: ${e instanceof Error ? e.message : String(e)}`);
    }
  }, []);

  useEffect(() => {
    void load();
    const timer = setInterval(() => void load(), REFRESH_MS);
    return () => clearInterval(timer);
  }, [load]);

  const remove = async (entry: Entry, rank: number) => {
    if (!window.confirm(`Take #${rank} (${entry.points} points) off the leaderboard? This cannot be undone.`)) return;
    await fetch(`/api/leaderboard/${entry.id}`, { method: "DELETE" });
    void load();
  };

  // Only after the confirmation dialog's "Clear leaderboard".
  const clearAll = async () => {
    setConfirmClear(false);
    setClearing(true);
    try {
      const response = await fetch("/api/leaderboard", { method: "DELETE" });
      if (!response.ok) throw new Error(`the server said ${response.status}`);
      setEntries([]);
      setError("");
    } catch (e) {
      setError(`Could not clear the leaderboard: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setClearing(false);
      void load();
    }
  };

  const rounds = entries?.length ?? 0;

  const fullScreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void root.current?.requestFullscreen();
  };

  return (
    <div className="page spells leaderboard" ref={root}>
      <Starfield />
      <header className="spells-bar">
        <div className="title">
          <h2>Leaderboard</h2>
          <p>
            Timeless: each hoop flown in {clock(ROUND.seconds)} scores {ROUND.pointsPerHoop}{" "}
            {ROUND.pointsPerHoop === 1 ? "point" : "points"}
          </p>
        </div>
        <div className="spells-actions">
          <button className="arcane-button gold" onClick={onPlay}>
            Play
          </button>
          <button className="arcane-button" onClick={fullScreen}>
            Full screen
          </button>
          <button
            className="arcane-button danger"
            disabled={rounds === 0 || clearing}
            title={rounds === 0 ? "The leaderboard is already empty" : "Remove every round from the leaderboard"}
            onClick={() => setConfirmClear(true)}
          >
            {clearing ? "Clearing…" : "Clear leaderboard"}
          </button>
        </div>
      </header>
      {confirmClear && (
        <Confirm
          title="Clear the leaderboard?"
          points={[
            `All ${rounds} ${rounds === 1 ? "round" : "rounds"} and their photos will be deleted.`,
            "This cannot be undone.",
          ]}
          action="Clear leaderboard"
          onConfirm={() => void clearAll()}
          onCancel={() => setConfirmClear(false)}
        />
      )}
      {error && <div className="callout">{error}</div>}
      {entries && entries.length === 0 && (
        <p className="board-empty">No rounds yet. Press Start on the Spells page, and cast Leviosa to start the clock.</p>
      )}
      <ol className="board">
        {(entries ?? []).map((entry) => {
          // Equal points share a place.
          const rank = 1 + (entries ?? []).findIndex((e) => e.points === entry.points);
          return (
            <li key={entry.id} className={`board-entry ${rank <= 3 ? `top top-${rank}` : ""}`}>
              <span className="board-rank">{rank}</span>
              <div className="board-photo">
                {entry.photo ? (
                  <img src={`/api/leaderboard/${entry.id}/photo`} alt={`Place ${rank}`} loading="lazy" />
                ) : (
                  <span aria-label="No photo">✦</span>
                )}
              </div>
              <span className="board-points">
                <b>{entry.points}</b> {entry.points === 1 ? "point" : "points"}
              </span>
              <button
                className="board-remove"
                aria-label={`Remove place ${rank} from the leaderboard`}
                title="Remove from the leaderboard"
                onClick={() => void remove(entry, rank)}
              >
                ×
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
