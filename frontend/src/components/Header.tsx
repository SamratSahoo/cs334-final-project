import { useEffect, useSyncExternalStore } from "react";
import { audio } from "../audio";
import { live, useLive } from "../live";
import type { Tick } from "../types";
import { StatusIcon, type Level } from "./ui";

export type Page = "perform" | "spells" | "leaderboard" | "setup" | "sounds";

const PAGES: { id: Page; label: string }[] = [
  { id: "perform", label: "Perform" },
  { id: "spells", label: "Spells" },
  { id: "leaderboard", label: "Leaderboard" },
  { id: "setup", label: "Setup" },
  { id: "sounds", label: "Sounds" },
];

function mocapStatus(state: Tick | null): [Level, string] {
  if (!state) return ["idle", "–"];
  const { mocap, wand } = state;
  if (mocap.source === "sim") return ["idle", "Simulated"];
  if (!mocap.receiving) return [mocap.error ? "bad" : "warning", "No data"];
  if (!wand.tracked) return ["warning", "No wand"];
  return ["good", `${Math.round(mocap.fps)} fps`];
}

function reachyStatus(state: Tick | null): [Level, string] {
  if (!state) return ["idle", "–"];
  const { reachy } = state;
  if (reachy.error) return ["bad", "Error"];
  if (!reachy.daemon.found) return ["idle", "Not started"];
  if (!reachy.connected) return ["warning", "Connecting"];
  return reachy.daemon.simulated ? ["idle", "Simulated"] : ["good", "Connected"];
}

function gitaStatus(state: Tick | null): [Level, string] {
  if (!state) return ["idle", "–"];
  const { link } = state.gita;
  if (link.kind === "sim") return ["idle", "Simulated"];
  return link.ok ? ["good", "Connected"] : ["warning", "No listener"];
}

function dronesStatus(state: Tick | null): [Level, string] {
  if (!state) return ["idle", "–"];
  const { drones } = state;
  const flying = drones.drones.filter((d) =>
    ["takeoff", "flight", "flip", "reverse"].includes(d.state),
  ).length;
  const label = flying ? `${flying} flying` : `${drones.drones.length} landed`;
  if (drones.kind === "sim") return ["idle", `Simulated · ${label}`];
  if (drones.drones.some((d) => !d.ok)) return ["warning", "Check drones"];
  return ["good", label];
}

function elapsed(seconds: number) {
  const s = Math.max(0, Math.floor(seconds));
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, "0")}`;
}

// Starts and stops the flight recorder. Each recording is a session of its
// own, listed in Replays once it is stopped.
function RecordButton() {
  const { state } = useLive(4);
  const recording = state?.recording;
  if (!recording) return null;
  const on = recording.on;
  return (
    <button
      className={`record-toggle ${on ? "on" : ""}`}
      aria-pressed={on}
      disabled={!on && !!state?.replay}
      title={
        on
          ? `Recording mocap and the whole dashboard state to .orchestra/logs/${recording.file}`
          : state?.replay
            ? "End the replay to record"
            : "Record mocap and the whole dashboard state, to replay or debug later"
      }
      onClick={() => live.send({ type: on ? "recording.stop" : "recording.start" })}
    >
      <span className={on ? "rec-dot" : "rec-dot idle"} aria-hidden="true" />
      {on ? `Stop recording ${recording.since != null ? elapsed(live.now() - recording.since) : ""}` : "Record"}
    </button>
  );
}

export function MenuIcon() {
  return (
    <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true">
      <path d="M3 5.5h14M3 10h14M3 14.5h14" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
    </svg>
  );
}

function Pill({ name, status }: { name: string; status: [Level, string] }) {
  const [level, text] = status;
  return (
    <div className={`status ${level} pill`}>
      <StatusIcon level={level} />
      <span className="pill-name">{name}</span>
      <span>{text}</span>
    </div>
  );
}

export function Header({
  page,
  onPage,
  replays,
  onReplays,
  hidden = false,
  onHide,
}: {
  page: Page;
  onPage: (page: Page) => void;
  replays: boolean;
  onReplays: (open: boolean) => void;
  hidden?: boolean; // Collapsed (the Spells page): still mounted, so Space still stops everything.
  onHide?: () => void; // Where it can be collapsed, a ☰ button that does.
}) {
  const { state } = useLive(6);
  // The sound may be turned on elsewhere too (the Spells page's Start).
  const soundOn = useSyncExternalStore(
    (changed) => audio.subscribe(changed),
    () => audio.enabled,
  );
  const stopped = state?.estop ?? false;

  // Space stops everything from anywhere, except while typing in a field.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      const typing = target.matches("input:not([type=range]), select, textarea");
      if (event.code === "Space" && !typing) {
        event.preventDefault();
        live.send({ type: "estop" });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <header className="header" hidden={hidden}>
      {onHide && (
        <button className="bar-toggle" aria-label="Hide the top bar" title="Hide the top bar" onClick={onHide}>
          <MenuIcon />
        </button>
      )}
      <h1 className="wordmark">Robot Orchestra</h1>
      <nav className="tabs" role="tablist" aria-label="Pages">
        {PAGES.map((item) => (
          <button
            key={item.id}
            className="tab"
            role="tab"
            aria-selected={page === item.id}
            onClick={() => onPage(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>
      <div className="pills">
        <Pill name="Mocap" status={mocapStatus(state)} />
        <Pill name="Reachy" status={reachyStatus(state)} />
        <Pill name="Gita" status={gitaStatus(state)} />
        <Pill name="Drones" status={dronesStatus(state)} />
      </div>
      <RecordButton />
      <button
        className="sound-toggle"
        aria-pressed={replays}
        aria-label="Replays sidebar"
        title="Saved sessions to replay"
        onClick={() => onReplays(!replays)}
      >
        {state?.replay ? "Replaying" : "Replays"}
      </button>
      <button
        className={`sound-toggle ${soundOn ? "" : "needs-attention"}`}
        aria-pressed={soundOn}
        onClick={() => {
          if (soundOn) audio.disable();
          else void audio.enable();
        }}
      >
        {soundOn ? "Sound on" : "Turn sound on"}
      </button>
      <button
        className={`stop ${stopped ? "engaged" : ""}`}
        onClick={() => live.send({ type: stopped ? "estop.clear" : "estop" })}
      >
        {stopped ? "Clear stop" : "STOP ALL"}
        {!stopped && <kbd>Space</kbd>}
      </button>
    </header>
  );
}
