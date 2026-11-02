import { useEffect, useState } from "react";
import { audio } from "../audio";
import { live, useLive } from "../live";
import type { Tick } from "../types";
import { StatusIcon, type Level } from "./ui";

export type Page = "perform" | "setup" | "sounds";

const PAGES: { id: Page; label: string }[] = [
  { id: "perform", label: "Perform" },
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

export function Header({ page, onPage }: { page: Page; onPage: (page: Page) => void }) {
  const { state } = useLive(6);
  const [soundOn, setSoundOn] = useState(false);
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
    <header className="header">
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
      </div>
      <button
        className={`sound-toggle ${soundOn ? "" : "needs-attention"}`}
        aria-pressed={soundOn}
        onClick={async () => {
          if (soundOn) audio.disable();
          else await audio.enable();
          setSoundOn(!soundOn);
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
