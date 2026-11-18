import { useEffect, useState } from "react";
import { AllRobots } from "./components/AllRobots";
import { DronePanel } from "./components/DronePanel";
import { GitaPanel } from "./components/GitaPanel";
import { Header, type Page } from "./components/Header";
import { Podium } from "./components/Podium";
import { ReplaySidebar } from "./components/Replay";
import { ReachyPanel } from "./components/ReachyPanel";
import { Score } from "./components/Score";
import { Setup } from "./components/Setup";
import { Sounds } from "./components/Sounds";
import { Spells } from "./components/Spells";
import { Stage } from "./components/Stage";
import { live, useLive } from "./live";

function Banners() {
  const { connected, state, notice } = useLive(6);
  return (
    <div>
      {!connected && (
        <div className="banner critical" role="alert">
          Lost the connection to the dashboard server. Robots stop by themselves when commands
          cease. Reconnecting.
        </div>
      )}
      {state?.estop && (
        <div className="banner critical" role="alert">
          Stopped. Robots will not move until you press Clear stop.
        </div>
      )}
      {state?.flourish && !state.estop && (
        <div className="banner flourish" role="status">
          ✨ Flourish — Gita spins, the drones twirl or pop up
        </div>
      )}
      {state?.followGita && !state.estop && (
        <div className="banner flourish" role="status">
          🗡️ Riding on Gita — drive Gita with the arrow keys (or W A S D) on this page; the drones ride on top. Stab again to switch back.
        </div>
      )}
      {state?.circling && !state.estop && !state.followGita && (
        <div className="banner flourish" role="status">
          🌀 Circles — the drones backflip and the music dresses up
        </div>
      )}
      {notice && <div className="banner info">{notice}</div>}
    </div>
  );
}

function Perform() {
  return (
    <main className="perform">
      <Stage />
      <Podium />
      <Score />
      <div className="robots-area">
        <AllRobots />
        <GitaPanel />
        <ReachyPanel />
        <DronePanel />
      </div>
    </main>
  );
}

const SIDEBAR_KEY = "orchestra.replays";

function remembered(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_KEY) === "open";
  } catch {
    return false;
  }
}

export function App() {
  const [page, setPage] = useState<Page>("perform");
  const [replays, setReplays] = useState(remembered);
  const toggleReplays = (open: boolean) => {
    setReplays(open);
    try {
      localStorage.setItem(SIDEBAR_KEY, open ? "open" : "closed");
    } catch {
      // Private windows: it just will not be remembered.
    }
  };

  useEffect(() => {
    live.connect();
  }, []);

  return (
    <div className="app">
      <Header page={page} onPage={setPage} replays={replays} onReplays={toggleReplays} />
      <Banners />
      <div className={`workspace ${replays ? "with-sidebar" : ""}`}>
        {replays && <ReplaySidebar onClose={() => toggleReplays(false)} />}
        {page === "perform" && <Perform />}
        {page === "spells" && <Spells />}
        {page === "setup" && <Setup />}
        {page === "sounds" && <Sounds />}
      </div>
    </div>
  );
}
