import { useEffect, useState } from "react";
import { AllRobots } from "./components/AllRobots";
import { DronePanel } from "./components/DronePanel";
import { GitaPanel } from "./components/GitaPanel";
import { Header, MenuIcon, type Page } from "./components/Header";
import { Leaderboard } from "./components/Leaderboard";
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

// With the top bar collapsed (the Spells page): a ☰ to bring it back, and,
// since STOP ALL is up there, a small stop of its own beside it.
function BarTab({ onShow }: { onShow: () => void }) {
  const { state } = useLive(4);
  const stopped = state?.estop ?? false;
  return (
    <div className="bar-tab">
      <button className="bar-toggle" aria-label="Show the top bar" title="Show the top bar" onClick={onShow}>
        <MenuIcon />
      </button>
      <button
        className={`stop small ${stopped ? "engaged" : ""}`}
        title={stopped ? "Clear the stop" : "Stop every robot (or press Space)"}
        onClick={() => live.send({ type: stopped ? "estop.clear" : "estop" })}
      >
        {stopped ? "Clear stop" : "STOP"}
      </button>
    </div>
  );
}

export function App() {
  const [page, setPage] = useState<Page>("perform");
  // The Spells page takes the whole window: the top bar folds away when it opens.
  const [barHidden, setBarHidden] = useState(false);
  useEffect(() => setBarHidden(page === "spells"), [page]);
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
    <div className={`app ${barHidden ? "bar-hidden" : ""}`}>
      <Header
        page={page}
        onPage={setPage}
        replays={replays}
        onReplays={toggleReplays}
        hidden={barHidden}
        onHide={page === "spells" ? () => setBarHidden(true) : undefined}
      />
      {barHidden && <BarTab onShow={() => setBarHidden(false)} />}
      <Banners />
      <div className={`workspace ${replays ? "with-sidebar" : ""}`}>
        {replays && <ReplaySidebar onClose={() => toggleReplays(false)} />}
        {page === "perform" && <Perform />}
        {page === "spells" && <Spells onLeaderboard={() => setPage("leaderboard")} />}
        {page === "leaderboard" && <Leaderboard onPlay={() => setPage("spells")} />}
        {page === "setup" && <Setup />}
        {page === "sounds" && <Sounds />}
      </div>
    </div>
  );
}
