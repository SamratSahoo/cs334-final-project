import { useEffect, useState } from "react";
import { GitaPanel } from "./components/GitaPanel";
import { Header, type Page } from "./components/Header";
import { Podium } from "./components/Podium";
import { ReachyPanel } from "./components/ReachyPanel";
import { Score } from "./components/Score";
import { Setup } from "./components/Setup";
import { Sounds } from "./components/Sounds";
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
          ✨ Flourish — Gita spins, Reachy dances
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
        <GitaPanel />
        <ReachyPanel />
      </div>
    </main>
  );
}

export function App() {
  const [page, setPage] = useState<Page>("perform");

  useEffect(() => {
    live.connect();
  }, []);

  return (
    <div className="app">
      <Header page={page} onPage={setPage} />
      <Banners />
      {page === "perform" && <Perform />}
      {page === "setup" && <Setup />}
      {page === "sounds" && <Sounds />}
    </div>
  );
}
