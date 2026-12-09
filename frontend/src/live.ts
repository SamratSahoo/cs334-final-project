// The one connection to the backend, plus short histories for the live charts.
//
// Live data sits in a plain object rather than React state: it changes 50 times
// a second, and only the canvases need it that often. They read it directly in
// their animation frames, while React panels refresh at a calmer rate.

import { useEffect, useReducer } from "react";
import { audio } from "./audio";
import type { BeatEvent, Config, NetInfo, Note, ProbeResult, SavedSession, ScanTopic, Tick } from "./types";

const HISTORY_SECONDS = 12;

export interface HeightSample {
  t: number;
  height: number;
}

class Live {
  state: Tick | null = null;
  config: Config | null = null;
  connected = false;
  net: NetInfo | null = null;
  wifi: string[] | null = null;
  scanningWifi = false;
  joining = false;
  probe: ProbeResult | null = null;
  probing = false;
  scan: { topics: ScanTopic[]; domains: number[]; error?: string } | null = null;
  scanning = false;
  notice = "";
  sessions: SavedSession[] | null = null;

  notes: Note[] = [];
  beats: BeatEvent[] = [];
  heights: HeightSample[] = [];

  private socket: WebSocket | null = null;
  private receivedAt = 0;
  private tickListeners = new Set<(state: Tick, receivedAt: number) => void>();
  private noticeTimer = 0;

  connect() {
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    const socket = new WebSocket(`${scheme}://${location.host}/ws`);
    this.socket = socket;
    socket.onopen = () => {
      this.connected = true;
      this.send({ type: "net.refresh" });
    };
    socket.onmessage = (event) => this.receive(JSON.parse(event.data));
    socket.onclose = () => {
      this.connected = false;
      setTimeout(() => this.connect(), 1000);
    };
  }

  send(message: Record<string, unknown>) {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.send(JSON.stringify(message));
    }
  }

  // The server's clock, advanced between messages, so charts scroll smoothly.
  now(): number {
    if (!this.state) return 0;
    return this.state.t + (performance.now() - this.receivedAt) / 1000;
  }

  // Told of every tick as it arrives (with performance.now() then), for what
  // must see each one, such as the Spells page's mocap wands.
  onTick(listener: (state: Tick, receivedAt: number) => void) {
    this.tickListeners.add(listener);
    return () => {
      this.tickListeners.delete(listener);
    };
  }

  setNotice(text: string) {
    this.notice = text;
    clearTimeout(this.noticeTimer);
    this.noticeTimer = window.setTimeout(() => (this.notice = ""), 5000);
  }

  private receive(message: any) {
    switch (message.type) {
      case "tick":
        this.tick(message.state, message.notes, message.beats);
        break;
      case "config": {
        const { type: _type, ...config } = message;
        this.config = config;
        audio.load(config.sounds);
        break;
      }
      case "net":
        if (message.ok) this.net = message.result;
        break;
      case "wifi":
        this.scanningWifi = false;
        if (message.ok) this.wifi = message.result;
        break;
      case "join":
        this.joining = false;
        this.setNotice(message.result?.message ?? (message.ok ? "Joined" : "Could not join"));
        break;
      case "probe":
        this.probing = false;
        this.probe = message.ok ? message.result : { ip: "", reachable: false };
        break;
      case "scan":
        this.scanning = false;
        this.scan = message.ok
          ? message.result
          : { topics: [], domains: [], error: message.error };
        break;
      case "notice":
        this.setNotice(message.text);
        break;
      case "replays":
        this.sessions = message.sessions;
        break;
    }
  }

  private tick(state: Tick, notes: Note[], beats: BeatEvent[]) {
    this.state = state;
    this.receivedAt = performance.now();
    for (const listener of this.tickListeners) listener(state, this.receivedAt);
    audio.sync(state.t);
    audio.hush(!!(state.speech?.speaking || state.speech?.pending));
    for (const note of notes) audio.play(note);

    const horizon = state.t - HISTORY_SECONDS;
    this.notes.push(...notes);
    this.beats.push(...beats);
    if (state.wand.tracked) {
      this.heights.push({ t: state.t, height: state.wand.tip[1] });
    }
    trimBefore(this.notes, (n) => n.at, horizon);
    trimBefore(this.beats, (b) => b.t, horizon);
    trimBefore(this.heights, (h) => h.t, horizon);
  }
}

function trimBefore<T>(items: T[], time: (item: T) => number, horizon: number) {
  let drop = 0;
  while (drop < items.length && time(items[drop]) < horizon) drop++;
  if (drop) items.splice(0, drop);
}

export const live = new Live();

// Re-renders the calling component at a human rate, not the data rate.
export function useLive(hz = 12): Live {
  const [, refresh] = useReducer((count: number) => count + 1, 0);
  useEffect(() => {
    const timer = setInterval(refresh, 1000 / hz);
    return () => clearInterval(timer);
  }, [hz]);
  return live;
}
