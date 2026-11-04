import { useEffect, useRef, useState } from "react";
import { live, useLive } from "../live";
import type { SavedSession } from "../types";

// Replays a saved session's mocap through the dashboard as it is now: the wand,
// the music composer and the robots all run live on the recorded frames, so a
// change to the music code is heard on the next replay. Every robot stays in
// simulation while replaying.

const SPEEDS = [0.25, 0.5, 1, 2, 4];

function clock(seconds: number) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rest = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${rest}` : `${m}:${rest}`;
}

// From the file name: session-YYYYMMDD-HHMMSS[-label].jsonl.gz
function parse(file: string) {
  const match = file.match(/^session-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})(?:-(.+?))?\.jsonl\.gz$/);
  if (!match) return null;
  const [, y, mo, d, h, mi, s, label] = match;
  return { start: new Date(+y, +mo - 1, +d, +h, +mi, +s), label: label?.replace(/[-_]/g, " ") ?? "" };
}

export function sessionTitle(file: string, name: string) {
  if (name) return name;
  const parsed = parse(file);
  if (!parsed) return file;
  const when = parsed.start.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
  return parsed.label ? `${when} · ${parsed.label}` : when;
}

function details(session: SavedSession) {
  const parsed = parse(session.file);
  const parts: string[] = [];
  if (parsed) {
    if (session.name) {
      parts.push(
        parsed.start.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }),
      );
    }
    const length = session.modified - parsed.start.getTime() / 1000;
    if (length > 0) parts.push(clock(length));
  }
  parts.push(`${(session.bytes / 1e6).toFixed(session.bytes < 1e7 ? 1 : 0)} MB`);
  return parts.join(" · ");
}

function Row({ session, active }: { session: SavedSession; active: boolean }) {
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [draft, setDraft] = useState(session.name);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (editing) input.current?.select();
  }, [editing]);

  const save = () => {
    setEditing(false);
    if (draft.trim() !== session.name) live.send({ type: "replay.rename", file: session.file, name: draft });
  };

  return (
    <li className={`replay-item ${active ? "active" : ""}`}>
      {editing ? (
        <input
          ref={input}
          type="text"
          value={draft}
          maxLength={80}
          placeholder={sessionTitle(session.file, "")}
          aria-label="Name"
          onChange={(e) => setDraft(e.target.value)}
          onBlur={save}
          onKeyDown={(e) => {
            if (e.key === "Enter") save();
            if (e.key === "Escape") {
              setDraft(session.name);
              setEditing(false);
            }
          }}
        />
      ) : (
        <button
          className="replay-open"
          title={active ? "Playing now" : `Replay ${session.file}`}
          onClick={() => !active && live.send({ type: "replay.open", file: session.file })}
        >
          <span className="replay-title">
            {active && <span className="replay-live" aria-label="Playing now" />}
            {sessionTitle(session.file, session.name)}
          </span>
          <span className="replay-meta">{details(session)}</span>
        </button>
      )}
      {deleting ? (
        <span className="replay-confirm" role="group" aria-label="Delete this recording?">
          <button
            className="button danger"
            onClick={() => {
              setDeleting(false);
              live.send({ type: "replay.delete", file: session.file });
            }}
          >
            Delete
          </button>
          <button className="button quiet" autoFocus onClick={() => setDeleting(false)}>
            Keep
          </button>
        </span>
      ) : (
        !editing && (
          <button
            className="icon-button"
            aria-label={`Delete ${sessionTitle(session.file, session.name)}`}
            title="Delete"
            onClick={() => setDeleting(true)}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
              <path
                d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinejoin="round"
              />
            </svg>
          </button>
        )
      )}
      {!editing && !deleting && (
        <button
          className="icon-button"
          aria-label={`Rename ${sessionTitle(session.file, session.name)}`}
          title="Rename"
          onClick={() => {
            setDraft(session.name);
            setEditing(true);
          }}
        >
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            <path d="M11 2.5l2.5 2.5L6 12.5 3 13l.5-3z" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinejoin="round" />
          </svg>
        </button>
      )}
    </li>
  );
}

export function ReplaySidebar({ onClose }: { onClose: () => void }) {
  const { sessions, state } = useLive(4);
  useEffect(() => {
    live.send({ type: "replay.list" });
  }, []);
  const playing = state?.replay?.file;

  return (
    <aside className="replay-sidebar" aria-label="Saved sessions">
      <div className="panel-head">
        <h2 className="panel-title">Replays</h2>
        <div className="panel-aside">
          <button className="button quiet" onClick={() => live.send({ type: "replay.list" })} title="Look for new recordings">
            Refresh
          </button>
          <button className="icon-button" aria-label="Close replays" onClick={onClose}>
            ×
          </button>
        </div>
      </div>
      <p className="hint replay-hint">
        Plays a session's mocap through today's code. Robots stay in simulation; the music is composed afresh.
      </p>
      {sessions === null ? (
        <p className="hint replay-hint">Looking for saved sessions…</p>
      ) : sessions.length === 0 ? (
        <p className="hint replay-hint">No saved sessions yet. Each dashboard run records one.</p>
      ) : (
        <ul className="replay-list">
          {sessions.map((s) => (
            <Row key={s.file} session={s} active={s.file === playing} />
          ))}
        </ul>
      )}
    </aside>
  );
}

export function ReplayBar() {
  const { state } = useLive(10);
  const replay = state?.replay;
  const [dragging, setDragging] = useState<number | null>(null);
  if (!replay) return null;

  const position = dragging ?? replay.position;
  const seek = (value: number) => live.send({ type: "replay.seek", position: value });
  const release = () => {
    if (dragging !== null) seek(dragging);
    setDragging(null);
  };

  return (
    <div className="replay-bar" role="group" aria-label="Replay">
      <button
        className="button"
        disabled={!!replay.error}
        onClick={() => live.send({ type: "replay.play", playing: !replay.playing })}
      >
        {replay.playing ? "Pause" : "Play"}
      </button>
      <span className="replay-time">{clock(position)}</span>
      <input
        type="range"
        min={0}
        max={Math.max(replay.duration, 0.1)}
        step={0.1}
        value={Math.min(position, replay.duration)}
        aria-label="Position in the recording"
        onChange={(e) => setDragging(Number(e.target.value))}
        onPointerUp={release}
        onKeyUp={release}
      />
      <span className="replay-time">
        {clock(replay.duration)}
        {replay.loading ? " +" : ""}
      </span>
      <select
        className="replay-speed"
        value={String(replay.speed)}
        aria-label="Speed"
        onChange={(e) => live.send({ type: "replay.speed", speed: Number(e.target.value) })}
      >
        {SPEEDS.map((s) => (
          <option key={s} value={String(s)}>
            {s}×
          </option>
        ))}
      </select>
      <button className="button quiet" onClick={() => live.send({ type: "replay.stop" })}>
        End replay
      </button>
      <span className="replay-note">
        {replay.error
          ? replay.error
          : `${sessionTitle(replay.file, replay.name)} · robots in simulation · music composed live${
              replay.loading ? " · still reading" : ""
            }`}
      </span>
    </div>
  );
}
