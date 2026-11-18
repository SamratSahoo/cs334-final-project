import { useEffect, useRef, useState, type PointerEvent } from "react";
import { FRAME_H, FRAME_W, spells, useSpells } from "../spells/engine";
import type { Outcome } from "../spells/game";
import { bounds, type Pt, TAU } from "../spells/geometry";
import { goalFor, GOAL_SHAPES, MANA, PERFORM_SHAPES, SPELLS } from "../spells/spellbook";
import { BONES } from "../spells/vision/pose";
import { Glyph } from "./Glyph";
import { Spellbook } from "./Spellbook";
import { type Level, Segmented, Slider, Status } from "./ui";

// Kept in step with --caster-1 and --caster-2 in styles.css.
const COLORS = ["#58a9f2", "#f09a4a"] as const;
const GOOD = "#f2cd78";
const BAD = "#e86b5f";

const casterName = (i: number) => `Caster ${i + 1}`;

// ---------------------------------------------------------------- Camera view

function polyline(ctx: CanvasRenderingContext2D, points: Pt[], kx: number, ky: number) {
  ctx.beginPath();
  points.forEach((p, i) => (i ? ctx.lineTo(p.x * kx, p.y * ky) : ctx.moveTo(p.x * kx, p.y * ky)));
  ctx.stroke();
}

function paint(canvas: HTMLCanvasElement, now: number) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(1, Math.round(rect.width * dpr));
  const H = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const kx = W / FRAME_W;
  const ky = H / FRAME_H;
  const video = spells.video;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (spells.camera === "on" && video.readyState >= 2) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const s = Math.max(W / vw, H / vh);
    ctx.save();
    ctx.setTransform(-1, 0, 0, 1, W, 0);
    ctx.drawImage(video, (W - vw * s) / 2, (H - vh * s) / 2, vw * s, vh * s);
    ctx.restore();
    ctx.fillStyle = "rgba(6, 6, 10, 0.3)";
    ctx.fillRect(0, 0, W, H);
  } else {
    ctx.fillStyle = "#0f1012";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#898781";
    ctx.font = `${14 * dpr}px -apple-system, sans-serif`;
    ctx.textAlign = "center";
    const lines =
      spells.camera === "starting"
        ? ["Starting the camera"]
        : spells.camera === "error"
          ? [spells.cameraError, "You can still draw spells here with the mouse."]
          : ["The camera is off.", "Start it in Settings, or draw spells here with the mouse."];
    lines.forEach((line, i) => ctx.fillText(line, W / 2, H / 2 + (i - (lines.length - 1) / 2) * 22 * dpr));
  }

  // Who is where: with body tracking each person is labelled; without it,
  // each caster has a half of the picture.
  const posed = spells.settings.bodyTracking && spells.pose.status === "ready";
  ctx.font = `600 ${13 * dpr}px -apple-system, sans-serif`;
  if (!posed) {
    ctx.save();
    ctx.setLineDash([6 * dpr, 8 * dpr]);
    ctx.strokeStyle = "rgba(255,255,255,0.18)";
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    ctx.moveTo(W / 2, 0);
    ctx.lineTo(W / 2, H);
    ctx.stroke();
    ctx.restore();
    ctx.textAlign = "left";
    ctx.fillStyle = COLORS[0];
    ctx.fillText(casterName(0), 12 * dpr, 22 * dpr);
    ctx.textAlign = "right";
    ctx.fillStyle = COLORS[1];
    ctx.fillText(casterName(1), W - 12 * dpr, 22 * dpr);
  } else {
    spells.pose.bodies.forEach((body, i) => {
      if (!body) return;
      ctx.strokeStyle = COLORS[i];
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = 3 * dpr;
      for (const [a, b] of BONES) {
        const p = body.points[a];
        const q = body.points[b];
        if (p.v < 0.4 || q.v < 0.4) continue;
        ctx.beginPath();
        ctx.moveTo(p.x * kx, p.y * ky);
        ctx.lineTo(q.x * kx, q.y * ky);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      const head = body.points[0];
      ctx.fillStyle = COLORS[i];
      ctx.textAlign = "center";
      ctx.fillText(casterName(i), head.x * kx, Math.max(16 * dpr, head.y * ky - 26 * dpr));
    });
  }

  if (spells.settings.debug) {
    const ridge = spells.ridge;
    if (ridge) {
      ctx.fillStyle = "rgba(255, 226, 120, 0.7)";
      for (let i = 0; i < ridge.length; i += 2) ctx.fillRect(ridge[i] * kx, ridge[i + 1] * ky, 1.5 * dpr, 1.5 * dpr);
    }
    ctx.strokeStyle = "rgba(110, 255, 230, 0.95)";
    ctx.lineWidth = 1.5 * dpr;
    for (const s of spells.segments ?? []) {
      ctx.beginPath();
      ctx.moveTo(s.x1 * kx, s.y1 * ky);
      ctx.lineTo(s.x2 * kx, s.y2 * ky);
      ctx.stroke();
    }
  }

  // Other sticks being followed, not taken for a wand: only in the finder's view.
  if (spells.settings.debug) {
    ctx.save();
    ctx.setLineDash([4 * dpr, 4 * dpr]);
    ctx.lineWidth = 2 * dpr;
    for (const c of spells.candidates ?? []) {
      ctx.strokeStyle = COLORS[c.caster];
      ctx.globalAlpha = c.state === "confirmed" ? 0.9 : 0.5;
      polyline(ctx, [c.ends[1], c.ends[0]], kx, ky);
    }
    ctx.restore();
  }

  for (const i of [0, 1] as const) {
    const track = spells.tracks[i];
    const color = COLORS[i];
    const confirmed = track.state === "confirmed";
    // A fading trail behind the tip.
    const trail = confirmed ? track.trail : [];
    ctx.strokeStyle = color;
    ctx.lineWidth = 3 * dpr;
    for (let k = 1; k < trail.length; k++) {
      ctx.globalAlpha = (k / trail.length) * 0.5;
      polyline(ctx, [trail[k - 1], trail[k]], kx, ky);
    }
    ctx.globalAlpha = 1;
    if (confirmed && track.ends && track.source === "stick") {
      ctx.strokeStyle = color;
      ctx.lineWidth = 3.5 * dpr;
      polyline(ctx, [track.ends[1], track.ends[0]], kx, ky);
    }
    if (track.drawing && track.stroke.length > 1) {
      ctx.save();
      ctx.shadowColor = color;
      ctx.shadowBlur = 14 * dpr;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 5 * dpr;
      polyline(ctx, track.stroke, kx, ky);
      ctx.restore();
    }
    if (confirmed && track.tip) {
      const x = track.tip.x * kx;
      const y = track.tip.y * ky;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 3 * dpr;
      ctx.shadowColor = color;
      ctx.shadowBlur = 16 * dpr;
      ctx.beginPath();
      ctx.arc(x, y, (track.armed || track.drawing ? 10 : 7) * dpr, 0, TAU);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = color;
      ctx.textAlign = "center";
      ctx.fillText(String(i + 1), x, y - 16 * dpr);
    }
    // The stroke just read: gold if it was a spell, red if not.
    const last = spells.last[i];
    const age = last ? now - last.at : Infinity;
    if (last && age < 1800) {
      const ok = !!last.result?.id;
      ctx.save();
      ctx.globalAlpha = Math.max(0, 1 - age / 1800);
      ctx.strokeStyle = ok ? GOOD : BAD;
      ctx.shadowColor = ok ? GOOD : BAD;
      ctx.shadowBlur = 18 * dpr;
      ctx.lineWidth = 5 * dpr;
      polyline(ctx, last.points, kx, ky);
      const box = bounds(last.points);
      ctx.shadowBlur = 0;
      ctx.fillStyle = ok ? GOOD : BAD;
      ctx.font = `700 ${18 * dpr}px -apple-system, sans-serif`;
      ctx.textAlign = "center";
      const label = ok && last.result?.id ? SPELLS[last.result.id].name : "?";
      ctx.fillText(label, ((box.x0 + box.x1) / 2) * kx, Math.max(20 * dpr, box.y0 * ky - 10 * dpr));
      ctx.restore();
    }
  }

  for (const drawing of spells.drawn.values()) {
    ctx.strokeStyle = COLORS[drawing.caster];
    ctx.lineWidth = 5 * dpr;
    polyline(ctx, drawing.points, kx, ky);
  }
}

function ResultBanner() {
  const s = useSpells(10);
  const latest = s.latest;
  const age = latest ? performance.now() - latest.at : Infinity;
  if (!latest || age > 4000) return null;
  const o = latest.outcome;
  return (
    <div className={`cast-result kind-${o.kind} team-${o.teamwork}`} role="status" key={o.id}>
      <div className="cast-result-glyphs">
        {o.casts.map((c, i) => (
          <span key={i} className={`caster-glyph c${c.caster + 1}`}>
            <Glyph shape={c.shape} size={34} />
          </span>
        ))}
      </div>
      <div className="cast-result-title">{o.title}</div>
      <div className="cast-result-detail">{o.detail}</div>
      {o.drone && <div className="cast-result-drone">Drone: {o.drone}</div>}
    </div>
  );
}

function CameraView() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let frame = 0;
    const draw = (now: number) => {
      frame = requestAnimationFrame(draw);
      if (canvas.current) paint(canvas.current, now);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, []);

  const toFrame = (event: PointerEvent<HTMLCanvasElement>): Pt => {
    const rect = event.currentTarget.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * FRAME_W,
      y: ((event.clientY - rect.top) / rect.height) * FRAME_H,
    };
  };

  return (
    <div className="cast-stage">
      <canvas
        ref={canvas}
        className="cast-canvas"
        aria-label="Camera picture with each caster's wand and spells drawn on it. You can also draw spells here with the mouse: the left half is Caster 1, the right half Caster 2."
        onPointerDown={(event) => {
          const p = toFrame(event);
          event.currentTarget.setPointerCapture(event.pointerId);
          spells.pointerDown(event.pointerId, event.shiftKey || p.x >= FRAME_W / 2 ? 1 : 0, p);
        }}
        onPointerMove={(event) => spells.pointerMove(event.pointerId, toFrame(event))}
        onPointerUp={(event) => spells.pointerUp(event.pointerId)}
        onPointerCancel={(event) => spells.pointerUp(event.pointerId)}
      />
      <ResultBanner />
    </div>
  );
}

// ---------------------------------------------------------------- Panels

function Hud() {
  const s = useSpells(8);
  const g = s.game;
  const goal = goalFor(g.level);
  const full = g.mana >= MANA.max;
  const drone =
    g.phase === "won"
      ? "Quest complete"
      : g.phase === "flying"
        ? full
          ? `Mana full: both draw the ${SPELLS[goal].name}`
          : "Flying: perform to gather mana"
        : "Asleep: both casters twirl (Leviosa)";
  return (
    <div className="hud">
      <ol className="hoops" aria-label="Hoops">
        {GOAL_SHAPES.map((shape, i) => {
          const level = i + 1;
          const cleared = g.phase === "won" || level < g.level;
          const current = !cleared && level === g.level;
          return (
            <li key={shape} className={`hoop ${cleared ? "cleared" : ""} ${current ? "current" : ""}`}>
              <Glyph shape={shape} size={26} />
              <span>
                Hoop {level}
                {cleared ? " ✓" : ""}
              </span>
            </li>
          );
        })}
      </ol>
      <div className={`mana ${full ? "full" : ""}`}>
        <div className="mana-head">
          <span>Mana</span>
          <b>
            {g.mana}
            <span className="mana-max"> / {MANA.max}</span>
          </b>
        </div>
        <div className="mana-track" role="meter" aria-label="Mana" aria-valuemin={0} aria-valuemax={MANA.max} aria-valuenow={g.mana}>
          <div className="mana-fill" style={{ width: `${(100 * g.mana) / MANA.max}%` }} />
        </div>
      </div>
      <div className={`drone-state phase-${g.phase}`}>
        <span className="label">Drone</span>
        <span>{drone}</span>
      </div>
    </div>
  );
}

function casterStatus(i: 0 | 1): [Level, string] {
  const track = spells.tracks[i];
  if (spells.camera !== "on") return ["idle", "Camera off: draw with the mouse"];
  if (track.state === "confirmed") {
    if (track.drawing) return track.source === "hand" ? ["warning", "Drawing: wand blurred"] : ["good", "Drawing"];
    return ["good", track.armed ? "Wand ready" : "Wand found"];
  }
  if (i === 1 && spells.settings.practice) return ["idle", "Not needed in practice"];
  return ["idle", "No wand yet: raise it and give it a wave"];
}

function CasterCard({ caster }: { caster: 0 | 1 }) {
  const s = useSpells(8);
  const now = performance.now();
  const [level, text] = casterStatus(caster);
  const last = s.last[caster];
  const waiting = s.game.waiting(caster, now / 1000);
  return (
    <section className={`caster-card c${caster + 1}`} aria-label={casterName(caster)}>
      <div className="caster-head">
        <span className={`caster-chip c${caster + 1}`}>{caster + 1}</span>
        <h3>{casterName(caster)}</h3>
        <Status level={level}>{text}</Status>
      </div>
      <div className="caster-last">
        {last ? (
          <>
            {last.result?.id ? <Glyph shape={last.result.id} size={36} /> : <span className="caster-unknown">?</span>}
            <div>
              <div className="caster-spell">{last.result?.id ? SPELLS[last.result.id].name : "Not a spell"}</div>
              <div className="hint">{last.result?.detail}</div>
            </div>
          </>
        ) : (
          <span className="hint">No spell yet</span>
        )}
      </div>
      {waiting !== null && (
        <div className="caster-waiting">
          <span>Waiting for {casterName(1 - caster)}</span>
          <span className="mono">{waiting.toFixed(1)} s</span>
          <div className="caster-waiting-bar" style={{ width: `${(100 * waiting) / s.settings.window}%` }} />
        </div>
      )}
    </section>
  );
}

function outcomeLine(o: Outcome) {
  return (
    <li key={o.id} className={`log-item kind-${o.kind}`}>
      <span className="log-glyphs">
        {o.casts.map((c, i) => (
          <span key={i} className={`caster-glyph c${c.caster + 1}`}>
            <Glyph shape={c.shape} size={20} />
          </span>
        ))}
      </span>
      <span className="log-title">{o.title}</span>
      {o.mana > 0 && <span className="log-mana">+{o.mana}</span>}
    </li>
  );
}

function SideColumn({ onBook }: { onBook: () => void }) {
  const s = useSpells(4);
  return (
    <aside className="cast-side">
      <CasterCard caster={0} />
      <CasterCard caster={1} />
      <section className="cast-log" aria-label="Recent spells">
        <h3>Recent spells</h3>
        {s.game.log.length ? <ol>{s.game.log.slice(0, 6).map(outcomeLine)}</ol> : <p className="hint">Nothing cast yet.</p>}
      </section>
      <button className="cast-legend" onClick={onBook} aria-label="Open the spellbook">
        <span className="legend-row">
          <Glyph shape="twirl" size={24} />
          <span>Leviosa</span>
        </span>
        {PERFORM_SHAPES.map((shape) => (
          <span className="legend-row" key={shape}>
            <Glyph shape={shape} size={24} />
            <span>{SPELLS[shape].name}</span>
            <span className="legend-mana">+{SPELLS[shape].mana}</span>
          </span>
        ))}
        <span className="legend-more">Spellbook: every spell and combination</span>
      </button>
    </aside>
  );
}

// ---------------------------------------------------------------- Settings

function SettingsPanel({ onClose }: { onClose: () => void }) {
  const s = useSpells(4);
  const st = s.settings;
  const camera = s.camera;
  const pose = s.pose.status;
  const poseText =
    pose === "ready"
      ? "Body tracking on: each wand must start at a hand."
      : pose === "loading"
        ? "Loading body tracking"
        : pose === "failed"
          ? `Body tracking could not load (${s.pose.error}). Wands are found without it.`
          : "";
  return (
    <aside className="cast-settings" aria-label="Spell settings">
      <div className="panel-head">
        <h2 className="panel-title">Settings</h2>
        <button className="icon-button" aria-label="Close settings" onClick={onClose}>
          ×
        </button>
      </div>
      <div className="panel-body">
        <h4>Camera</h4>
        <div className="row">
          <select
            aria-label="Camera"
            className="grow"
            value={st.deviceId || s.activeDeviceId}
            onChange={(event) => s.update({ deviceId: event.target.value })}
          >
            {!s.devices.length && <option value="">Default camera</option>}
            {s.devices.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>
          {camera === "on" ? (
            <button className="button" onClick={() => s.stopCamera()}>
              Stop
            </button>
          ) : (
            <button className="button" onClick={() => void s.startCamera()}>
              Start
            </button>
          )}
        </div>
        {camera === "on" && (
          <p className="hint">
            {s.fps} frames a second · wand finder {s.workerMs.toFixed(0)} ms
            {pose === "ready" ? ` · body ${s.pose.millis.toFixed(0)} ms` : ""}
          </p>
        )}
        {camera === "error" && <div className="callout">{s.cameraError}</div>}
        {camera === "on" && (
          <div className="row">
            {s.clip ? (
              <button className="button" onClick={() => s.stopClip()}>
                Stop recording ({Math.max(0, Math.ceil(s.clip.seconds - (performance.now() - s.clip.startedAt) / 1000))} s)
              </button>
            ) : (
              <button className="button quiet" onClick={() => s.recordClip(20)}>
                Record a 20 s test clip
              </button>
            )}
          </div>
        )}
        {camera === "on" && (
          <p className="hint">
            A clip of the casters, saved to Downloads, lets the wand finder be tuned to this room: run{" "}
            <code>npm run clip -- &lt;file&gt;</code> in frontend.
          </p>
        )}

        <h4>Finding wands</h4>
        <Segmented
          label="How wands are found"
          value={st.bodyTracking ? "body" : "stick"}
          options={[
            { value: "stick", label: "Stick only" },
            { value: "body", label: "Stick + body" },
          ]}
          onChange={(value) => s.update({ bodyTracking: value === "body" })}
        />
        <p className="hint">
          {st.bodyTracking
            ? poseText
            : "Caster 1 is the stick on the left half of the picture, Caster 2 the right half."}
        </p>
        <Slider
          label="Contrast"
          value={st.finder.contrast}
          min={4}
          max={30}
          step={1}
          format={(v) => `${v} levels`}
          onChange={(v) => s.update({ finder: { ...st.finder, contrast: v } })}
        />
        <Slider
          label="Shortest"
          value={st.finder.minLength}
          min={0.03}
          max={0.2}
          step={0.01}
          format={(v) => `${Math.round(v * 100)}% high`}
          onChange={(v) => s.update({ finder: { ...st.finder, minLength: v } })}
        />
        <Slider
          label="Widest"
          value={st.finder.maxWidth}
          min={0.01}
          max={0.05}
          step={0.002}
          format={(v) => `${(v * FRAME_H).toFixed(1)} px`}
          onChange={(v) => s.update({ finder: { ...st.finder, maxWidth: v } })}
        />
        <label className="row check">
          <input
            type="checkbox"
            checked={st.finder.ignoreRoom}
            onChange={(event) => s.update({ finder: { ...st.finder, ignoreRoom: event.target.checked } })}
          />
          Ignore lines that belong to the room
        </label>
        <label className="row check">
          <input type="checkbox" checked={st.debug} onChange={(event) => s.update({ debug: event.target.checked })} />
          Show what the wand finder sees
        </label>
        {st.debug && (
          <p className="hint">
            Yellow dots: thin bars that are not part of the room ({s.roomPixels} room pixels ignored). Cyan lines:
            stick candidates. Dashed: other sticks being followed but not taken for a wand, because they have not
            been waved.
          </p>
        )}
        <div className="row">
          <button className="button quiet" onClick={() => s.relearnRoom()}>
            Relearn the room
          </button>
          <button className="button quiet" onClick={() => s.restoreDefaults()}>
            Default settings
          </button>
        </div>

        <h4>Strokes</h4>
        <Slider
          label="Start speed"
          value={st.track.startSpeed}
          min={1}
          max={4}
          step={0.1}
          format={(v) => `${v.toFixed(1)} wands/s`}
          onChange={(v) => s.update({ track: { ...st.track, startSpeed: v } })}
        />
        <Slider
          label="Pause to end"
          value={st.track.pauseSeconds}
          min={0.15}
          max={0.8}
          step={0.05}
          format={(v) => `${v.toFixed(2)} s`}
          onChange={(v) => s.update({ track: { ...st.track, pauseSeconds: v } })}
        />

        <h4>Game</h4>
        <Slider
          label="Cast window"
          value={st.window}
          min={1}
          max={6}
          step={0.5}
          format={(v) => `${v.toFixed(1)} s`}
          onChange={(v) => s.update({ window: v })}
        />
        <label className="row check">
          <input type="checkbox" checked={st.practice} onChange={(event) => s.update({ practice: event.target.checked })} />
          Practice: one caster can play alone
        </label>
        <p className="hint">
          No camera? Draw on the picture with the mouse: the left half is Caster 1, the right half Caster 2 (or hold
          Shift).
        </p>
      </div>
    </aside>
  );
}

// ---------------------------------------------------------------- Page

export function Spells() {
  const [view, setView] = useState<"play" | "book">("play");
  const [settings, setSettings] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  // The camera and wand tracking run while this page is open, in either view.
  useEffect(() => {
    spells.attach();
    return () => spells.detach();
  }, []);

  const fullScreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void root.current?.requestFullscreen();
  };

  return (
    <div className="page spells" ref={root}>
      <div className="spells-bar">
        <Segmented
          label="View"
          value={view}
          options={[
            { value: "play", label: "Cast" },
            { value: "book", label: "Spellbook" },
          ]}
          onChange={setView}
        />
        <Hud />
        <div className="spells-actions">
          <button className="button quiet" onClick={() => spells.newGame()}>
            New game
          </button>
          <button className="button quiet" onClick={fullScreen}>
            Full screen
          </button>
          <button className="button" aria-pressed={settings} onClick={() => setSettings(!settings)}>
            Settings
          </button>
        </div>
      </div>
      <div className="spells-body">
        {view === "play" ? (
          <div className="cast-layout">
            <CameraView />
            <SideColumn onBook={() => setView("book")} />
          </div>
        ) : (
          <Spellbook window={spells.settings.window} />
        )}
        {settings && <SettingsPanel onClose={() => setSettings(false)} />}
      </div>
    </div>
  );
}
