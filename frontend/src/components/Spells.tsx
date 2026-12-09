import "@fontsource/cinzel/latin-600.css";
import "@fontsource/cinzel/latin-700.css";
import "@fontsource/cormorant-garamond/latin-500-italic.css";
import "@fontsource/cormorant-garamond/latin-600.css";
import { useEffect, useId, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { live, useLive } from "../live";
import { FRAME_H, FRAME_W, type HoopFlip, spells, useSpells, type WandSource } from "../spells/engine";
import { type BodyInfo, type Facing, isWand } from "../spells/mocap";
import * as fx from "../spells/fx";
import type { Outcome } from "../spells/game";
import { bounds, type Pt } from "../spells/geometry";
import { clock } from "../spells/round";
import { COMBOS, comboKey, goalFor, GOAL_SHAPES, MANA, PERFORM_SHAPES, SPELLS } from "../spells/spellbook";
import { BONES } from "../spells/vision/pose";
import { Glyph } from "./Glyph";
import { Spellbook } from "./Spellbook";
import { Starfield } from "./Starfield";
import { type Level, Segmented, Slider, Status } from "./ui";

// Kept in step with --caster-1 and --caster-2 in styles.css.
const COLORS = ["#63b5ff", "#ffa24f"] as const;
const GOLD = "#f4cf7a";
const ROSE = "#ff8a9a";
const NUMERALS = ["I", "II"] as const;
const DISPLAY = "Cinzel, 'Iowan Old Style', Palatino, Georgia, serif";
const FLAVOR = "'Cormorant Garamond', Georgia, serif";

const casterName = (i: number) => `Caster ${NUMERALS[i]}`;
const roman = (n: number) => ["I", "II", "III"][n - 1] ?? String(n);

// ---------------------------------------------------------------- The scrying glass

// Darkened edges, like an old mirror: drawn once per size, small, and
// stretched, under everything drawn on the glass.
let vignetteCache: { w: number; h: number; canvas: HTMLCanvasElement } | null = null;
function vignette(w: number, h: number): HTMLCanvasElement {
  if (!vignetteCache || vignetteCache.w !== w || vignetteCache.h !== h) {
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = Math.round((320 * h) / w);
    const c = canvas.getContext("2d")!;
    const g = c.createRadialGradient(160, canvas.height / 2, canvas.height * 0.32, 160, canvas.height / 2, canvas.height);
    g.addColorStop(0, "rgba(4, 2, 16, 0)");
    g.addColorStop(1, "rgba(4, 2, 16, 0.72)");
    c.fillStyle = g;
    c.fillRect(0, 0, canvas.width, canvas.height);
    vignetteCache = { w, h, canvas };
  }
  return vignetteCache.canvas;
}

// What the effects remember between frames.
const glass = {
  lastT: 0,
  seenStroke: [0, 0],
  seenOutcome: 0,
  prevTip: [null, null] as (Pt | null)[],
};

function paint(canvas: HTMLCanvasElement, now: number) {
  const rect = canvas.getBoundingClientRect();
  // Sharp enough for a big screen, without spending the camera's time.
  const dpr = Math.min(1.5, window.devicePixelRatio || 1);
  const W = Math.max(1, Math.round(rect.width * dpr));
  const H = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const dt = glass.lastT ? Math.min(0.1, (now - glass.lastT) / 1000) : 0;
  glass.lastT = now;
  const kx = W / FRAME_W;
  const ky = H / FRAME_H;
  const px = (p: Pt): Pt => ({ x: p.x * kx, y: p.y * ky });
  const t = now / 1000;
  const video = spells.video;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const text = spells.glassText();
  if (spells.settings.source === "camera" && spells.camera === "on" && video.readyState >= 2) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const s = Math.max(W / vw, H / vh);
    ctx.save();
    ctx.setTransform(-1, 0, 0, 1, W, 0);
    ctx.drawImage(video, (W - vw * s) / 2, (H - vh * s) / 2, vw * s, vh * s);
    ctx.restore();
    // A cool, moonlit wash, so the light drawn on top glows.
    ctx.fillStyle = "rgba(22, 12, 64, 0.38)";
    ctx.fillRect(0, 0, W, H);
  } else {
    const night = ctx.createRadialGradient(W / 2, H / 2, 0, W / 2, H / 2, H * 0.9);
    night.addColorStop(0, "#1a1440");
    night.addColorStop(1, "#06051a");
    ctx.fillStyle = night;
    ctx.fillRect(0, 0, W, H);
    // Dimmer behind the wands, once there are wands to draw.
    fx.arcaneCircle(ctx, W / 2, H / 2, H * 0.36, fx.reducedMotion() ? 0 : t, text ? 0.9 : 0.35);
    if (text) {
      ctx.textAlign = "center";
      ctx.fillStyle = "#f3e7c4";
      ctx.font = `600 ${22 * dpr}px ${DISPLAY}`;
      ctx.fillText(text.title, W / 2, H / 2 - 6 * dpr);
      ctx.fillStyle = "#c9c0ec";
      ctx.font = `italic 500 ${17 * dpr}px ${FLAVOR}`;
      text.lines.forEach((line, i) => ctx.fillText(line, W / 2, H / 2 + (24 + i * 22) * dpr));
    }
  }

  ctx.drawImage(vignette(W, H), 0, 0, W, H);

  // Who is where: with body tracking each person is named; without it, a
  // line of light parts the two casters' halves.
  // One player with mocap wands: no parting line, and only Caster I is named
  // (the camera's wand finder still parts the picture into halves).
  const posed = spells.settings.source === "camera" && spells.settings.bodyTracking && spells.pose.status === "ready";
  const solo = spells.settings.players === 1 && spells.settings.source === "mocap";
  ctx.font = `600 ${14 * dpr}px ${DISPLAY}`;
  if (!posed) {
    if (!solo) {
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      const ley = ctx.createLinearGradient(0, 0, 0, H);
      ley.addColorStop(0, "rgba(160, 140, 255, 0)");
      ley.addColorStop(0.5, "rgba(160, 140, 255, 0.35)");
      ley.addColorStop(1, "rgba(160, 140, 255, 0)");
      ctx.strokeStyle = ley;
      ctx.lineWidth = 1.2 * dpr;
      ctx.setLineDash([2 * dpr, 7 * dpr]);
      ctx.beginPath();
      ctx.moveTo(W / 2, 0);
      ctx.lineTo(W / 2, H);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(200, 185, 255, 0.5)";
      for (let y = H * 0.2; y < H * 0.85; y += H * 0.13) {
        ctx.beginPath();
        ctx.moveTo(W / 2, y - 4 * dpr);
        ctx.lineTo(W / 2 + 3 * dpr, y);
        ctx.lineTo(W / 2, y + 4 * dpr);
        ctx.lineTo(W / 2 - 3 * dpr, y);
        ctx.fill();
      }
      ctx.restore();
    }
    ctx.save();
    ctx.shadowBlur = 12 * dpr;
    ctx.textAlign = "left";
    ctx.fillStyle = ctx.shadowColor = COLORS[0];
    ctx.fillText(`✦ ${casterName(0)}`, 16 * dpr, 28 * dpr);
    if (!solo) {
      ctx.textAlign = "right";
      ctx.fillStyle = ctx.shadowColor = COLORS[1];
      ctx.fillText(`${casterName(1)} ✦`, W - 16 * dpr, 28 * dpr);
    }
    ctx.restore();
  } else {
    spells.pose.bodies.forEach((body, i) => {
      if (!body) return;
      for (const [a, b] of BONES) {
        const p = body.points[a];
        const q = body.points[b];
        if (p.v < 0.4 || q.v < 0.4) continue;
        fx.glowLine(ctx, [px(p), px(q)], COLORS[i], 1.5 * dpr, 0.35);
      }
      const head = px(body.points[0]);
      ctx.save();
      ctx.textAlign = "center";
      ctx.shadowBlur = 12 * dpr;
      ctx.fillStyle = ctx.shadowColor = COLORS[i];
      ctx.fillText(casterName(i), head.x, Math.max(18 * dpr, head.y - 28 * dpr));
      ctx.restore();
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
    // Other sticks being followed, not taken for a wand.
    ctx.save();
    ctx.setLineDash([4 * dpr, 4 * dpr]);
    ctx.lineWidth = 2 * dpr;
    for (const c of spells.candidates ?? []) {
      ctx.strokeStyle = COLORS[c.caster];
      ctx.globalAlpha = c.state === "confirmed" ? 0.9 : 0.5;
      ctx.beginPath();
      ctx.moveTo(c.ends[1].x * kx, c.ends[1].y * ky);
      ctx.lineTo(c.ends[0].x * kx, c.ends[0].y * ky);
      ctx.stroke();
    }
    ctx.restore();
  }

  for (const i of [0, 1] as const) {
    const track = spells.tracks[i];
    const color = COLORS[i];
    const confirmed = track.state === "confirmed";

    // A ribbon of light behind the tip, thinning as it fades.
    if (confirmed && track.trail.length > 1) {
      const trail = track.trail.map(px);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.strokeStyle = color;
      for (let k = 1; k < trail.length; k++) {
        const f = k / trail.length;
        ctx.globalAlpha = f * 0.55;
        ctx.lineWidth = (1 + 5 * f) * dpr;
        ctx.beginPath();
        ctx.moveTo(trail[k - 1].x, trail[k - 1].y);
        ctx.lineTo(trail[k].x, trail[k].y);
        ctx.stroke();
      }
      ctx.restore();
    }
    // The wand itself: dim at the grip, bright toward the tip.
    if (confirmed && track.ends && track.source === "stick") {
      const tip = px(track.ends[0]);
      const grip = px(track.ends[1]);
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      const shaft = ctx.createLinearGradient(grip.x, grip.y, tip.x, tip.y);
      shaft.addColorStop(0, "rgba(255,255,255,0)");
      shaft.addColorStop(1, color);
      ctx.strokeStyle = shaft;
      ctx.lineWidth = 5 * dpr;
      ctx.globalAlpha = 0.35;
      ctx.beginPath();
      ctx.moveTo(grip.x, grip.y);
      ctx.lineTo(tip.x, tip.y);
      ctx.stroke();
      ctx.lineWidth = 2 * dpr;
      ctx.globalAlpha = 0.9;
      ctx.stroke();
      ctx.restore();
    }
    if (track.drawing && track.stroke.length > 1) fx.glowLine(ctx, track.stroke.map(px), color, 3 * dpr);
    if (confirmed && track.tip) {
      const tip = px(track.tip);
      const before = glass.prevTip[i];
      if (before && dt > 0) {
        const vx = (tip.x - before.x) / dt;
        const vy = (tip.y - before.y) / dt;
        const n = Math.min(6, Math.floor(Math.random() + Math.hypot(vx, vy) * dt / (14 * dpr)));
        if (n) fx.sparks(tip, vx, vy, color, n, dpr);
      }
      if (Math.random() < 0.08) fx.sparks(tip, 0, 0, color, 1, dpr);
      glass.prevTip[i] = tip;
      const bright = track.armed || track.drawing;
      fx.tipOrb(ctx, tip, color, (bright ? 9 : 7) * dpr, fx.reducedMotion() ? 0 : t * 1.6, bright);
    } else {
      glass.prevTip[i] = null;
    }

    // The stroke just read: it flares gold and bursts if it was a spell, and
    // sputters into smoke if it was not.
    const last = spells.last[i];
    if (last && last.at !== glass.seenStroke[i]) {
      glass.seenStroke[i] = last.at;
      fx.burst(last.points.map(px), !!last.result?.id, color, dpr);
    }
    const age = last ? now - last.at : Infinity;
    if (last && age < 1800) {
      const ok = !!last.result?.id;
      const fade = Math.max(0, 1 - age / 1800);
      fx.glowLine(ctx, last.points.map(px), ok ? GOLD : ROSE, 3 * dpr, fade);
      const box = bounds(last.points);
      ctx.save();
      ctx.globalAlpha = fade;
      ctx.textAlign = "center";
      ctx.font = `700 ${20 * dpr}px ${DISPLAY}`;
      ctx.shadowBlur = 18 * dpr;
      ctx.fillStyle = ctx.shadowColor = ok ? GOLD : ROSE;
      const label = ok && last.result?.id ? SPELLS[last.result.id].name : "fizzle";
      ctx.fillText(label, ((box.x0 + box.x1) / 2) * kx, Math.max(24 * dpr, box.y0 * ky - 14 * dpr));
      ctx.restore();
    }
  }

  // A ring of light when spells land together.
  const latest = spells.latest;
  if (latest && latest.outcome.id !== glass.seenOutcome) {
    glass.seenOutcome = latest.outcome.id;
    const o = latest.outcome;
    if (o.kind !== "fizzle" && (o.teamwork !== "solo" || o.kind !== "perform")) {
      fx.ring({ x: W / 2, y: H / 2 }, H * 0.55, GOLD);
      if (o.teamwork === "harmony" || o.kind === "goal" || o.kind === "victory") fx.ring({ x: W / 2, y: H / 2 }, H * 0.8, "#c9b6ff");
    }
  }

  for (const drawing of spells.drawn.values()) fx.glowLine(ctx, drawing.points.map(px), COLORS[drawing.caster], 3 * dpr);

  fx.step(dt);
  fx.draw(ctx);
}

// The announcement over the glass when spells resolve.
const KICKERS: Record<Outcome["kind"], string> = {
  leviosa: "The drone awakens",
  perform: "",
  goal: "A hoop is passed",
  victory: "The quest is complete",
  fizzle: "The spell fizzles",
};

function Proclamation() {
  const s = useSpells(10);
  const latest = s.latest;
  const age = latest ? performance.now() - latest.at : Infinity;
  if (!latest || age > 4200) return null;
  const o = latest.outcome;
  const [head, ...rest] = o.title.split(": ");
  const kicker = o.kind === "perform" ? (rest.length ? head : "Solo") : KICKERS[o.kind];
  const title = o.kind === "perform" ? (rest.length ? rest.join(": ") : head) : o.title.replace(/!$/, "");
  return (
    <div className={`proclamation kind-${o.kind} team-${o.teamwork} ${o.inSync ? "in-sync" : ""}`} role="status" key={o.id}>
      <div className="proclamation-rays" aria-hidden="true" />
      <div className="proclamation-glyphs">
        {o.casts.map((c, i) => (
          <span key={i} className={`medallion c${c.caster + 1}`}>
            <Glyph shape={c.shape} size={30} />
          </span>
        ))}
      </div>
      {kicker && <div className="proclamation-kicker">{kicker}</div>}
      <div className="proclamation-title">{title}</div>
      <div className="flourish" aria-hidden="true">
        <span />✦<span />
      </div>
      <div className="proclamation-detail">{o.detail}</div>
      {o.drone && <div className="proclamation-drone">The drone {o.drone.charAt(0).toLowerCase() + o.drone.slice(1)}</div>}
    </div>
  );
}

// Gilded corner flourishes for the mirror's frame.
function Corner({ at }: { at: "tl" | "tr" | "bl" | "br" }) {
  return (
    <svg className={`mirror-corner ${at}`} viewBox="0 0 60 60" aria-hidden="true">
      <path d="M4 56 V22 Q4 4 22 4 H56" />
      <path d="M12 56 V26 Q12 12 26 12 H56" className="thin" />
      <path d="M22 22 l6 -6 l6 6 l-6 6 z" className="gem" />
      <circle cx="4" cy="56" r="2.5" className="gem" />
      <circle cx="56" cy="4" r="2.5" className="gem" />
    </svg>
  );
}

// A timed round on the glass: before it, how to start the clock (and the
// camera's view, for the photo); during it, the clock and the points; after
// it, the score and its photo.
function RoundOverlay({ onLeaderboard }: { onLeaderboard: () => void }) {
  const s = useSpells(5);
  const r = s.round;
  const now = performance.now();
  const preview = useRef<HTMLDivElement>(null);
  const booth = s.booth;
  const showPreview = r.state === "ready" && booth.state === "on";
  useEffect(() => {
    const box = preview.current;
    if (!showPreview || !box) return;
    box.appendChild(booth.video);
    return () => booth.video.remove();
  }, [showPreview, booth]);
  if (r.state === "off") return null;
  if (r.state === "over") {
    return (
      <div className="round-card" role="dialog" aria-label="Round over">
        <h3>Time's up!</h3>
        <div className="round-photo">{r.photo ? <img src={r.photo} alt="The casters at their first Leviosa" /> : <span>No photo</span>}</div>
        <div className="round-score">
          <b>{r.points}</b> {r.points === 1 ? "point" : "points"}
        </div>
        <p className="round-detail">
          {r.hoops} {r.hoops === 1 ? "hoop" : "hoops"} flown in {clock(r.seconds)}
        </p>
        <p className={`round-saved ${r.save}`}>
          {r.save === "saving" && "Saving to the leaderboard…"}
          {r.save === "saved" && "On the leaderboard"}
          {r.save === "failed" && `Not saved: ${r.saveError}`}
        </p>
        <div className="round-actions">
          {r.save === "failed" && (
            <button className="arcane-button" onClick={() => void s.saveRound()}>
              Try saving again
            </button>
          )}
          <button className="arcane-button gold" onClick={() => s.startRound()}>
            Play again
          </button>
          <button className="arcane-button" onClick={onLeaderboard}>
            Leaderboard
          </button>
          <button className="arcane-button" onClick={() => s.toStart()}>
            Close
          </button>
        </div>
      </div>
    );
  }
  const left = r.left(now);
  const flash = r.photoAt && now - r.photoAt < 700;
  const speech = live.state?.speech;
  return (
    <>
      {flash ? <div className="round-flash" aria-hidden="true" /> : null}
      {speech?.speaking && (
        <div className="round-speech" role="status">
          <span>
            {speech.via === "reachy" ? "Reachy" : "The laptop"} is explaining the game · {clock(speech.left)}
          </span>
          <button className="arcane-button" onClick={() => s.skipTutorial()}>
            Skip
          </button>
        </div>
      )}
      {showPreview && (
        <div className="round-preview" ref={preview} aria-label="The camera, for the photo at Leviosa">
          <span>Get in the picture</span>
        </div>
      )}
      <div className={`round-clock ${r.state} ${r.state === "running" && left <= 10 ? "late" : ""}`} role="timer" aria-live="off">
        {r.state === "ready" ? (
          <span className="round-hint">
            {s.settings.players === 1 ? "Twirl" : "Both twirl"} (Leviosa) to start the {clock(r.seconds)} clock
            {booth.state === "error" ? ` · ${booth.error}` : ""}
          </span>
        ) : (
          <>
            {r.photo && <img className="round-thumb" src={r.photo} alt="" />}
            <span className="round-time">{clock(left)}</span>
            <span className="round-points">
              ★ {r.points} {r.points === 1 ? "point" : "points"}
            </span>
          </>
        )}
      </div>
    </>
  );
}

function ScryingGlass({ onLeaderboard }: { onLeaderboard: () => void }) {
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
    <div className="mirror">
      <div className="mirror-frame">
        <div className="mirror-glass">
          <canvas
            ref={canvas}
            className="cast-canvas"
            aria-label="Camera picture with each caster's wand and spells drawn on it. You can also draw spells here with the mouse: the left half is Caster I, the right half Caster II."
            onPointerDown={(event) => {
              const p = toFrame(event);
              event.currentTarget.setPointerCapture(event.pointerId);
              spells.pointerDown(event.pointerId, event.shiftKey || p.x >= FRAME_W / 2 ? 1 : 0, p);
            }}
            onPointerMove={(event) => spells.pointerMove(event.pointerId, toFrame(event))}
            onPointerUp={(event) => spells.pointerUp(event.pointerId)}
            onPointerCancel={(event) => spells.pointerUp(event.pointerId)}
          />
          <Proclamation />
          <RoundOverlay onLeaderboard={onLeaderboard} />
        </div>
      </div>
      <Corner at="tl" />
      <Corner at="tr" />
      <Corner at="bl" />
      <Corner at="br" />
    </div>
  );
}

// The steps of a cast, under the glass.
const RITUAL = ["Raise your wand", "Give it a wave", "Hold still", "Draw the shape", "Hold still to cast"];

function Ritual() {
  return (
    <ol className="ritual" aria-label="How to cast">
      {RITUAL.map((step, i) => (
        <li key={step}>
          <span className="ritual-mark">{["I", "II", "III", "IV", "V"][i]}</span>
          {step}
        </li>
      ))}
    </ol>
  );
}

// ---------------------------------------------------------------- The altar: mana, hoops, the drone

function ManaOrb({ mana }: { mana: number }) {
  const id = useId().replace(/:/g, "");
  const full = mana >= MANA.max;
  const level = 92 - 84 * Math.min(1, mana / MANA.max);
  const wave = (amp: number) => {
    let d = `M0 ${amp}`;
    for (let x = 0; x <= 200; x += 25) d += ` Q${x + 12.5} ${x % 50 === 0 ? -amp : amp} ${x + 25} ${amp}`;
    return `${d} V120 H0 Z`;
  };
  return (
    <div className={`orb ${full ? "full" : ""}`} role="meter" aria-label="Mana" aria-valuemin={0} aria-valuemax={MANA.max} aria-valuenow={mana}>
      <svg viewBox="0 0 100 100">
        <defs>
          <clipPath id={`${id}-clip`}>
            <circle cx="50" cy="50" r="40" />
          </clipPath>
          <linearGradient id={`${id}-liquid`} x1="0" y1="1" x2="0" y2="0">
            <stop offset="0" stopColor={full ? "#b97a1c" : "#3b22a8"} />
            <stop offset="0.6" stopColor={full ? "#f4cf7a" : "#8a6dff"} />
            <stop offset="1" stopColor={full ? "#fff0c2" : "#c7b8ff"} />
          </linearGradient>
          <radialGradient id={`${id}-glass`} cx="0.35" cy="0.3" r="0.75">
            <stop offset="0" stopColor="rgba(255,255,255,0.35)" />
            <stop offset="0.35" stopColor="rgba(255,255,255,0.04)" />
            <stop offset="1" stopColor="rgba(255,255,255,0)" />
          </radialGradient>
        </defs>
        <circle cx="50" cy="50" r="47" className="orb-rim" />
        {Array.from({ length: 10 }, (_, i) => {
          const a = (i / 10) * Math.PI * 2 - Math.PI / 2;
          const lit = i < Math.round((mana / MANA.max) * 10);
          return (
            <circle key={i} cx={50 + 47 * Math.cos(a)} cy={50 + 47 * Math.sin(a)} r="2" className={`orb-rune ${lit ? "lit" : ""}`} />
          );
        })}
        <g clipPath={`url(#${id}-clip)`}>
          <rect x="0" y="0" width="100" height="100" className="orb-void" />
          <g className="orb-level" style={{ transform: `translateY(${level}px)` }}>
            <path d={wave(3)} className="orb-wave back" fill={`url(#${id}-liquid)`} />
            <path d={wave(2.4)} className="orb-wave front" fill={`url(#${id}-liquid)`} />
          </g>
        </g>
        <circle cx="50" cy="50" r="40" fill={`url(#${id}-glass)`} className="orb-glass" />
        <text x="50" y="56" className="orb-number">
          {mana}
        </text>
      </svg>
    </div>
  );
}

function Portal({ shape, level, state }: { shape: (typeof GOAL_SHAPES)[number]; level: number; state: "cleared" | "current" | "ahead" }) {
  return (
    <li className={`portal ${state}`} title={`Hoop ${level}: ${SPELLS[shape].name}`}>
      <span className="portal-ring">
        <Glyph shape={shape} size={24} />
      </span>
      <span className="portal-label">{state === "cleared" ? "✓" : roman(level)}</span>
    </li>
  );
}

// The drone flying the spells: which one, and what it is doing.
function droneStatus(regardless = false): [Level, string] {
  // (The developer page flies the drone whatever the game's Drone switch says.)
  if (!spells.settings.drone && !regardless) return ["idle", "The drone sits this game out (Settings)"];
  const drones = live.state?.drones;
  if (!live.connected || !drones) return ["idle", "No drone: the dashboard's server is not answering"];
  // Only the real drones fly the spells; this page connects them.
  if (drones.kind !== "usb") {
    return ["warning", drones.linkError ? `No real drone yet: ${drones.linkError}` : "Connecting to the real drones…"];
  }
  const sp = drones.spells;
  if (drones.stopped) return ["warning", "The drones are stopped: clear the stop to fly"];
  // Why the last spell was not flown as cast (kept clear of someone, refused...), for a few seconds.
  if (sp.note) return ["warning", sp.note];
  if (!drones.drones.some((d) => d.ok)) {
    const why = drones.drones.find((d) => d.detail)?.detail;
    return ["warning", `The drone's controller is plugged in, but the drone is not answering${why ? `: ${why}` : ": is it on?"}`];
  }
  if (drones.mode !== "spells" || !sp.drone || !sp.state) return ["good", "The drone takes off at Leviosa"];
  const name = sp.drone;
  if (sp.state === "ready") return ["idle", `${name} is down; Leviosa takes it off`];
  if (sp.state === "takeoff") return ["good", `${name} is taking off`];
  if (sp.state === "landing") return ["idle", `${name} is landing`];
  if (!sp.seen) {
    return ["warning", `${name} hovers on its own: the mocap cannot see it, so spells wait${sp.next ? ` (next ${sp.next})` : ""}`];
  }
  if (sp.doing) return ["good", `${name}: ${sp.doing}${sp.next ? ` · next ${sp.next}` : ""}`];
  if (sp.status && !sp.status.startsWith("Holding")) return ["warning", `${name}: ${sp.status}`];
  return ["good", `${name} hovers, ready for spells${sp.next ? ` · next ${sp.next}` : ""}`];
}

function Altar() {
  const s = useSpells(8);
  const g = s.game;
  const goal = goalFor(g.level);
  const full = g.mana >= MANA.max;
  const solo = s.settings.players === 1;
  const [mood, words] =
    g.phase === "won"
      ? ["✦", "The quest is complete. Every hoop has been flown."]
      : g.phase === "flying"
        ? full
          ? ["✦", `Brimming with power. ${solo ? "Draw" : "Both casters, draw"} the ${SPELLS[goal].name}.`]
          : ["❋", solo ? "Aloft. Perform to gather mana." : "Aloft. Perform together to gather mana."]
        : ["☾", solo ? "The drone slumbers. Twirl to cast Leviosa." : "The drone slumbers. Both casters twirl to cast Leviosa."];
  const need = MANA.max - g.mana;
  return (
    <section className="altar" aria-label="Mana, hoops and the drone">
      <div className="altar-top">
        <ManaOrb mana={g.mana} />
        <div className="altar-mana">
          <div className="altar-label">Mana</div>
          <div className="altar-count">
            {g.mana}
            <span> / {MANA.max}</span>
          </div>
          <div className="altar-need">
            {g.phase === "won" ? "All hoops cleared" : full ? `Hoop ${roman(g.level)} awaits` : `${need} more for hoop ${roman(g.level)}`}
          </div>
          <ol className="portals" aria-label="Hoops">
            {GOAL_SHAPES.map((shape, i) => {
              const level = i + 1;
              const cleared = g.phase === "won" || level < g.level;
              return <Portal key={shape} shape={shape} level={level} state={cleared ? "cleared" : level === g.level ? "current" : "ahead"} />;
            })}
          </ol>
        </div>
      </div>
      <p className={`omen phase-${g.phase}`}>
        <span className="omen-mark" aria-hidden="true">
          {mood}
        </span>
        {words}
      </p>
      <DroneLine />
    </section>
  );
}

function DroneLine({ regardless = false }: { regardless?: boolean }) {
  const [level, text] = droneStatus(regardless);
  return (
    <div className="altar-drone">
      <Status level={level}>{text}</Status>
      <BatteryLine />
    </div>
  );
}

// Every real drone's battery, always on show. In flight the drone's radio
// often goes quiet (its replies stop while it is steered), so a reading may
// be the last one heard; it also reads low under load, and recovers on landing.
function BatteryLine() {
  const drones = live.state?.drones;
  if (!drones || drones.kind !== "usb" || !drones.drones.length) return null;
  return (
    <div className="battery-line" aria-label="Drone batteries">
      {drones.drones.map((d) => {
        const b = d.battery;
        const level = b === null ? "unknown" : b < 20 ? "bad" : b < 40 ? "low" : "good";
        const stale = d.replying === false;
        return (
          <span key={d.index} className={`battery ${level}`} title={stale ? "The last reading heard: the drone's radio has gone quiet" : undefined}>
            <svg viewBox="0 0 24 12" width="22" height="11" aria-hidden="true">
              <rect x="0.5" y="0.5" width="20" height="11" rx="2" />
              <rect x="21" y="3.5" width="2.5" height="5" rx="1" />
              <rect className="charge" x="2" y="2" width={Math.max(0, Math.min(1, (b ?? 0) / 100)) * 17} height="8" rx="1" />
            </svg>
            {d.color} {b === null ? "battery unknown" : `${b}%`}
            {stale && b !== null ? <span className="battery-stale"> (last heard)</span> : null}
          </span>
        );
      })}
    </div>
  );
}

// ---------------------------------------------------------------- The casters

function casterStatus(i: 0 | 1): [Level, string] {
  const track = spells.tracks[i];
  if (i === 1 && spells.settings.players === 1) return ["idle", "Not playing: 1 player"];
  if (spells.settings.source === "mocap") {
    const wand = spells.mocap.casters[i];
    if (!spells.mocap.receiving) return ["idle", "No mocap: trace with the mouse"];
    if (wand.present) return wand.drawing ? ["good", "Casting"] : ["good", wand.armed ? "Wand ready" : `Wand ${wand.id} in hand`];
    if (wand.id !== null) return ["warning", `Wand ${wand.id} out of the mocap's view`];
    if (i === 1 && spells.mocap.present === 1) return ["idle", "No second wand in view (or play 1 player)"];
    return ["idle", "No wand in the mocap's view"];
  }
  if (spells.camera !== "on") return ["idle", "Camera dark: trace with the mouse"];
  if (track.state === "confirmed") {
    if (track.drawing) return track.source === "hand" ? ["warning", "Casting: wand blurred"] : ["good", "Casting"];
    return ["good", track.armed ? "Wand ready" : "Wand found"];
  }
  return ["idle", "Raise your wand and give it a wave"];
}

function CasterCard({ caster }: { caster: 0 | 1 }) {
  const s = useSpells(10);
  const now = performance.now();
  const [level, text] = casterStatus(caster);
  const last = s.last[caster];
  const waiting = s.game.waiting(caster, now / 1000);
  const track = s.tracks[caster];
  const live = track.state === "confirmed";
  const circumference = 2 * Math.PI * 27;
  const spell = last?.result?.id ? SPELLS[last.result.id] : null;
  return (
    <section
      className={`caster c${caster + 1} ${live ? "live" : ""} ${track.drawing ? "casting" : ""} ${caster === 1 && s.settings.players === 1 ? "benched" : ""}`}
      aria-label={casterName(caster)}
    >
      <div className="caster-crest">
        <svg viewBox="0 0 64 64" aria-hidden="true">
          <circle cx="32" cy="32" r="27" className="crest-track" />
          {waiting !== null && (
            <circle
              cx="32"
              cy="32"
              r="27"
              className="crest-timer"
              strokeDasharray={circumference}
              strokeDashoffset={circumference * (1 - waiting / s.settings.window)}
            />
          )}
        </svg>
        <span className="crest-numeral">{NUMERALS[caster]}</span>
      </div>
      <div className="caster-text">
        <h3>{casterName(caster)}</h3>
        <Status level={level}>{text}</Status>
        {waiting !== null && (
          <div className="caster-awaiting">
            Awaiting {casterName(1 - caster)} · {waiting.toFixed(1)}s
          </div>
        )}
      </div>
      <div className={`medallion big c${caster + 1} ${spell ? "lit" : last ? "dud" : "empty"}`} title={spell?.name}>
        {spell ? <Glyph shape={spell.shape} size={32} /> : <span>{last ? "✕" : "✦"}</span>}
      </div>
      <div className="caster-last">
        {last ? (
          <>
            <b>{spell ? spell.name : "No spell"}</b> · {last.result?.detail}
          </>
        ) : (
          "No spell cast yet"
        )}
      </div>
    </section>
  );
}

function Chronicle() {
  const s = useSpells(4);
  return (
    <section className="chronicle" aria-label="Recent spells">
      <Heading>Chronicle</Heading>
      {s.game.log.length ? (
        <ol>
          {s.game.log.slice(0, 4).map((o) => (
            <li key={o.id} className={`entry kind-${o.kind}`}>
              <span className="entry-glyphs">
                {o.casts.map((c, i) => (
                  <span key={i} className={`medallion small c${c.caster + 1}`}>
                    <Glyph shape={c.shape} size={16} />
                  </span>
                ))}
              </span>
              <span className="entry-title">{o.title}</span>
              {o.mana > 0 && <span className="entry-mana">+{o.mana}</span>}
            </li>
          ))}
        </ol>
      ) : (
        <p className="quiet-note">No spells yet. The first is always the twirl.</p>
      )}
    </section>
  );
}

function Grimoire({ onBook }: { onBook: () => void }) {
  return (
    <button className="grimoire" onClick={onBook} aria-label="Open the spellbook">
      <Heading>Grimoire</Heading>
      <span className="grimoire-grid">
        {(["twirl", ...PERFORM_SHAPES] as const).map((shape) => (
          <span className="grimoire-item" key={shape}>
            <Glyph shape={shape} size={22} />
            <span className="grimoire-name">{shape === "twirl" ? "Leviosa" : SPELLS[shape].name}</span>
            {SPELLS[shape].mana > 0 && <span className="grimoire-mana">+{SPELLS[shape].mana}</span>}
          </span>
        ))}
        <span className="grimoire-item more">Open the spellbook ›</span>
      </span>
    </button>
  );
}

function Heading({ children }: { children: ReactNode }) {
  return (
    <h3 className="rune-heading">
      <span aria-hidden="true" />
      {children}
      <span aria-hidden="true" />
    </h3>
  );
}

// ---------------------------------------------------------------- Settings

const FACINGS: { value: Facing; label: string }[] = [
  { value: "auto", label: "Toward the robots (or the room's middle)" },
  { value: "+x", label: "+X" },
  { value: "-x", label: "−X" },
  { value: "+z", label: "+Z" },
  { value: "-z", label: "−Z" },
];

// Which rigid bodies are the wands, and which way the casters face.
function MocapWandSettings() {
  const s = useSpells(4);
  const st = s.settings.mocap;
  const m = s.mocap;
  const now = (live.state?.t ?? 0) * 1000;
  const bodies = [...m.bodies.values()].sort((a, b) => a.id - b.id);
  const setWand = (caster: 0 | 1, value: string) => {
    const wands: [number | null, number | null] = [...st.wands];
    wands[caster] = value === "auto" ? null : value === "none" ? -1 : Number(value);
    // One rigid body is one caster's wand.
    if (wands[caster] !== null && wands[caster]! >= 0 && wands[1 - caster] === wands[caster]) wands[1 - caster] = null;
    s.update({ mocap: { ...st, wands } });
  };
  const role = (b: BodyInfo) => {
    if (b.caster !== null) return `${casterName(b.caster)}'s wand`;
    if (isWand(b)) return "a spare wand";
    if (b.line === false) return "not a wand";
    return b.seenAt > -1e11 ? "shape not known: wave it" : "not in view yet";
  };
  // What its markers look like: a wand's lie in a line.
  const shape = (b: BodyInfo) =>
    b.line === null
      ? ""
      : `${b.markers} markers ${b.line ? "in a line" : "spread out"}${b.length ? `, ${Math.round(b.length * 100)} cm` : ""}`;
  return (
    <>
      <p className="hint">
        {m.receiving
          ? `Motion capture: ${s.fps} frames a second · ${bodies.length} rigid ${bodies.length === 1 ? "body" : "bodies"} · ${m.present} ${m.present === 1 ? "caster" : "casters"} here`
          : "No motion capture. Connect Motive in Setup."}
      </p>
      {bodies.length > 0 && (
        <ul className="body-list" aria-label="Rigid bodies in the mocap">
          {bodies.map((b) => {
            const seen = b.tracked && now - b.seenAt < 500;
            return (
              <li key={b.id} className={`row ${b.caster !== null ? "wand" : ""}`}>
                <span className="body-id">ID {b.id}</span>
                <span className="grow">{role(b)}</span>
                <span className="body-shape">{shape(b)}</span>
                <span className={seen ? "body-seen" : "body-lost"}>{seen ? "in view" : "out of view"}</span>
              </li>
            );
          })}
        </ul>
      )}
      {([0, 1] as const).map((caster) => (
        <label className="row" key={caster}>
          <span className="grow">{casterName(caster)}</span>
          <select
            aria-label={`${casterName(caster)}'s wand`}
            value={st.wands[caster] === null ? "auto" : st.wands[caster]! < 0 ? "none" : st.wands[caster]!}
            onChange={(event) => setWand(caster, event.target.value)}
          >
            <option value="auto">Found by shape</option>
            <option value="none">No wand</option>
            {bodies.map((b) => (
              <option key={b.id} value={b.id}>
                Streaming ID {b.id}
              </option>
            ))}
            {st.wands[caster] !== null && st.wands[caster]! >= 0 && !m.bodies.has(st.wands[caster]!) && (
              <option value={st.wands[caster]!}>Streaming ID {st.wands[caster]} (not seen)</option>
            )}
          </select>
        </label>
      ))}
      <label className="row">
        <span className="grow">Casters face</span>
        <select aria-label="Which way the casters face" value={st.facing} onChange={(event) => s.update({ mocap: { ...st, facing: event.target.value as Facing } })}>
          {FACINGS.map((f) => (
            <option key={f.value} value={f.value}>
              {f.label}
            </option>
          ))}
        </select>
      </label>
      <p className="hint">
        Each wand is a rigid body in Motive, streamed (its pivot is the point that draws). A rigid body is a wand when
        its markers lie in a line, whatever its Streaming ID, so nothing else Motive knows is taken for one (that needs
        Labeled Markers on in Motive's streaming settings; without them, a rigid body is a wand once waved). A wand stays
        its caster's while in view; at first Caster I has the lower Streaming ID. One wand in view means one caster. The
        direction they face only turns the picture: spells read the same either way.
      </p>
    </>
  );
}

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
        <h4>Wands</h4>
        <Segmented
          label="Where the wands are followed"
          value={st.source}
          options={[
            { value: "mocap", label: "Motion capture" },
            { value: "camera", label: "Camera" },
          ]}
          onChange={(value) => s.update({ source: value as WandSource })}
        />
        {st.source === "mocap" && <MocapWandSettings />}
        {st.source === "camera" && (
          <>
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
              : "Caster 1 is the stick on the left half of the picture, Caster 2 the right half. A wand held close to the camera needs body tracking: without it, anything that thick is taken for an arm."}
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
            max={0.08}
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
          </>
        )}

        <h4>Drone</h4>
        <label className="row check">
          <input type="checkbox" checked={st.drone} onChange={(event) => s.update({ drone: event.target.checked })} />
          A drone flies the spells (Leviosa takes off, each spell flies its motion)
        </label>
        <DroneBodies />
        <HoopBodies />
        <HoopFlipChoice />
        <GitaTurnChoice />
        <label className="row check">
          <input type="checkbox" checked={st.gitaSpin} onChange={(event) => s.update({ gitaSpin: event.target.checked })} />
          Gita spins once the drone has been through the hoop and back
        </label>
        <label className="row check">
          <input type="checkbox" checked={st.tutorial} onChange={(event) => s.update({ tutorial: event.target.checked })} />
          Reachy explains the game when Start is pressed (about 30 s; the laptop speaks if Reachy is not there)
        </label>
        <label className="row check">
          <input type="checkbox" checked={st.music} onChange={(event) => s.update({ music: event.target.checked })} />
          Start turns the music on (the Perform page's music; quiet while Reachy explains the game, then it fades in)
        </label>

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
        <p className="hint">
          1 player or 2 is set at the top of the page. With 1 player, Caster I plays alone: Leviosa and the hoops need
          only them{st.source === "mocap" ? ", with whichever wand they last waved" : ""}.
        </p>
        <p className="hint">
          To test without wands, draw on the picture with the mouse: the left half is Caster 1, the right half Caster 2
          (or hold Shift).
        </p>
      </div>
    </aside>
  );
}

// The drones by controller, as the backend names them (COLORS in robots/drones.py):
// Red is on the first controller found, Blue the second, Orange the third.
const DRONE_NAMES = ["Red", "Blue", "Orange"] as const;

// Which rigid body in Motive each drone is: found as it rises at takeoff, or
// set here by its Streaming ID. It can be typed before the drones or the mocap
// are connected; the backend keeps it with the settings.
function DroneBodies() {
  const s = useSpells(2);
  const drones = live.state?.drones;
  if (!drones) return <p className="hint">Not connected to the dashboard.</p>;
  const real = drones.kind === "usb" ? drones.drones : [];
  // The real drones plugged in, else every controller's drone, so an ID can be set ahead.
  const rows = real.length
    ? real.map((d) => ({ index: d.index, name: d.color as string, found: d.body }))
    : DRONE_NAMES.map((name, index) => ({ index, name: name as string, found: null }));
  // Suggestions: the rigid bodies Motive streams, wands last.
  const bodies = [...s.mocap.bodies.values()].sort((a, b) => Number(a.line === true) - Number(b.line === true) || a.id - b.id);
  const listId = "drone-body-ids";
  return (
    <>
      <datalist id={listId}>
        {bodies.map((b) => (
          <option key={b.id} value={b.id} label={bodyLabel(b)} />
        ))}
      </datalist>
      {rows.map((row) => (
        <DroneBodyField
          key={row.index}
          index={row.index}
          name={row.name}
          pin={drones.bodyPins[row.index] ?? null}
          found={row.found}
          listId={listId}
        />
      ))}
      <p className="hint">
        Type the Streaming ID Motive gives each drone's rigid body, and the drone is followed by it from takeoff. Left
        empty, the dashboard takes the rigid body that rises as the drone takes off (never a wand).
        {real.length ? "" : " Red is the drone on the first controller plugged in, Blue the second, Orange the third."}
      </p>
    </>
  );
}

const bodyLabel = (b: BodyInfo) => {
  const what = b.line === true ? "a wand" : b.line === false ? `${b.markers} markers, spread out` : "shape not known";
  return `ID ${b.id} · ${what}${b.tracked ? "" : " · out of view"}`;
};

function DroneBodyField({
  index,
  name,
  pin,
  found,
  listId,
}: {
  index: number;
  name: string;
  pin: number | null;
  found: number | null;
  listId: string;
}) {
  const id = useId();
  const [draft, setDraft] = useState<string | null>(null); // While typing; null shows the saved ID.
  const text = draft ?? (pin === null ? "" : String(pin));
  const value = text.trim() === "" ? null : Number(text);
  const valid = value === null || (Number.isInteger(value) && value >= 0);
  const commit = () => {
    if (draft === null) return;
    setDraft(null);
    if (valid && value !== pin) live.send({ type: "drones.body", index, body: value });
  };
  // What the mocap says about the ID saved.
  let note: ReactNode;
  if (draft !== null && !valid) {
    note = <span className="body-warn">A Streaming ID is a whole number</span>;
  } else if (pin === null) {
    note = found !== null ? `Found as it rose: ID ${found}` : "Empty: found as it rises at takeoff";
  } else if (!spells.mocap.receiving) {
    note = "Saved. Motive is not streaming here yet to check it.";
  } else {
    const body = spells.mocap.bodies.get(pin);
    const now = (live.state?.t ?? 0) * 1000;
    if (!body) note = <span className="body-warn">Motive is not streaming a rigid body {pin}</span>;
    else if (body.line === true) note = <span className="body-warn">ID {pin} is shaped like a wand</span>;
    else if (body.tracked && now - body.seenAt < 500) note = <span className="body-seen">In view</span>;
    else note = <span className="body-lost">Out of view</span>;
  }
  return (
    <div className="drone-body">
      <div className="row">
        <label className="grow" htmlFor={id}>
          {name}'s Streaming ID
        </label>
        <input
          id={id}
          type="number"
          min={0}
          step={1}
          inputMode="numeric"
          placeholder="Auto"
          list={listId}
          aria-invalid={!valid}
          value={text}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === "Enter") event.currentTarget.blur();
            if (event.key === "Escape") setDraft(null);
          }}
        />
      </div>
      <p className="body-note">{note}</p>
    </div>
  );
}

// Which rigid body in Motive each hoop is, so the drone flies through it.
function HoopBodies() {
  const s = useSpells(2);
  const hoops = s.settings.hoops ?? [null, null, null];
  const bodies = [...s.mocap.bodies.values()].filter((b) => b.line !== true).sort((a, b) => a.id - b.id);
  const label = (b: BodyInfo) =>
    `ID ${b.id}${b.line === false ? ` · ${b.markers} markers` : ""}${b.tracked ? "" : " · out of view"}`;
  const choose = (i: number, value: string) => {
    const next = [...hoops] as [number | null, number | null, number | null];
    next[i] = value === "none" ? null : Number(value);
    s.update({ hoops: next });
  };
  return (
    <>
      {([0, 1, 2] as const).map((i) => {
        const pin = hoops[i];
        return (
          <label className="row" key={i}>
            <span className="grow">Hoop {["I", "II", "III"][i]}'s rigid body</span>
            <select aria-label={`Hoop ${i + 1}'s rigid body`} value={pin === null ? "none" : String(pin)} onChange={(event) => choose(i, event.target.value)}>
              <option value="none">{i === 0 ? "None: a straight pass" : "Same as hoop I"}</option>
              {bodies.map((b) => (
                <option key={b.id} value={b.id}>
                  {label(b)}
                </option>
              ))}
              {pin !== null && !s.mocap.bodies.has(pin) && <option value={pin}>ID {pin} (not seen)</option>}
            </select>
          </label>
        );
      })}
      <p className="hint">
        A goal spell flies the drone through its hoop: from its own side of the hoop, straight through the middle and
        back. The hoop is found from its markers (their middle, and the plane they lie in), so put them round its ring.
        With no hoop set, the drone flies 1.2 m out, away from the casters, and back.
      </p>
    </>
  );
}

// ---------------------------------------------------------------- Page

function Icon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 20 20" width="15" height="15" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

// Starts a timed round, or calls off the one under way (not scored).
function RoundButton() {
  const s = useSpells(4);
  const under = s.round.state === "ready" || s.round.state === "running";
  return under ? (
    <button className="arcane-button" onClick={() => s.cancelRound()}>
      <Icon d="M5 5l10 10M15 5L5 15" />
      Cancel round
    </button>
  ) : (
    <button className="arcane-button gold" onClick={() => s.startRound()}>
      <Icon d="M6 4l10 6l-10 6z" />
      Start
    </button>
  );
}

// One player or two: with one, Caster I plays alone (Leviosa and the hoops too).
function PlayersSwitch() {
  const s = useSpells(4);
  return (
    <div className="view-tabs players" role="group" aria-label="Players">
      {([1, 2] as const).map((n) => (
        <button key={n} aria-pressed={s.settings.players === n} onClick={() => s.setPlayers(n)}>
          {n === 1 ? "1 player" : "2 players"}
        </button>
      ))}
    </div>
  );
}

// Before a round: the whole page is the start screen. One player or two, a
// big Start, and whether each caster's wand is in view.
function StartScreen({
  onLeaderboard,
  onFullScreen,
  onDeveloper,
}: {
  onLeaderboard: () => void;
  onFullScreen: () => void;
  onDeveloper: () => void;
}) {
  const s = useSpells(4);
  const [settings, setSettings] = useState(false);
  const casters = s.settings.players === 1 ? ([0] as const) : ([0, 1] as const);
  return (
    <div className="start-screen">
      <div className="start-sigil" aria-hidden="true">
        <svg viewBox="0 0 48 48">
          <circle cx="24" cy="24" r="21" />
          <circle cx="24" cy="24" r="16" className="thin" />
          <path d="M24 5 L28 20 L43 24 L28 28 L24 43 L20 28 L5 24 L20 20 Z" className="star" />
        </svg>
      </div>
      <h1 className="start-title">Timeless</h1>
      <p className="start-tagline">
        {s.settings.players === 1 ? "One caster, one drone, and the magic of it" : "Two casters, one drone, and the magic between them"}
      </p>
      <PlayersSwitch />
      <button className="start-button" onClick={() => s.startRound()}>
        Start
      </button>
      <p className="start-rules">
        {s.settings.players === 1 ? "Twirl" : "Both twirl"} (Leviosa) to start the {clock(s.round.seconds)} clock. Every hoop
        flown before it runs out scores.
      </p>
      <div className="start-drone">
        <DroneLine />
        <button className="arcane-button" aria-pressed={s.settings.drone} onClick={() => s.update({ drone: !s.settings.drone })}>
          {s.settings.drone ? "Drone on" : "Drone off"}
        </button>
      </div>
      <ul className="start-casters" aria-label="The casters' wands">
        {casters.map((i) => {
          const [level, text] = casterStatus(i);
          return (
            <li key={i} className={`c${i + 1}`}>
              <b>{casterName(i)}</b>
              <Status level={level}>{text}</Status>
            </li>
          );
        })}
      </ul>
      <div className="start-links">
        <button className="arcane-button" onClick={onLeaderboard}>
          Leaderboard
        </button>
        <button className="arcane-button" onClick={() => s.playFree()}>
          Free play (no clock)
        </button>
        <button className="arcane-button" aria-pressed={settings} onClick={() => setSettings(!settings)}>
          <Icon d="M10 7a3 3 0 1 0 0 6a3 3 0 0 0 0-6zM10 2v2.5M10 15.5V18M2 10h2.5M15.5 10H18M4.3 4.3l1.8 1.8M13.9 13.9l1.8 1.8M4.3 15.7l1.8-1.8M13.9 6.1l1.8-1.8" />
          Settings
        </button>
        <button className="arcane-button" onClick={onFullScreen}>
          <Icon d="M3 7V3h4M13 3h4v4M17 13v4h-4M7 17H3v-4" />
          Full screen
        </button>
        <button className="arcane-button" onClick={onDeveloper}>
          Developer
        </button>
      </div>
      {settings && <SettingsPanel onClose={() => setSettings(false)} />}
    </div>
  );
}

// A flip at the hoop: after it (onward, away from the casters, then home), or
// through it. Only from 50% battery; a flip through it only when the drone
// faces the way through (a flip goes only front, back, left or right).
const HOOP_FLIPS: { value: HoopFlip; label: string; title: string }[] = [
  { value: "off", label: "No flip", title: "Through the hoop and back, no flip" },
  { value: "after", label: "Flip after it", title: "Through the hoop, a flip onward beyond it, then back home" },
  {
    value: "through",
    label: "Flip through it",
    title: "Hovers just before the hoop and flips through it (aimed from one measured flip; it may clip the hoop)",
  },
];

function HoopFlipChoice() {
  const s = useSpells(4);
  return (
    <div className="row hoop-flip">
      <span>Flip at the hoop (needs 50% battery)</span>
      <Segmented label="Flip at the hoop" value={s.settings.hoopFlip} options={HOOP_FLIPS} onChange={(hoopFlip) => s.update({ hoopFlip })} />
    </div>
  );
}

// Whether the real Gita is turning: the page connects it, but a dashboard
// restart leaves the simulator in, which turns while the real one stands still.
function gitaTurnStatus(gita: NonNullable<typeof live.state>["gita"]): string {
  if (gita.stopped) return "Gita is stopped: clear the stop to let it turn.";
  if (gita.link.kind === "sim") {
    return gita.linkError ? `The real Gita cannot be reached: ${gita.linkError}` : "Connecting the real Gita…";
  }
  if (!gita.link.ok) return `The real Gita is not answering: ${gita.link.detail}`;
  return gita.turning ? "The real Gita is turning." : "The real Gita is connected; it starts turning in a moment.";
}

// Gita turns in place while the Spells page is open, the hoop riding on it.
function GitaTurnChoice() {
  const s = useSpells(4);
  const st = s.settings;
  const gita = live.state?.gita;
  return (
    <>
      <label className="row check">
        <input type="checkbox" checked={st.gitaTurn} onChange={(event) => s.update({ gitaTurn: event.target.checked })} />
        Gita turns in place while this page is open (the hoop rides on it)
      </label>
      {gita && st.gitaTurn && <p className="test-hint">{gitaTurnStatus(gita)}</p>}
      {st.gitaTurn && (
        <Slider
          label="Gita's turn"
          value={st.gitaTurnRate}
          min={5}
          max={40}
          step={1}
          format={(v) => `${v}°/s (a turn in ${Math.round(360 / v)} s)`}
          onChange={(v) => s.update({ gitaTurnRate: v })}
        />
      )}
    </>
  );
}

// ---------------------------------------------------------------- Developer: test flights

const FLYING = ["takeoff", "flight"];

const minutes = (seconds: number) => {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

// The developer page always records: it starts the flight recorder when it
// opens (unless a recording is going already), and stops the one it started
// when it closes. Stop recording saves it (it is then in Replays).
function DevRecording() {
  const { state } = useLive(4);
  const recording = state?.recording;
  const startedHere = useRef(false);
  const [saved, setSaved] = useState<string | null>(null);

  useEffect(() => {
    let decided = false;
    const id = window.setInterval(() => {
      const known = live.state;
      if (decided || !live.connected || !known) return;
      decided = true;
      if (known.recording && !known.recording.on && !known.replay) {
        live.send({ type: "recording.start" });
        startedHere.current = true;
      }
    }, 300);
    return () => {
      window.clearInterval(id);
      if (startedHere.current && live.state?.recording?.on) live.send({ type: "recording.stop" });
    };
  }, []);

  if (!recording) return <p className="test-recording">Recording is not available on this server.</p>;
  if (recording.on) {
    return (
      <div className="test-recording on">
        <span className="rec-dot" aria-hidden="true" />
        <span>
          Recording {recording.file}
          {recording.since != null ? ` · ${minutes(live.now() - recording.since)}` : ""}
        </span>
        <button
          className="arcane-button"
          onClick={() => {
            setSaved(recording.file);
            live.send({ type: "recording.stop" });
          }}
        >
          Stop recording
        </button>
      </div>
    );
  }
  return (
    <div className="test-recording">
      <span>{saved ? `Saved ${saved}: it is in Replays.` : "Not recording."}</span>
      <button
        className="arcane-button"
        disabled={!!state?.replay}
        onClick={() => {
          setSaved(null);
          startedHere.current = true;
          live.send({ type: "recording.start" });
        }}
      >
        Record again
      </button>
    </div>
  );
}

// Every spell the drone flies, as the table of them: click one and the real
// drone flies it, no wands needed. Leviosa and Land, each spell cast alone,
// every pair the two casters can make, and the three hoops.
function TestFlights({ onClose }: { onClose: () => void }) {
  const s = useSpells(4);
  const drones = live.state?.drones;
  const sp = drones?.spells;
  const real = drones?.kind === "usb";
  const up = !!sp?.state && FLYING.includes(sp.state);
  const fly = (message: Record<string, unknown>) => live.send({ type: "spells.drone", ...message });
  const cast = (shapes: string[]) => fly({ action: "cast", shapes, players: 2 });

  const why = !real ? "Connecting to the real drone…" : !up ? "Take off first (Leviosa)" : undefined;
  return (
    <div className="test-flights">
      <div className="test-head">
        <div>
          <h2>Test flights</h2>
          <p>Click a spell and the real drone flies it. No wands needed.</p>
        </div>
        <button className="arcane-button" onClick={onClose}>
          Back to the game
        </button>
      </div>
      <DevRecording />
      <div className="test-status" aria-live="polite">
        <DroneLine regardless />
        {sp?.doing && <p>Flying: {sp.doing}</p>}
        {sp?.next && <p>Next: {sp.next}</p>}
      </div>

      <section className="test-section" aria-label="Take off and land">
        <h3>Take off and land</h3>
        <div className="test-row">
          <button className="test-spell gold" disabled={!real || up} onClick={() => fly({ action: "leviosa" })}>
            <Glyph shape="twirl" size={36} />
            <b>Leviosa</b>
            <span>{SPELLS.twirl.drone}</span>
          </button>
          <button className="test-spell" disabled={!up} onClick={() => fly({ action: "land", after: true })}>
            <b>Land after this spell</b>
            <span>Once the spell under way is done</span>
          </button>
          <button className="test-spell" disabled={!up} onClick={() => fly({ action: "land" })}>
            <b>Land now</b>
            <span>Stops the spell and lands</span>
          </button>
        </div>
      </section>

      <section className="test-section" aria-label="One spell, cast alone">
        <h3>One spell, cast alone</h3>
        <div className="test-row">
          {PERFORM_SHAPES.map((shape) => (
            <button key={shape} className="test-spell" disabled={!!why} title={why} onClick={() => cast([shape])}>
              <Glyph shape={shape} size={36} />
              <b>{SPELLS[shape].name}</b>
              <span>{SPELLS[shape].drone}</span>
            </button>
          ))}
        </div>
      </section>

      <section className="test-section" aria-label="Two casters together">
        <h3>Two casters together</h3>
        <p className="test-hint">Caster I down the side, Caster II along the top. The diagonal is also what one player gets.</p>
        <table className="test-table">
          <thead>
            <tr>
              <th scope="col">
                <span className="caster-chip c1">I</span> × <span className="caster-chip c2">II</span>
              </th>
              {PERFORM_SHAPES.map((shape) => (
                <th key={shape} scope="col">
                  <Glyph shape={shape} size={24} />
                  <span>{SPELLS[shape].name}</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {PERFORM_SHAPES.map((row) => (
              <tr key={row}>
                <th scope="row">
                  <Glyph shape={row} size={24} />
                  <span>{SPELLS[row].name}</span>
                </th>
                {PERFORM_SHAPES.map((col) => {
                  const combo = COMBOS[comboKey(row, col)];
                  return (
                    <td key={col}>
                      <button
                        className={`test-cell ${row === col ? "harmony" : ""}`}
                        disabled={!!why}
                        title={why ?? combo.drone}
                        onClick={() => cast([row, col])}
                      >
                        {combo.name}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="test-section" aria-label="Hoops">
        <h3>Through the hoops</h3>
        <HoopFlipChoice />
        <GitaTurnChoice />
        <p className="test-hint">
          {s.settings.gitaSpin
            ? "Gita spins once the drone has been through the hoop and back."
            : "Gita's spin after a hoop is off (Settings)."}
        </p>
        <div className="test-row">
          {GOAL_SHAPES.map((shape, i) => {
            const level = i + 1;
            const body = s.hoopBody(level);
            return (
              <button
                key={shape}
                className="test-spell"
                disabled={!!why}
                title={why}
                onClick={() => fly({ action: "hoop", level, body, spin: s.settings.gitaSpin, flip: s.settings.hoopFlip })}
              >
                <Glyph shape={shape} size={36} />
                <b>
                  Hoop {roman(level)}: {SPELLS[shape].name}
                </b>
                <span>{body === null ? "No hoop set: a straight pass out and back" : `Through rigid body ${body}`}</span>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}

export function Spells({ onLeaderboard }: { onLeaderboard: () => void }) {
  const [view, setView] = useState<"play" | "book">("play");
  const [settings, setSettings] = useState(false);
  const [developer, setDeveloper] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const s = useSpells(4);

  // The camera and wand tracking run while this page is open, in either view.
  useEffect(() => {
    spells.attach();
    return () => spells.detach();
  }, []);

  // Gita turns in place while this page is open (the hoop rides on it). Asked
  // every second: the server stops it 3 s after the last ask, so a closed tab
  // or a lost connection stops it too.
  useEffect(() => {
    let was = false;
    const ask = () => {
      const on = spells.settings.gitaTurn;
      if (on && live.connected) live.send({ type: "spells.gita", action: "turn", rate: spells.settings.gitaTurnRate });
      else if (was && live.connected) live.send({ type: "spells.gita", action: "stop" });
      was = on;
    };
    ask();
    const id = window.setInterval(ask, 1000);
    return () => {
      window.clearInterval(id);
      live.send({ type: "spells.gita", action: "stop" });
    };
  }, []);

  const fullScreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void root.current?.requestFullscreen();
  };

  if (developer) {
    return (
      <div className="page spells" ref={root}>
        <Starfield />
        <TestFlights onClose={() => setDeveloper(false)} />
      </div>
    );
  }

  if (s.onStartScreen) {
    return (
      <div className="page spells" ref={root}>
        <Starfield />
        <StartScreen onLeaderboard={onLeaderboard} onFullScreen={fullScreen} onDeveloper={() => setDeveloper(true)} />
      </div>
    );
  }

  return (
    <div className="page spells" ref={root}>
      <Starfield />
      <header className="spells-bar">
        <div className="sigil" aria-hidden="true">
          <svg viewBox="0 0 48 48">
            <circle cx="24" cy="24" r="21" />
            <circle cx="24" cy="24" r="16" className="thin" />
            <path d="M24 5 L28 20 L43 24 L28 28 L24 43 L20 28 L5 24 L20 20 Z" className="star" />
          </svg>
        </div>
        <div className="title">
          <h2>Timeless</h2>
          <p>Two casters, one drone, and the magic between them</p>
        </div>
        <nav className="view-tabs" aria-label="View">
          {(
            [
              ["play", "Cast"],
              ["book", "Spellbook"],
            ] as const
          ).map(([value, label]) => (
            <button key={value} aria-pressed={view === value} onClick={() => setView(value)}>
              {label}
            </button>
          ))}
        </nav>
        <div className="spells-actions">
          <PlayersSwitch />
          <RoundButton />
          <button className="arcane-button" onClick={() => spells.newGame()}>
            <Icon d="M4 10a6 6 0 1 0 2-4.5M4 3v3.5h3.5" />
            New game
          </button>
          <button className="arcane-button" onClick={fullScreen}>
            <Icon d="M3 7V3h4M13 3h4v4M17 13v4h-4M7 17H3v-4" />
            Full screen
          </button>
          <button className="arcane-button" aria-pressed={settings} onClick={() => setSettings(!settings)}>
            <Icon d="M10 7a3 3 0 1 0 0 6a3 3 0 0 0 0-6zM10 2v2.5M10 15.5V18M2 10h2.5M15.5 10H18M4.3 4.3l1.8 1.8M13.9 13.9l1.8 1.8M4.3 15.7l1.8-1.8M13.9 6.1l1.8-1.8" />
            Settings
          </button>
          <button className="arcane-button" onClick={() => setDeveloper(true)}>
            Developer
          </button>
        </div>
      </header>
      <div className="spells-body">
        {view === "play" ? (
          <div className="cast-layout">
            <div className="cast-main">
              <ScryingGlass onLeaderboard={onLeaderboard} />
              <Ritual />
            </div>
            <aside className="cast-side">
              <Altar />
              <CasterCard caster={0} />
              <CasterCard caster={1} />
              <Chronicle />
              <Grimoire onBook={() => setView("book")} />
            </aside>
          </div>
        ) : (
          <Spellbook window={spells.settings.window} />
        )}
        {settings && <SettingsPanel onClose={() => setSettings(false)} />}
      </div>
    </div>
  );
}
