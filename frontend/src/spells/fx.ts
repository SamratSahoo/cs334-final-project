// Visual effects for the scrying glass: sparks thrown off a moving wand tip,
// bursts of gold when a spell is read, a puff of smoke when it is not, a ring
// of light when two casters' spells land together, and the arcane circle shown
// while the camera is dark. Everything is in canvas pixels and drawn with
// additive light ("lighter"), so overlapping glows brighten like real light.

import { type Pt, TAU } from "./geometry";

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number; // Seconds left.
  span: number; // Seconds it lives.
  size: number;
  color: string;
  kind: "spark" | "mote" | "smoke";
}

interface Ring {
  x: number;
  y: number;
  age: number;
  span: number;
  radius: number;
  color: string;
}

const particles: Particle[] = [];
const rings: Ring[] = [];
const MAX_PARTICLES = 500;

// A soft round glow in one colour, drawn once and reused: far cheaper than a
// fresh gradient for every spark in every frame.
const sprites = new Map<string, HTMLCanvasElement>();
export function glowSprite(color: string): HTMLCanvasElement {
  let sprite = sprites.get(color);
  if (!sprite) {
    sprite = document.createElement("canvas");
    sprite.width = sprite.height = 64;
    const c = sprite.getContext("2d")!;
    const g = c.createRadialGradient(32, 32, 0, 32, 32, 32);
    g.addColorStop(0, color);
    g.addColorStop(0.3, color);
    g.addColorStop(1, "rgba(0,0,0,0)");
    c.fillStyle = g;
    c.fillRect(0, 0, 64, 64);
    sprites.set(color, sprite);
  }
  return sprite;
}

export const reducedMotion = () =>
  typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;

function add(p: Particle) {
  if (particles.length >= MAX_PARTICLES) particles.shift();
  particles.push(p);
}

// A few sparks from a wand tip moving with velocity (vx, vy) pixels a second.
export function sparks(at: Pt, vx: number, vy: number, color: string, count: number, scale: number) {
  if (reducedMotion()) return;
  for (let i = 0; i < count; i++) {
    const a = Math.random() * TAU;
    const s = (10 + Math.random() * 40) * scale;
    const life = 0.35 + Math.random() * 0.7;
    add({
      x: at.x + (Math.random() - 0.5) * 4 * scale,
      y: at.y + (Math.random() - 0.5) * 4 * scale,
      vx: Math.cos(a) * s - vx * 0.08,
      vy: Math.sin(a) * s - vy * 0.08 - 12 * scale,
      life,
      span: life,
      size: (1.1 + Math.random() * 2) * scale,
      color: Math.random() < 0.35 ? "#fff1c6" : color,
      kind: "spark",
    });
  }
}

// Light bursting off the length of a stroke: gold for a spell, smoke if not.
export function burst(points: Pt[], ok: boolean, color: string, scale: number) {
  if (reducedMotion() || points.length < 2) return;
  const step = Math.max(1, Math.floor(points.length / 70));
  for (let i = 0; i < points.length; i += step) {
    const p = points[i];
    for (let k = 0; k < (ok ? 3 : 2); k++) {
      const a = Math.random() * TAU;
      const s = (ok ? 25 + Math.random() * 90 : 8 + Math.random() * 25) * scale;
      const life = ok ? 0.6 + Math.random() * 0.9 : 0.9 + Math.random() * 0.8;
      add({
        x: p.x,
        y: p.y,
        vx: Math.cos(a) * s,
        vy: Math.sin(a) * s - (ok ? 10 : 22) * scale,
        life,
        span: life,
        size: (ok ? 1 + Math.random() * 2.2 : 3 + Math.random() * 5) * scale,
        color: ok ? (Math.random() < 0.5 ? "#ffe6a6" : Math.random() < 0.5 ? color : "#f4cf7a") : "#b9a7d8",
        kind: ok ? "spark" : "smoke",
      });
    }
  }
}

// An expanding ring of light, for spells that land together.
export function ring(at: Pt, radius: number, color: string) {
  if (reducedMotion()) return;
  rings.push({ x: at.x, y: at.y, age: 0, span: 1.1, radius, color });
}

export function step(dt: number) {
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.life -= dt;
    if (p.life <= 0) {
      particles.splice(i, 1);
      continue;
    }
    const drag = p.kind === "smoke" ? 0.9 : 0.94;
    p.vx *= Math.pow(drag, dt * 60);
    p.vy *= Math.pow(drag, dt * 60);
    p.x += p.vx * dt;
    p.y += p.vy * dt;
  }
  for (let i = rings.length - 1; i >= 0; i--) {
    rings[i].age += dt;
    if (rings[i].age > rings[i].span) rings.splice(i, 1);
  }
}

export function draw(ctx: CanvasRenderingContext2D) {
  ctx.save();
  for (const p of particles) {
    const t = p.life / p.span;
    if (p.kind === "smoke") {
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 0.18 * t;
      ctx.fillStyle = p.color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size * (2 - t), 0, TAU);
      ctx.fill();
      continue;
    }
    ctx.globalCompositeOperation = "lighter";
    ctx.globalAlpha = Math.min(1, t * 1.4);
    const r = p.size * (0.6 + 0.6 * t) * 3.5;
    ctx.drawImage(glowSprite(p.color), p.x - r, p.y - r, 2 * r, 2 * r);
  }
  ctx.globalCompositeOperation = "lighter";
  for (const r of rings) {
    const t = r.age / r.span;
    const ease = 1 - Math.pow(1 - t, 3);
    ctx.globalAlpha = (1 - t) * 0.8;
    ctx.strokeStyle = r.color;
    ctx.lineWidth = Math.max(1, r.radius * 0.04 * (1 - t));
    ctx.beginPath();
    ctx.arc(r.x, r.y, r.radius * (0.15 + ease), 0, TAU);
    ctx.stroke();
  }
  ctx.restore();
}

// A line drawn as light: a wide soft glow, a coloured body and a bright core.
export function glowLine(ctx: CanvasRenderingContext2D, points: Pt[], color: string, width: number, alpha = 1) {
  if (points.length < 2) return;
  const path = () => {
    ctx.beginPath();
    points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  };
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  path();
  ctx.globalAlpha = 0.16 * alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width * 4.5;
  ctx.stroke();
  ctx.globalAlpha = 0.55 * alpha;
  ctx.lineWidth = width * 1.8;
  ctx.stroke();
  ctx.globalAlpha = 0.95 * alpha;
  ctx.strokeStyle = "#fffaf0";
  ctx.lineWidth = width * 0.6;
  ctx.stroke();
  ctx.restore();
}

// A soft orb of light with a four-pointed glint, for a wand's tip.
export function tipOrb(ctx: CanvasRenderingContext2D, at: Pt, color: string, radius: number, spin: number, bright: boolean) {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  const glow = ctx.createRadialGradient(at.x, at.y, 0, at.x, at.y, radius * 2.6);
  glow.addColorStop(0, "rgba(255,250,235,0.95)");
  glow.addColorStop(0.18, color);
  glow.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = glow;
  ctx.globalAlpha = bright ? 1 : 0.75;
  ctx.fillRect(at.x - radius * 2.6, at.y - radius * 2.6, radius * 5.2, radius * 5.2);
  // The glint.
  ctx.translate(at.x, at.y);
  ctx.rotate(spin);
  ctx.fillStyle = "#fff6dc";
  ctx.globalAlpha = bright ? 0.95 : 0.6;
  const long = radius * (bright ? 2.4 : 1.7);
  const thin = radius * 0.16;
  for (let k = 0; k < 2; k++) {
    ctx.rotate(Math.PI / 2);
    ctx.beginPath();
    ctx.moveTo(-long, 0);
    ctx.lineTo(0, -thin);
    ctx.lineTo(long, 0);
    ctx.lineTo(0, thin);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
}

// The arcane circle: rings, rune ticks and an eight-pointed star, turning.
export function arcaneCircle(ctx: CanvasRenderingContext2D, cx: number, cy: number, radius: number, t: number, alpha: number) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = "rgba(186, 160, 255, 0.55)";
  ctx.lineWidth = Math.max(1, radius * 0.008);
  ctx.save();
  ctx.rotate(t * 0.08);
  for (const f of [1, 0.93, 0.62]) {
    ctx.beginPath();
    ctx.arc(0, 0, radius * f, 0, TAU);
    ctx.stroke();
  }
  // Rune ticks between the outer rings.
  for (let i = 0; i < 48; i++) {
    const a = (i / 48) * TAU;
    const r0 = radius * 0.94;
    const r1 = radius * (i % 4 === 0 ? 0.995 : 0.97);
    ctx.beginPath();
    ctx.moveTo(Math.cos(a) * r0, Math.sin(a) * r0);
    ctx.lineTo(Math.cos(a) * r1, Math.sin(a) * r1);
    ctx.stroke();
  }
  ctx.restore();
  // Two squares make an eight-pointed star, turning the other way.
  ctx.save();
  ctx.rotate(-t * 0.12);
  ctx.strokeStyle = "rgba(244, 207, 122, 0.45)";
  for (let k = 0; k < 2; k++) {
    ctx.rotate(Math.PI / 4);
    ctx.strokeRect(-radius * 0.62, -radius * 0.62, radius * 1.24, radius * 1.24);
  }
  ctx.beginPath();
  ctx.arc(0, 0, radius * 0.3, 0, TAU);
  ctx.stroke();
  ctx.restore();
  ctx.restore();
}
