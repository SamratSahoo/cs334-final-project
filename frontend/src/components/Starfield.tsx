import { useEffect, useRef } from "react";
import { glowSprite, reducedMotion } from "../spells/fx";

// The night sky behind the casters' screen: twinkling stars, motes of light
// drifting upward and the odd shooting star. Drawn at normal resolution and
// about 24 frames a second, so it never competes with the camera for time;
// still (one frame) for anyone who prefers reduced motion.
export function Starfield() {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const el = canvas.current;
    if (!el) return;
    const ctx = el.getContext("2d");
    if (!ctx) return;
    const stars = Array.from({ length: 220 }, () => ({
      x: Math.random(),
      y: Math.random(),
      r: Math.random() ** 2 * 1.4 + 0.3,
      phase: Math.random() * Math.PI * 2,
      speed: 0.4 + Math.random() * 1.4,
      warm: Math.random() < 0.15,
    }));
    const motes = Array.from({ length: 46 }, () => ({
      x: Math.random(),
      y: Math.random(),
      r: 0.8 + Math.random() * 2,
      drift: 0.004 + Math.random() * 0.012,
      sway: Math.random() * Math.PI * 2,
      gold: Math.random() < 0.55,
    }));
    let shooting: { x: number; y: number; age: number } | null = null;
    let frame = 0;
    let last = 0;

    const draw = (now: number) => {
      const still = reducedMotion();
      if (!still) frame = requestAnimationFrame(draw);
      if (!still && now - last < 41) return;
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
      last = now;
      const dpr = 1;
      const w = Math.max(1, Math.round(el.clientWidth * dpr));
      const h = Math.max(1, Math.round(el.clientHeight * dpr));
      if (el.width !== w || el.height !== h) {
        el.width = w;
        el.height = h;
      }
      ctx.clearRect(0, 0, w, h);
      const t = now / 1000;
      for (const s of stars) {
        const twinkle = still ? 0.8 : 0.55 + 0.45 * Math.sin(t * s.speed + s.phase);
        ctx.globalAlpha = twinkle;
        ctx.fillStyle = s.warm ? "#ffe7b0" : "#e6e0ff";
        const d = s.r * 1.6;
        ctx.fillRect(s.x * w - d / 2, s.y * h - d / 2, d, d);
      }
      ctx.globalCompositeOperation = "lighter";
      for (const m of motes) {
        if (!still) {
          m.y -= m.drift * dt;
          if (m.y < -0.02) {
            m.y = 1.02;
            m.x = Math.random();
          }
        }
        const x = (m.x + 0.01 * Math.sin(t * 0.6 + m.sway)) * w;
        const y = m.y * h;
        const r = m.r * dpr * 3;
        ctx.globalAlpha = 0.25 + 0.25 * Math.sin(t * 1.3 + m.sway);
        ctx.drawImage(glowSprite(m.gold ? "rgb(255, 214, 140)" : "rgb(170, 150, 255)"), x - r, y - r, 2 * r, 2 * r);
      }
      if (!still) {
        if (!shooting && Math.random() < dt / 9) shooting = { x: 0.2 + Math.random() * 0.6, y: Math.random() * 0.3, age: 0 };
        if (shooting) {
          shooting.age += dt;
          const p = shooting.age / 0.9;
          const x = (shooting.x + p * 0.25) * w;
          const y = (shooting.y + p * 0.12) * h;
          const tail = ctx.createLinearGradient(x, y, x - 0.08 * w, y - 0.04 * h);
          tail.addColorStop(0, "rgba(255, 245, 220, 0.9)");
          tail.addColorStop(1, "rgba(255, 245, 220, 0)");
          ctx.globalAlpha = Math.sin(Math.PI * Math.min(1, p));
          ctx.strokeStyle = tail;
          ctx.lineWidth = 1.5 * dpr;
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x - 0.08 * w, y - 0.04 * h);
          ctx.stroke();
          if (p >= 1) shooting = null;
        }
      }
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1;
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, []);

  return <canvas ref={canvas} className="starfield" aria-hidden="true" />;
}
