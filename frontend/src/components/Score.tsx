import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { live } from "../live";
import type { Note } from "../types";
import { fitCanvas, INK, roundedBar } from "./charts";
import { Panel } from "./ui";

const WINDOW_SECONDS = 7;
const AHEAD_SECONDS = 0.5; // Room to the right of "now" for upcoming notes.
const GUTTER = 66;
const RIGHT_PAD = 8;
const SURFACE = "#141513";

const ROWS: { section: "reachy" | "gita"; voice: string; label: string }[] = [
  { section: "reachy", voice: "melody", label: "Melody" },
  { section: "reachy", voice: "rhythm", label: "Rhythm" },
  { section: "reachy", voice: "texture", label: "Texture" },
  { section: "gita", voice: "bass", label: "Bass" },
  { section: "gita", voice: "pulse", label: "Pulse" },
  { section: "gita", voice: "texture", label: "Texture" },
];

function rowIndex(note: Note) {
  return ROWS.findIndex((row) => row.section === note.sec && row.voice === note.v);
}

function noteWidth(note: Note, pixelsPerSecond: number) {
  const seconds = note.l > 0 ? note.l : 0.09;
  return Math.max(3, seconds * pixelsPerSecond);
}

// Every note the robots play, scrolling past a "now" line, grouped by section so
// the balance the wand is setting can be seen at a glance.
export function Score() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    let frame = 0;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const { context, width, height } = fitCanvas(canvas);
      const plotWidth = width - GUTTER - RIGHT_PAD;
      const pixelsPerSecond = plotWidth / WINDOW_SECONDS;
      const now = live.now();
      const nowX = GUTTER + plotWidth - AHEAD_SECONDS * pixelsPerSecond;
      const toX = (t: number) => nowX + (t - now) * pixelsPerSecond;
      const rowHeight = (height - 8) / (ROWS.length + 0.5);
      const rowY = (index: number) => 4 + (index + (index >= 3 ? 0.5 : 0)) * rowHeight;

      context.font = "11px -apple-system, BlinkMacSystemFont, sans-serif";
      context.textBaseline = "middle";
      ROWS.forEach((row, index) => {
        const y = rowY(index);
        context.fillStyle = index % 3 === 0 ? INK.ink2 : INK.muted;
        context.fillText(row.label, 8, y + rowHeight / 2);
        context.strokeStyle = INK.grid;
        context.lineWidth = 1;
        context.beginPath();
        context.moveTo(GUTTER, Math.round(y + rowHeight) + 0.5);
        context.lineTo(width - RIGHT_PAD, Math.round(y + rowHeight) + 0.5);
        context.stroke();
      });

      for (const beat of live.beats) {
        const x = toX(beat.t);
        if (x < GUTTER) continue;
        context.strokeStyle = beat.n === 1 ? INK.axis : INK.grid;
        context.lineWidth = beat.n === 1 ? 2 : 1;
        context.beginPath();
        context.moveTo(Math.round(x) + 0.5, 4);
        context.lineTo(Math.round(x) + 0.5, height - 4);
        context.stroke();
      }

      context.save();
      context.beginPath();
      context.rect(GUTTER, 0, plotWidth, height);
      context.clip();
      for (const note of live.notes) {
        const index = rowIndex(note);
        if (index < 0) continue;
        const x = toX(note.at);
        if (x > width) continue;
        const span = noteWidth(note, pixelsPerSecond);
        if (x + span < GUTTER) continue;
        // Long notes overlap. A sliver of background before each one keeps its
        // onset visible instead of merging everything into one solid bar.
        context.globalAlpha = 1;
        context.fillStyle = SURFACE;
        context.fillRect(x - 2, rowY(index) + 3, 2, rowHeight - 6);
        context.globalAlpha = 0.35 + 0.65 * Math.min(1, note.g * 2);
        context.fillStyle = note.sec === "reachy" ? INK.reachy : INK.gita;
        roundedBar(context, x, rowY(index) + 3, span, rowHeight - 6, 3);
      }
      context.restore();
      context.globalAlpha = 1;

      context.strokeStyle = INK.ink;
      context.lineWidth = 2;
      context.beginPath();
      context.moveTo(nowX, 0);
      context.lineTo(nowX, height);
      context.stroke();
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, []);

  const onMove = (event: ReactPointerEvent) => {
    const canvas = canvasRef.current!;
    const box = canvas.getBoundingClientRect();
    const plotWidth = box.width - GUTTER - RIGHT_PAD;
    const pixelsPerSecond = plotWidth / WINDOW_SECONDS;
    const nowX = GUTTER + plotWidth - AHEAD_SECONDS * pixelsPerSecond;
    const t = live.now() + (event.clientX - box.left - nowX) / pixelsPerSecond;
    const rowHeight = (box.height - 8) / (ROWS.length + 0.5);
    const y = event.clientY - box.top - 4;
    const row = Math.floor(y / rowHeight);
    const index = row >= 4 ? Math.floor(y / rowHeight - 0.5) : row;

    const hit = live.notes.find((note) => {
      if (rowIndex(note) !== index) return false;
      const span = noteWidth(note, pixelsPerSecond) / pixelsPerSecond;
      return t >= note.at - 0.02 && t <= note.at + span + 0.02;
    });
    setHover(
      hit
        ? {
            x: event.clientX + 12,
            y: event.clientY - 28,
            text: `${hit.s.split("/").pop()}, level ${hit.g.toFixed(2)}, speed ${hit.r.toFixed(2)}×`,
          }
        : null,
    );
  };

  return (
    <Panel
      title="Score"
      className="score-area"
      aside={
        <>
          <span className="section-mark reachy" /> Reachy (top)
          <span className="section-mark gita" /> Gita (bottom)
        </>
      }
    >
      <div className="score-canvas" onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <canvas ref={canvasRef} role="img" aria-label="Scrolling view of notes played by each robot" />
      </div>
      {hover && (
        <div className="tooltip" style={{ left: hover.x, top: hover.y }}>
          {hover.text}
        </div>
      )}
    </Panel>
  );
}
