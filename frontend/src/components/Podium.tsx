import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { live, useLive } from "../live";
import { fitCanvas, INK } from "./charts";
import { Meter, Panel, Slider, Status } from "./ui";

const WINDOW_SECONDS = 8;

// Tip height over time, with a tick at every detected beat: the quickest way to
// see whether the beat detector agrees with the hand.
function HeightStrip() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    let frame = 0;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const { context, width, height } = fitCanvas(canvas);
      const now = live.now();
      const points = live.heights.filter((point) => point.t > now - WINDOW_SECONDS);
      const toX = (t: number) => width - ((now - t) / WINDOW_SECONDS) * width;

      context.strokeStyle = INK.grid;
      context.lineWidth = 1;
      context.beginPath();
      context.moveTo(0, height - 0.5);
      context.lineTo(width, height - 0.5);
      context.stroke();

      if (points.length < 2) return;
      let low = Infinity;
      let high = -Infinity;
      for (const point of points) {
        low = Math.min(low, point.height);
        high = Math.max(high, point.height);
      }
      const margin = Math.max(0.05, (high - low) * 0.1);
      low -= margin;
      high += margin;
      const toY = (value: number) => height - 4 - ((value - low) / (high - low)) * (height - 8);

      context.strokeStyle = INK.axis;
      for (const beat of live.beats) {
        if (beat.t < now - WINDOW_SECONDS) continue;
        const x = Math.round(toX(beat.t)) + 0.5;
        context.lineWidth = beat.n === 1 ? 2 : 1;
        context.strokeStyle = beat.n === 1 ? INK.ink2 : INK.axis;
        context.beginPath();
        context.moveTo(x, 0);
        context.lineTo(x, height);
        context.stroke();
      }

      context.strokeStyle = INK.ink;
      context.lineWidth = 2;
      context.lineJoin = "round";
      context.beginPath();
      points.forEach((point, i) => {
        const x = toX(point.t);
        const y = toY(point.height);
        if (i === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.stroke();
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, []);

  const onMove = (event: ReactPointerEvent) => {
    const box = canvasRef.current!.getBoundingClientRect();
    const t = live.now() - ((box.right - event.clientX) / box.width) * WINDOW_SECONDS;
    let nearest = live.heights[0];
    for (const point of live.heights) {
      if (Math.abs(point.t - t) < Math.abs((nearest?.t ?? Infinity) - t)) nearest = point;
    }
    if (!nearest) return;
    setHover({
      x: event.clientX + 12,
      y: event.clientY - 28,
      text: `${nearest.height.toFixed(2)} m, ${(live.now() - nearest.t).toFixed(1)} s ago`,
    });
  };

  return (
    <div className="field">
      <span className="label">Tip height, with beats marked</span>
      <div className="strip" onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        <canvas ref={canvasRef} role="img" aria-label="Wand tip height over the last eight seconds" />
      </div>
      {hover && (
        <div className="tooltip" style={{ left: hover.x, top: hover.y }}>
          {hover.text}
        </div>
      )}
    </div>
  );
}

function HandPad() {
  const send = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!event.buttons) return;
    const box = event.currentTarget.getBoundingClientRect();
    live.send({
      type: "sim.pointer",
      lateral: ((event.clientX - box.left) / box.width - 0.5) * 1.1,
      height: (0.5 - (event.clientY - box.top) / box.height) * 0.9,
    });
  };
  return (
    <div
      className="hand-pad"
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId);
        send(event);
      }}
      onPointerMove={send}
    >
      Drag up and down to conduct by hand
    </div>
  );
}

export function Podium() {
  const { state, config } = useLive(14);
  const [auto, setAuto] = useState(true);
  const [tempo, setTempo] = useState(96);
  if (!state || !config) return <Panel title="Podium" className="podium-area">{null}</Panel>;

  const { music, wand, mocap } = state;
  const beatsPerBar = music.stepsPerBar / 4;
  const beat = Math.floor((music.step % music.stepsPerBar) / 4);
  const balancePercent = ((music.balance + 1) / 2) * 100;
  const lead = music.balance < -0.15 ? "Drones lead" : music.balance > 0.15 ? "Gita leads" : "Together";

  return (
    <Panel
      title="Podium"
      className="podium-area"
      aside={
        state.estop
          ? "Stopped"
          : `${music.playing ? "Conducting" : wand.tracked ? "Base music · beat to build" : "Base music"} · layer ${
              music.layer
            }/4 · ${music.section}`
      }
    >
      <div className="panel-body">
        <div className="tempo">
          <span className="tempo-value">{Math.round(music.tempo)}</span>
          <span className="tempo-unit">BPM</span>
        </div>
        <div className="beat-dots" role="img" aria-label={`Beat ${beat + 1} of ${beatsPerBar}`}>
          {Array.from({ length: beatsPerBar }, (_, i) => (
            <div key={i} className={`beat-dot ${!state.estop && i === beat ? "lit" : ""}`} />
          ))}
        </div>

        <Meter
          label="Expression"
          value={wand.intensity}
          text={wand.intensity > 0.66 ? "Vigorous" : wand.intensity < 0.33 ? "Calm" : "Moderate"}
        />
        <Meter label="Loudness" value={music.dynamics} />
        <Meter label="Busyness" value={music.density} />
        <Meter
          label="Note length"
          value={music.articulation}
          text={music.articulation > 0.6 ? "Legato" : music.articulation < 0.35 ? "Staccato" : "Medium"}
        />
        <Meter
          label="Register"
          value={(music.register + 1) / 2}
          text={music.register > 0.25 ? "High" : music.register < -0.25 ? "Low" : "Middle"}
        />

        <div className="meter">
          <div className="meter-head">
            <span>Balance</span>
            <span className="meter-value">{lead}</span>
          </div>
          <div className="balance-track">
            <div className="balance-thumb" style={{ left: `${balancePercent}%` }} />
          </div>
          <div className="balance-ends">
            <span>Drones</span>
            <span>Gita</span>
          </div>
        </div>

        <HeightStrip />

        {mocap.source === "sim" ? (
          <>
            <div className="row">
              <label className="row grow">
                <input
                  type="checkbox"
                  checked={auto}
                  onChange={(event) => {
                    setAuto(event.target.checked);
                    live.send({ type: "sim.conducting", playing: event.target.checked });
                  }}
                />
                Simulated conductor
              </label>
            </div>
            <Slider
              label="Sim tempo"
              value={tempo}
              min={50}
              max={160}
              step={1}
              format={(value) => `${value}`}
              onChange={(value) => {
                setTempo(value);
                live.send({ type: "sim.tempo", bpm: value });
              }}
            />
            <HandPad />
          </>
        ) : (
          <Status level={wand.visible === 2 ? "good" : wand.visible === 1 ? "warning" : "idle"}>
            {wand.visible === 2
              ? "Both wand markers in view"
              : wand.visible === 1
                ? "One marker hidden, inferring the other"
                : "Wand not in view"}
          </Status>
        )}
      </div>
    </Panel>
  );
}
