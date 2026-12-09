import { type ShapeId, STROKES, strokePath } from "../spells/shapes";

// A spell's shape. Animated, it draws itself the way a caster would, with a
// dot showing where to start and which way to go.
export function Glyph({
  shape,
  size = 40,
  animate = false,
  className = "",
  label,
}: {
  shape: ShapeId;
  size?: number;
  animate?: boolean;
  className?: string;
  label?: string;
}) {
  const d = strokePath(STROKES[shape], 100, 14);
  const start = d.match(/^M([\d.-]+) ([\d.-]+)/);
  const seconds = shape === "hline" || shape === "vline" ? 1.4 : shape === "star" || shape === "twirl" ? 3.2 : 2.6;
  return (
    <svg
      className={`glyph ${animate ? "animated" : ""} ${className}`}
      viewBox="0 0 100 100"
      width={size}
      height={size}
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      style={{ ["--draw-seconds" as string]: `${seconds}s` }}
    >
      {animate && <path className="glyph-ghost" d={d} />}
      <path className="glyph-line" d={d} pathLength={1} />
      {animate && start && (
        <>
          <circle className="glyph-start" cx={start[1]} cy={start[2]} r={6} />
          <circle className="glyph-pen" r={5}>
            <animateMotion dur={`${seconds}s`} repeatCount="indefinite" path={d} keyPoints="0;1;1" keyTimes="0;0.8;1" calcMode="linear" />
          </circle>
        </>
      )}
    </svg>
  );
}
