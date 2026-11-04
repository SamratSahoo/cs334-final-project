import { useState, type ReactNode } from "react";

export type Level = "good" | "warning" | "bad" | "idle";

const ICONS: Record<Level, ReactNode> = {
  good: <path d="M2.5 7.5 5.5 10.5 11.5 3.5" fill="none" stroke="currentColor" strokeWidth="2" />,
  warning: <path d="M7 1.5 13 12.5H1Z M7 5.5V8.5 M7 10V10.8" fill="none" stroke="currentColor" strokeWidth="1.6" />,
  bad: <path d="M3 3 11 11 M11 3 3 11" fill="none" stroke="currentColor" strokeWidth="2" />,
  idle: <circle cx="7" cy="7" r="3.5" fill="none" stroke="currentColor" strokeWidth="1.6" />,
};

// Status always pairs an icon with words, so it never relies on colour alone.
export function StatusIcon({ level }: { level: Level }) {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      {ICONS[level]}
    </svg>
  );
}

export function Status({ level, children }: { level: Level; children: ReactNode }) {
  return (
    <div className={`status ${level}`}>
      <StatusIcon level={level} />
      <span>{children}</span>
    </div>
  );
}

export function Panel({
  title,
  section,
  aside,
  className = "",
  children,
}: {
  title: string;
  section?: "reachy" | "gita" | "drones";
  aside?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section className={`panel ${className}`} aria-label={title}>
      <div className="panel-head">
        {section && <span className={`section-mark ${section}`} />}
        <h2 className="panel-title">{title}</h2>
        {aside && <div className="panel-aside">{aside}</div>}
      </div>
      {children}
    </section>
  );
}

export function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { value: T; label: string; disabled?: boolean; title?: string }[];
  onChange: (value: T) => void;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          aria-pressed={value === option.value}
          disabled={option.disabled}
          title={option.title}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

// Holds its own value while dragged. The value echoed by the server lags the
// pointer, and following it would make the thumb stutter under the hand.
export function Slider({
  label,
  value,
  min,
  max,
  step,
  format,
  disabled,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format: (value: number) => string;
  disabled?: boolean;
  onChange: (value: number) => void;
}) {
  const [held, setHeld] = useState<number | null>(null);
  const shown = held ?? value;
  return (
    <div className="slider">
      <label>{label}</label>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={shown}
        disabled={disabled}
        onChange={(event) => {
          const next = Number(event.target.value);
          setHeld(next);
          onChange(next);
        }}
        onPointerUp={() => setHeld(null)}
        onBlur={() => setHeld(null)}
      />
      <output>{format(shown)}</output>
    </div>
  );
}

export function Meter({ label, value, text }: { label: string; value: number; text?: string }) {
  return (
    <div className="meter">
      <div className="meter-head">
        <span>{label}</span>
        <span className="meter-value">{text ?? `${Math.round(value * 100)}%`}</span>
      </div>
      <div className="meter-track">
        <div className="meter-fill" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </div>
    </div>
  );
}

export function Confirm({
  title,
  points,
  action,
  onConfirm,
  onCancel,
}: {
  title: string;
  points: string[];
  action: string;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <div className="dialog-backdrop" role="dialog" aria-modal="true" aria-label={title}>
      <div className="dialog">
        <h3>{title}</h3>
        <ul>
          {points.map((point) => (
            <li key={point}>{point}</li>
          ))}
        </ul>
        <div className="dialog-actions">
          <button className="button quiet" autoFocus onClick={onCancel}>
            Cancel
          </button>
          <button className="button danger" onClick={onConfirm}>
            {action}
          </button>
        </div>
      </div>
    </div>
  );
}

export const degrees = (radians: number | null | undefined) =>
  radians === null || radians === undefined ? "–" : `${Math.round((radians * 180) / Math.PI)}°`;
