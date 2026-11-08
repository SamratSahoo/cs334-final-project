import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { live, useLive } from "../live";
import type { Mode } from "../types";
import { Confirm, Panel, Segmented, Slider, Status } from "./ui";

const SEND_MS = 50; // Faster than the backend's 300 ms command timeout.
const KEYS: Record<string, [number, number]> = {
  KeyW: [1, 0],
  ArrowUp: [1, 0],
  KeyS: [-1, 0],
  ArrowDown: [-1, 0],
  KeyA: [0, 1],
  ArrowLeft: [0, 1],
  KeyD: [0, -1],
  ArrowRight: [0, -1],
};

// Deadman control: motion lasts only while a key or the stick is held, because
// the backend stops the robot as soon as these messages cease.
function useTeleop(enabled: boolean) {
  const stick = useRef<[number, number]>([0, 0]);
  const held = useRef(new Set<string>());

  useEffect(() => {
    if (!enabled) return;
    const typing = (target: EventTarget | null) =>
      (target as HTMLElement | null)?.matches?.("input:not([type=range]), select, textarea");

    const onDown = (event: KeyboardEvent) => {
      if (event.code in KEYS && !typing(event.target)) {
        event.preventDefault();
        held.current.add(event.code);
      }
    };
    const onUp = (event: KeyboardEvent) => held.current.delete(event.code);
    // Losing focus swallows the key-up, which would otherwise leave it held.
    const release = () => {
      held.current.clear();
      stick.current = [0, 0];
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", release);
    document.addEventListener("visibilitychange", release);

    const timer = setInterval(() => {
      let linear = stick.current[0];
      let angular = stick.current[1];
      for (const code of held.current) {
        linear += KEYS[code][0];
        angular += KEYS[code][1];
      }
      linear = Math.max(-1, Math.min(1, linear));
      angular = Math.max(-1, Math.min(1, angular));
      if (linear || angular) live.send({ type: "gita.teleop", linear, angular });
    }, SEND_MS);

    return () => {
      clearInterval(timer);
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", release);
      document.removeEventListener("visibilitychange", release);
      release();
    };
  }, [enabled]);

  return stick;
}

// Reports [forward, left] in -1..1 while held, and springs back to centre.
export function Joystick({
  enabled,
  stick,
  label = "Drive stick. Hold to move, release to stop.",
}: {
  enabled: boolean;
  stick: React.RefObject<[number, number]>;
  label?: string;
}) {
  const [knob, setKnob] = useState<[number, number]>([0, 0]);

  const update = (event: ReactPointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    let x = ((event.clientX - box.left) / box.width - 0.5) * 2;
    let y = ((event.clientY - box.top) / box.height - 0.5) * 2;
    const length = Math.hypot(x, y);
    if (length > 1) {
      x /= length;
      y /= length;
    }
    setKnob([x, y]);
    stick.current = [-y, -x]; // Up is forward; left is a positive turn.
  };
  const release = () => {
    setKnob([0, 0]);
    stick.current = [0, 0];
  };

  return (
    <div
      className="joystick"
      role="slider"
      aria-label={label}
      aria-valuenow={0}
      aria-disabled={!enabled}
      onPointerDown={(event) => {
        if (!enabled) return;
        event.currentTarget.setPointerCapture(event.pointerId);
        update(event);
      }}
      onPointerMove={(event) => {
        if (enabled && event.buttons) update(event);
      }}
      onPointerUp={release}
      onPointerCancel={release}
    >
      <div
        className="joystick-knob"
        style={{ left: `${50 + knob[0] * 34}%`, top: `${50 + knob[1] * 34}%` }}
      />
    </div>
  );
}

export function GitaPanel() {
  const { state, config } = useLive(10);
  const [confirming, setConfirming] = useState<null | "link" | "wand">(null);
  const teleopActive = state?.gita.mode === "teleop";
  const stick = useTeleop(teleopActive);

  if (!state || !config) return <Panel title="Gita" section="gita">{null}</Panel>;

  const { gita, estop } = state;
  const { link } = gita;
  const real = link.kind === "dds";

  const chooseMode = (mode: Mode) => {
    if (mode === "wand" && real) setConfirming("wand");
    else live.send({ type: "gita.mode", mode });
  };

  return (
    <Panel
      title="Gita"
      section="gita"
      aside={
        <select
          aria-label="Which Gita"
          value={config.settings.gita_robot}
          onChange={(event) => live.send({ type: "gita.set", robot: Number(event.target.value) })}
        >
          {config.robots.map((robot) => (
            <option key={robot.id} value={robot.id}>
              {robot.name} ({robot.id})
            </option>
          ))}
        </select>
      }
    >
      <div className="panel-body">
        <Segmented
          label="Robot link"
          value={link.kind}
          options={[
            { value: "sim", label: "Simulator" },
            { value: "dds", label: "Real robot" },
          ]}
          onChange={(kind) => {
            if (kind === "dds") setConfirming("link");
            else live.send({ type: "gita.link", kind });
          }}
        />
        <Status level={!real ? "idle" : link.ok ? "good" : "warning"}>{link.detail}</Status>
        {gita.linkError && <Status level="bad">{gita.linkError}</Status>}
        {real && !link.verified && (
          <div className="callout">
            This topic has not been confirmed on the robot. Find the real one with Scan on the
            Setup page.
          </div>
        )}

        <Segmented
          label="Gita control"
          value={gita.mode}
          options={[
            { value: "off", label: "Off" },
            { value: "teleop", label: "Teleop", disabled: estop },
            { value: "wand", label: "Wand", disabled: estop },
          ]}
          onChange={chooseMode}
        />

        {gita.mode === "wand" ? (
          <>
            <Segmented
              label="Wand style"
              value={gita.style}
              options={[
                { value: "dance", label: "Dance" },
                { value: "steer", label: "Steer" },
                { value: "point", label: "Point" },
              ]}
              onChange={(style) => live.send({ type: "gita.style", style })}
            />
            <p className="hint">
              {gita.style === "dance"
                ? "Sways on the spot in time with the music, and more when its section leads."
                : gita.style === "point"
                  ? "Point the wand at the floor: Gita drives to that spot. Point above level and it carries on to the last one."
                  : "Push the wand out to drive forward, pull back to reverse, move it right or left to turn."}
            </p>
          </>
        ) : (
          <div className="drive">
            <Joystick enabled={teleopActive} stick={stick} />
            <div className="readouts">
              <div className="readout">
                Speed <b>{gita.linear.toFixed(2)} m/s</b>
              </div>
              <div className="readout">
                Turn <b>{gita.angular.toFixed(2)} rad/s</b>
              </div>
              <p className="hint">
                {teleopActive ? (
                  <>
                    {gita.keyed && "Riding on Gita: the drones follow it. "}
                    Hold the arrow keys, <kbd>W</kbd> <kbd>A</kbd> <kbd>S</kbd> <kbd>D</kbd> or the
                    stick. Let go to stop.
                  </>
                ) : (
                  "Choose Teleop to drive."
                )}
              </p>
            </div>
          </div>
        )}

        <Slider
          label="Speed limit"
          value={gita.maxSpeed}
          min={0.1}
          max={1}
          step={0.05}
          format={(value) => `${value.toFixed(2)} m/s`}
          onChange={(speed) => live.send({ type: "gita.maxSpeed", speed })}
        />

        <div className="row">
          <span className="label grow">Flourish spin (fast up-down shakes)</span>
          <input
            type="number"
            style={{ width: 64 }}
            min={1}
            max={12}
            value={config.settings.gita_spin_rotations}
            onChange={(event) =>
              live.send({ type: "gita.set", spinRotations: Number(event.target.value) })
            }
          />
          <span className="label">spins</span>
        </div>

        <div className="row">
          {["stand", "sit", "pair", "unpair"].map((action) => (
            <button
              key={action}
              className="button"
              disabled={!link.actions.includes(action)}
              title={
                link.actions.includes(action)
                  ? undefined
                  : "Unavailable until the robot's command topics are confirmed"
              }
              onClick={() => live.send({ type: "gita.action", action })}
            >
              {action[0].toUpperCase() + action.slice(1)}
            </button>
          ))}
        </div>
        {gita.message && <p className="hint">{gita.message}</p>}
      </div>

      {confirming === "link" && (
        <Confirm
          title="Connect to the real Gita?"
          points={[
            "Only for operators who have finished the robot safety training.",
            "Clear the area around the robot and stay near its physical controls.",
            "It starts in Off, and nothing is sent until you choose a mode.",
          ]}
          action="Connect"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "gita.link", kind: "dds" });
            setConfirming(null);
          }}
        />
      )}
      {confirming === "wand" && (
        <Confirm
          title="Let the wand drive Gita?"
          points={[
            `It will move on its own, up to ${gita.maxSpeed.toFixed(2)} m/s, following the wand.`,
            "It stops if the wand or the mocap stream is lost.",
            "STOP ALL is software. Stay within reach of the robot's physical controls.",
          ]}
          action="Start"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "gita.mode", mode: "wand" });
            setConfirming(null);
          }}
        />
      )}
    </Panel>
  );
}
