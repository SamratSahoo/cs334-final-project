import { useEffect, useRef, useState } from "react";
import { live, useLive } from "../live";
import type { Drone, Drones, DroneMode } from "../types";
import { Joystick } from "./GitaPanel";
import { Confirm, Panel, Segmented, Slider, Status, type Level } from "./ui";

const SEND_MS = 50; // Faster than the backend's 300 ms command timeout.

// Gita drives on WASD and the arrows, so the drones take the other hand's keys
// and both can be teleoperated at once without either moving the other.
// [roll, pitch, yaw, throttle]
const KEYS: Record<string, [number, number, number, number]> = {
  KeyI: [0, 1, 0, 0],
  KeyK: [0, -1, 0, 0],
  KeyJ: [-1, 0, 0, 0],
  KeyL: [1, 0, 0, 0],
  KeyU: [0, 0, 1, 0],
  KeyO: [0, 0, -1, 0],
  KeyR: [0, 0, 0, 1],
  KeyF: [0, 0, 0, -1],
};

// The LED colour each drone and its controller are lit with on connect.
export const DRONE_COLORS: Record<Drone["color"], string> = {
  Red: "#e5484d",
  Blue: "#3a8fd9",
  Orange: "#f08c2a",
};

const FLYING = new Set(["takeoff", "flight", "flip", "reverse"]);

const STATE_TEXT: Record<string, string> = {
  connecting: "Connecting",
  unpaired: "No drone",
  error: "Error",
  none_: "No drone",
  ready: "Landed",
  start: "Starting",
  takeoff: "Taking off",
  flight: "Flying",
  landing: "Landing",
  flip: "Flipping",
  reverse: "Upside down",
  stop: "Stopped",
  accident: "Crashed",
};

function stateLevel(drone: Drone): Level {
  if (!drone.ok || drone.state === "accident") return "bad";
  if (drone.state === "connecting" || drone.state === "unpaired") return "warning";
  if (drone.kind === "sim") return "idle";
  if (drone.battery !== null && drone.battery < 20) return "warning";
  return "good";
}

// Deadman control, two sticks in the usual RC layout: left for climb and turn,
// right for moving. Motion lasts only while a stick or key is held.
function useDroneTeleop(enabled: boolean, target: number | null) {
  const left = useRef<[number, number]>([0, 0]); // [climb, turn left]
  const right = useRef<[number, number]>([0, 0]); // [forward, left]
  const held = useRef(new Set<string>());
  const targetRef = useRef(target);
  targetRef.current = target;

  useEffect(() => {
    if (!enabled) return;
    const typing = (element: EventTarget | null) =>
      (element as HTMLElement | null)?.matches?.("input:not([type=range]), select, textarea");

    const onDown = (event: KeyboardEvent) => {
      if (event.code in KEYS && !typing(event.target)) {
        event.preventDefault();
        held.current.add(event.code);
      }
    };
    const onUp = (event: KeyboardEvent) => held.current.delete(event.code);
    const release = () => {
      held.current.clear();
      left.current = [0, 0];
      right.current = [0, 0];
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", release);
    document.addEventListener("visibilitychange", release);

    const timer = setInterval(() => {
      let roll = -right.current[1];
      let pitch = right.current[0];
      let yaw = left.current[1];
      let throttle = left.current[0];
      for (const code of held.current) {
        roll += KEYS[code][0];
        pitch += KEYS[code][1];
        yaw += KEYS[code][2];
        throttle += KEYS[code][3];
      }
      const clamp = (value: number) => Math.max(-1, Math.min(1, value));
      [roll, pitch, yaw, throttle] = [roll, pitch, yaw, throttle].map(clamp);
      if (roll || pitch || yaw || throttle) {
        live.send({ type: "drones.teleop", roll, pitch, yaw, throttle, index: targetRef.current });
      }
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

  return { left, right };
}

function DroneRow({ drone, stopped }: { drone: Drone; stopped: boolean }) {
  const flying = FLYING.has(drone.state);
  const level = stateLevel(drone);
  const silent = drone.kind === "usb" && drone.replying === false && drone.state !== "unpaired";
  const facts = [
    silent ? `No reply · last seen ${STATE_TEXT[drone.state] ?? drone.state}` : STATE_TEXT[drone.state] ?? drone.state,
    drone.battery !== null ? `${drone.battery}%` : null,
    flying && drone.height !== null ? `${drone.height.toFixed(2)} m` : null,
    drone.twirling ? "twirling" : null,
  ].filter(Boolean);
  const formation = drone.formation && flying ? drone.formation.status : null;
  const unmatched = drone.kind === "usb" && flying && !drone.bound;

  return (
    <div className="drone-row">
      <span
        className="drone-led"
        style={{ background: DRONE_COLORS[drone.color] }}
        aria-hidden="true"
      />
      <div className="drone-info">
        <div className="drone-name">{drone.color}</div>
        <Status level={level}>{drone.ok ? facts.join(" · ") : drone.detail}</Status>
        {formation && <div className="drone-formation">{formation}</div>}
        {unmatched && (
          <div className="drone-formation warn">Not matched to the mocap, so it only hovers in Perform</div>
        )}
      </div>
      <div className="drone-actions">
        {drone.kind === "usb" && (
          <button
            className="button quiet"
            title="Beep this drone, to tell which is which"
            onClick={() => live.send({ type: "drones.identify", index: drone.index })}
          >
            Beep
          </button>
        )}
        {flying || drone.state === "landing" ? (
          <button
            className="button"
            disabled={drone.state === "landing"}
            onClick={() => live.send({ type: "drones.land", index: drone.index })}
          >
            Land
          </button>
        ) : (
          <button
            className="button"
            disabled={stopped || !drone.ok || drone.state !== "ready"}
            onClick={() => live.send({ type: "drones.takeoff", index: drone.index })}
          >
            Take off
          </button>
        )}
      </div>
    </div>
  );
}

// The band the wand's up-and-down range maps onto, and where it is now.
function HeightBand({ drones }: { drones: Drones }) {
  const [low, high] = drones.heightRange;
  const [bottom, top] = drones.heightLimits;
  const send = (l: number, h: number) => live.send({ type: "drones.heightRange", low: l, high: h });
  return (
    <div className="height-band">
      <Slider
        label="Lowest"
        value={low}
        min={bottom}
        max={top - 0.1}
        step={0.05}
        format={(v) => `${v.toFixed(2)} m`}
        onChange={(v) => send(v, Math.max(high, v + 0.1))}
      />
      <Slider
        label="Highest"
        value={high}
        min={bottom + 0.1}
        max={top}
        step={0.05}
        format={(v) => `${v.toFixed(2)} m`}
        onChange={(v) => send(Math.min(low, v - 0.1), v)}
      />
      <p className="hint">
        {drones.wandLevel === null
          ? "Wand not in view."
          : `Wand at ${Math.round(drones.wandLevel * 100)}% of its recent range: flying to ${drones.rideHeight.toFixed(2)} m.`}
      </p>
    </div>
  );
}

// Follow mode: the same switch as a stab of the wand.
function RideOnGita({ drones }: { drones: Drones }) {
  const legs = Object.entries(drones.legs);
  const words = { rise: "climbing", ride: "riding", leave: "going home" } as const;
  return (
    <div className="row">
      <button
        className="button"
        title="Or stab the wand along its length, fast"
        onClick={() => live.send({ type: "follow.set", on: !drones.following })}
      >
        {drones.following ? "Back to their spots" : "Ride on Gita"}
      </button>
      <span className="hint grow">
        {drones.following
          ? "The arrow keys drive Gita; the drones ride on top."
          : "A fierce stab of the wand switches this on and off."}
        {legs.length > 0 && " " + legs.map(([name, leg]) => `${name} ${words[leg]}`).join(", ") + "."}
      </span>
    </div>
  );
}

// Sorting the marker cloud: needed before real drones can fly in Perform.
function SceneBox() {
  const { state } = useLive(4);
  if (!state) return null;
  const { scene, drones } = state;
  const real = drones.kind === "usb";
  const level = !scene.captured ? (real ? "warning" : "idle") : scene.message.includes("—") ? "warning" : "good";
  return (
    <div className="scene-box">
      <div className="row">
        <span className="label grow">Mocap scene</span>
        <button
          className="button"
          title="With the drones on the floor and Gita in place, wave the wand and press this"
          onClick={() => live.send({ type: "scene.capture" })}
        >
          Find robots
        </button>
      </div>
      <Status level={level}>
        {scene.captured
          ? scene.message
          : real
            ? "Not done yet. Drones on the floor, Gita in place, wave the wand, then press Find robots."
            : "Not needed for simulated drones."}
      </Status>
      {scene.captured && (
        <p className="hint">
          Tracking {scene.drones.filter((d) => d.tracked).length}/{scene.drones.length} drones
          {scene.gita ? `, Gita ${scene.gita.tracked ? "tracked" : "lost"}` : ""}. Real drones take off
          one at a time, so each is matched to the markers that rise.
        </p>
      )}
    </div>
  );
}

export function DronePanel() {
  const { state, config } = useLive(10);
  const [confirming, setConfirming] = useState<null | "link" | "wand" | "takeoff">(null);
  const [target, setTarget] = useState<number | null>(null);
  const teleopActive = state?.drones.mode === "teleop";
  const sticks = useDroneTeleop(teleopActive, target);

  if (!state || !config) return <Panel title="Drones">{null}</Panel>;

  const { drones, estop } = state;
  const real = drones.kind === "usb";
  const stopped = drones.stopped || estop;
  const anyFlying = drones.drones.some((d) => FLYING.has(d.state));
  const anyReady = drones.drones.some((d) => d.ok && d.state === "ready");

  const chooseMode = (mode: DroneMode) => {
    if (mode === "wand" && real) setConfirming("wand");
    else live.send({ type: "drones.mode", mode });
  };

  return (
    <Panel
      title="Drones"
      aside={
        real ? (
          `${drones.drones.length} connected`
        ) : (
          <select
            aria-label="How many simulated drones"
            value={drones.count}
            onChange={(event) => live.send({ type: "drones.count", count: Number(event.target.value) })}
          >
            {Array.from({ length: config.maxDrones }, (_, i) => i + 1).map((n) => (
              <option key={n} value={n}>
                {n} {n === 1 ? "drone" : "drones"}
              </option>
            ))}
          </select>
        )
      }
    >
      <div className="panel-body">
        <Segmented
          label="Drone link"
          value={drones.kind}
          options={[
            { value: "sim", label: "Simulator" },
            { value: "usb", label: "Real drones" },
          ]}
          onChange={(kind) => {
            if (kind === "usb") setConfirming("link");
            else live.send({ type: "drones.link", kind });
          }}
        />
        {drones.linkError && <Status level="bad">{drones.linkError}</Status>}

        <div className="drone-list">
          {drones.drones.map((drone) => (
            <DroneRow key={drone.index} drone={drone} stopped={stopped} />
          ))}
        </div>

        <div className="row">
          <button
            className="button"
            disabled={stopped || !anyReady}
            onClick={() => (real ? setConfirming("takeoff") : live.send({ type: "drones.takeoff" }))}
          >
            Take off all
          </button>
          <button
            className="button"
            disabled={!anyFlying}
            onClick={() => live.send({ type: "drones.land" })}
          >
            Land all
          </button>
          <button
            className="button danger grow"
            title="Cuts the motors at once. The drones fall."
            onClick={() => live.send({ type: "drones.kill" })}
          >
            Kill motors
          </button>
        </div>

        <Segmented
          label="Drone control"
          value={drones.mode}
          options={[
            { value: "off", label: "Off" },
            { value: "teleop", label: "Teleop", disabled: stopped },
            { value: "wand", label: "Wand", disabled: stopped },
            { value: "spells", label: "Spells", disabled: stopped },
          ]}
          onChange={chooseMode}
        />
        {drones.mode === "spells" && (
          <p className="hint">
            The Spells page flies {drones.spells.drone ?? "a drone"}: Leviosa takes it off, each spell flies its motion, and
            it lands when the game ends.
            {drones.spells.doing ? ` Now: ${drones.spells.doing}.` : ""}
          </p>
        )}

        {drones.mode === "wand" && (
          <>
            <Segmented
              label="Drone wand style"
              value={drones.style}
              options={[
                { value: "dance", label: "Dance" },
                { value: "follow", label: "Follow" },
                { value: "formation", label: "Perform" },
              ]}
              onChange={(style) => live.send({ type: "drones.style", style })}
            />
            <p className="hint">
              {drones.style === "dance"
                ? drones.choreography === "height"
                  ? "They hold their spots, and your wand's up-and-down range sets their height: the bottom of your wave flies them at Lowest, the top at Highest. (A drone the mocap cannot see follows the wand's rise and fall instead.)"
                  : `Flown without the mocap. Your tempo picks the dance: slow, big circles; medium, a figure-eight; fast, quick circles. Now: ${drones.dance}.`
                : drones.style === "follow"
                  ? "The formation follows the wand: up and down to climb, side to side to slide, out and in to fly forward and back."
                  : drones.choreography === "height"
                    ? "They hold their spots, and your wand's up-and-down range sets their height: the bottom of your wave flies them at Lowest, the top at Highest."
                    : `Mocap-guided, at your wand tip's height. Your tempo picks the dance: slow circles (carousel), medium crosses over in a figure-eight (weave), fast spirals (helix). Now: ${drones.pattern}.`}
            </p>
            {drones.style !== "follow" && (
              <Segmented
                label="What the wand does to the drones"
                value={drones.choreography}
                options={[
                  { value: "height", label: "Height" },
                  { value: "dances", label: "Dances" },
                ]}
                onChange={(name) => live.send({ type: "drones.choreography", name })}
              />
            )}
          </>
        )}

        {drones.mode === "teleop" && (
          <>
            <Segmented
              label="Which drones to fly"
              value={target === null ? "all" : String(target)}
              options={[
                { value: "all", label: "All" },
                ...drones.drones.map((d) => ({ value: String(d.index), label: d.color })),
              ]}
              onChange={(value) => setTarget(value === "all" ? null : Number(value))}
            />
            <div className="drone-sticks">
              <div className="drone-stick">
                <Joystick
                  enabled={teleopActive}
                  stick={sticks.left}
                  label="Climb and turn stick. Hold to move, release to hover."
                />
                <span className="label">Climb · turn</span>
              </div>
              <div className="drone-stick">
                <Joystick
                  enabled={teleopActive}
                  stick={sticks.right}
                  label="Move stick. Hold to move, release to hover."
                />
                <span className="label">Move</span>
              </div>
            </div>
            <p className="hint">
              Or hold <kbd>I</kbd> <kbd>J</kbd> <kbd>K</kbd> <kbd>L</kbd> to move, <kbd>U</kbd>{" "}
              <kbd>O</kbd> to turn, <kbd>R</kbd> <kbd>F</kbd> to climb. Let go and they hover.
            </p>
          </>
        )}

        <label className="row check">
          <input
            type="checkbox"
            checked={drones.autoFly}
            onChange={(event) => live.send({ type: "drones.autoFly", on: event.target.checked })}
          />
          <span className="grow">
            Take off when I start conducting
            <span className="hint"> (in Wand; they land after 8 s without it)</span>
          </span>
        </label>

        <SceneBox />

        {drones.style !== "follow" && <HeightBand drones={drones} />}

        <RideOnGita drones={drones} />

        <Slider
          label="Power limit"
          value={drones.power}
          min={0.1}
          max={drones.maxPower}
          step={0.05}
          format={(value) => `${Math.round(value * 100)}%`}
          onChange={(power) => live.send({ type: "drones.power", power })}
        />
        {drones.power > 0.6 && (
          <Status level="warning">
            Above 60% the drones move fast. Keep people well clear and stay ready with STOP ALL.
          </Status>
        )}
        {drones.message && <p className="hint">{drones.message}</p>}
      </div>

      {confirming === "link" && (
        <Confirm
          title="Connect to the real drones?"
          points={[
            "Plug in each controller with its red USB cable (up to 3), and turn the drones on.",
            "Each drone and its controller light up in the colour shown here.",
            "They stay on the ground until you press Take off.",
          ]}
          action="Connect"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "drones.link", kind: "usb" });
            setConfirming(null);
          }}
        />
      )}
      {confirming === "takeoff" && (
        <Confirm
          title="Take off every drone?"
          points={[
            "Clear the space above and around each drone, and keep people out from under them.",
            "Set them out in a row facing away from the conductor, at least 1 m apart.",
            "STOP ALL lands them. Kill motors drops them. Both are software, so stay ready.",
          ]}
          action="Take off"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "drones.takeoff" });
            setConfirming(null);
          }}
        />
      )}
      {confirming === "wand" && (
        <Confirm
          title="Let the wand fly the drones?"
          points={[
            drones.autoFly
              ? "Every landed drone takes off when you start conducting, and lands after 8 s without it."
              : "Only drones already in the air will follow the wand.",
            `They will move on their own, at up to ${Math.round(drones.power * 100)}% power.`,
            "They hover in place if the wand or the mocap stream is lost.",
            "STOP ALL lands them. Stay ready to step in.",
          ]}
          action="Start"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "drones.mode", mode: "wand" });
            setConfirming(null);
          }}
        />
      )}
    </Panel>
  );
}
