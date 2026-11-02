import { useState } from "react";
import { live, useLive } from "../live";
import type { ReachyPose } from "../types";
import { degrees, Panel, Segmented, Slider, Status } from "./ui";

const toRadians = (value: number) => (value * Math.PI) / 180;
const toDegrees = (value: number) => (value * 180) / Math.PI;
const showDegrees = (value: number) => `${Math.round(value)}°`;

const JOINTS: { key: keyof ReachyPose; label: string; range: number }[] = [
  { key: "yaw", label: "Head turn", range: 60 },
  { key: "pitch", label: "Head tilt", range: 30 },
  { key: "roll", label: "Head roll", range: 25 },
  { key: "body_yaw", label: "Body turn", range: 70 },
  { key: "antenna_left", label: "Left antenna", range: 80 },
  { key: "antenna_right", label: "Right antenna", range: 80 },
];

export function ReachyPanel() {
  const { state, config } = useLive(10);
  const [dataset, setDataset] = useState("emotions");
  const [move, setMove] = useState("");
  if (!state || !config) return <Panel title="Reachy" section="reachy">{null}</Panel>;

  const { reachy } = state;
  const { daemon } = reachy;
  const ready = reachy.connected;
  const moves = reachy.moves[dataset] ?? [];
  const send = (type: string, extra: object = {}) => live.send({ type, ...extra });

  let connection = "No daemon running";
  if (daemon.found) {
    const kind = daemon.simulated ? "Simulated robot" : "Robot";
    connection = ready ? `${kind} connected, port ${daemon.port}` : `Connecting on port ${daemon.port}`;
  }

  return (
    <Panel
      title="Reachy"
      section="reachy"
      aside={reachy.motors ? `Motors ${reachy.motors}` : undefined}
    >
      <div className="panel-body">
        <Status level={ready ? (daemon.simulated ? "idle" : "good") : daemon.found ? "warning" : "idle"}>
          {connection}
        </Status>
        {reachy.error && <Status level="bad">{reachy.error}</Status>}
        {daemon.error && <Status level="bad">{daemon.error}</Status>}
        {reachy.message && <p className="hint">{reachy.message}</p>}

        {!daemon.found ? (
          <div className="row">
            <button className="button" onClick={() => send("reachy.daemon", { simulate: true })}>
              Use simulator
            </button>
            <button className="button" onClick={() => send("reachy.daemon", { simulate: false })}>
              Use USB robot
            </button>
          </div>
        ) : (
          <div className="row">
            <button className="button" disabled={!ready || reachy.busy} onClick={() => send("reachy.wake")}>
              Wake
            </button>
            <button className="button" disabled={!ready || reachy.busy} onClick={() => send("reachy.sleep")}>
              Sleep
            </button>
            {daemon.ours && (
              <button
                className="button quiet"
                onClick={() => send("reachy.daemon", { action: "stop" })}
              >
                Disconnect
              </button>
            )}
          </div>
        )}

        <Segmented
          label="Reachy control"
          value={reachy.mode}
          options={[
            { value: "off", label: "Off" },
            { value: "teleop", label: "Teleop", disabled: !ready || state.estop },
            { value: "wand", label: "Wand", disabled: !ready || state.estop },
          ]}
          onChange={(mode) => send("reachy.mode", { mode })}
        />

        {reachy.mode === "wand" && (
          <p className="hint">
            Follows the wand tip with its gaze, nods on the beat, and flicks its antennas on its
            notes. Heading now: {degrees(reachy.yaw)}, tilt {degrees(reachy.pitch)}.
          </p>
        )}

        {reachy.mode === "teleop" && (
          <>
            {JOINTS.map((joint) => (
              <Slider
                key={joint.key}
                label={joint.label}
                value={toDegrees(reachy.teleop[joint.key])}
                min={-joint.range}
                max={joint.range}
                step={1}
                format={showDegrees}
                onChange={(value) => send("reachy.pose", { [joint.key]: toRadians(value) })}
              />
            ))}
            <div className="row">
              <button className="button" onClick={() => send("reachy.center")}>
                Centre
              </button>
            </div>
          </>
        )}

        {ready && (
          <div className="row">
            <select
              aria-label="Move library"
              className="grow"
              style={{ flex: "0 0 96px" }}
              value={dataset}
              onChange={(event) => {
                setDataset(event.target.value);
                setMove("");
              }}
            >
              {config.datasets.map((name) => (
                <option key={name} value={name}>
                  {name[0].toUpperCase() + name.slice(1)}
                </option>
              ))}
            </select>
            {moves.length ? (
              <>
                <select
                  aria-label="Move"
                  className="grow"
                  value={move}
                  onChange={(event) => setMove(event.target.value)}
                >
                  <option value="">Choose a move</option>
                  {moves.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
                <button
                  className="button"
                  disabled={!move || reachy.busy}
                  onClick={() => send("reachy.play", { dataset, move })}
                >
                  Play
                </button>
              </>
            ) : (
              <button
                className="button"
                disabled={reachy.busy}
                onClick={() => send("reachy.loadMoves", { dataset })}
              >
                {reachy.busy ? "Loading" : "Load moves"}
              </button>
            )}
          </div>
        )}
      </div>
    </Panel>
  );
}
