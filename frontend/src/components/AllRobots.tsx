import { useState } from "react";
import { live, useLive } from "../live";
import type { Mode } from "../types";
import { Confirm, Panel, Segmented } from "./ui";

// One switch for every robot in the performance: Gita and the drones. Each
// panel below still has its own controls for working on one robot at a time.
export function AllRobots() {
  const { state } = useLive(8);
  const [confirming, setConfirming] = useState<null | "real" | "wand">(null);
  if (!state) return null;

  const { gita, drones, estop } = state;
  const gitaReal = gita.link.kind === "dds";
  const dronesReal = drones.kind === "usb";
  const link = gitaReal && dronesReal ? "real" : !gitaReal && !dronesReal ? "sim" : "mixed";
  const mode = gita.mode === drones.mode ? gita.mode : "mixed";
  const anyReal = gitaReal || dronesReal;

  return (
    <Panel title="All robots" aside="Gita and the drones together">
      <div className="panel-body">
        <Segmented
          label="Every robot's link"
          value={link}
          options={[
            { value: "sim", label: "Simulators" },
            { value: "real", label: "Real robots" },
          ]}
          onChange={(value) =>
            value === "real" ? setConfirming("real") : live.send({ type: "all.link", real: false })
          }
        />
        <Segmented
          label="Every robot's control"
          value={mode}
          options={[
            { value: "off", label: "Off" },
            { value: "teleop", label: "Teleop", disabled: estop },
            { value: "wand", label: "Wand", disabled: estop },
          ]}
          onChange={(value: Mode | "mixed") => {
            if (value === "wand" && anyReal) setConfirming("wand");
            else live.send({ type: "all.mode", mode: value });
          }}
        />
        {(link === "mixed" || mode === "mixed") && (
          <p className="hint">The robots are set differently; choose above to bring them in line.</p>
        )}
      </div>

      {confirming === "real" && (
        <Confirm
          title="Connect every robot for real?"
          points={[
            "Gita over EE-IoT, and each drone through its USB controller.",
            "Only for operators trained on these robots. Clear the area and stay near their controls.",
            "Everything starts in Off, and nothing moves until you choose a mode.",
          ]}
          action="Connect all"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "all.link", real: true });
            setConfirming(null);
          }}
        />
      )}
      {confirming === "wand" && (
        <Confirm
          title="Let the wand drive every robot?"
          points={[
            `Gita moves on its own at up to ${gita.maxSpeed.toFixed(2)} m/s.`,
            drones.autoFly
              ? "Landed drones take off as soon as you start conducting, and land after 8 s without it."
              : "Drones already in the air follow their wand style.",
            "They stop or hover if the wand or the mocap stream is lost.",
            "STOP ALL is software. Stay within reach of the robots' physical controls.",
          ]}
          action="Start all"
          onCancel={() => setConfirming(null)}
          onConfirm={() => {
            live.send({ type: "all.mode", mode: "wand" });
            setConfirming(null);
          }}
        />
      )}
    </Panel>
  );
}
