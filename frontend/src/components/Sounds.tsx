import { useState, type DragEvent } from "react";
import { audio } from "../audio";
import { live, useLive } from "../live";
import type { Sample } from "../types";
import { Panel, Segmented, Slider, Status } from "./ui";

const ROLES = [
  { value: "hit", label: "Hit" },
  { value: "tone", label: "Tone" },
  { value: "texture", label: "Texture" },
];

function Section({ section, title, samples }: { section: "drones" | "gita"; title: string; samples: Sample[] }) {
  const [over, setOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const placeholders = samples.length > 0 && samples.every((sample) => sample.placeholder);

  const upload = async (files: FileList | File[]) => {
    setUploading(true);
    for (const file of Array.from(files)) {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch(`/api/sounds/${section}`, { method: "POST", body });
      if (!response.ok) {
        const reason = await response.json().catch(() => ({ detail: response.statusText }));
        live.setNotice(`${file.name}: ${reason.detail}`);
      }
    }
    setUploading(false);
  };

  const onDrop = (event: DragEvent) => {
    event.preventDefault();
    setOver(false);
    void upload(event.dataTransfer.files);
  };

  return (
    <Panel title={title} section={section} aside={`${samples.length} sounds`}>
      <div className="panel-body">
        {placeholders && (
          <div className="callout">
            These are synthesised placeholders. Add your recordings of {title} and they replace
            these.
          </div>
        )}
        <label
          className={`drop-zone ${over ? "over" : ""}`}
          onDragOver={(event) => {
            event.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={onDrop}
        >
          {uploading ? "Adding" : `Drop ${title} sounds here, or click to choose`}
          <input
            type="file"
            accept="audio/*,.wav,.flac,.ogg,.mp3,.aif,.aiff"
            multiple
            hidden
            onChange={(event) => event.target.files && upload(event.target.files)}
          />
        </label>
        <table className="table">
          <thead>
            <tr>
              <th>Sound</th>
              <th>Length</th>
              <th>Pitch</th>
              <th>Used as</th>
              <th aria-label="Listen" />
            </tr>
          </thead>
          <tbody>
            {samples.map((sample) => (
              <tr key={sample.id}>
                <td>
                  {sample.name} {sample.placeholder && <span className="tag">placeholder</span>}
                </td>
                <td className="mono">{sample.duration.toFixed(2)} s</td>
                <td className="mono">{sample.root_hz ? `${Math.round(sample.root_hz)} Hz` : "–"}</td>
                <td>
                  <select
                    aria-label={`Role of ${sample.name}`}
                    value={sample.role}
                    onChange={(event) =>
                      live.send({ type: "sounds.role", id: sample.id, role: event.target.value })
                    }
                  >
                    {ROLES.map((role) => (
                      <option key={role.value} value={role.value}>
                        {role.label}
                      </option>
                    ))}
                  </select>
                </td>
                <td>
                  <button className="button" onClick={() => audio.audition(sample)}>
                    Play
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

export function Sounds() {
  const { config } = useLive(4);
  if (!config) return null;
  const { settings, sounds } = config;
  const set = (values: object) => live.send({ type: "music.set", ...values });
  const drones = sounds.filter((sample) => sample.section === "drones");
  const gita = sounds.filter((sample) => sample.section === "gita");
  const missing = (["drones", "gita"] as const).filter(
    (section) => !sounds.some((sample) => sample.section === section && sample.role === "hit"),
  );

  return (
    <div className="page">
      <div className="page-grid">
        <Panel title="Composition" className="span-all">
          <div className="panel-body">
            <p className="hint">
              Hits play the rhythm, tones are retuned into melody and bass, and textures sit
              underneath as long held sounds. Each sound is sorted automatically and can be changed
              below.
            </p>
            <div className="row">
              <div className="field" style={{ width: 200 }}>
                <label htmlFor="scale">Scale</label>
                <select id="scale" value={settings.scale} onChange={(event) => set({ scale: event.target.value })}>
                  {config.scales.map((scale) => (
                    <option key={scale}>{scale}</option>
                  ))}
                </select>
              </div>
              <div className="field" style={{ width: 80 }}>
                <label htmlFor="root">Key</label>
                <select id="root" value={settings.root} onChange={(event) => set({ root: event.target.value })}>
                  {config.roots.map((root) => (
                    <option key={root}>{root}</option>
                  ))}
                </select>
              </div>
              <div className="field" style={{ width: 170 }}>
                <span className="label">Beats in a bar</span>
                <Segmented
                  label="Beats in a bar"
                  value={String(settings.meter)}
                  options={["2", "3", "4"].map((value) => ({ value, label: value }))}
                  onChange={(meter) => set({ meter: Number(meter) })}
                />
              </div>
              <div className="grow" style={{ minWidth: 260 }}>
                <Slider
                  label="Sensitivity"
                  value={settings.sensitivity}
                  min={0.3}
                  max={2.5}
                  step={0.05}
                  format={(value) => `${value.toFixed(2)}×`}
                  onChange={(sensitivity) => set({ sensitivity })}
                />
                <Slider
                  label="Volume"
                  value={settings.master}
                  min={0}
                  max={1}
                  step={0.01}
                  format={(value) => `${Math.round(value * 100)}%`}
                  onChange={(master) => set({ master })}
                />
              </div>
            </div>
            {missing.length > 0 && (
              <Status level="warning">
                No hit sounds for {missing.join(" or ")}, so its rhythm part will be silent.
              </Status>
            )}
          </div>
        </Panel>
        <Section section="drones" title="Drones" samples={drones} />
        <Section section="gita" title="Gita" samples={gita} />
      </div>
    </div>
  );
}
