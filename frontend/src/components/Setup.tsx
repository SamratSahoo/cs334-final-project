import { useEffect, useState } from "react";
import { live, useLive } from "../live";
import type { Config, Interface, NetInfo, Tick } from "../types";
import { Panel, Segmented, Status, type Level } from "./ui";

interface Check {
  level: Level;
  title: string;
  detail: string;
}

function checks(state: Tick, net: NetInfo | null): Check[] {
  const { mocap, wand, reachy, gita } = state;
  const live_ = mocap.source === "natnet";
  const list: Check[] = [];

  list.push(
    net
      ? {
          level: net.onMocapNetwork ? "good" : net.onGitaNetwork ? "warning" : "warning",
          title: `Wi-Fi: ${net.ssid ?? "not connected"}`,
          detail: net.onMocapNetwork
            ? "On the SRC address range, where mocap streams."
            : net.onGitaNetwork
              ? "On EE-IoT, which reaches Gita. Mocap needs a route to the SRC network too."
              : "Mocap streams on SRC, and Gita needs EE-IoT.",
        }
      : { level: "idle", title: "Wi-Fi", detail: "Checking this laptop's network." },
  );

  if (net?.activeMac) {
    list.push(
      net.privateMac
        ? {
            level: "warning",
            title: "Wi-Fi is using a private address",
            detail: `Using ${net.activeMac}, not the hardware address ${net.hardwareMac}. Static IPs are tied to one address, so set Private Wi-Fi Address to Off for SRC, and give staff that address.`,
          }
        : {
            level: "good",
            title: "Wi-Fi is using its hardware address",
            detail: `${net.activeMac}. This matches what a static IP is registered against.`,
          },
    );
  }

  list.push(
    !live_
      ? { level: "idle", title: "Motive", detail: "Using the simulated conductor." }
      : mocap.server
        ? {
            level: "good",
            title: `${mocap.server.name} ${mocap.server.version} answers`,
            detail: `NatNet ${mocap.server.natnet} at ${mocap.serverIp}.`,
          }
        : {
            level: mocap.error ? "bad" : "warning",
            title: "Motive has not answered",
            detail:
              mocap.error ?? `Nothing yet from ${mocap.serverIp}. Is Motive open with streaming on?`,
          },
  );

  if (live_) {
    list.push(
      mocap.receiving
        ? {
            level: "good",
            title: `Receiving ${Math.round(mocap.fps)} frames a second`,
            detail: `${mocap.dropped} dropped, ${mocap.jitterMs.toFixed(1)} ms network jitter.`,
          }
        : {
            level: "warning",
            title: "No frames arriving",
            detail: mocap.multicast
              ? "Multicast may be filtered on this network. Try Unicast here and in Motive."
              : "Check that Motive's transmission type is also Unicast.",
          },
    );
    list.push(
      wand.tracked
        ? {
            level: wand.visible === 2 ? "good" : "warning",
            title: "Wand found",
            detail: `${mocap.markers.length} markers in view. Wand length ${(mocap.wandLength ?? 0).toFixed(3)} m.`,
          }
        : {
            level: "warning",
            title: `Wand not found, ${mocap.markers.length} markers in view`,
            detail:
              "In Motive's streaming settings, turn on Labeled Markers and Unlabeled Markers. A two-marker wand cannot be a rigid body.",
          },
    );
  }

  list.push(
    reachy.connected
      ? {
          level: reachy.daemon.simulated ? "idle" : "good",
          title: reachy.daemon.simulated ? "Reachy: simulated" : "Reachy connected",
          detail: `Daemon on port ${reachy.daemon.port}.`,
        }
      : {
          level: "idle",
          title: "Reachy not connected",
          detail: "Plug in USB, then choose Use USB robot on the Perform page.",
        },
  );

  list.push(
    gita.link.kind === "sim"
      ? { level: "idle", title: "Gita: simulated", detail: "Switch to Real robot on the Perform page." }
      : {
          level: gita.link.ok ? "good" : "warning",
          title: gita.link.ok ? "Gita is listening" : "Gita is not listening",
          detail: gita.link.detail,
        },
  );
  return list;
}

function NetworkPanel({ net }: { net: NetInfo | null }) {
  const { wifi, scanningWifi, joining } = live;
  const wifiInterfaces = net?.interfaces.filter((i) => i.kind === "wifi") ?? [];
  const [device, setDevice] = useState("");
  const [ssid, setSsid] = useState("EE-IoT");
  const [password, setPassword] = useState("");

  const current = wifiInterfaces.find((i) => i.device === device) ?? wifiInterfaces[0];
  const activeDevice = device || current?.device || "en0";
  const singleRadio = wifiInterfaces.length < 2;

  return (
    <Panel
      title="Network"
      className="span-all"
      aside={
        <button className="button quiet" onClick={() => live.send({ type: "net.refresh" })}>
          Refresh
        </button>
      }
    >
      <div className="panel-body">
        <table className="table">
          <thead>
            <tr>
              <th>Interface</th>
              <th>Network</th>
              <th>Address</th>
              <th>Reaches</th>
            </tr>
          </thead>
          <tbody>
            {(net?.interfaces ?? []).map((item: Interface) => (
              <tr key={item.device}>
                <td>
                  {item.port} <span className="tag">{item.device}</span>
                </td>
                <td>{item.kind === "wifi" ? (item.ssid ?? "—") : item.ip ? "wired" : "—"}</td>
                <td className="mono">{item.ip ?? "—"}</td>
                <td>
                  {item.ip
                    ? reaches(item, net)
                    : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <div className="row" style={{ alignItems: "flex-end" }}>
          {wifiInterfaces.length > 1 && (
            <div className="field" style={{ width: 150 }}>
              <label htmlFor="net-device">Wi-Fi adapter</label>
              <select
                id="net-device"
                value={activeDevice}
                onChange={(event) => setDevice(event.target.value)}
              >
                {wifiInterfaces.map((i) => (
                  <option key={i.device} value={i.device}>
                    {i.port} ({i.device})
                  </option>
                ))}
              </select>
            </div>
          )}
          <div className="field grow">
            <label htmlFor="net-ssid">Network name</label>
            <input
              id="net-ssid"
              list="wifi-list"
              value={ssid}
              onChange={(event) => setSsid(event.target.value)}
              placeholder="Type a hidden name, or Scan"
            />
            <datalist id="wifi-list">
              {(wifi ?? []).map((name) => (
                <option key={name} value={name} />
              ))}
            </datalist>
          </div>
          <div className="field grow">
            <label htmlFor="net-pw">Password</label>
            <input
              id="net-pw"
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              placeholder="Leave empty for an open network"
            />
          </div>
          <button
            className="button"
            disabled={scanningWifi}
            onClick={() => {
              live.scanningWifi = true;
              live.send({ type: "net.scan", device: activeDevice });
            }}
          >
            {scanningWifi ? "Scanning" : "Scan"}
          </button>
          <button
            className="button"
            disabled={joining || !ssid}
            onClick={() => {
              live.joining = true;
              live.send({ type: "net.join", device: activeDevice, ssid, password });
            }}
          >
            {joining ? "Joining…" : "Join"}
          </button>
        </div>

        {singleRadio && (
          <div className="callout">
            This laptop has one Wi-Fi radio, so it is on one network at a time.
            Mocap streams over the SRC range and Gita is on EE-IoT — but EE-IoT reaches
            the Motive computers directly, so it can serve both. To be on two Wi-Fi
            networks at once, add a USB Wi-Fi adapter and it appears here as a second
            interface.
          </div>
        )}
        <p className="hint">
          Joining switches this laptop's Wi-Fi, so the dashboard's own link blinks
          until it settles. Hidden networks like EE-IoT will not show in a scan — type
          the name in.
        </p>
      </div>
    </Panel>
  );
}

function reaches(item: Interface, net: NetInfo | null): string {
  const parts: string[] = [];
  if (net?.onMocapNetwork && item.ip?.startsWith("172.24")) parts.push("mocap");
  if (item.ssid === "EE-IoT") parts.push("Gita");
  return parts.length ? parts.join(", ") : "network";
}

function Preflight({ state, net }: { state: Tick; net: NetInfo | null }) {
  return (
    <Panel
      title="Preflight"
      className="span-all"
      aside={
        <button className="button quiet" onClick={() => live.send({ type: "net.refresh" })}>
          Recheck network
        </button>
      }
    >
      <div className="panel-body checklist">
        {checks(state, net).map((check) => (
          <Status key={check.title} level={check.level}>
            <div className="check-title">{check.title}</div>
            <div className="check-detail">{check.detail}</div>
          </Status>
        ))}
      </div>
    </Panel>
  );
}

function MocapForm({ config, state }: { config: Config; state: Tick }) {
  const { settings, rooms } = config;
  const [room, setRoom] = useState(settings.motive_room);
  const [ip, setIp] = useState(settings.motive_ip);
  const [relayHost, setRelayHost] = useState(settings.relay_host);
  const { probe, probing } = live;
  const selected = rooms.find((item) => item.id === room);
  const multicast = state.mocap.multicast;
  // During a replay, show the room's own source; choosing one ends the replay.
  const source = state.mocap.source === "replay" ? settings.mocap_source : state.mocap.source;
  const connect = (next: "sim" | "natnet" | "relay", nextMulticast = multicast) =>
    live.send({
      type: "mocap.source",
      source: next,
      ip: next === "relay" ? relayHost : ip,
      multicast: nextMulticast,
    });

  return (
    <Panel title="Motion capture">
      <div className="panel-body">
        <Segmented
          label="Mocap source"
          value={source}
          options={[
            { value: "sim", label: "Simulated" },
            { value: "natnet", label: "Motive direct" },
            { value: "relay", label: "Relay" },
          ]}
          onChange={(next) => connect(next)}
        />

        {source === "relay" ? (
          <>
            <div className="callout">
              Use this when the laptop is on a different network than mocap (such as EE-IoT for
              the robots). Run <span className="mono">mocap_relay.py</span> on the Motive computer
              first — see the README — then enter that computer's address.
            </div>
            <div className="field">
              <label htmlFor="relay-host">Motive computer address</label>
              <input
                id="relay-host"
                type="text"
                value={relayHost}
                placeholder="e.g. 172.24.68.67"
                onChange={(event) => setRelayHost(event.target.value)}
              />
            </div>
            <div className="row">
              <button
                className="button"
                disabled={probing || !relayHost}
                onClick={() => {
                  live.probing = true;
                  live.send({ type: "mocap.probe", relay: true, ip: relayHost });
                }}
              >
                {probing ? "Testing" : "Test relay"}
              </button>
              <button className="button" disabled={!relayHost} onClick={() => connect("relay")}>
                Connect
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="field">
              <label htmlFor="room">Room</label>
              <select
                id="room"
                value={room}
                onChange={(event) => {
                  const next = rooms.find((item) => item.id === event.target.value);
                  setRoom(event.target.value);
                  if (next?.ip) setIp(next.ip);
                }}
              >
                {rooms.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                    {item.license ? ` (${item.license})` : ""}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="motive-ip">Motive address</label>
              <input id="motive-ip" type="text" value={ip} onChange={(event) => setIp(event.target.value)} />
            </div>
            <div className="row">
              <span className="label">Transmission</span>
              <div className="grow">
                <Segmented
                  label="Transmission type"
                  value={multicast ? "multicast" : "unicast"}
                  options={[
                    { value: "multicast", label: "Multicast" },
                    { value: "unicast", label: "Unicast" },
                  ]}
                  onChange={(value) => connect(source, value === "multicast")}
                />
              </div>
            </div>
            <div className="row">
              <button
                className="button"
                disabled={probing || !ip}
                onClick={() => {
                  live.probing = true;
                  live.send({ type: "mocap.probe", ip });
                }}
              >
                {probing ? "Testing" : "Test connection"}
              </button>
              <button className="button" disabled={!ip} onClick={() => connect("natnet")}>
                Connect
              </button>
            </div>
          </>
        )}

        {probe && (
          <Status level={probe.reachable ? "good" : "warning"}>
            {probe.reachable
              ? source === "relay"
                ? `Relay answered, forwarding NatNet ${probe.natnet}.`
                : `${probe.name} ${probe.version} answered, NatNet ${probe.natnet}.`
              : source === "relay"
                ? `No relay at ${probe.ip}. Is mocap_relay.py running on the Motive computer?`
                : `No answer from ${probe.ip}. Motive may be closed, or this network may not reach it.`}
          </Status>
        )}
        {source !== "relay" && selected?.license === "Tracker" && (
          <div className="callout">
            This room has a Motive Tracker license. Confirm with staff that it streams individual
            markers, or use a room with Motive Unlimited.
          </div>
        )}
      </div>
    </Panel>
  );
}

function WandForm({ config, state }: { config: Config; state: Tick }) {
  const { settings } = config;
  const [length, setLength] = useState(settings.wand_length?.toString() ?? "");
  const tracked = state.wand.tracked;
  return (
    <Panel title="Wand">
      <div className="panel-body">
        <p className="hint">
          Stand where you will conduct, hold the wand at rest pointing at the robots, then
          calibrate. That position becomes the centre of your conducting space.
        </p>
        <div className="row">
          <button className="button" disabled={!tracked} onClick={() => live.send({ type: "wand.calibrate" })}>
            Calibrate
          </button>
          <button className="button" disabled={!tracked} onClick={() => live.send({ type: "wand.swap" })}>
            Swap ends
          </button>
          <button
            className="button"
            disabled={!tracked}
            title="Touch the wand tip to Reachy's head, then press this"
            onClick={() => live.send({ type: "wand.placeReachy" })}
          >
            Place Reachy at tip
          </button>
        </div>
        <div className="field">
          <label htmlFor="wand-length">
            Marker spacing in metres. Leave empty to learn it automatically.
          </label>
          <input
            id="wand-length"
            type="number"
            step="0.001"
            min="0.05"
            max="1.5"
            value={length}
            onChange={(event) => setLength(event.target.value)}
            onBlur={() =>
              live.send({ type: "wand.length", length: length ? Number(length) : null })
            }
          />
        </div>
        <div className="row">
          <span className="label">Motive up axis</span>
          <div className="grow">
            <Segmented
              label="Up axis"
              value={settings.up_axis}
              options={[
                { value: "y", label: "Y up" },
                { value: "z", label: "Z up" },
              ]}
              onChange={(axis) => live.send({ type: "mocap.upAxis", axis })}
            />
          </div>
        </div>
        <p className="hint">
          Set automatically when the stream starts, from the robots lying on the floor (the Kitchen
          streams Z up, the Dance Studio Y up). Choosing one here keeps it until the stream restarts.
        </p>
      </div>
    </Panel>
  );
}

function GitaNetwork({ config, net }: { config: Config; net: NetInfo | null }) {
  const { settings } = config;
  const [domain, setDomain] = useState(String(settings.gita_domain));
  const [domains, setDomains] = useState(`${settings.gita_domain}, 1, 3`);
  const [peers, setPeers] = useState(settings.gita_peers);
  const [iface, setIface] = useState(settings.gita_interface);
  const [topic, setTopic] = useState(settings.gita_velocity_topic);
  const { scan, scanning } = live;

  const saveNetwork = () =>
    live.send({ type: "gita.set", domain: Number(domain) || 0, peers, interface: iface });

  const topics = (scan?.topics ?? []).filter(
    (item) => item.kind === "topic" && !["/rosout", "/parameter_events"].includes(item.name),
  );

  return (
    <Panel title="Gita network" className="span-all">
      <div className="panel-body">
        {net && !net.onGitaNetwork && (
          <div className="callout">
            This laptop is on {net.ssid ?? "no Wi-Fi"}, not EE-IoT, so a scan will not find the
            robot from here. Other Stanford networks are firewalled from it.
          </div>
        )}
        <div className="row" style={{ alignItems: "flex-start" }}>
          <div className="field grow">
            <label htmlFor="velocity-topic">Velocity topic, {"{id}"} is the robot number</label>
            <input
              id="velocity-topic"
              type="text"
              value={topic}
              onChange={(event) => setTopic(event.target.value)}
              onBlur={() => live.send({ type: "gita.set", velocityTopic: topic })}
            />
          </div>
          <div className="field" style={{ width: 90 }}>
            <label htmlFor="domain">DDS domain</label>
            <input
              id="domain"
              type="number"
              value={domain}
              onChange={(event) => setDomain(event.target.value)}
              onBlur={saveNetwork}
            />
          </div>
          <div className="field grow">
            <label htmlFor="peers">Robot addresses, if multicast is blocked</label>
            <input
              id="peers"
              type="text"
              value={peers}
              placeholder="Comma separated"
              onChange={(event) => setPeers(event.target.value)}
              onBlur={saveNetwork}
            />
          </div>
          <div className="field" style={{ width: 90 }}>
            <label htmlFor="iface">Network card</label>
            <input
              id="iface"
              type="text"
              value={iface}
              placeholder="Auto"
              onChange={(event) => setIface(event.target.value)}
              onBlur={saveNetwork}
            />
          </div>
        </div>
        <div className="row">
          <div className="field" style={{ width: 150 }}>
            <label htmlFor="scan-domains">Domains to scan</label>
            <input
              id="scan-domains"
              type="text"
              value={domains}
              onChange={(event) => setDomains(event.target.value)}
            />
          </div>
          <button
            className="button"
            style={{ alignSelf: "flex-end" }}
            disabled={scanning}
            onClick={() => {
              live.scanning = true;
              live.send({
                type: "gita.scan",
                domains: domains
                  .split(",")
                  .map((value) => Number(value.trim()))
                  .filter((value) => Number.isInteger(value) && value >= 0),
              });
            }}
          >
            {scanning ? "Scanning" : "Scan for ROS topics"}
          </button>
        </div>

        {scan?.error && <Status level="bad">{scan.error}</Status>}
        {scan && !scan.error && (
          <Status level={topics.length ? "good" : "warning"}>
            {topics.length
              ? `Found ${topics.length} topics on domain ${[...new Set(topics.map((item) => item.domain))].join(", ")}.`
              : `Nothing found on domain ${scan.domains.join(", ")}.`}
          </Status>
        )}
        {topics.length > 0 && (
          <table className="table">
            <thead>
              <tr>
                <th>Topic</th>
                <th>Type</th>
                <th>Domain</th>
                <th>Listeners</th>
                <th aria-label="Action" />
              </tr>
            </thead>
            <tbody>
              {topics.map((item) => (
                <tr key={`${item.domain}${item.name}${item.type}`}>
                  <td className="mono">{item.name}</td>
                  <td className="mono">{item.type}</td>
                  <td className="mono">{item.domain}</td>
                  <td className="mono">{item.subscribers}</td>
                  <td>
                    {item.type === "geometry_msgs/msg/Twist" && item.subscribers > 0 && (
                      <button
                        className="button"
                        onClick={() => {
                          setTopic(item.name);
                          setDomain(String(item.domain));
                          live.send({
                            type: "gita.set",
                            velocityTopic: item.name,
                            domain: item.domain,
                            verified: true,
                          });
                        }}
                      >
                        Drive with this
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </Panel>
  );
}

export function Setup() {
  const { state, config, net } = useLive(4);
  useEffect(() => {
    live.send({ type: "net.refresh" });
  }, []);
  if (!state || !config) return null;
  return (
    <div className="page">
      <div className="page-grid">
        <Preflight state={state} net={net} />
        <NetworkPanel net={net} />
        <MocapForm config={config} state={state} />
        <WandForm config={config} state={state} />
        <GitaNetwork config={config} net={net} />
      </div>
    </div>
  );
}
