// Mirrors the backend's snapshot() and config() messages.

export type Mode = "off" | "teleop" | "wand";
export type Vec3 = [number, number, number];

export interface Tick {
  t: number;
  estop: boolean;
  flourish: boolean;
  mocap: {
    source: "sim" | "natnet" | "relay";
    fps: number;
    markers: Vec3[];
    frame: number;
    dropped: number;
    jitterMs: number;
    rigidBodies: number;
    wandLength: number | null;
    serverIp: string;
    multicast: boolean;
    server: { name: string; version: string; natnet: string } | null;
    error: string | null;
    receiving: boolean;
  };
  wand: {
    tracked: boolean;
    visible: number;
    tip: Vec3;
    butt: Vec3;
    speed: number;
    lateral: number;
    height: number;
    reach: number;
    azimuth: number;
    elevation: number;
    gestureSize: number;
    energy: number;
    intensity: number;
    smoothness: number;
    bpm: number | null;
    confidence: number;
  };
  music: {
    playing: boolean;
    bpm: number;
    dynamics: number;
    density: number;
    balance: number;
    register: number;
    articulation: number;
    step: number;
    stepsPerBar: number;
  };
  gita: {
    mode: Mode;
    style: "dance" | "steer";
    linear: number;
    angular: number;
    stale: boolean;
    stopped: boolean;
    maxSpeed: number;
    message: string;
    linkError: string | null;
    link: {
      kind: "sim" | "dds";
      ok: boolean;
      detail: string;
      actions: string[];
      x?: number;
      z?: number;
      heading?: number;
      posture?: string;
      paired?: boolean;
      listeners?: number;
      topic?: string;
      verified?: boolean;
    };
  };
  reachy: {
    mode: Mode;
    connected: boolean;
    daemon: {
      found: boolean;
      port: number | null;
      state: string | null;
      simulated: boolean;
      ours: boolean;
      error: string | null;
    };
    motors: string | null;
    yaw: number | null;
    pitch: number | null;
    roll: number | null;
    bodyYaw: number | null;
    antennas: [number, number] | null;
    teleop: ReachyPose;
    busy: boolean;
    error: string | null;
    message: string;
    moves: Record<string, string[]>;
  };
}

export interface ReachyPose {
  yaw: number;
  pitch: number;
  roll: number;
  lift: number;
  body_yaw: number;
  antenna_right: number;
  antenna_left: number;
}

export interface Note {
  s: string;
  sec: "reachy" | "gita";
  v: string;
  at: number;
  g: number;
  r: number;
  p: number;
  l: number;
}

export interface BeatEvent {
  t: number;
  depth: number;
  n: number;
}

export interface Sample {
  id: string;
  section: "reachy" | "gita";
  name: string;
  duration: number;
  role: "hit" | "tone" | "texture";
  root_hz: number | null;
  gain: number;
  placeholder: boolean;
}

export interface Config {
  settings: {
    mocap_source: "sim" | "natnet" | "relay";
    relay_host: string;
    motive_room: string;
    motive_ip: string;
    multicast: boolean;
    up_axis: "y" | "z";
    wand_length: number | null;
    origin: Vec3;
    forward: Vec3;
    reachy_position: Vec3;
    gita_robot: number;
    gita_domain: number;
    gita_interface: string;
    gita_peers: string;
    gita_velocity_topic: string;
    gita_verified: boolean;
    gita_max_speed: number;
    gita_wand_style: string;
    gita_spin_rotations: number;
    meter: number;
    scale: string;
    root: string;
    sensitivity: number;
    master: number;
  };
  rooms: { id: string; name: string; ip: string; license: string }[];
  robots: { id: number; name: string }[];
  sounds: Sample[];
  scales: string[];
  roots: string[];
  datasets: string[];
}

export interface Interface {
  device: string;
  port: string;
  kind: "wifi" | "ethernet";
  ip: string | null;
  ssid: string | null;
}

export interface NetInfo {
  device: string | null;
  ssid: string | null;
  activeMac: string | null;
  hardwareMac: string | null;
  privateMac: boolean;
  interfaces: Interface[];
  onMocapNetwork: boolean;
  onGitaNetwork: boolean;
  motiveRoutable: boolean;
}

export interface ProbeResult {
  ip: string;
  reachable: boolean;
  name?: string;
  version?: string;
  natnet?: string;
}

export interface ScanTopic {
  domain: number;
  name: string;
  kind: string;
  type: string;
  publishers: number;
  subscribers: number;
}
