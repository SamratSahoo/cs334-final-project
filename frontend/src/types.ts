// Mirrors the backend's snapshot() and config() messages.

export type Mode = "off" | "teleop" | "wand";
// The drones also fly the Spells page's game.
export type DroneMode = Mode | "spells";
export type Vec3 = [number, number, number];

// A rigid body from Motive, in the room frame (Y up, metres).
export interface RigidBodyPose {
  id: number; // Motive's Streaming ID.
  t: number; // When it was captured, on the tick's "t" clock (seconds).
  p: Vec3;
  q: [number, number, number, number]; // Orientation, x y z w.
  tracked: boolean;
  // The shape its markers make, from the most seen at once: whether they lie
  // in a line (a wand), or null when not known (fewer than three seen, or
  // Motive not streaming labeled markers).
  line?: boolean | null;
  markers?: number;
  length?: number | null; // Metres along that line.
}

export interface Tick {
  t: number;
  estop: boolean;
  flourish: boolean;
  circling: boolean; // The wand is tracing circles: backflips, and the music dresses up.
  followGita: boolean; // Switched by a stab: the wand steers Gita, and the drones ride on it.
  // Reachy's voice (the Spells page's tutorial): speaking now, through Reachy or the laptop, how long left.
  // Pending: asked to speak and about to (its speech being made, or Reachy's daemon awaited). The music
  // holds while it is pending or speaking.
  speech: { speaking: boolean; pending?: boolean; via: "reachy" | "laptop" | ""; left: number; what: string; error: string };
  mocap: {
    source: "sim" | "natnet" | "relay" | "replay";
    fps: number;
    markers: Vec3[];
    frame: number;
    dropped: number;
    jitterMs: number;
    rigidBodies: number;
    bodies: RigidBodyPose[]; // Rigid bodies seen in the last 2 s (the Spells page's wands).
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
    tempo: number; // The piece's own tempo, which follows the conductor then drifts home.
    layer: number; // 0 the base alone .. 4 everything.
    section: string; // A or B.
  };
  gita: {
    mode: Mode;
    style: "dance" | "steer" | "point";
    keyed: boolean; // Follow mode: driven by the arrow keys while the drones ride on it.
    goal: [number, number] | null; // The spot on the floor (x, z) it is driving to, pointed at with the wand.
    linear: number;
    angular: number;
    stale: boolean;
    stopped: boolean;
    maxSpeed: number;
    turning?: boolean; // Turning in place (the Spells page, the hoop riding on it).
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
  drones: Drones;
  scene: Scene;
  recording: {
    on: boolean;
    file: string | null;
    events: number;
    dropped: number;
    since: number | null; // On the same clock as t.
  } | null;
  replay: ReplayStatus | null;
}

export interface ReplayStatus {
  file: string;
  name: string;
  loading: boolean; // Still reading; playback has already started.
  error: string | null;
  playing: boolean;
  speed: number;
  position: number; // Seconds into the recording.
  duration: number; // As far as has been read.
  frames: number;
  calibrated: boolean;
}

export interface SavedSession {
  file: string;
  name: string; // Given by the user; empty for none.
  bytes: number;
  modified: number; // Unix seconds.
}

export interface SceneTrack {
  name: string;
  pos: Vec3;
  yaw: number; // Turn since the capture, radians, as the Stage rotates.
  tracked: boolean;
  lostFor: number | null;
  markers: number;
  of: number;
}

export interface Scene {
  captured: boolean;
  message: string;
  wandLength: number | null;
  drones: SceneTrack[];
  gita: SceneTrack | null;
  gitaFront: number | null; // Where Gita's front is, relative to its markers' turn.
  background: number;
}

export type DroneState =
  | "connecting"
  | "unpaired"
  | "error"
  | "none_"
  | "ready"
  | "start"
  | "takeoff"
  | "flight"
  | "landing"
  | "flip"
  | "reverse"
  | "stop"
  | "accident";

export interface Drone {
  index: number;
  color: "Red" | "Blue" | "Orange";
  kind: "sim" | "usb";
  ok: boolean;
  detail: string;
  state: DroneState;
  battery: number | null;
  height: number | null;
  port: string | null;
  replying?: boolean; // Real drones only: false once it stops answering.
  sticks: { roll: number; pitch: number; yaw: number; throttle: number };
  twirling: boolean;
  bound: boolean; // Matched to a cluster of mocap markers (always, when simulated).
  body: number | null; // The rigid body in Motive it is followed by (set by hand, or found as it rose).
  tracked?: boolean;
  formation: {
    phase: "waiting" | "queued" | "identifying" | "flying";
    status: string;
    heading: number | null;
    target: Vec3 | null;
  } | null;
  x?: number;
  y?: number;
  z?: number;
  heading?: number;
}

export interface Drones {
  kind: "sim" | "usb";
  mode: DroneMode;
  // The Spells page's drone: which, its state, the motion it flies and the one next.
  bodyPins: (number | null)[]; // Each drone's rigid body, set by hand (by index); null: found as it rises.
  spells: {
    drone: string | null;
    battery: number | null; // Percent, as it last reported.
    seen: boolean; // The mocap sees it (else it hovers on its own, and spells wait).
    state: string | null;
    doing: string;
    next: string;
    status: string;
    note: string;
  };
  style: "dance" | "follow" | "formation";
  pattern: "hover" | "carousel" | "weave" | "helix";
  dance: "carousel" | "weave" | "helix";
  autoFly: boolean;
  crew: number;
  choreography: "height" | "dances"; // Hold spots with height from the wand, or dance.
  heightRange: [number, number]; // The band the wand's range maps onto, metres.
  heightLimits: [number, number];
  rideHeight: number; // The height being flown to now.
  wandLevel: number | null; // The wand's place in its recent range, 0 bottom .. 1 top.
  following: boolean; // Riding on Gita.
  legs: Record<string, "rise" | "ride" | "leave">; // Each drone's part in that, by colour.
  power: number;
  maxPower: number;
  stopped: boolean;
  message: string;
  linkError: string | null;
  count: number;
  drones: Drone[];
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
  sec: "drones" | "gita";
  v: string;
  at: number;
  g: number;
  r: number;
  p: number;
  l: number;
  a?: number; // Seconds to swell in over.
  w?: number; // Reverb send, 0..1.
  f?: number; // Hz to soften above (a lowpass); 0 or absent for none.
  rl?: number; // Seconds to die away when it ends; 0 or absent: the browser chooses.
  hp?: number; // Hz to thin below (a highpass); 0 or absent for none.
}

export interface BeatEvent {
  t: number;
  depth: number;
  n: number;
}

export interface Sample {
  id: string;
  section: "drones" | "gita";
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
    drone_count: number;
    drone_power: number;
    drone_wand_style: string;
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
  maxDrones: number;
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
