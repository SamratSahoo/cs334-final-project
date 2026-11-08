import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { live, useLive } from "../live";
import droneScan from "../splats/drone.json?url";
import gitaScan from "../splats/gita.json?url";
import { loadSplat, Splat } from "../splat";
import type { Tick } from "../types";
import { DRONE_COLORS } from "./DronePanel";
import { ReplayBar } from "./Replay";
import { Panel } from "./ui";

const TRAIL_POINTS = 140;
const MAX_MARKERS = 64;
const REACHY = 0x3a8fd9;
const GITA = 0xc9772a;
const WAND = 0xf0efec;
const UNMATCHED = 0x898781;
// The drone scan is about a metre across; a CoDrone EDU is about 18 cm, and
// true size keeps the spacing on screen honest.
const DRONE_SCALE = 0.18;
const DRONE_POOL = 6; // Three drones, plus up to three not yet matched to one.
const FLYING = new Set(["takeoff", "flight", "flip", "reverse"]);

// A viewer behind the conductor sees the stage as the conductor does, so the
// section on the conductor's left is on the left of the screen.
function buildScene() {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x141513);
  scene.add(new THREE.GridHelper(6, 12, 0x454541, 0x2c2c2a));

  const wandGeometry = new THREE.BufferGeometry().setAttribute(
    "position",
    new THREE.BufferAttribute(new Float32Array(6), 3),
  );
  const wandLine = new THREE.Line(wandGeometry, new THREE.LineBasicMaterial({ color: WAND }));
  wandLine.frustumCulled = false;
  scene.add(wandLine);

  const tip = new THREE.Mesh(
    new THREE.SphereGeometry(0.028, 16, 16),
    new THREE.MeshBasicMaterial({ color: WAND }),
  );
  const butt = new THREE.Mesh(
    new THREE.SphereGeometry(0.02, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x898781 }),
  );
  scene.add(tip, butt);

  const trailGeometry = new THREE.BufferGeometry();
  const trailPositions = new Float32Array(TRAIL_POINTS * 3);
  const trailColors = new Float32Array(TRAIL_POINTS * 3);
  trailGeometry.setAttribute("position", new THREE.BufferAttribute(trailPositions, 3));
  trailGeometry.setAttribute("color", new THREE.BufferAttribute(trailColors, 3));
  const trail = new THREE.Line(
    trailGeometry,
    new THREE.LineBasicMaterial({ vertexColors: true }),
  );
  trail.frustumCulled = false;
  scene.add(trail);

  // Every marker Motive reports, so strays are visible while setting up.
  const cloudGeometry = new THREE.BufferGeometry();
  cloudGeometry.setAttribute(
    "position",
    new THREE.BufferAttribute(new Float32Array(MAX_MARKERS * 3), 3),
  );
  const cloud = new THREE.Points(
    cloudGeometry,
    new THREE.PointsMaterial({ color: 0xc3c2b7, size: 0.03 }),
  );
  cloud.frustumCulled = false;
  scene.add(cloud);

  const reachy = new THREE.Mesh(
    new THREE.BoxGeometry(0.2, 0.2, 0.2),
    new THREE.MeshBasicMaterial({ color: REACHY }),
  );
  scene.add(reachy);

  // Gita: a stand-in until its scan has loaded, then the scan itself.
  const gita = new THREE.Group();
  const gitaFallback = new THREE.Group();
  gita.add(gitaFallback);
  const body = new THREE.Mesh(
    new THREE.CylinderGeometry(0.22, 0.22, 0.36, 24),
    new THREE.MeshBasicMaterial({ color: GITA }),
  );
  body.rotation.z = Math.PI / 2;
  body.position.y = 0.2;
  // A nose, so its heading can be read at a glance.
  const nose = new THREE.Mesh(
    new THREE.ConeGeometry(0.07, 0.18, 12),
    new THREE.MeshBasicMaterial({ color: 0xf0efec }),
  );
  nose.rotation.x = Math.PI / 2;
  nose.position.set(0, 0.2, 0.3);
  gitaFallback.add(body, nose);
  scene.add(gita);

  // Drones: a disc until the scan has loaded, then the scan, always over a
  // thin ring in the LED colour each real drone and its controller are lit
  // with, so Red, Blue and Orange can be told apart at a glance.
  const drones = Array.from({ length: DRONE_POOL }, () => {
    const group = new THREE.Group();
    const fallback = new THREE.Mesh(
      new THREE.CylinderGeometry(0.09, 0.09, 0.03, 20),
      new THREE.MeshBasicMaterial({ color: UNMATCHED }),
    );
    const ringMaterial = new THREE.MeshBasicMaterial({ color: UNMATCHED, side: THREE.DoubleSide, transparent: true, opacity: 0.9 });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.11, 0.135, 32), ringMaterial);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -0.03;
    group.add(fallback, ring);
    group.visible = false;
    scene.add(group);
    return { group, fallback, ring, ringMaterial, splat: null as Splat | null, spin: 0 };
  });

  const conductor = new THREE.Mesh(
    new THREE.RingGeometry(0.2, 0.24, 32),
    new THREE.MeshBasicMaterial({ color: 0x898781, side: THREE.DoubleSide }),
  );
  conductor.rotation.x = -Math.PI / 2;
  conductor.position.y = 0.01;
  scene.add(conductor);

  // Where the wand points Gita to, on the floor.
  const goal = new THREE.Mesh(
    new THREE.RingGeometry(0.1, 0.15, 32),
    new THREE.MeshBasicMaterial({ color: 0xf2b13a, side: THREE.DoubleSide }),
  );
  goal.rotation.x = -Math.PI / 2;
  goal.position.y = 0.012;
  goal.visible = false;
  scene.add(goal);

  return {
    scene,
    goal,
    wandLine,
    tip,
    butt,
    trail,
    trailPositions,
    trailColors,
    cloud,
    reachy,
    gita,
    gitaFallback,
    gitaSplat: null as Splat | null,
    gitaWheel: 0,
    drones,
    conductor,
  };
}

type Parts = ReturnType<typeof buildScene>;

interface Body {
  pos: [number, number, number];
  heading: number;
  color: number;
  flying: boolean;
  lost: boolean; // Its markers are out of sight: drawn faint at its last place.
}

// How faint a robot is drawn while its markers are out of sight.
const LOST_OPACITY = 0.3;
const SEEN = new THREE.Color(1, 1, 1);

// Every drone to draw: those the dashboard knows (simulated, or real and
// matched to their markers), then any marker clusters on the floor not yet
// matched to a drone, in grey, so the layout shows before takeoff.
function droneBodies(state: Tick): Body[] {
  const bodies: Body[] = [];
  for (const drone of state.drones.drones) {
    if (drone.x === undefined || drone.y === undefined || drone.z === undefined) continue;
    const heading =
      drone.kind === "sim"
        ? drone.heading ?? 0
        : drone.formation?.heading != null
          ? (drone.formation.heading * Math.PI) / 180
          : 0;
    bodies.push({
      pos: [drone.x, drone.y, drone.z],
      heading,
      color: new THREE.Color(DRONE_COLORS[drone.color]).getHex(),
      flying: FLYING.has(drone.state),
      lost: drone.kind === "usb" && drone.tracked === false,
    });
  }
  if (state.drones.kind === "sim" && state.scene.captured) {
    // Rehearsing in the real room: the simulated drones fly from the real
    // drones' spots, and the real ones stay on stage, faint, where they sit.
    for (const track of state.scene.drones) {
      bodies.push({ pos: track.pos, heading: track.yaw, color: UNMATCHED, flying: false, lost: true });
    }
  } else if (state.drones.kind === "usb") {
    for (const track of state.scene.drones) {
      const claimed = bodies.some((b) => Math.hypot(b.pos[0] - track.pos[0], b.pos[1] - track.pos[1], b.pos[2] - track.pos[2]) < 0.08);
      if (!claimed)
        bodies.push({
          pos: track.pos,
          heading: track.yaw,
          color: UNMATCHED,
          flying: false,
          lost: !track.tracked,
        });
    }
  }
  return bodies.slice(0, DRONE_POOL);
}

function placeRobots(parts: Parts, state: Tick, dt: number) {
  const { gita } = state;
  const simulated = gita.link.kind === "sim";
  // The real Gita stands where its markers are, turned as they have turned,
  // and stays on stage, faint, while they are out of sight.
  const real = simulated ? null : state.scene.gita;
  parts.gita.visible = simulated || Boolean(real);
  if (simulated) {
    parts.gita.position.set(gita.link.x ?? 0, 0, gita.link.z ?? 0);
    parts.gita.rotation.y = gita.link.heading ?? 0;
  } else if (real) {
    parts.gita.position.set(real.pos[0], 0, real.pos[2]);
    parts.gita.rotation.y = real.yaw + (state.scene.gitaFront ?? 0);
  }
  parts.gitaSplat?.setTint(SEEN, real && !real.tracked ? LOST_OPACITY : 1);
  if (parts.gitaSplat) {
    // Wheels roll with its speed (radius about 0.2 m).
    parts.gitaWheel += (gita.linear * dt) / 0.2;
    for (let k = 1; k <= parts.gitaSplat.partCount; k++) parts.gitaSplat.setPart(k, parts.gitaWheel);
  }

  const bodies = droneBodies(state);
  parts.drones.forEach((slot, i) => {
    const body = bodies[i];
    slot.group.visible = Boolean(body);
    if (!body) return;
    slot.group.position.set(body.pos[0], body.pos[1] + 0.03, body.pos[2]);
    slot.group.rotation.y = body.heading;
    slot.ringMaterial.color.setHex(body.color);
    slot.ringMaterial.opacity = body.lost ? LOST_OPACITY : 0.9;
    slot.splat?.setTint(SEEN, body.lost ? LOST_OPACITY : 1);
    if (slot.splat) {
      // Propellers spin when flying, alternate pairs the opposite way.
      slot.spin += (body.flying ? 45 : 0) * dt;
      for (let k = 1; k <= slot.splat.partCount; k++) slot.splat.setPart(k, (k % 2 ? 1 : -1) * slot.spin);
    }
  });
}

// Aim the camera at the real robots: from behind the conductor (past the wand
// toward the robots) when the wand is in view, else from above one side.
function frameRobots(state: Tick, camera: THREE.PerspectiveCamera, target: THREE.Vector3): boolean {
  const points: THREE.Vector3[] = [];
  for (const d of state.scene.drones) points.push(new THREE.Vector3(...d.pos));
  if (state.scene.gita) points.push(new THREE.Vector3(...state.scene.gita.pos));
  if (!points.length) return false;
  const box = new THREE.Box3().setFromPoints(points);
  const centre = box.getCenter(new THREE.Vector3());
  centre.y = 0.4;
  const span = Math.max(1.5, box.getSize(new THREE.Vector3()).length());
  const away = new THREE.Vector3(0, 0, -1);
  if (state.wand.tracked) {
    const tip = new THREE.Vector3(...state.wand.tip);
    const toward = centre.clone().sub(tip).setY(0);
    if (toward.lengthSq() > 0.04) away.copy(toward.normalize().negate());
  }
  target.copy(centre);
  camera.position.copy(centre).addScaledVector(away, span * 1.1).setY(0.4 + span * 0.75);
  return true;
}

function Stage3D() {
  const host = useRef<HTMLDivElement>(null);
  const labels = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    const element = host.current!;
    const parts = buildScene();
    let disposed = false;
    // The scans are large (about 1.5 MB together), so the stand-ins show
    // until they arrive. Each drone gets its own copy, sorted for its own view.
    loadSplat(droneScan).then((data) => {
      if (disposed) return;
      for (const slot of parts.drones) {
        const splat = new Splat(data);
        splat.mesh.scale.setScalar(DRONE_SCALE);
        slot.group.add(splat.mesh);
        slot.splat = splat;
        slot.fallback.visible = false;
      }
    });
    loadSplat(gitaScan).then((data) => {
      if (disposed) return;
      const splat = new Splat(data);
      splat.mesh.position.y = -data.lo[1]; // Wheels on the floor.
      parts.gita.add(splat.mesh);
      parts.gitaSplat = splat;
      parts.gitaFallback.visible = false;
    });
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    element.prepend(renderer.domElement);
    renderer.domElement.setAttribute("aria-label", "3D view of the capture space");

    const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 60);
    camera.position.set(0, 2.15, -2.45);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0.8, 1.05);
    controls.enableDamping = true;

    const resize = () => {
      const { clientWidth, clientHeight } = element;
      if (!clientWidth || !clientHeight) return;
      renderer.setSize(clientWidth, clientHeight);
      camera.aspect = clientWidth / clientHeight;
      camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(element);
    resize();

    const placeLabel = (name: string, position: THREE.Vector3, visible: boolean) => {
      const label = labels.current[name];
      if (!label) return;
      const projected = position.clone().project(camera);
      const behind = projected.z > 1;
      label.style.display = visible && !behind ? "block" : "none";
      const x = ((projected.x + 1) / 2) * element.clientWidth;
      const y = ((1 - projected.y) / 2) * element.clientHeight;
      label.style.transform = `translate(calc(${x}px - 50%), ${y + 12}px)`;
    };

    let trailCount = 0;
    let lastTip = "";
    let frame = 0;
    let lastFrame = performance.now();
    let framedFor = "";
    const reframe = () => {
      const state = live.state;
      if (state && frameRobots(state, camera, controls.target)) controls.update();
    };
    window.addEventListener("stage:frame", reframe);

    const animate = () => {
      frame = requestAnimationFrame(animate);
      controls.update();
      // Frame the real robots once each time a scene is found.
      const scene = live.state?.scene;
      const key = scene?.captured ? `${scene.drones.length}:${scene.gita ? 1 : 0}:${scene.message}` : "";
      if (key && key !== framedFor) {
        framedFor = key;
        reframe();
      }
      const state = live.state;
      const config = live.config;

      if (state) {
        const { wand, mocap } = state;
        parts.wandLine.visible = parts.tip.visible = parts.butt.visible = wand.tracked;
        if (wand.tracked) {
          parts.tip.position.set(...wand.tip);
          parts.butt.position.set(...wand.butt);
          const line = parts.wandLine.geometry.attributes.position as THREE.BufferAttribute;
          line.setXYZ(0, ...wand.tip);
          line.setXYZ(1, ...wand.butt);
          line.needsUpdate = true;
        }

        const key = wand.tip.join();
        if (wand.tracked && key !== lastTip) {
          lastTip = key;
          parts.trailPositions.copyWithin(3, 0, (TRAIL_POINTS - 1) * 3);
          parts.trailPositions.set(wand.tip, 0);
          trailCount = Math.min(TRAIL_POINTS, trailCount + 1);
          for (let i = 0; i < trailCount; i++) {
            // Fades into the surface colour as it ages.
            const fade = 1 - i / TRAIL_POINTS;
            const glow = fade * fade;
            parts.trailColors[i * 3] = 0.08 + 0.86 * glow;
            parts.trailColors[i * 3 + 1] = 0.08 + 0.85 * glow;
            parts.trailColors[i * 3 + 2] = 0.07 + 0.85 * glow;
          }
          const geometry = parts.trail.geometry;
          geometry.attributes.position.needsUpdate = true;
          geometry.attributes.color.needsUpdate = true;
          geometry.setDrawRange(0, trailCount);
        }
        if (!wand.tracked) trailCount = 0;
        if (!wand.tracked) parts.trail.geometry.setDrawRange(0, 0);

        const cloud = parts.cloud.geometry;
        const positions = cloud.attributes.position as THREE.BufferAttribute;
        mocap.markers.slice(0, MAX_MARKERS).forEach((marker, i) => positions.setXYZ(i, ...marker));
        positions.needsUpdate = true;
        cloud.setDrawRange(0, Math.min(mocap.markers.length, MAX_MARKERS));

        const pointedTo = state.gita.goal;
        parts.goal.visible = pointedTo !== null && state.gita.mode === "wand" && state.gita.style === "point";
        if (pointedTo) parts.goal.position.set(pointedTo[0], 0.012, pointedTo[1]);

        const nowMs = performance.now();
        placeRobots(parts, state, Math.min(0.1, (nowMs - lastFrame) / 1000));
        lastFrame = nowMs;
      }

      if (config) {
        parts.reachy.position.set(...config.settings.reachy_position);
        parts.conductor.position.set(config.settings.origin[0], 0.01, config.settings.origin[2]);
      }

      placeLabel("Reachy", parts.reachy.position, Boolean(config));
      placeLabel(
        "Gita",
        parts.gita.position.clone().setY(0.4),
        parts.gita.visible,
      );
      placeLabel("Conductor", parts.conductor.position, Boolean(config));
      renderer.render(parts.scene, camera);
    };
    animate();

    return () => {
      window.removeEventListener("stage:frame", reframe);
      disposed = true;
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, []);

  return (
    <div className="stage-canvas" ref={host}>
      {["Reachy", "Gita", "Conductor"].map((name) => (
        <div
          key={name}
          className="stage-label"
          ref={(element) => {
            labels.current[name] = element;
          }}
        >
          {name}
        </div>
      ))}
    </div>
  );
}

export function Stage() {
  const { state } = useLive(4);
  const mocap = state?.mocap;
  const wand = state?.wand;
  const stats = mocap
    ? `${
        mocap.source === "sim" ? "Simulated" : mocap.source === "replay" ? "Replay" : mocap.server?.name ?? "Motive"
      } · ${Math.round(
        mocap.fps,
      )} fps · ${mocap.markers.length} markers`
    : "";

  let empty = "";
  if (state && !wand?.tracked) {
    if (mocap?.source === "natnet" && !mocap.receiving) {
      empty = mocap.server
        ? "Motive answers, but no frames are arriving. Check that streaming is on and the transmission type matches."
        : "Waiting for Motive. Check the network and address on the Setup page.";
    } else if (mocap && mocap.markers.length === 0) {
      empty = "Frames are arriving with no markers. In Motive, stream Labeled and Unlabeled Markers.";
    } else if (mocap && mocap.markers.length === 1) {
      empty = "Only one marker in view. The wand needs both.";
    } else {
      empty = "Looking for the wand.";
    }
  }

  const realGita = state && state.gita.link.kind !== "sim" ? state.scene.gita : null;
  const aside = (
    <>
      {state?.scene.captured && (
        <button className="button quiet" onClick={() => window.dispatchEvent(new Event("stage:frame"))}>
          Frame robots
        </button>
      )}
      {realGita && (
        <button
          className="button quiet"
          title={
            state?.scene.gitaFront == null
              ? "Gita's markers show how far it turns, not which way is its front. Driving it forward teaches the model; until then, turn it to match."
              : "Learnt from Gita driving; turn it if it still looks wrong."
          }
          onClick={() => live.send({ type: "scene.turnGita", degrees: 90 })}
        >
          Turn Gita's model
        </button>
      )}
      <span>{stats}</span>
    </>
  );

  return (
    <Panel title="Stage" className="stage-area" aside={aside}>
      <Stage3D />
      <ReplayBar />
      {empty && (
        <div className="stage-empty">
          <div>{empty}</div>
        </div>
      )}
    </Panel>
  );
}
