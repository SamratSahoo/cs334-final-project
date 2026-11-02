import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { live, useLive } from "../live";
import { Panel } from "./ui";

const TRAIL_POINTS = 140;
const MAX_MARKERS = 64;
const REACHY = 0x3a8fd9;
const GITA = 0xc9772a;
const WAND = 0xf0efec;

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

  const gita = new THREE.Group();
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
  gita.add(body, nose);
  scene.add(gita);

  const conductor = new THREE.Mesh(
    new THREE.RingGeometry(0.2, 0.24, 32),
    new THREE.MeshBasicMaterial({ color: 0x898781, side: THREE.DoubleSide }),
  );
  conductor.rotation.x = -Math.PI / 2;
  conductor.position.y = 0.01;
  scene.add(conductor);

  return {
    scene,
    wandLine,
    tip,
    butt,
    trail,
    trailPositions,
    trailColors,
    cloud,
    reachy,
    gita,
    conductor,
  };
}

function Stage3D() {
  const host = useRef<HTMLDivElement>(null);
  const labels = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    const element = host.current!;
    const parts = buildScene();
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
    const animate = () => {
      frame = requestAnimationFrame(animate);
      controls.update();
      const state = live.state;
      const config = live.config;

      if (state) {
        const { wand, mocap, gita } = state;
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

        const simulated = gita.link.kind === "sim";
        parts.gita.visible = simulated;
        if (simulated) {
          parts.gita.position.set(gita.link.x ?? 0, 0, gita.link.z ?? 0);
          parts.gita.rotation.y = gita.link.heading ?? 0;
        }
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
    ? `${mocap.source === "sim" ? "Simulated" : mocap.server?.name ?? "Motive"} · ${Math.round(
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

  return (
    <Panel title="Stage" className="stage-area" aside={stats}>
      <Stage3D />
      {empty && (
        <div className="stage-empty">
          <div>{empty}</div>
        </div>
      )}
    </Panel>
  );
}
