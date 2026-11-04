// Gaussian-splat robots: the drone and Gita scans, drawn as soft 3D blobs.
//
// Ported from the "Musique Machinique" stage, without its show effects. Each
// splat is a tiny oriented ellipsoid; the vertex shader projects it to a 2D
// footprint, and a back-to-front sort each frame (only when the view moved)
// makes the blending come out right. Parts tagged in the scan (propellers,
// wheels) have their own transform so they can spin about their pivots.

import * as THREE from "three";

export interface SplatData {
  n: number;
  lo: [number, number, number];
  hi: [number, number, number];
  smin: number;
  smax: number;
  b64: string;
  groups: { pivot: [number, number, number]; axis: [number, number, number] }[];
}

const VERTEX = `
precision highp float;
uniform sampler2D tCenter, tCovA, tCovB, tColor;
uniform vec2 texSize, viewport;
uniform mat4 groupMat[5];
uniform vec3 tint;
uniform float opacity;
attribute float sidx;
varying vec4 vColor;
varying vec2 vPos;
void main() {
  vec2 uv = (vec2(mod(sidx, texSize.x), floor(sidx / texSize.x)) + 0.5) / texSize;
  vec4 c4 = texture2D(tCenter, uv);
  vec3 a = texture2D(tCovA, uv).xyz, b = texture2D(tCovB, uv).xyz;
  vec4 col = texture2D(tColor, uv);
  int g = int(c4.w + 0.5);
  mat4 G = groupMat[0];
  if (g == 1) G = groupMat[1]; else if (g == 2) G = groupMat[2]; else if (g == 3) G = groupMat[3]; else if (g == 4) G = groupMat[4];
  vec3 ctr = (G * vec4(c4.xyz, 1.0)).xyz;
  mat3 Rg = mat3(G);
  mat3 S = mat3(a.x, a.y, a.z, a.y, b.x, b.y, a.z, b.y, b.z);
  S = Rg * S * transpose(Rg);
  vec4 cam = modelViewMatrix * vec4(ctr, 1.0);
  vec4 p2 = projectionMatrix * cam;
  if (cam.z > -0.05 || col.a < 0.01) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  mat3 W = mat3(modelViewMatrix);
  mat3 V = W * S * transpose(W);
  float fx = projectionMatrix[0][0] * viewport.x * 0.5, fy = projectionMatrix[1][1] * viewport.y * 0.5;
  float z = cam.z, iz = 1.0 / z;
  vec3 j0 = vec3(-fx * iz, 0.0, fx * cam.x * iz * iz), j1 = vec3(0.0, -fy * iz, fy * cam.y * iz * iz);
  float c00 = dot(j0, V * j0) + 0.3, c01 = dot(j0, V * j1), c11 = dot(j1, V * j1) + 0.3;
  float mid = 0.5 * (c00 + c11), rad = length(vec2(0.5 * (c00 - c11), c01));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 dv = normalize(vec2(c01, l1 - c00));
  if (abs(c01) < 1e-7) dv = c00 >= c11 ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  vec2 maj = min(sqrt(2.0 * l1), 1024.0) * dv, mnr = min(sqrt(2.0 * l2), 1024.0) * vec2(dv.y, -dv.x);
  vec2 ndc = p2.xy / p2.w;
  vPos = position.xy;
  gl_Position = vec4(ndc + (position.x * maj + position.y * mnr) * 2.0 / viewport, p2.z / p2.w, 1.0);
  vColor = vec4(col.rgb * tint, col.a * opacity);
}`;

const FRAGMENT = `
precision highp float;
varying vec4 vColor;
varying vec2 vPos;
void main() {
  float A = -dot(vPos, vPos);
  if (A < -4.0) discard;
  float B = exp(A) * vColor.a;
  if (B < 1.0 / 255.0) discard;
  gl_FragColor = vec4(vColor.rgb * B, B);
}`;

function bytes(b64: string): Uint8Array {
  const text = atob(b64);
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out;
}

const _mv = new THREE.Matrix4();
const _a = new THREE.Matrix4();
const _b = new THREE.Matrix4();
const _c = new THREE.Matrix4();
const _axis = new THREE.Vector3();

export class Splat {
  readonly mesh: THREE.Mesh;
  private readonly material: THREE.ShaderMaterial;
  private readonly groups: SplatData["groups"];
  private readonly groupMats = [0, 1, 2, 3, 4].map(() => new THREE.Matrix4());
  private readonly pos: Float32Array;
  private readonly depth: Float32Array;
  private readonly keys: Uint32Array;
  private readonly order: Float32Array;
  private readonly counts = new Uint32Array(65536);
  private readonly sidx: THREE.InstancedBufferAttribute;
  private readonly lastSort = new THREE.Matrix4();
  private readonly n: number;
  private sorted = false;

  constructor(d: SplatData) {
    const n = d.n;
    this.n = n;
    const raw = bytes(d.b64);
    // Layout: positions (3 x uint16), log-scales (3 x uint8), rotation
    // quaternion (4 x int8), colour RGBA (4 x uint8), part group (uint8).
    let o = 0;
    const P = new Uint16Array(raw.buffer.slice(o, o + n * 6));
    o += n * 6;
    const S = raw.subarray(o, o + n * 3);
    o += n * 3;
    const Q = new Int8Array(raw.buffer.slice(o, o + n * 4));
    o += n * 4;
    const C = raw.subarray(o, o + n * 4);
    o += n * 4;
    const L = raw.subarray(o, o + n);

    const W = 1024;
    const H = Math.ceil(n / W);
    const centre = new Float32Array(W * H * 4);
    const covA = new Float32Array(W * H * 4);
    const covB = new Float32Array(W * H * 4);
    const colour = new Uint8Array(W * H * 4);
    const { lo, hi, smin, smax } = d;
    this.pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const x = lo[0] + (P[i * 3] / 65535) * (hi[0] - lo[0]);
      const y = lo[1] + (P[i * 3 + 1] / 65535) * (hi[1] - lo[1]);
      const z = lo[2] + (P[i * 3 + 2] / 65535) * (hi[2] - lo[2]);
      centre.set([x, y, z, L[i]], i * 4);
      this.pos.set([x, y, z], i * 3);
      const s0 = Math.exp(smin + (S[i * 3] / 255) * (smax - smin));
      const s1 = Math.exp(smin + (S[i * 3 + 1] / 255) * (smax - smin));
      const s2 = Math.exp(smin + (S[i * 3 + 2] / 255) * (smax - smin));
      let qw = Q[i * 4] / 127, qx = Q[i * 4 + 1] / 127, qy = Q[i * 4 + 2] / 127, qz = Q[i * 4 + 3] / 127;
      const ql = Math.hypot(qw, qx, qy, qz) || 1;
      qw /= ql; qx /= ql; qy /= ql; qz /= ql;
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
      const m00 = r00 * s0, m01 = r01 * s1, m02 = r02 * s2;
      const m10 = r10 * s0, m11 = r11 * s1, m12 = r12 * s2;
      const m20 = r20 * s0, m21 = r21 * s1, m22 = r22 * s2;
      // The covariance R S S^T R^T, stored as its six distinct entries.
      covA.set([m00 * m00 + m01 * m01 + m02 * m02, m00 * m10 + m01 * m11 + m02 * m12, m00 * m20 + m01 * m21 + m02 * m22, 0], i * 4);
      covB.set([m10 * m10 + m11 * m11 + m12 * m12, m10 * m20 + m11 * m21 + m12 * m22, m20 * m20 + m21 * m21 + m22 * m22, 0], i * 4);
      colour.set([C[i * 4], C[i * 4 + 1], C[i * 4 + 2], C[i * 4 + 3]], i * 4);
    }
    const texture = (array: Float32Array | Uint8Array, type: THREE.TextureDataType) => {
      const t = new THREE.DataTexture(array, W, H, THREE.RGBAFormat, type);
      t.minFilter = t.magFilter = THREE.NearestFilter;
      t.generateMipmaps = false;
      t.needsUpdate = true;
      return t;
    };

    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-2, -2, 0, 2, -2, 0, 2, 2, 0, -2, 2, 0]), 3));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    this.order = new Float32Array(n);
    for (let i = 0; i < n; i++) this.order[i] = i;
    this.sidx = new THREE.InstancedBufferAttribute(this.order, 1);
    this.sidx.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("sidx", this.sidx);
    geometry.instanceCount = n;
    this.depth = new Float32Array(n);
    this.keys = new Uint32Array(n);
    this.groups = d.groups;

    this.material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      uniforms: {
        tCenter: { value: texture(centre, THREE.FloatType) },
        tCovA: { value: texture(covA, THREE.FloatType) },
        tCovB: { value: texture(covB, THREE.FloatType) },
        tColor: { value: texture(colour, THREE.UnsignedByteType) },
        texSize: { value: new THREE.Vector2(W, H) },
        viewport: { value: new THREE.Vector2(1, 1) },
        groupMat: { value: this.groupMats },
        tint: { value: new THREE.Color(1, 1, 1) },
        opacity: { value: 1 },
      },
    });
    this.mesh = new THREE.Mesh(geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 5;
    this.mesh.onBeforeRender = (renderer, _scene, camera) => {
      this.sortFor(camera);
      renderer.getDrawingBufferSize(this.material.uniforms.viewport.value);
    };
  }

  /** Spin a tagged part (a propeller, a wheel) about its own pivot. */
  setPart(k: number, angle: number) {
    const g = this.groups[k - 1];
    if (!g) return;
    const [px, py, pz] = g.pivot;
    _axis.set(g.axis[0], g.axis[1], g.axis[2]);
    this.groupMats[k]
      .copy(_a.makeTranslation(px, py, pz))
      .multiply(_b.makeRotationAxis(_axis, angle))
      .multiply(_c.makeTranslation(-px, -py, -pz));
  }

  get partCount() {
    return this.groups.length;
  }

  setTint(color: THREE.Color, opacity = 1) {
    (this.material.uniforms.tint.value as THREE.Color).copy(color);
    this.material.uniforms.opacity.value = opacity;
  }

  /** Back-to-front counting sort, redone only when the view has moved. */
  private sortFor(camera: THREE.Camera) {
    const mv = _mv.multiplyMatrices(camera.matrixWorldInverse, this.mesh.matrixWorld);
    const e = mv.elements;
    if (this.sorted) {
      let same = true;
      for (let i = 0; i < 16; i++) {
        if (Math.abs(e[i] - this.lastSort.elements[i]) > 0.002) {
          same = false;
          break;
        }
      }
      if (same) return;
    }
    this.sorted = true;
    this.lastSort.copy(mv);
    const { n, pos: P, depth: D, keys: K, order: O, counts } = this;
    const e2 = e[2], e6 = e[6], e10 = e[10], e14 = e[14];
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < n; i++) {
      const z = e2 * P[i * 3] + e6 * P[i * 3 + 1] + e10 * P[i * 3 + 2] + e14;
      D[i] = z;
      if (z < min) min = z;
      if (z > max) max = z;
    }
    counts.fill(0);
    const scale = 65535 / Math.max(1e-6, max - min);
    for (let i = 0; i < n; i++) {
      const k = ((D[i] - min) * scale) | 0;
      K[i] = k;
      counts[k]++;
    }
    for (let i = 1; i < 65536; i++) counts[i] += counts[i - 1];
    for (let i = n - 1; i >= 0; i--) O[--counts[K[i]]] = i;
    this.sidx.needsUpdate = true;
  }
}

/** Fetch a scan once and share it between every robot that uses it. */
const cache = new Map<string, Promise<SplatData>>();
export function loadSplat(url: string): Promise<SplatData> {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => r.json()));
  return cache.get(url)!;
}
