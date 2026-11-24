/**
 * CNN 3D 舞台：Three.js 命令式场景，与 React 状态解耦。
 * 视觉参考浅色教学风格：每层为有厚度的彩色层板，特征图使用分层配色。
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type CnnMode = "overview" | "forward" | "backward";

export interface ActivationMap {
  data: Float32Array;
  channels: number;
  height: number;
  width: number;
}

export interface CnnSceneHandle {
  setStep: (index: number, mode: CnnMode) => void;
  setMode: (mode: CnnMode) => void;
  focusLayer: (key: string) => void;
  resetView: () => void;
  setLayerVisibility: (group: string, visible: boolean) => void;
  setProbeOpen: (open: boolean) => void;
  setActivations: (maps: Record<string, ActivationMap>) => void;
  setOptions: (options: { connections?: boolean }) => void;
  dispose: () => void;
}

export interface CnnLayerMeta {
  key: string;
  label: string;
  name: string;
  shape: string;
  group: string;
  kind: "image" | "grid" | "vector" | "classes";
  channels: number;
  height: number;
  width: number;
  role: string;
  formula: string;
  implementation: string;
  x: number;
}

const LAYER_DEFS: Omit<CnnLayerMeta, "x">[] = [
  { key: "input", label: "INPUT", name: "输入层", shape: "28×28×1", group: "input", kind: "image", channels: 1, height: 28, width: 28, role: "接收 28×28 灰度手写数字，像素值归一化到 0~1。", formula: "x \\in [0,1]^{28\\times28}", implementation: "28×28 单通道矩阵" },
  { key: "conv1", label: "CONV1", name: "卷积层 1", shape: "28×28×32", group: "conv1", kind: "grid", channels: 32, height: 28, width: 28, role: "32 个 3×3 卷积核提取边缘、笔画等低级特征。", formula: "y_{o}=f\\left(\\sum_{c} x_{c} * w_{o,c}+b_{o}\\right)", implementation: "3×3 卷积，32 通道，padding=1" },
  { key: "relu1", label: "RELU1", name: "激活层 1", shape: "28×28×32", group: "conv1", kind: "grid", channels: 32, height: 28, width: 28, role: "ReLU 把负响应置零，保留正向特征。", formula: "\\mathrm{ReLU}(x)=\\max(0,x)", implementation: "逐元素 max(0, x)" },
  { key: "pool1", label: "POOL1", name: "池化层 1", shape: "14×14×32", group: "conv1", kind: "grid", channels: 32, height: 14, width: 14, role: "2×2 最大池化，空间尺寸减半，增强平移不变性。", formula: "y_{i,j}=\\max_{0\\le u,v<2} x_{2i+u,2j+v}", implementation: "2×2 最大池化，stride=2" },
  { key: "conv2", label: "CONV2", name: "卷积层 2", shape: "14×14×64", group: "conv2", kind: "grid", channels: 64, height: 14, width: 14, role: "64 个 3×3 卷积核组合低级特征，形成笔画片段与局部结构。", formula: "y_{o}=\\mathrm{ReLU}\\left(\\sum_{c} x_{c} * w_{o,c}+b_{o}\\right)", implementation: "3×3 卷积，64 通道，padding=1" },
  { key: "relu2", label: "RELU2", name: "激活层 2", shape: "14×14×64", group: "conv2", kind: "grid", channels: 64, height: 14, width: 14, role: "第二次非线性激活。", formula: "\\mathrm{ReLU}(x)=\\max(0,x)", implementation: "逐元素 max(0, x)" },
  { key: "pool2", label: "POOL2", name: "池化层 2", shape: "7×7×64", group: "conv2", kind: "grid", channels: 64, height: 7, width: 7, role: "再次最大池化，得到 7×7×64 的特征图。", formula: "y_{i,j}=\\max_{0\\le u,v<2} x_{2i+u,2j+v}", implementation: "2×2 最大池化，stride=2" },
  { key: "fc", label: "FC", name: "全连接层", shape: "128", group: "head", kind: "vector", channels: 1, height: 1, width: 128, role: "把 3136 维特征压缩为 128 维语义表示。", formula: "h=\\mathrm{ReLU}(W_f\\,x+b_f)", implementation: "3136 → 128 全连接 + ReLU" },
  { key: "softmax", label: "SOFTMAX", name: "输出层", shape: "10", group: "output", kind: "classes", channels: 1, height: 1, width: 10, role: "10 个神经元对应数字 0~9，Softmax 输出概率。", formula: "p_k=\\frac{e^{z_k}}{\\sum_{j=0}^{9}e^{z_j}}", implementation: "128 → 10 全连接 + Softmax" },
];

export const CNN_LAYERS: CnnLayerMeta[] = LAYER_DEFS.map((layer, index) => ({
  ...layer,
  x: (index - (LAYER_DEFS.length - 1) / 2) * 2.25,
}));

export function layerMeta(key: string): CnnLayerMeta | undefined {
  return CNN_LAYERS.find((layer) => layer.key === key);
}

const ACTIVE_COLOR = 0x38bdf8;
const FORWARD_COLOR = 0x2563eb;
const BACKWARD_COLOR = 0xf97316;
const UPDATE_COLOR = 0x7c3aed;

/** 每层的主色，用于层板本体、描边与标签边框。 */
const LAYER_ACCENTS: Record<string, number> = {
  input: 0x3b82f6,
  conv1: 0xf97316,
  relu1: 0xf59e0b,
  pool1: 0x2563eb,
  conv2: 0x0d9488,
  relu2: 0x0891b2,
  pool2: 0x7c3aed,
  fc: 0xdb2777,
  softmax: 0xef4444,
};

/** 每层特征图的热力色阶：由浅到深，保证白底上仍然清晰。 */
const COLOR_SCALES: Record<string, number[][]> = {
  conv1: [[255, 251, 235], [253, 186, 116], [249, 115, 22], [194, 65, 12], [120, 53, 15]],
  relu1: [[254, 252, 232], [253, 224, 71], [245, 158, 11], [180, 83, 9], [69, 26, 3]],
  pool1: [[239, 246, 255], [147, 197, 253], [59, 130, 246], [29, 78, 216], [30, 58, 138]],
  conv2: [[240, 253, 250], [153, 246, 228], [45, 212, 191], [13, 148, 136], [19, 78, 74]],
  relu2: [[236, 254, 255], [165, 243, 252], [34, 211, 238], [14, 116, 144], [22, 78, 99]],
  pool2: [[245, 243, 255], [196, 181, 253], [139, 92, 246], [109, 40, 217], [76, 29, 149]],
  fc: [[253, 242, 248], [251, 207, 232], [244, 114, 182], [219, 39, 119], [131, 24, 67]],
  softmax: [[236, 253, 245], [167, 243, 208], [52, 211, 153], [234, 179, 8], [239, 68, 68]],
};

const clamp01 = (value: number) => Math.max(0, Math.min(1, value));

function heatColor(value: number, key: string): string {
  const stops = COLOR_SCALES[key];
  if (!stops) {
    const gray = Math.round(255 * (1 - clamp01(value)));
    return `rgb(${gray},${gray},${gray})`;
  }
  const t = clamp01(value) * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(t));
  const local = t - index;
  const from = stops[index];
  const to = stops[index + 1];
  const channel = (offset: number) => Math.round(from[offset] + (to[offset] - from[offset]) * local);
  return `rgb(${channel(0)},${channel(1)},${channel(2)})`;
}

function rgbaOf(accent: number, alpha: number): string {
  const red = (accent >> 16) & 255;
  const green = (accent >> 8) & 255;
  const blue = accent & 255;
  return `rgba(${red},${green},${blue},${alpha})`;
}

function maxValue(values: Float32Array): number {
  let max = 0;
  for (let index = 0; index < values.length; index += 1) {
    if (values[index] > max) max = values[index];
  }
  return max || 1;
}

interface PlateRig {
  mesh: THREE.Mesh;
  canvas: HTMLCanvasElement;
  context: CanvasRenderingContext2D;
  texture: THREE.CanvasTexture;
  size: number;
  channel: number;
}

interface LayerRig {
  def: CnnLayerMeta;
  accent: number;
  depth: number;
  group: THREE.Group;
  hitbox: THREE.Mesh;
  halo: THREE.LineSegments;
  outline: THREE.LineSegments;
  bodyMaterial: THREE.MeshStandardMaterial;
  plates: PlateRig[];
  materials: THREE.MeshBasicMaterial[];
  label: THREE.Sprite;
  activation?: ActivationMap;
}

function makeLabel(text: string, accent: number): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 360;
  canvas.height = 76;
  const context = canvas.getContext("2d");
  if (context) {
    context.fillStyle = "rgba(255,255,255,0.94)";
    const radius = 18;
    context.beginPath();
    context.moveTo(8 + radius, 10);
    context.arcTo(352, 10, 352, 66, radius);
    context.arcTo(352, 66, 8, 66, radius);
    context.arcTo(8, 66, 8, 10, radius);
    context.arcTo(8, 10, 352, 10, radius);
    context.closePath();
    context.fill();
    context.strokeStyle = rgbaOf(accent, 0.9);
    context.lineWidth = 3;
    context.stroke();
    context.fillStyle = "#0f172a";
    context.font = 'bold 24px "Microsoft YaHei", "PingFang SC", sans-serif';
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(text, 180, 39);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false }));
  sprite.scale.set(2.15, 0.45, 1);
  return sprite;
}

/** 通道越多层板越厚，让“深度”在视觉上可读。 */
function layerDepth(def: CnnLayerMeta): number {
  if (def.kind === "vector" || def.kind === "classes") return 0.4;
  return 0.44 + (Math.min(def.channels, 64) / 64) * 0.65;
}

function layerSize(def: CnnLayerMeta): { width: number; height: number } {
  if (def.kind === "image") return { width: 1.7, height: 1.7 };
  if (def.kind === "vector") return { width: 1.85, height: 0.52 };
  if (def.kind === "classes") return { width: 1.9, height: 1.2 };
  return { width: 1.9, height: 1.9 };
}

export function createCnnScene(
  container: HTMLElement,
  options: { onLayerClick?: (key: string | null) => void } = {},
): CnnSceneHandle {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(Math.max(1, container.clientWidth), Math.max(1, container.clientHeight));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);
  renderer.domElement.style.display = "block";
  renderer.domElement.style.touchAction = "none";
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute("role", "img");
  renderer.domElement.setAttribute(
    "aria-label",
    "卷积神经网络三维层级图。方向键旋转，Page Up 和 Page Down 缩放，Home 重置；各层名称、公式与数值也可通过下方控件查看。",
  );
  renderer.domElement.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown PageUp PageDown Home");

  const controls = new OrbitControls(camera, renderer.domElement);
  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  let reducedMotion = motionQuery.matches;
  controls.enableDamping = !reducedMotion;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.7;
  controls.zoomSpeed = 0.8;
  controls.panSpeed = 0.6;
  controls.minDistance = 5;
  controls.maxDistance = 60;

  const root = new THREE.Group();
  scene.add(root);

  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const hemisphere = new THREE.HemisphereLight(0xffffff, 0xc7d2fe, 0.55);
  scene.add(hemisphere);
  const directional = new THREE.DirectionalLight(0xffffff, 1.05);
  directional.position.set(6, 10, 12);
  scene.add(directional);

  const grid = new THREE.GridHelper(30, 30, 0xcfdded, 0xe6eef8);
  grid.position.y = -1.55;
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = 0.55;
  root.add(grid);

  const rigs: LayerRig[] = [];
  const hitboxes: THREE.Object3D[] = [];

  for (const def of CNN_LAYERS) {
    const group = new THREE.Group();
    group.position.set(def.x, 0, 0);
    const accent = LAYER_ACCENTS[def.key] ?? ACTIVE_COLOR;
    const depth = layerDepth(def);
    const { width: bodyWidth, height: bodyHeight } = layerSize(def);

    // 层板本体：决定“厚度”，侧面与描边使用该层主色
    const bodyMaterial = new THREE.MeshStandardMaterial({
      color: accent,
      roughness: 0.52,
      metalness: 0.12,
      transparent: true,
      opacity: 0.92,
    });
    const body = new THREE.Mesh(new THREE.BoxGeometry(bodyWidth + 0.08, bodyHeight + 0.08, depth), bodyMaterial);
    body.position.z = -depth / 2 - 0.02;
    group.add(body);

    const plates: PlateRig[] = [];
    const materials: THREE.MeshBasicMaterial[] = [];

    if (def.kind === "grid") {
      const displayCount = Math.min(def.channels, 9);
      const columns = 3;
      const rows = Math.ceil(displayCount / columns);
      const cell = 0.6;
      const planeSize = 0.55;
      const canvasSize = 48;
      for (let index = 0; index < displayCount; index += 1) {
        const column = index % columns;
        const row = Math.floor(index / columns);
        const canvas = document.createElement("canvas");
        canvas.width = canvasSize;
        canvas.height = canvasSize;
        const context = canvas.getContext("2d");
        if (!context) continue;
        context.fillStyle = "#f8fbff";
        context.fillRect(0, 0, canvasSize, canvasSize);
        const texture = new THREE.CanvasTexture(canvas);
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.magFilter = THREE.NearestFilter;
        const material = new THREE.MeshBasicMaterial({
          map: texture,
          transparent: true,
          side: THREE.DoubleSide,
          opacity: 1,
        });
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(planeSize, planeSize), material);
        // 略微浮在层板前面，避免与本体共面闪烁
        mesh.position.set(
          (column - (columns - 1) / 2) * cell,
          ((rows - 1) / 2 - row) * cell,
          0.02,
        );
        group.add(mesh);
        plates.push({ mesh, canvas, context, texture, size: canvasSize, channel: index });
        materials.push(material);
      }
    } else {
      const canvas = document.createElement("canvas");
      canvas.width = def.kind === "image" ? 112 : def.kind === "vector" ? 256 : 280;
      canvas.height = def.kind === "image" ? 112 : def.kind === "vector" ? 52 : 150;
      const context = canvas.getContext("2d");
      if (context) {
        context.fillStyle = def.kind === "image" ? "#ffffff" : "#f8fbff";
        context.fillRect(0, 0, canvas.width, canvas.height);
        const texture = new THREE.CanvasTexture(canvas);
        texture.colorSpace = THREE.SRGBColorSpace;
        texture.magFilter = THREE.NearestFilter;
        const material = new THREE.MeshBasicMaterial({
          map: texture,
          transparent: true,
          side: THREE.DoubleSide,
          opacity: 1,
        });
        const width = def.kind === "image" ? 1.7 : def.kind === "vector" ? 1.85 : 1.9;
        const height = def.kind === "image" ? 1.7 : def.kind === "vector" ? 0.5 : 1.15;
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
        mesh.position.set(0, 0, 0.02);
        group.add(mesh);
        plates.push({ mesh, canvas, context, texture, size: canvas.width, channel: 0 });
        materials.push(material);
      }
    }

    const label = makeLabel(`${def.label}  ${def.shape}`, accent);
    label.position.set(0, bodyHeight / 2 + 0.42, 0);
    group.add(label);

    const hitbox = new THREE.Mesh(
      new THREE.BoxGeometry(bodyWidth + 0.4, bodyHeight + 0.4, depth + 0.5),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false }),
    );
    hitbox.position.z = -depth / 2;
    hitbox.userData.key = def.key;
    group.add(hitbox);
    hitboxes.push(hitbox);

    const outline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(bodyWidth + 0.1, bodyHeight + 0.1, depth + 0.04)),
      new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.55 }),
    );
    outline.position.z = -depth / 2 - 0.02;
    group.add(outline);

    const halo = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(bodyWidth + 0.26, bodyHeight + 0.26, depth + 0.18)),
      new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.8 }),
    );
    halo.position.z = -depth / 2 - 0.02;
    halo.visible = false;
    group.add(halo);

    root.add(group);
    rigs.push({ def, accent, depth, group, hitbox, halo, outline, bodyMaterial, plates, materials, label });
  }

  // 层间连线
  const connectionPoints: number[] = [];
  for (let index = 0; index < CNN_LAYERS.length - 1; index += 1) {
    connectionPoints.push(CNN_LAYERS[index].x, -1.22, 0, CNN_LAYERS[index + 1].x, -1.22, 0);
  }
  const connections = new THREE.LineSegments(
    new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(connectionPoints, 3)),
    new THREE.LineBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.9 }),
  );
  root.add(connections);

  // 前向 / 反向粒子
  const pulses: THREE.Mesh[] = [];
  for (let index = 0; index < 14; index += 1) {
    const pulse = new THREE.Mesh(
      new THREE.SphereGeometry(0.06, 10, 10),
      new THREE.MeshBasicMaterial({ color: FORWARD_COLOR, transparent: true, opacity: 0.9 }),
    );
    root.add(pulse);
    pulses.push(pulse);
  }

  const state = {
    mode: "overview" as CnnMode,
    step: 0,
    autoCamera: true,
    cameraFrames: 0,
    targetY: 0,
    pulseT: 0,
    connectionsVisible: true,
    visibility: { input: true, conv1: true, conv2: true, head: true, output: true } as Record<string, boolean>,
    raf: 0,
  };

  const onMotionChange = () => {
    reducedMotion = motionQuery.matches;
    controls.enableDamping = !reducedMotion;
    if (reducedMotion) {
      state.cameraFrames = 0;
      state.autoCamera = false;
      state.pulseT = 0;
    }
  };
  motionQuery.addEventListener("change", onMotionChange);

  const cameraTarget = new THREE.Vector3();
  const lookTarget = new THREE.Vector3();

  function viewDistance(zoom = 1): number {
    const aspect = Math.max(0.55, container.clientWidth / Math.max(1, container.clientHeight));
    return (12 / (Math.tan((45 * Math.PI) / 360) * aspect)) * zoom;
  }

  function resetView(): void {
    cameraTarget.set(2.4, 3.5, viewDistance(0.9));
    lookTarget.set(0, 0.05, 0);
    state.cameraFrames = reducedMotion ? 0 : 70;
    state.autoCamera = !reducedMotion;
    if (reducedMotion) {
      camera.position.copy(cameraTarget);
      controls.target.copy(lookTarget);
      controls.update();
    }
  }

  function focusLayer(key: string): void {
    const layer = layerMeta(key);
    if (!layer) return;
    cameraTarget.set(layer.x + 2.4, 2.0, viewDistance(0.66));
    lookTarget.set(layer.x, 0, 0);
    state.cameraFrames = reducedMotion ? 0 : 60;
    state.autoCamera = !reducedMotion;
    if (reducedMotion) {
      camera.position.copy(cameraTarget);
      controls.target.copy(lookTarget);
      controls.update();
    }
  }

  function applyHighlight(): void {
    rigs.forEach((rig, index) => {
      const active = state.mode === "overview" || index === state.step;
      const dim = state.mode === "overview" ? 1 : active ? 1 : 0.28;
      rig.materials.forEach((material) => {
        material.opacity = dim;
        material.transparent = true;
      });
      rig.bodyMaterial.opacity = 0.92 * dim;
      rig.bodyMaterial.transparent = true;
      (rig.label.material as THREE.SpriteMaterial).opacity = dim < 1 ? 0.35 : 1;
      (rig.outline.material as THREE.LineBasicMaterial).opacity = active ? 0.85 : 0.25;
      rig.halo.visible = active && state.mode !== "overview";
      rig.group.scale.setScalar(active && state.mode !== "overview" ? 1.05 : 1);
    });
  }

  function setStep(index: number, mode: CnnMode): void {
    state.step = Math.max(0, Math.min(CNN_LAYERS.length - 1, index));
    state.mode = mode;
    applyHighlight();
  }

  function setMode(mode: CnnMode): void {
    state.mode = mode;
    applyHighlight();
  }

  function setLayerVisibility(group: string, visible: boolean): void {
    state.visibility[group] = visible;
    rigs.forEach((rig) => {
      if (rig.def.group === group) rig.group.visible = visible;
    });
  }

  function setProbeOpen(open: boolean): void {
    state.targetY = open ? 0.55 : 0;
  }

  function setOptions(next: { connections?: boolean }): void {
    if (typeof next.connections === "boolean") {
      state.connectionsVisible = next.connections;
      connections.visible = next.connections;
    }
  }

  function drawImage(rig: LayerRig, activation: ActivationMap): void {
    const plate = rig.plates[0];
    if (!plate) return;
    const { context, size } = plate;
    const cell = size / Math.max(activation.height, activation.width);
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, size, size);
    for (let y = 0; y < activation.height; y += 1) {
      for (let x = 0; x < activation.width; x += 1) {
        const value = clamp01(activation.data[y * activation.width + x]);
        // 墨迹越强颜色越深，白底黑字与参考站一致
        const gray = Math.round((1 - value) * 255);
        context.fillStyle = `rgb(${gray},${gray},${gray})`;
        context.fillRect(x * cell, y * cell, Math.ceil(cell), Math.ceil(cell));
      }
    }
    plate.texture.needsUpdate = true;
  }

  function drawGrid(rig: LayerRig, activation: ActivationMap): void {
    const max = maxValue(activation.data);
    rig.plates.forEach((plate) => {
      const channel = plate.channel % Math.max(1, activation.channels);
      const offset = channel * activation.height * activation.width;
      const { context, size } = plate;
      const cell = size / Math.max(activation.height, activation.width);
      context.fillStyle = "#f8fbff";
      context.fillRect(0, 0, size, size);
      for (let y = 0; y < activation.height; y += 1) {
        for (let x = 0; x < activation.width; x += 1) {
          const value = activation.data[offset + y * activation.width + x] / max;
          context.fillStyle = heatColor(value, rig.def.key);
          context.fillRect(x * cell, y * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
      // 细网格增强“特征图”的读图感
      context.strokeStyle = "rgba(15,23,42,0.1)";
      context.lineWidth = 1;
      const step = cell * 4;
      context.beginPath();
      for (let line = 0; line <= size; line += step) {
        context.moveTo(line, 0);
        context.lineTo(line, size);
        context.moveTo(0, line);
        context.lineTo(size, line);
      }
      context.stroke();
      plate.texture.needsUpdate = true;
    });
  }

  function drawVector(rig: LayerRig, activation: ActivationMap): void {
    const plate = rig.plates[0];
    if (!plate) return;
    const { context, canvas } = plate;
    const max = maxValue(activation.data);
    const count = activation.data.length;
    const barWidth = canvas.width / count;
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    for (let index = 0; index < count; index += 1) {
      const ratio = activation.data[index] / max;
      const height = Math.max(1, ratio * (canvas.height - 8));
      context.fillStyle = heatColor(ratio, rig.def.key);
      context.fillRect(index * barWidth, canvas.height - height, Math.max(1, barWidth - 0.4), height);
    }
    context.strokeStyle = "rgba(15,23,42,0.2)";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(0, canvas.height - 0.5);
    context.lineTo(canvas.width, canvas.height - 0.5);
    context.stroke();
    plate.texture.needsUpdate = true;
  }

  function drawClasses(rig: LayerRig, activation: ActivationMap): void {
    const plate = rig.plates[0];
    if (!plate) return;
    const { context, canvas } = plate;
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    const count = activation.data.length || 10;
    const gap = 6;
    const barWidth = (canvas.width - gap * (count + 1)) / count;
    let best = 0;
    for (let index = 1; index < count; index += 1) {
      if (activation.data[index] > activation.data[best]) best = index;
    }
    for (let index = 0; index < count; index += 1) {
      const ratio = clamp01(activation.data[index]);
      const height = Math.max(2, ratio * (canvas.height - 34));
      const x = gap + index * (barWidth + gap);
      context.fillStyle = index === best ? "#ef4444" : "#93c5fd";
      context.fillRect(x, canvas.height - 22 - height, barWidth, height);
      context.fillStyle = index === best ? "#dc2626" : "#475569";
      context.font = '16px "Microsoft YaHei", sans-serif';
      context.textAlign = "center";
      context.fillText(String(index), x + barWidth / 2, canvas.height - 5);
    }
    plate.texture.needsUpdate = true;
  }

  function setActivations(maps: Record<string, ActivationMap>): void {
    rigs.forEach((rig) => {
      const activation = maps[rig.def.key];
      if (!activation) return;
      rig.activation = activation;
      if (rig.def.kind === "image") drawImage(rig, activation);
      else if (rig.def.kind === "grid") drawGrid(rig, activation);
      else if (rig.def.kind === "vector") drawVector(rig, activation);
      else drawClasses(rig, activation);
    });
  }

  const pointer = new THREE.Vector2();
  const raycaster = new THREE.Raycaster();
  let pointerStart = { x: 0, y: 0 };

  function onPointerDown(event: PointerEvent): void {
    pointerStart = { x: event.clientX, y: event.clientY };
  }

  function onPointerUp(event: PointerEvent): void {
    const distance = Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y);
    if (distance > 5) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(hitboxes, false);
    options.onLayerClick?.(hits.length > 0 ? (hits[0].object.userData.key as string) : null);
  }

  function onKeyDown(event: KeyboardEvent): void {
    if (event.key === "Home") {
      event.preventDefault();
      resetView();
      return;
    }
    const offset = camera.position.clone().sub(controls.target);
    const spherical = new THREE.Spherical().setFromVector3(offset);
    if (event.key === "ArrowLeft") spherical.theta -= 0.12;
    else if (event.key === "ArrowRight") spherical.theta += 0.12;
    else if (event.key === "ArrowUp") spherical.phi -= 0.1;
    else if (event.key === "ArrowDown") spherical.phi += 0.1;
    else if (["PageUp", "+", "="].includes(event.key)) spherical.radius *= 0.9;
    else if (["PageDown", "-", "_"].includes(event.key)) spherical.radius *= 1.1;
    else return;
    event.preventDefault();
    state.autoCamera = false;
    state.cameraFrames = 0;
    spherical.phi = Math.max(0.12, Math.min(Math.PI - 0.12, spherical.phi));
    spherical.radius = Math.max(controls.minDistance, Math.min(controls.maxDistance, spherical.radius));
    camera.position.copy(controls.target).add(offset.setFromSpherical(spherical));
    controls.update();
  }

  renderer.domElement.addEventListener("pointerdown", onPointerDown);
  renderer.domElement.addEventListener("pointerup", onPointerUp);
  renderer.domElement.addEventListener("keydown", onKeyDown);

  function resize(): void {
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }

  const observer = new ResizeObserver(resize);
  observer.observe(container);

  let lastTime = performance.now();
  function animate(now: number): void {
    state.raf = requestAnimationFrame(animate);
    const delta = Math.min(50, now - lastTime);
    lastTime = now;

    if (!reducedMotion && (state.autoCamera || state.cameraFrames > 0)) {
      camera.position.lerp(cameraTarget, 0.075);
      controls.target.lerp(lookTarget, 0.075);
      state.cameraFrames = Math.max(0, state.cameraFrames - 1);
      if (state.cameraFrames === 0 && camera.position.distanceTo(cameraTarget) < 0.08) {
        state.autoCamera = false;
      }
    }
    controls.update();
    root.position.y = reducedMotion
      ? state.targetY
      : root.position.y + (state.targetY - root.position.y) * 0.09;

    if (!reducedMotion) state.pulseT = (state.pulseT + delta * 0.00035) % 1;
    const active = state.mode !== "overview";
    const color = state.mode === "backward" ? BACKWARD_COLOR : state.mode === "forward" ? FORWARD_COLOR : UPDATE_COLOR;
    pulses.forEach((pulse, index) => {
      pulse.visible = !reducedMotion && state.connectionsVisible && (active || index < 6);
      const material = pulse.material as THREE.MeshBasicMaterial;
      material.color.setHex(color);
      material.opacity = active ? 0.95 : 0.55;
      if (state.mode === "overview") {
        const t = (state.pulseT + index / pulses.length) % 1;
        pulse.position.set(-8.6 + t * 17.2, -0.7 + Math.sin(t * Math.PI * 4 + index) * 0.18, 0.85);
        return;
      }
      if (state.mode === "backward") {
        const t = 1 - ((state.pulseT + index / pulses.length) % 1);
        pulse.position.set(-8.6 + t * 17.2, 0.9 + Math.sin(t * Math.PI * 5 + index) * 0.16, 0.85);
        return;
      }
      const t = (state.pulseT + index / pulses.length) % 1;
      pulse.position.set(-8.6 + t * 17.2, 0.9 + Math.sin(t * Math.PI * 6 + index) * 0.22, 0.85);
    });

    renderer.render(scene, camera);
  }

  resetView();
  camera.position.copy(cameraTarget);
  camera.lookAt(lookTarget);
  resize();
  applyHighlight();
  state.raf = requestAnimationFrame(animate);

  return {
    setStep,
    setMode,
    focusLayer,
    resetView,
    setLayerVisibility,
    setProbeOpen,
    setActivations,
    setOptions,
    dispose: () => {
      cancelAnimationFrame(state.raf);
      observer.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      renderer.domElement.removeEventListener("keydown", onKeyDown);
      motionQuery.removeEventListener("change", onMotionChange);
      controls.dispose();
      scene.traverse((object) => {
        const mesh = object as THREE.Mesh;
        if (mesh.geometry) mesh.geometry.dispose();
        const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
        if (Array.isArray(material)) material.forEach((item) => item.dispose());
        else material?.dispose();
      });
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
