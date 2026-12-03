/**
 * 分割算法（浏览器端）：K-Means、图割最小割（Dinic 最大流）、分水岭。
 * 输入为下采样后的像素数据，输出标签 / 快照，供 3D 特征空间与分割叠层渲染。
 */

export interface KMeansSnapshot {
  iter: number;
  labels: Uint8Array;
  centers: Float32Array;
  counts: number[];
  movement: number;
  distance: number;
}

export interface KMeansResult {
  width: number;
  height: number;
  dims: number;
  useXY: boolean;
  k: number;
  snapshots: KMeansSnapshot[];
}

const FIXED_POINTS: [number, number][] = [
  [0.18, 0.22],
  [0.78, 0.22],
  [0.24, 0.76],
  [0.76, 0.76],
  [0.5, 0.5],
  [0.5, 0.14],
];

/** 构造特征向量：RGB 0~255，可选追加按比例缩放的 XY。 */
export function buildFeatures(rgba: Uint8ClampedArray, width: number, height: number, useXY: boolean, xyWeight: number) {
  const count = width * height;
  const dims = useXY ? 5 : 3;
  const features = new Float32Array(count * dims);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      const p = i * 4;
      const f = i * dims;
      features[f] = rgba[p];
      features[f + 1] = rgba[p + 1];
      features[f + 2] = rgba[p + 2];
      if (useXY) {
        features[f + 3] = (x / Math.max(1, width - 1)) * 255 * xyWeight;
        features[f + 4] = (y / Math.max(1, height - 1)) * 255 * xyWeight;
      }
    }
  }
  return { features, dims, count };
}

function initCenters(features: Float32Array, dims: number, count: number, width: number, height: number, k: number, random: boolean): Float32Array {
  const centers = new Float32Array(k * dims);
  for (let c = 0; c < k; c += 1) {
    let index: number;
    if (random) {
      index = Math.floor(Math.random() * count);
    } else {
      const [fx, fy] = FIXED_POINTS[c % FIXED_POINTS.length];
      index = Math.min(count - 1, Math.max(0, Math.round(fy * (height - 1)) * width + Math.round(fx * (width - 1))));
    }
    for (let d = 0; d < dims; d += 1) centers[c * dims + d] = features[index * dims + d];
  }
  return centers;
}

function assignClusters(features: Float32Array, centers: Float32Array, dims: number, k: number, labels: Uint8Array, counts: Uint32Array): number {
  counts.fill(0);
  let total = 0;
  for (let i = 0; i < labels.length; i += 1) {
    const f = i * dims;
    let best = 0;
    let bestDist = Infinity;
    for (let c = 0; c < k; c += 1) {
      const cc = c * dims;
      let dist = 0;
      for (let d = 0; d < dims; d += 1) {
        const diff = features[f + d] - centers[cc + d];
        dist += diff * diff;
      }
      if (dist < bestDist) {
        bestDist = dist;
        best = c;
      }
    }
    labels[i] = best;
    counts[best] += 1;
    total += bestDist;
  }
  return total / Math.max(1, labels.length);
}

function updateCenters(features: Float32Array, centers: Float32Array, dims: number, k: number, labels: Uint8Array, counts: Uint32Array): number {
  const sums = new Float64Array(centers.length);
  for (let i = 0; i < labels.length; i += 1) {
    const label = labels[i];
    const f = i * dims;
    const c = label * dims;
    for (let d = 0; d < dims; d += 1) sums[c + d] += features[f + d];
  }
  let movement = 0;
  for (let c = 0; c < k; c += 1) {
    const cc = c * dims;
    if (!counts[c]) continue;
    for (let d = 0; d < dims; d += 1) {
      const next = sums[cc + d] / counts[c];
      movement += Math.abs(next - centers[cc + d]);
      centers[cc + d] = next;
    }
  }
  return movement;
}

export function runKMeans(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  k: number,
  useXY: boolean,
  xyWeight: number,
  maxIter = 25,
  randomInit = false,
): KMeansResult {
  const { features, dims, count } = buildFeatures(rgba, width, height, useXY, xyWeight);
  const labels = new Uint8Array(count);
  const counts = new Uint32Array(k);
  const centers = initCenters(features, dims, count, width, height, k, randomInit);
  const snapshots: KMeansSnapshot[] = [];
  let movement = 0;
  let distance = 0;
  for (let iter = 1; iter <= maxIter; iter += 1) {
    distance = assignClusters(features, centers, dims, k, labels, counts);
    movement = updateCenters(features, centers, dims, k, labels, counts);
    snapshots.push({
      iter,
      labels: new Uint8Array(labels),
      centers: new Float32Array(centers),
      counts: Array.from(counts),
      movement,
      distance,
    });
    if (movement < 0.35) break;
  }
  return { width, height, dims, useXY, k, snapshots };
}

/* ---------------- 图割：Dinic 最大流 / 最小割 ---------------- */

class Dinic {
  private graph: Array<Array<{ to: number; cap: number; rev: number }>>;
  constructor(n: number) {
    this.graph = Array.from({ length: n }, () => []);
  }
  addEdge(from: number, to: number, cap: number): void {
    this.graph[from].push({ to, cap, rev: this.graph[to].length });
    this.graph[to].push({ to: from, cap: 0, rev: this.graph[from].length - 1 });
  }
  maxFlow(s: number, t: number): number {
    let flow = 0;
    const n = this.graph.length;
    const level = new Int32Array(n);
    const iter = new Int32Array(n);
    // eslint-disable-next-line no-constant-condition
    while (true) {
      level.fill(-1);
      const queue: number[] = [s];
      level[s] = 0;
      let head = 0;
      while (head < queue.length) {
        const v = queue[head++];
        for (const edge of this.graph[v]) {
          if (edge.cap > 0 && level[edge.to] < 0) {
            level[edge.to] = level[v] + 1;
            queue.push(edge.to);
          }
        }
      }
      if (level[t] < 0) return flow;
      iter.fill(0);
      let f = 0;
      const dfs = (v: number, f2: number): number => {
        if (v === t) return f2;
        const edges = this.graph[v];
        for (let i = iter[v]; i < edges.length; i += 1) {
          const edge = edges[i];
          if (edge.cap > 0 && level[v] < level[edge.to]) {
            const d = dfs(edge.to, Math.min(f2, edge.cap));
            if (d > 0) {
              edge.cap -= d;
              this.graph[edge.to][edge.rev].cap += d;
              return d;
            }
          }
          iter[v] = i + 1;
        }
        return 0;
      };
      do {
        f = dfs(s, Infinity);
        flow += f;
      } while (f > 0);
    }
  }
  reachable(s: number): Uint8Array {
    const n = this.graph.length;
    const seen = new Uint8Array(n);
    const queue = [s];
    seen[s] = 1;
    let head = 0;
    while (head < queue.length) {
      const v = queue[head++];
      for (const edge of this.graph[v]) {
        if (edge.cap > 0 && !seen[edge.to]) {
          seen[edge.to] = 1;
          queue.push(edge.to);
        }
      }
    }
    return seen;
  }
}

export interface GraphCutResult {
  labels: Uint8Array; // 1 = 前景（S 侧），0 = 背景（T 侧）
  boundary: Uint8Array; // 割线：两侧标签不同的像素
  objectSeeds: number[];
  bgSeeds: number[];
}

const INF = 1e9;

/** 在低分辨率网格上跑图割最小割。种子为像素索引列表。 */
export function runGraphCut(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  objectSeeds: number[],
  bgSeeds: number[],
  lambda = 14,
): GraphCutResult {
  const count = width * height;
  const S = 0;
  const T = 1;
  const nodeOf = (i: number) => 2 + i;
  const dinic = new Dinic(2 + count);

  // 估计种子颜色均值
  const meanColor = (seeds: number[]): [number, number, number] => {
    if (seeds.length === 0) return [0, 0, 0];
    let r = 0;
    let g = 0;
    let b = 0;
    for (const idx of seeds) {
      r += rgba[idx * 4];
      g += rgba[idx * 4 + 1];
      b += rgba[idx * 4 + 2];
    }
    return [r / seeds.length, g / seeds.length, b / seeds.length];
  };
  const [or2, og, ob] = meanColor(objectSeeds);
  const [br, bg, bb] = meanColor(bgSeeds);

  const distSq = (i: number, mr: number, mg: number, mb: number) => {
    const dr = rgba[i * 4] - mr;
    const dg = rgba[i * 4 + 1] - mg;
    const db = rgba[i * 4 + 2] - mb;
    return dr * dr + dg * dg + db * db;
  };

  const seedSet = new Set<number>();
  objectSeeds.forEach((s) => seedSet.add(s));
  bgSeeds.forEach((s) => seedSet.add(s));

  for (let i = 0; i < count; i += 1) {
    const node = nodeOf(i);
    if (seedSet.has(i)) {
      if (objectSeeds.includes(i)) {
        dinic.addEdge(S, node, INF);
        dinic.addEdge(node, T, 0);
      } else {
        dinic.addEdge(S, node, 0);
        dinic.addEdge(node, T, INF);
      }
    } else {
      const dT = distSq(i, br, bg, bb); // 分到背景（T）的代价 → S→p
      const dS = distSq(i, or2, og, ob); // 分到前景（S）的代价 → p→T
      dinic.addEdge(S, node, dT);
      dinic.addEdge(node, T, dS);
    }
  }
  // 相邻像素 n-link
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      if (x + 1 < width) {
        const j = y * width + (x + 1);
        dinic.addEdge(nodeOf(i), nodeOf(j), lambda);
        dinic.addEdge(nodeOf(j), nodeOf(i), lambda);
      }
      if (y + 1 < height) {
        const j = (y + 1) * width + x;
        dinic.addEdge(nodeOf(i), nodeOf(j), lambda);
        dinic.addEdge(nodeOf(j), nodeOf(i), lambda);
      }
    }
  }
  dinic.maxFlow(S, T);
  const reached = dinic.reachable(S);
  const labels = new Uint8Array(count);
  for (let i = 0; i < count; i += 1) labels[i] = reached[nodeOf(i)] ? 1 : 0;

  const boundary = new Uint8Array(count);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const i = y * width + x;
      const lab = labels[i];
      let isBoundary = false;
      if (x + 1 < width && labels[i + 1] !== lab) isBoundary = true;
      if (y + 1 < height && labels[i + width] !== lab) isBoundary = true;
      boundary[i] = isBoundary ? 1 : 0;
    }
  }
  return { labels, boundary, objectSeeds, bgSeeds };
}

/* ---------------- 分水岭：拓扑浸没 ---------------- */

export interface WatershedResult {
  labels: Int32Array; // 盆地编号，-1 为山脊
  boundary: Uint8Array;
  numBasins: number;
}

export function runWatershed(gradient: Float32Array, width: number, height: number): WatershedResult {
  const count = width * height;
  const order = Array.from({ length: count }, (_, i) => i);
  order.sort((a, b) => gradient[a] - gradient[b]);
  const labels = new Int32Array(count).fill(-1);
  let nextLabel = 0;
  const neighborOffsets = [-1, 1, -width, width];
  const inBounds = (i: number, dir: number) => {
    if (dir === -1) return i % width !== 0;
    if (dir === 1) return i % width !== width - 1;
    return true;
  };
  for (const p of order) {
    const seen = new Set<number>();
    for (const d of neighborOffsets) {
      if (!inBounds(p, d)) continue;
      const n = p + d;
      if (n < 0 || n >= count) continue;
      if (labels[n] >= 0) seen.add(labels[n]);
    }
    const arr = Array.from(seen);
    if (arr.length === 0) {
      labels[p] = nextLabel;
      nextLabel += 1;
    } else if (arr.length === 1) {
      labels[p] = arr[0];
    } else {
      labels[p] = -1; // 山脊
    }
  }
  const boundary = new Uint8Array(count);
  for (let i = 0; i < count; i += 1) boundary[i] = labels[i] < 0 ? 1 : 0;
  return { labels, boundary, numBasins: nextLabel };
}

/** 把小图标签放大渲染到目标上下文（最近邻）。 */
export function paintLabels(
  ctx: CanvasRenderingContext2D,
  labels: Uint8Array | Int8Array | Int32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
  colorOf: (label: number) => string,
): void {
  const scaleX = dstW / srcW;
  const scaleY = dstH / srcH;
  for (let y = 0; y < srcH; y += 1) {
    for (let x = 0; x < srcW; x += 1) {
      const label = labels[y * srcW + x];
      ctx.fillStyle = colorOf(label);
      ctx.fillRect(Math.floor(x * scaleX), Math.floor(y * scaleY), Math.ceil(scaleX), Math.ceil(scaleY));
    }
  }
}

/* ------------------------------------------------------------------ *
 * 掩码后处理分解（gemm → sigmoid → 阈值/ROI）
 * 拆解依据：yolo-seg-onnxruntime-web 的 postProcess_mask（代码 MIT，模型 AGPL，这里只重写算法结构）。
 * ------------------------------------------------------------------ */

/** 原型张量：YOLO11n-seg 输出 [1, 32, 160, 160]，通道优先。 */
export interface PrototypeTensor {
  data: Float32Array;
  channels: number;
  height: number;
  width: number;
  layout: "chw" | "hwc";
}

export interface MaskRoi {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface StridePlan {
  /** 对齐步长，YOLO 默认最大 stride = 32。 */
  stride: number;
  /** 对齐后的网络输入边长。 */
  paddedSize: number;
  /** 原型掩码分辨率 = 对齐边长 / 4。 */
  maskSize: number;
}

export interface MaskPostprocessTrace {
  logits: Float32Array;
  logitsRange: [number, number];
  probabilities: Float32Array;
  binary: Uint8Array;
  roi: MaskRoi;
  roiPixels: number;
  keptPixels: number;
  stride: StridePlan;
}

/**
 * 就近对齐：余数 ≥ stride/2 时向上取整，否则向下取整。
 * 这是参考实现 `divStride(32, w, h)` 的规则，比直接 ceil 更接近原图比例。
 */
export function alignToStride(size: number, stride = 32): number {
  if (!(size > 0) || !(stride > 0)) return 0;
  const remainder = size % stride;
  if (remainder === 0) return size;
  return remainder >= stride / 2 ? size + (stride - remainder) : size - remainder;
}

export function maskStridePlan(inputSize: number, stride = 32, downscale = 4): StridePlan {
  const paddedSize = alignToStride(inputSize, stride);
  return { stride, paddedSize, maskSize: Math.round(paddedSize / downscale) };
}

/** 第一步：每个实例用 32 维系数与共享原型做矩阵乘（等价于 cv.gemm）。 */
export function gemmPrototypes(coeffs: Float32Array, prototype: PrototypeTensor): Float32Array {
  const count = prototype.height * prototype.width;
  const logits = new Float32Array(count);
  const channels = Math.min(coeffs.length, prototype.channels);
  for (let index = 0; index < count; index += 1) {
    let sum = 0;
    for (let channel = 0; channel < channels; channel += 1) {
      const protoIndex = prototype.layout === "chw"
        ? channel * count + index
        : index * prototype.channels + channel;
      sum += coeffs[channel] * prototype.data[protoIndex];
    }
    logits[index] = sum;
  }
  return logits;
}

/** 第二步：逐元素 sigmoid（1 / (1 + exp(-x))）。 */
export function sigmoidMask(values: Float32Array): Float32Array {
  const output = new Float32Array(values.length);
  for (let index = 0; index < values.length; index += 1) {
    output[index] = 1 / (1 + Math.exp(-values[index]));
  }
  return output;
}

/** 第三步：先按 bbox 裁 ROI，再做阈值二值化（与参考实现的顺序一致）。 */
export function thresholdRoi(
  probabilities: Float32Array,
  width: number,
  height: number,
  threshold: number,
  roi: MaskRoi,
): { binary: Uint8Array; roiPixels: number; keptPixels: number } {
  const binary = new Uint8Array(width * height);
  const x1 = Math.max(0, Math.min(width, Math.floor(roi.x1)));
  const y1 = Math.max(0, Math.min(height, Math.floor(roi.y1)));
  const x2 = Math.max(x1, Math.min(width, Math.ceil(roi.x2)));
  const y2 = Math.max(y1, Math.min(height, Math.ceil(roi.y2)));
  let roiPixels = 0;
  let keptPixels = 0;
  for (let y = y1; y < y2; y += 1) {
    for (let x = x1; x < x2; x += 1) {
      roiPixels += 1;
      if (probabilities[y * width + x] >= threshold) {
        binary[y * width + x] = 1;
        keptPixels += 1;
      }
    }
  }
  return { binary, roiPixels, keptPixels };
}

/** 串起三步并记录中间结果，供实验台逐步展示。 */
export function maskPostprocessTrace(
  coeffs: Float32Array,
  prototype: PrototypeTensor,
  options: { threshold: number; roi: MaskRoi; inputSize: number; stride?: number },
): MaskPostprocessTrace {
  const logits = gemmPrototypes(coeffs, prototype);
  let min = Infinity;
  let max = -Infinity;
  logits.forEach((value) => {
    if (value < min) min = value;
    if (value > max) max = value;
  });
  const probabilities = sigmoidMask(logits);
  const { binary, roiPixels, keptPixels } = thresholdRoi(
    probabilities,
    prototype.width,
    prototype.height,
    options.threshold,
    options.roi,
  );
  return {
    logits,
    logitsRange: [Number.isFinite(min) ? min : 0, Number.isFinite(max) ? max : 0],
    probabilities,
    binary,
    roi: options.roi,
    roiPixels,
    keptPixels,
    stride: maskStridePlan(options.inputSize, options.stride ?? 32),
  };
}

/** 掩码坐标 → letterbox 输入坐标：mask 是 1/4 分辨率，需要先乘回输入尺寸。 */
export function maskToInput(maskX: number, maskY: number, plan: StridePlan): [number, number] {
  const scale = plan.paddedSize / Math.max(1, plan.maskSize);
  return [maskX * scale, maskY * scale];
}
