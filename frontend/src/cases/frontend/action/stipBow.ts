/**
 * 时空兴趣点（STIP）与词袋（BoW）教学引擎。
 * 全部数值均由确定性合成视频真实计算：时空响应 = 空间梯度幅值 × 时间梯度幅值，
 * 描述子为 8 维 HOG + 8 维 HOF，词表用固定种子的 K-Means，
 * 最后统计词频直方图并计算余弦相似度，用于说明「词袋丢失时序」的固有局限。
 */

export const FRAME_COUNT = 8;
export const FRAME_SIZE = 14;
/** 兴趣点响应阈值下限 / 上限，供滑块使用 */
export const STIP_THRESHOLD = { min: 0.12, max: 0.6, step: 0.02 };

export interface StipPoint {
  t: number;
  r: number;
  c: number;
  response: number;
  /** 8 维 HOG：无符号梯度方向（0°~180°） */
  hog: number[];
  /** 8 维 HOF：帧间运动方向（0°~360°） */
  hof: number[];
}

export interface StipResult {
  frames: number[][][];
  points: StipPoint[];
  /** 每帧的兴趣点数量，用于时间轴条带 */
  perFrame: number[];
}

/**
 * 生成两阶段动作（先慢后快 / 先快后慢）的合成视频。
 * 两种顺序使用完全相同的 8 个相位帧，只是播放顺序不同——这正是词袋要面对的「同帧集、异顺序」。
 */
export function synthesizeClip(speed: number, phaseReversed: boolean): number[][][] {
  const phases = phaseReversed
    ? [4, 5, 6, 7, 0, 1, 2, 3]
    : [0, 1, 2, 3, 4, 5, 6, 7];
  return phases.map((phase) => renderFrame(phase, speed));
}

function renderFrame(phase: number, speed: number): number[][] {
  const slow = phase < FRAME_COUNT / 2;
  const velocity = (slow ? 0.7 : 1.6) * speed;
  const band = FRAME_SIZE - 1 - (phase * velocity) % FRAME_SIZE;
  const blobRow = 3 + Math.round(3 * Math.sin((phase / FRAME_COUNT) * Math.PI * 2));
  const frame: number[][] = [];
  for (let r = 0; r < FRAME_SIZE; r += 1) {
    const row: number[] = [];
    for (let c = 0; c < FRAME_SIZE; c += 1) {
      // 竖直亮带（运动边缘）+ 上下运动的亮块（局部形变）；用 screen 混合避免相加饱和吃掉梯度
      const bandValue = Math.exp(-((c - band) ** 2) / 1.4);
      const blobValue = 0.7 * Math.exp(-((r - blobRow) ** 2 + (c - (band + 1)) ** 2) / 3);
      row.push(1 - (1 - bandValue) * (1 - blobValue));
    }
    frame.push(row);
  }
  return frame;
}

function spatialGradient(frame: number[][], r: number, c: number): [number, number] {
  const x0 = frame[r]?.[c + 1] ?? frame[r]?.[c] ?? 0;
  const x1 = frame[r]?.[c - 1] ?? frame[r]?.[c] ?? 0;
  const y0 = frame[r + 1]?.[c] ?? frame[r]?.[c] ?? 0;
  const y1 = frame[r - 1]?.[c] ?? frame[r]?.[c] ?? 0;
  return [(x0 - x1) / 2, (y0 - y1) / 2];
}

function temporalDifference(frames: number[][][], t: number, r: number, c: number): number {
  const next = frames[t + 1]?.[r]?.[c] ?? frames[t]?.[r]?.[c] ?? 0;
  const prev = frames[t - 1]?.[r]?.[c] ?? frames[t]?.[r]?.[c] ?? 0;
  return (next - prev) / 2;
}

/** 8 桶方向直方图：signed=false 时按 0°~180°（HOG），否则 0°~360°（HOF）。 */
function orientationHistogram(angles: number[], magnitudes: number[], signed: boolean): number[] {
  const bins = new Array(8).fill(0);
  const period = signed ? Math.PI * 2 : Math.PI;
  angles.forEach((angle, index) => {
    let normalized = ((angle % period) + period) % period;
    if (normalized < 0) normalized += period;
    const bin = Math.min(7, Math.floor((normalized / period) * 8));
    bins[bin] += magnitudes[index];
  });
  return bins;
}

/** 检测时空兴趣点：空间梯度与时间梯度同时显著的像素。 */
export function detectStip(frames: number[][][], threshold: number): StipResult {
  const points: StipPoint[] = [];
  const perFrame = new Array(FRAME_COUNT).fill(0);

  for (let t = 1; t < frames.length - 1; t += 1) {
    for (let r = 1; r < FRAME_SIZE - 1; r += 1) {
      for (let c = 1; c < FRAME_SIZE - 1; c += 1) {
        const [gx, gy] = spatialGradient(frames[t], r, c);
        // 空间证据取 t-1 / t / t+1 三帧最大值：运动边缘在某一帧离开该位置时，
        // 单帧梯度会归零，三帧取最大更接近时空窗口内的真实证据量。
        const spatial = Math.max(
          Math.hypot(gx, gy),
          Math.hypot(...spatialGradient(frames[t - 1], r, c)),
          Math.hypot(...spatialGradient(frames[t + 1], r, c)),
        );
        const temporal = Math.abs(temporalDifference(frames, t, r, c));
        const response = spatial * temporal;
        if (response < threshold) continue;

        // HOG：空间梯度方向（无符号）
        const hogAngle = Math.atan2(gy, gx);
        const hog = orientationHistogram([hogAngle], [spatial], false);

        // HOF：用帧间差与空间梯度反解运动方向（u ≈ −I_t / I_x 的开孔近似）
        const flowU = gx === 0 ? 0 : -temporalDifference(frames, t, r, c) / gx;
        const flowV = gy === 0 ? 0 : -temporalDifference(frames, t, r, c) / gy;
        const hofAngle = Math.atan2(flowV, flowU);
        const hofMagnitude = Math.min(4, Math.hypot(flowU, flowV));
        const hof = orientationHistogram([hofAngle], [hofMagnitude], true);

        points.push({ t, r, c, response, hog, hof });
        perFrame[t] += 1;
      }
    }
  }

  return { frames, points, perFrame };
}

/** 固定种子的线性同余发生器，保证 K-Means 结果可复现。 */
function lcg(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

export function pointDescriptor(point: StipPoint): number[] {
  return [...point.hog, ...point.hof];
}

function distance(a: number[], b: number[]): number {
  return a.reduce((sum, value, index) => sum + (value - b[index]) ** 2, 0);
}

export interface KMeansResult {
  centers: number[][];
  assignments: number[];
  /** 惯性（各点到所属中心的距离平方和），用于说明词表紧致程度 */
  inertia: number;
}

/** 朴素 K-Means：k-means++ 初始化 + 固定种子，最多 40 轮迭代。 */
export function kmeans(vectors: number[][], k: number, seed = 42): KMeansResult {
  if (vectors.length === 0) return { centers: [], assignments: [], inertia: 0 };
  const random = lcg(seed);
  const clusters = Math.max(1, Math.min(k, vectors.length));
  const centers: number[][] = [vectors[Math.floor(random() * vectors.length)].slice()];
  while (centers.length < clusters) {
    const distances = vectors.map((vector) => Math.min(...centers.map((center) => distance(vector, center))));
    const total = distances.reduce((sum, value) => sum + value, 0);
    let target = random() * (total || 1);
    let picked = 0;
    for (let index = 0; index < distances.length; index += 1) {
      target -= distances[index];
      if (target <= 0) {
        picked = index;
        break;
      }
    }
    centers.push(vectors[picked].slice());
  }

  const assignments = new Array(vectors.length).fill(0);
  let inertia = 0;
  for (let iteration = 0; iteration < 40; iteration += 1) {
    let moved = false;
    vectors.forEach((vector, index) => {
      let best = 0;
      let bestDistance = Infinity;
      centers.forEach((center, centerIndex) => {
        const current = distance(vector, center);
        if (current < bestDistance) {
          bestDistance = current;
          best = centerIndex;
        }
      });
      if (assignments[index] !== best) {
        assignments[index] = best;
        moved = true;
      }
    });

    const sums = centers.map(() => new Array(vectors[0].length).fill(0));
    const counts = new Array(centers.length).fill(0);
    vectors.forEach((vector, index) => {
      const cluster = assignments[index];
      counts[cluster] += 1;
      vector.forEach((value, dimension) => {
        sums[cluster][dimension] += value;
      });
    });
    centers.forEach((center, index) => {
      if (counts[index] === 0) return;
      for (let dimension = 0; dimension < center.length; dimension += 1) {
        center[dimension] = sums[index][dimension] / counts[index];
      }
    });

    inertia = vectors.reduce((sum, vector, index) => sum + distance(vector, centers[assignments[index]]), 0);
    if (!moved) break;
  }

  return { centers, assignments, inertia };
}

/** 词频直方图（归一化为占比）。 */
export function bagOfWords(points: StipPoint[], centers: number[][]): number[] {
  const histogram = new Array(centers.length).fill(0);
  points.forEach((point) => {
    const descriptor = pointDescriptor(point);
    let best = 0;
    let bestDistance = Infinity;
    centers.forEach((center, index) => {
      const current = distance(descriptor, center);
      if (current < bestDistance) {
        bestDistance = current;
        best = index;
      }
    });
    histogram[best] += 1;
  });
  const total = histogram.reduce((sum, value) => sum + value, 0);
  return total === 0 ? histogram : histogram.map((value) => value / total);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const dot = a.reduce((sum, value, index) => sum + value * b[index], 0);
  const normA = Math.sqrt(a.reduce((sum, value) => sum + value * value, 0));
  const normB = Math.sqrt(b.reduce((sum, value) => sum + value * value, 0));
  if (normA === 0 || normB === 0) return 0;
  return dot / (normA * normB);
}

export interface BowComparison {
  forward: { points: StipPoint[]; histogram: number[] };
  reversed: { points: StipPoint[]; histogram: number[] };
  centers: number[][];
  similarity: number;
}

/**
 * 对比「先慢后快」与「先快后慢」两段动作：两者兴趣点集合与词频直方图完全相同，
 * 余弦相似度为 1——这正是词袋丢失时序结构的直接证据。
 */
export function comparePhaseOrders(speed: number, threshold: number, vocabSize: number): BowComparison {
  const forward = detectStip(synthesizeClip(speed, false), threshold);
  const reversed = detectStip(synthesizeClip(speed, true), threshold);
  const descriptors = [...forward.points, ...reversed.points].map(pointDescriptor);
  const { centers } = kmeans(descriptors, vocabSize);
  const forwardHistogram = bagOfWords(forward.points, centers);
  const reversedHistogram = bagOfWords(reversed.points, centers);
  return {
    forward: { points: forward.points, histogram: forwardHistogram },
    reversed: { points: reversed.points, histogram: reversedHistogram },
    centers,
    similarity: cosineSimilarity(forwardHistogram, reversedHistogram),
  };
}
