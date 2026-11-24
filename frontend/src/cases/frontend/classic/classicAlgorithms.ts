/**
 * 经典视觉算法（浏览器端）：
 * 1) Hough 直线变换：边缘点投票 → 参数空间累加器 → 峰值抑制 → 直线回投。
 * 2) 二值形态学：结构元素、腐蚀、膨胀、开运算与闭运算。
 * 全部使用 TypedArray 在浏览器内计算，便于逐步展示中间量。
 */

export interface HoughOptions {
  thetaBins?: number;
  rhoStep?: number;
  peakCount?: number;
  minVotes?: number;
  minVoteRatio?: number;
  suppressRho?: number;
  suppressTheta?: number;
}

export interface HoughLine {
  rho: number;
  theta: number; // 角度（度），范围 [0, 180)
  votes: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface HoughResult {
  accum: Uint32Array;
  maxVotes: number;
  thetaBins: number;
  rhoMin: number;
  rhoStep: number;
  peaks: HoughLine[];
  edgeCount: number;
  width: number;
  height: number;
}

/** 将直线 (ρ, θ) 与图像矩形求交，返回落在画布内的线段端点。 */
function lineEndpoints(
  rho: number,
  thetaDeg: number,
  width: number,
  height: number,
): [number, number, number, number] | null {
  const theta = (thetaDeg * Math.PI) / 180;
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  const x0 = rho * cos;
  const y0 = rho * sin;
  const dx = -sin;
  const dy = cos;
  const points: Array<[number, number]> = [];
  const push = (x: number, y: number) => {
    if (x < -0.5 || x > width - 0.5 || y < -0.5 || y > height - 0.5) return;
    if (points.some(([px, py]) => Math.abs(px - x) < 0.5 && Math.abs(py - y) < 0.5)) return;
    points.push([x, y]);
  };
  if (Math.abs(dx) > 1e-9) {
    for (const x of [0, width - 1]) {
      const t = (x - x0) / dx;
      push(x, y0 + t * dy);
    }
  }
  if (Math.abs(dy) > 1e-9) {
    for (const y of [0, height - 1]) {
      const t = (y - y0) / dy;
      push(x0 + t * dx, y);
    }
  }
  if (points.length < 2) return null;
  let best: [number, number, number, number] | null = null;
  let bestLength = -1;
  for (let i = 0; i < points.length; i += 1) {
    for (let j = i + 1; j < points.length; j += 1) {
      const length = Math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1]);
      if (length > bestLength) {
        bestLength = length;
        best = [points[i][0], points[i][1], points[j][0], points[j][1]];
      }
    }
  }
  return best;
}

/** Hough 直线检测：edges 为 0/1 二值边缘图。 */
export function houghLines(
  edges: Uint8Array,
  width: number,
  height: number,
  options: HoughOptions = {},
): HoughResult {
  const thetaBins = options.thetaBins ?? 180;
  const rhoStep = Math.max(1, options.rhoStep ?? 1);
  const peakCount = options.peakCount ?? 8;
  const suppressRho = options.suppressRho ?? 8;
  const suppressTheta = options.suppressTheta ?? 4;
  const rhoMax = Math.ceil(Math.hypot(width, height));
  const rhoMin = -rhoMax;
  const rhoCount = Math.floor((2 * rhoMax) / rhoStep) + 1;
  const accum = new Uint32Array(rhoCount * thetaBins);
  const cosTable = new Float32Array(thetaBins);
  const sinTable = new Float32Array(thetaBins);
  for (let t = 0; t < thetaBins; t += 1) {
    const theta = (t * Math.PI) / thetaBins;
    cosTable[t] = Math.cos(theta);
    sinTable[t] = Math.sin(theta);
  }

  let edgeCount = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (!edges[y * width + x]) continue;
      edgeCount += 1;
      for (let t = 0; t < thetaBins; t += 1) {
        const rho = x * cosTable[t] + y * sinTable[t];
        const row = Math.round((rho - rhoMin) / rhoStep);
        if (row < 0 || row >= rhoCount) continue;
        accum[row * thetaBins + t] += 1;
      }
    }
  }

  let maxVotes = 0;
  for (let i = 0; i < accum.length; i += 1) maxVotes = Math.max(maxVotes, accum[i]);

  // 峰值抑制：按投票数从高到低贪心接受，抑制邻近的 ρ/θ 单元。
  const minVotes = Math.max(
    1,
    options.minVotes ?? Math.round(maxVotes * (options.minVoteRatio ?? 0.35)),
  );
  const candidates: Array<{ row: number; theta: number; votes: number }> = [];
  for (let row = 0; row < rhoCount; row += 1) {
    for (let t = 0; t < thetaBins; t += 1) {
      const votes = accum[row * thetaBins + t];
      if (votes >= minVotes) candidates.push({ row, theta: t, votes });
    }
  }
  candidates.sort((a, b) => b.votes - a.votes || b.theta - a.theta);

  const peaks: HoughLine[] = [];
  for (const candidate of candidates) {
    if (peaks.length >= peakCount) break;
    const thetaDeg = (candidate.theta * 180) / thetaBins;
    const rho = rhoMin + candidate.row * rhoStep;
    const suppressed = peaks.some((peak) => {
      const dTheta = Math.abs(peak.theta - thetaDeg);
      const circular = Math.min(dTheta, 180 - dTheta);
      return Math.abs(peak.rho - rho) <= suppressRho && circular <= suppressTheta;
    });
    if (suppressed) continue;
    const segment = lineEndpoints(rho, thetaDeg, width, height);
    if (!segment) continue;
    peaks.push({
      rho: Math.round(rho * 10) / 10,
      theta: Math.round(thetaDeg * 10) / 10,
      votes: candidate.votes,
      x1: segment[0],
      y1: segment[1],
      x2: segment[2],
      y2: segment[3],
    });
  }

  return {
    accum,
    maxVotes,
    thetaBins,
    rhoMin,
    rhoStep,
    peaks,
    edgeCount,
    width,
    height,
  };
}

export type StructShape = "rect" | "ellipse" | "cross";

export interface StructElement {
  width: number;
  height: number;
  data: Uint8Array;
}

/** 生成奇数尺寸的结构元素：矩形、椭圆与十字。 */
export function structuringElement(shape: StructShape, size: number): StructElement {
  const side = Math.max(1, Math.round(size) | 1);
  const half = (side - 1) / 2;
  const data = new Uint8Array(side * side);
  for (let y = 0; y < side; y += 1) {
    for (let x = 0; x < side; x += 1) {
      let on = true;
      if (shape === "ellipse" && half > 0) {
        const nx = (x - half) / half;
        const ny = (y - half) / half;
        on = nx * nx + ny * ny <= 1.0001;
      } else if (shape === "cross") {
        on = x === half || y === half;
      }
      data[y * side + x] = on ? 1 : 0;
    }
  }
  return { width: side, height: side, data };
}

/** 灰度图 → 二值图，threshold 为 0~255。 */
export function binaryFromGray(
  gray: Float32Array,
  width: number,
  height: number,
  threshold: number,
  invert = false,
): Uint8Array {
  const out = new Uint8Array(width * height);
  for (let i = 0; i < out.length; i += 1) {
    const foreground = gray[i] > threshold;
    out[i] = foreground !== invert ? 1 : 0;
  }
  return out;
}

/** 单次腐蚀或膨胀；边界外按背景处理。 */
export function morphPass(
  binary: Uint8Array,
  width: number,
  height: number,
  element: StructElement,
  op: "erode" | "dilate",
): Uint8Array {
  const out = new Uint8Array(binary.length);
  const cx = Math.floor(element.width / 2);
  const cy = Math.floor(element.height / 2);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = op === "erode" ? 1 : 0;
      for (let ey = 0; ey < element.height && (op === "erode" ? value === 1 : value === 0); ey += 1) {
        for (let ex = 0; ex < element.width; ex += 1) {
          if (!element.data[ey * element.width + ex]) continue;
          const nx = x + ex - cx;
          const ny = y + ey - cy;
          const neighbor = nx >= 0 && nx < width && ny >= 0 && ny < height ? binary[ny * width + nx] : 0;
          if (op === "erode" && neighbor === 0) {
            value = 0;
            break;
          }
          if (op === "dilate" && neighbor === 1) {
            value = 1;
            break;
          }
        }
      }
      out[y * width + x] = value;
    }
  }
  return out;
}

export type MorphOp = "erode" | "dilate" | "open" | "close";

export interface MorphStage {
  title: string;
  data: Uint8Array;
  count: number;
}

export interface MorphResult {
  result: Uint8Array;
  stages: MorphStage[];
  element: StructElement;
}

const countForeground = (data: Uint8Array) => data.reduce((sum, value) => sum + (value ? 1 : 0), 0);

/** 按运算类型组合腐蚀/膨胀，并记录可展示的中间阶段。 */
export function applyMorphology(
  binary: Uint8Array,
  width: number,
  height: number,
  op: MorphOp,
  element: StructElement,
  iterations = 1,
): MorphResult {
  const rounds = Math.max(1, Math.round(iterations));
  const stages: MorphStage[] = [{ title: "二值输入", data: binary, count: countForeground(binary) }];

  let working = binary;
  const run = (kind: "erode" | "dilate") => {
    for (let i = 0; i < rounds; i += 1) {
      working = morphPass(working, width, height, element, kind);
    }
    return working;
  };
  const snapshot = (title: string, data: Uint8Array): Uint8Array => {
    stages.push({ title, data, count: countForeground(data) });
    return data;
  };

  let result: Uint8Array;
  if (op === "erode") {
    result = snapshot("腐蚀", run("erode"));
  } else if (op === "dilate") {
    result = snapshot("膨胀", run("dilate"));
  } else if (op === "open") {
    const eroded = snapshot("腐蚀", run("erode"));
    working = eroded;
    result = snapshot("膨胀（开运算结果）", run("dilate"));
  } else {
    const dilated = snapshot("膨胀", run("dilate"));
    working = dilated;
    result = snapshot("腐蚀（闭运算结果）", run("erode"));
  }

  return { result, stages, element };
}
