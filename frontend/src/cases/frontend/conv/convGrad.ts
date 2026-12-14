/**
 * CNN 梯度数值实验室：固定 4×4 输入、3×3 卷积核，逐步回放前向 / 反向 / 参数更新。
 * 与参考站 conv_gradient_lab.js 对齐：重点展示 dK 与 dX 的 scatter-add 累加。
 */

export type MatrixName = "X" | "K" | "Z" | "dZ" | "dK" | "dX" | "Knew";

export interface GradMatrices {
  X: number[][];
  K: number[][];
  Z: number[][];
  dZ: number[][];
  dK: number[][];
  dX: number[][];
  db: number;
  Knew: number[][];
  bnew: number;
}

export interface GradStep {
  title: string;
  desc: string;
  latex: string;
  fallback: string;
  /** 高亮单元格，键为矩阵名，值为 "r,c" 列表 */
  highlight: Partial<Record<MatrixName, string[]>>;
  highlightDb?: boolean;
  highlightB?: boolean;
  matrices: GradMatrices;
  /** 当前 3×3 感受野在 X 上的左上角；前向 / 反向模式用于滑窗动画 */
  window?: { row: number; col: number };
  /** 前向的逐项乘积进度；乘积面板按 shown 逐项揭示 */
  products?: { values: number[]; shown: number; sum: number };
}

export const X = [
  [1.0, 0.2, -0.5, 0.7],
  [0.3, 1.2, 0.0, -0.2],
  [0.8, -0.4, 0.6, 1.1],
  [-0.1, 0.5, 0.9, -0.3],
];
export const K = [
  [0.25, -0.1, 0.35],
  [0.4, 0.15, -0.2],
  [-0.3, 0.5, 0.1],
];
export const BIAS = 0.05;
export const LR = 0.1;
export const dZ = [
  [0.42, -0.18],
  [0.31, 0.27],
];

const clone = (m: number[][]): number[][] => m.map((r) => r.slice());
const zeros = (r: number, c: number): number[][] => Array.from({ length: r }, () => new Array(c).fill(0));
const f = (n: number) => (Number.isInteger(n) ? n.toFixed(0) : n.toFixed(3));

function snapshot(partial: Partial<GradMatrices>): GradMatrices {
  return {
    X: clone(X),
    K: clone(K),
    Z: partial.Z ? clone(partial.Z) : zeros(2, 2),
    dZ: clone(dZ),
    dK: partial.dK ? clone(partial.dK) : zeros(3, 3),
    dX: partial.dX ? clone(partial.dX) : zeros(4, 4),
    db: partial.db ?? 0,
    Knew: partial.Knew ? clone(partial.Knew) : clone(K),
    bnew: partial.bnew ?? BIAS,
  };
}

/** 完整前向：Z[i,j] = Σ X[i+u,j+v]·K[u,v] + b */
export function computeForward(): number[][] {
  const Z = zeros(2, 2);
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      let sum = 0;
      for (let u = 0; u < 3; u += 1) {
        for (let v = 0; v < 3; v += 1) {
          sum += X[i + u][j + v] * K[u][v];
        }
      }
      Z[i][j] = sum + BIAS;
    }
  }
  return Z;
}

/** 完整反向：dK / dX / db */
export function computeBackward(): { dK: number[][]; dX: number[][]; db: number } {
  const dK = zeros(3, 3);
  const dX = zeros(4, 4);
  let db = 0;
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      const g = dZ[i][j];
      for (let u = 0; u < 3; u += 1) {
        for (let v = 0; v < 3; v += 1) {
          dK[u][v] += X[i + u][j + v] * g;
          dX[i + u][j + v] += K[u][v] * g;
        }
      }
      db += g;
    }
  }
  return { dK, dX, db };
}

const cell = (r: number, c: number) => `${r},${c}`;

export function buildForwardSteps(): GradStep[] {
  const steps: GradStep[] = [];
  const Z = zeros(2, 2);
  // 行优先展开一个感受野的 9 个乘积，供乘积面板逐项揭示。
  const productsAt = (i: number, j: number): number[] => {
    const values: number[] = [];
    for (let u = 0; u < 3; u += 1) {
      for (let v = 0; v < 3; v += 1) values.push(X[i + u][j + v] * K[u][v]);
    }
    return values;
  };
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      const products = productsAt(i, j);
      steps.push({
        title: `计算输出 Z[${i},${j}]`,
        desc: `取输入 X 中以 (${i},${j}) 为左上角的 3×3 感受野，与卷积核 K 逐元素相乘再求和，最后加偏置 b=${BIAS}。`,
        latex: `Z[${i},${j}] = \\sum_{u,v} X[${i}+u,${j}+v]\\cdot K[u,v] + b`,
        fallback: `Z[${i},${j}] = Σ X·K + b`,
        highlight: { Z: [cell(i, j)] },
        matrices: snapshot({ Z }),
        window: { row: i, col: j },
        products: { values: products, shown: 0, sum: 0 },
      });
      const patchX: string[] = [];
      const patchK: string[] = [];
      for (let u = 0; u < 3; u += 1) {
        for (let v = 0; v < 3; v += 1) {
          patchX.push(cell(i + u, j + v));
          patchK.push(cell(u, v));
        }
      }
      steps.push({
        title: "感受野与卷积核对齐",
        desc: "高亮区域是本次卷积参与计算的 9 个输入与 9 个权重。",
        latex: "X_{patch} \\odot K",
        fallback: "X_patch ⊙ K",
        highlight: { X: patchX, K: patchK },
        matrices: snapshot({ Z }),
        window: { row: i, col: j },
        products: { values: products, shown: 0, sum: 0 },
      });
      let sum = 0;
      for (let u = 0; u < 3; u += 1) {
        for (let v = 0; v < 3; v += 1) {
          const product = X[i + u][j + v] * K[u][v];
          sum += product;
          steps.push({
            title: `X[${i + u},${j + v}] × K[${u},${v}] = ${f(product)}`,
            desc: `累加到部分和：当前 Σ = ${f(sum)}。`,
            latex: `X[${i + u},${j + v}]\\cdot K[${u},${v}] = ${f(product)}`,
            fallback: `X·K = ${f(product)}`,
            highlight: { X: [cell(i + u, j + v)], K: [cell(u, v)] },
            matrices: snapshot({ Z }),
            window: { row: i, col: j },
            products: { values: products, shown: u * 3 + v + 1, sum },
          });
        }
      }
      Z[i][j] = sum + BIAS;
      steps.push({
        title: `写入 Z[${i},${j}] = ${f(sum)} + ${BIAS} = ${f(Z[i][j])}`,
        desc: "部分和加偏置后写入输出特征图对应位置。",
        latex: `Z[${i},${j}] = ${f(sum)} + ${BIAS} = ${f(Z[i][j])}`,
        fallback: `Z[${i},${j}] = ${f(Z[i][j])}`,
        highlight: { Z: [cell(i, j)] },
        matrices: snapshot({ Z }),
        window: { row: i, col: j },
        products: { values: products, shown: 9, sum },
      });
    }
  }
  return steps;
}

export function buildBackwardSteps(): GradStep[] {
  const steps: GradStep[] = [];
  const Z = computeForward();
  const dK = zeros(3, 3);
  const dX = zeros(4, 4);
  let db = 0;
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      const g = dZ[i][j];
      steps.push({
        title: `取上游梯度 dZ[${i},${j}] = ${f(g)}`,
        desc: "反向传播从输出梯度出发，把误差分摊到卷积核（dK）、偏置（db）和输入（dX）。",
        latex: `dZ[${i},${j}] = ${f(g)}`,
        fallback: `dZ = ${f(g)}`,
        highlight: { dZ: [cell(i, j)] },
        matrices: snapshot({ Z, dK, dX, db }),
        window: { row: i, col: j },
      });
      for (let u = 0; u < 3; u += 1) {
        for (let v = 0; v < 3; v += 1) {
          const contrib = X[i + u][j + v] * g;
          dK[u][v] += contrib;
          steps.push({
            title: `dK[${u},${v}] += X[${i + u},${j + v}]·dZ = ${f(contrib)} → ${f(dK[u][v])}`,
            desc: "卷积核梯度 = 输入 patch 与上游梯度的相关；重叠位置会累加（scatter-add）。",
            latex: `dK[${u},${v}] \\mathrel{+}= X[${i + u},${j + v}]\\cdot dZ[${i},${j}]`,
            fallback: `dK += X·dZ`,
            highlight: { dK: [cell(u, v)], X: [cell(i + u, j + v)] },
            matrices: snapshot({ Z, dK, dX, db }),
            window: { row: i, col: j },
          });
        }
      }
      db += g;
      steps.push({
        title: `db += dZ[${i},${j}] → ${f(db)}`,
        desc: "偏置梯度直接等于上游梯度之和。",
        latex: "db = \\sum_{i,j} dZ[i,j]",
        fallback: "db = Σ dZ",
        highlight: {},
        highlightDb: true,
        matrices: snapshot({ Z, dK, dX, db }),
        window: { row: i, col: j },
      });
      for (let u = 0; u < 3; u += 1) {
        for (let v = 0; v < 3; v += 1) {
          const contrib = K[u][v] * g;
          dX[i + u][j + v] += contrib;
          steps.push({
            title: `dX[${i + u},${j + v}] += K[${u},${v}]·dZ = ${f(contrib)} → ${f(dX[i + u][j + v])}`,
            desc: "输入梯度 = 卷积核翻转后与上游梯度做卷积；同一输入被多个输出共享时梯度累加，这正是 dX 重叠区数值较大的原因。",
            latex: `dX[${i + u},${j + v}] \\mathrel{+}= K[${u},${v}]\\cdot dZ[${i},${j}]`,
            fallback: `dX += K·dZ`,
            highlight: { dX: [cell(i + u, j + v)], K: [cell(u, v)] },
            matrices: snapshot({ Z, dK, dX, db }),
            window: { row: i, col: j },
          });
        }
      }
    }
  }
  return steps;
}

export function buildUpdateSteps(): GradStep[] {
  const steps: GradStep[] = [];
  const Z = computeForward();
  const { dK, dX, db } = computeBackward();
  const Knew = clone(K);
  let bnew = BIAS;
  steps.push({
    title: "准备更新参数",
    desc: "dK 与 db 已由反向传播求得；dX 不是参数，仅用于继续向上一层传播，不参与更新。",
    latex: `dK = \\begin{bmatrix}${dK.map((r) => r.map(f).join(" & ")).join(" \\\\ ")}\\end{bmatrix},\\quad db = ${f(db)}`,
    fallback: `dK 已求得，db = ${f(db)}`,
    highlight: { dK: ["0,0", "0,1", "0,2", "1,0", "1,1", "1,2", "2,0", "2,1", "2,2"] },
    highlightDb: true,
    matrices: snapshot({ Z, dK, dX, db, Knew, bnew }),
  });
  for (let u = 0; u < 3; u += 1) {
    for (let v = 0; v < 3; v += 1) {
      const delta = LR * dK[u][v];
      Knew[u][v] = K[u][v] - delta;
      steps.push({
        title: `K[${u},${v}] ← ${f(K[u][v])} − ${LR}×${f(dK[u][v])} = ${f(Knew[u][v])}`,
        desc: "沿负梯度方向更新权重；学习率 η 控制每步移动幅度。",
        latex: `K[${u},${v}] \\leftarrow K[${u},${v}] - \\eta\\cdot dK[${u},${v}]`,
        fallback: `K ← K − η·dK`,
        highlight: { Knew: [cell(u, v)] },
        matrices: snapshot({ Z, dK, dX, db, Knew: clone(Knew), bnew }),
      });
    }
  }
  bnew = BIAS - LR * db;
  steps.push({
    title: `b ← ${BIAS} − ${LR}×${f(db)} = ${f(bnew)}`,
    desc: "偏置同样沿负梯度更新。",
    latex: "b \\leftarrow b - \\eta\\cdot db",
    fallback: "b ← b − η·db",
    highlight: {},
    highlightB: true,
    matrices: snapshot({ Z, dK, dX, db, Knew, bnew }),
  });
  return steps;
}

export type GradMode = "forward" | "backward" | "update";

export function buildSteps(mode: GradMode): GradStep[] {
  if (mode === "forward") return buildForwardSteps();
  if (mode === "backward") return buildBackwardSteps();
  return buildUpdateSteps();
}

/** 矩阵全局最大绝对值，用于发散色阶归一化。 */
export function matricesMaxAbs(m: GradMatrices): number {
  let max = 0;
  const all = [m.X, m.K, m.Z, m.dZ, m.dK, m.dX, m.Knew];
  for (const mat of all) {
    for (const row of mat) for (const v of row) max = Math.max(max, Math.abs(v));
  }
  max = Math.max(max, Math.abs(m.db), Math.abs(m.bnew));
  return max || 1;
}
