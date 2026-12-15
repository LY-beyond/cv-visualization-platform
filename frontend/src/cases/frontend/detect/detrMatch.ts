/**
 * 第三代检测器实验台引擎（第5章 · DETR 的集合预测 vs 锚框 + NMS）。
 *
 * 同一组 8 个候选框上真实执行两种后处理：
 * - 锚框路线：按类别逐类做贪心 NMS，统计保留框、重复框与 GT 覆盖；
 * - 集合预测路线：把「查询—真值」的 1−IoU 作为代价，用匈牙利算法求全局最优一对一分配，
 *   未匹配的查询直接判为 no-object（背景），因此结构上不可能输出重复框。
 *
 * 候选框是固定的教学数据（确定性），NMS / 匈牙利 / IoU 计算全部真实可复算。
 */

export type BoxTuple = [number, number, number, number];

export interface GroundTruthBox {
  id: string;
  label: string;
  box: BoxTuple;
}

export interface PredictionBox {
  id: string;
  label: string;
  score: number;
  box: BoxTuple;
  /** 预测类别是否与该框重叠最大的真值同类。 */
  sameClass: boolean;
}

export interface DetectionSet {
  groundTruth: GroundTruthBox[];
  predictions: PredictionBox[];
}

export function iouTuple(a: BoxTuple, b: BoxTuple): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const intersection = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
  return union > 0 ? intersection / union : 0;
}

/** 判定「重复框」使用的 IoU 阈值（与课程里 COCO 的 0.5 保持一致）。 */
export const DUPLICATE_IOU = 0.5;
/** no-object 查询的代价：低于它才值得把查询分配给某个真值。 */
export const NO_OBJECT_COST = 0.7;
/** 类别不一致时叠加的代价惩罚。 */
export const CLASS_PENALTY = 0.4;

const GROUND_TRUTH: GroundTruthBox[] = [
  { id: "G1", label: "行人", box: [30, 60, 96, 196] },
  { id: "G2", label: "自行车", box: [128, 124, 246, 204] },
  { id: "G3", label: "小狗", box: [206, 28, 276, 104] },
];

const RAW_PREDICTIONS: { id: string; label: string; score: number; box: BoxTuple }[] = [
  { id: "P1", label: "行人", score: 0.95, box: [33, 63, 98, 192] },
  { id: "P2", label: "行人", score: 0.83, box: [27, 57, 92, 200] },
  { id: "P3", label: "自行车", score: 0.9, box: [132, 121, 242, 208] },
  { id: "P4", label: "自行车", score: 0.72, box: [142, 132, 230, 198] },
  { id: "P5", label: "小狗", score: 0.87, box: [211, 33, 272, 99] },
  { id: "P6", label: "小狗", score: 0.66, box: [8, 8, 58, 38] },
  { id: "P7", label: "猫", score: 0.58, box: [204, 25, 279, 101] },
  { id: "P8", label: "自行车", score: 0.53, box: [150, 140, 252, 212] },
];

/**
 * 固定的检测候选集：3 个真值框 + 8 个候选框。
 * 其中 P1/P3/P5 接近真值，P2/P4/P8 是同类别重复框，P7 是「框对了但类别错了」的重复框，
 * P6 是背景误检。
 */
export function syntheticDetections(): DetectionSet {
  return {
    groundTruth: GROUND_TRUTH.map((item) => ({ ...item, box: [...item.box] as BoxTuple })),
    predictions: RAW_PREDICTIONS.map((item) => {
      let best = { iou: 0, label: "" };
      for (const truth of GROUND_TRUTH) {
        const value = iouTuple(item.box, truth.box);
        if (value > best.iou) best = { iou: value, label: truth.label };
      }
      return {
        ...item,
        box: [...item.box] as BoxTuple,
        sameClass: best.iou > 0 && best.label === item.label,
      };
    }),
  };
}

export interface NmsOptions {
  iouThreshold: number;
  /** 是否按类别独立抑制（主流检测器的默认做法）。 */
  classAware?: boolean;
}

export interface NmsResult {
  /** 保留的预测索引（按分数降序）。 */
  kept: number[];
  /** 被抑制的预测索引。 */
  suppressed: number[];
  suppressedCount: number;
  /** 保留框中「同一真值被保留多次」的多余数量。 */
  duplicateCount: number;
  /** 被至少一个保留框覆盖（IoU > 0.5）的真值数量。 */
  coveredGt: number;
}

/** 贪心 NMS：分数降序扫描，与已保留的同类别框 IoU 超过阈值即抑制。 */
export function greedyNms(predictions: PredictionBox[], { iouThreshold, classAware = true }: NmsOptions): NmsResult {
  const order = predictions
    .map((prediction, index) => ({ prediction, index }))
    .sort((a, b) => b.prediction.score - a.prediction.score || a.index - b.index);
  const kept: number[] = [];
  const suppressed: number[] = [];
  for (const { prediction, index } of order) {
    const overlapped = kept.some((other) => {
      const otherPrediction = predictions[other];
      if (classAware && otherPrediction.label !== prediction.label) return false;
      return iouTuple(prediction.box, otherPrediction.box) > iouThreshold;
    });
    if (overlapped) suppressed.push(index);
    else kept.push(index);
  }
  const truth = syntheticDetections().groundTruth;
  let duplicateCount = 0;
  let coveredGt = 0;
  for (const item of truth) {
    const hits = kept.filter((index) => iouTuple(predictions[index].box, item.box) > DUPLICATE_IOU).length;
    if (hits > 0) coveredGt += 1;
    duplicateCount += Math.max(0, hits - 1);
  }
  return { kept, suppressed, suppressedCount: suppressed.length, duplicateCount, coveredGt };
}

/**
 * 匈牙利算法（e-maxx 势能版）求最小代价完美匹配，O(n³)。
 * 返回长度为行数的数组，assignment[row] = 列号；行多于列时内部转置后再映射回来。
 */
export function hungarian(cost: number[][]): number[] {
  const rows = cost.length;
  if (rows === 0) return [];
  const cols = cost[0].length;
  if (cols === 0) return new Array<number>(rows).fill(-1);
  if (cols < rows) {
    const transposed = Array.from({ length: cols }, (_, column) =>
      Array.from({ length: rows }, (_, row) => cost[row][column]),
    );
    const transposedAssignment = solveAssignment(transposed);
    const result = new Array<number>(rows).fill(-1);
    transposedAssignment.forEach((column, row) => {
      if (column >= 0) result[column] = row;
    });
    return result;
  }
  return solveAssignment(cost);
}

/** 内部求解器：要求列数 ≥ 行数。返回每行分配到的列号。 */
function solveAssignment(cost: number[][]): number[] {
  const rows = cost.length;
  const cols = cost[0].length;
  const u = new Array<number>(rows + 1).fill(0);
  const v = new Array<number>(cols + 1).fill(0);
  const matchOfColumn = new Array<number>(cols + 1).fill(0);
  const way = new Array<number>(cols + 1).fill(0);
  for (let row = 1; row <= rows; row += 1) {
    matchOfColumn[0] = row;
    let column0 = 0;
    const minValue = new Array<number>(cols + 1).fill(Number.POSITIVE_INFINITY);
    const used = new Array<boolean>(cols + 1).fill(false);
    do {
      used[column0] = true;
      const currentRow = matchOfColumn[column0];
      let delta = Number.POSITIVE_INFINITY;
      let column1 = 0;
      for (let column = 1; column <= cols; column += 1) {
        if (used[column]) continue;
        const reduced = cost[currentRow - 1][column - 1] - u[currentRow] - v[column];
        if (reduced < minValue[column]) {
          minValue[column] = reduced;
          way[column] = column0;
        }
        if (minValue[column] < delta) {
          delta = minValue[column];
          column1 = column;
        }
      }
      for (let column = 0; column <= cols; column += 1) {
        if (used[column]) {
          u[matchOfColumn[column]] += delta;
          v[column] -= delta;
        } else {
          minValue[column] -= delta;
        }
      }
      column0 = column1;
    } while (matchOfColumn[column0] !== 0);
    do {
      const column1 = way[column0];
      matchOfColumn[column0] = matchOfColumn[column1];
      column0 = column1;
    } while (column0 !== 0);
  }
  const assignment = new Array<number>(rows).fill(-1);
  for (let column = 1; column <= cols; column += 1) {
    const row = matchOfColumn[column];
    if (row > 0) assignment[row - 1] = column - 1;
  }
  return assignment;
}

export interface SetMatchOptions {
  iouThreshold: number;
}

export interface SetMatch {
  prediction: number;
  gt: number;
  iou: number;
}

export interface SetMatchResult {
  /** 每个查询（预测）分配到的真值下标，−1 表示 no-object。 */
  assignment: number[];
  matches: SetMatch[];
  /** 被判为 no-object 的查询数。 */
  noObject: number;
  /** 未被任何查询覆盖的真值数。 */
  unmatchedGt: number;
  /** 匹配对的平均 IoU，没有匹配时为 0。 */
  meanIou: number;
  /** 纯 IoU 代价矩阵（行 = 查询，列 = 真值），供表格展示。 */
  iouMatrix: number[][];
  totalCost: number;
}

/**
 * 集合预测的一对一匹配：代价 = 1 − IoU + 类别不一致惩罚，
 * 再补若干 no-object 虚拟列（代价 NO_OBJECT_COST）让匈牙利算法可以「放弃」查询。
 * 匹配结果中 IoU 低于阈值的配对也记为 no-object。
 */
export function setPredictionMatch({ iouThreshold }: SetMatchOptions): SetMatchResult {
  const { groundTruth, predictions } = syntheticDetections();
  const queryCount = predictions.length;
  const gtCount = groundTruth.length;
  const iouMatrix = predictions.map((prediction) =>
    groundTruth.map((truth) => iouTuple(prediction.box, truth.box)),
  );
  const columnCount = Math.max(queryCount, gtCount);
  const cost = predictions.map((prediction, row) => {
    const rowCost: number[] = [];
    for (let column = 0; column < columnCount; column += 1) {
      if (column < gtCount) {
        const sameLabel = prediction.label === groundTruth[column].label;
        rowCost.push(1 - iouMatrix[row][column] + (sameLabel ? 0 : CLASS_PENALTY));
      } else {
        rowCost.push(NO_OBJECT_COST);
      }
    }
    return rowCost;
  });
  const assignment = hungarian(cost);
  const matches: SetMatch[] = [];
  const usedGt = new Set<number>();
  assignment.forEach((column, row) => {
    if (column < 0 || column >= gtCount) return;
    const value = iouMatrix[row][column];
    if (value < iouThreshold) return;
    matches.push({ prediction: row, gt: column, iou: value });
    usedGt.add(column);
  });
  const totalCost = matches.reduce((sum, match) => {
    const prediction = predictions[match.prediction];
    const sameLabel = prediction.label === groundTruth[match.gt].label;
    return sum + 1 - match.iou + (sameLabel ? 0 : CLASS_PENALTY);
  }, 0);
  return {
    assignment,
    matches,
    noObject: queryCount - matches.length,
    unmatchedGt: gtCount - usedGt.size,
    meanIou: matches.length > 0 ? matches.reduce((sum, match) => sum + match.iou, 0) / matches.length : 0,
    iouMatrix,
    totalCost,
  };
}

export interface CompareResult {
  gtCount: number;
  candidateCount: number;
  nms: NmsResult;
  set: SetMatchResult;
}

/** 在同一候选集上汇总两条后处理路线的结果，供 UI 并排对比。 */
export function compare(iouThreshold: number): CompareResult {
  const { groundTruth, predictions } = syntheticDetections();
  return {
    gtCount: groundTruth.length,
    candidateCount: predictions.length,
    nms: greedyNms(predictions, { iouThreshold }),
    set: setPredictionMatch({ iouThreshold }),
  };
}
