/**
 * 多目标跟踪数据关联教学引擎（第7章 目标跟踪 · 多目标跟踪）。
 *
 * 合成一帧：5 条轨迹的卡尔曼预测框 + 8 个检测框（其中 3 个是 0.1~0.5 的低分框），
 * 全部坐标确定性给出。然后真实计算：
 * - 5×8 的 IoU 矩阵与代价矩阵；
 * - 匈牙利算法（最优分配）求一对一匹配；
 * - 两种关联策略：
 *   "sort"     —— 只使用高分框，未匹配轨迹直接丢弃（SORT 的经典做法）；
 *   "bytetrack"—— 高分框先匹配全部轨迹，低分框再二次匹配剩余轨迹，且低分框绝不新建 ID。
 */

import { iouBoxes } from "./sotMetric";

export interface TrackBox {
  id: number;
  x: number;
  y: number;
  w: number;
  h: number;
  /** 轨迹编号的后一个数字，例如 A1 */
  label: string;
}

export interface DetectionBox {
  id: number;
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
}

export interface MotFrame {
  tracks: TrackBox[];
  dets: DetectionBox[];
  /** 被完全遮挡的轨迹 id（-1 表示没有）。 */
  hidden: number;
}

interface TrackSeed {
  id: number;
  label: string;
  box: [number, number, number, number];
  /** 对应高分检测的偏移与分数 */
  det: [number, number, number, number, number] | null;
  /** 只能被低分框检出的轨迹 */
  lowDet?: [number, number, number, number, number];
}

/**
 * 5 条轨迹：T1/T2/T4 有高分检测，T3/T5 只有低分检测（模拟漏检后的低置信度响应）。
 * 另外给 T4 一个重复的高分框（D6），以及 1 个高分背景误检（D8）和 2 个低分背景误检（D7）。
 */
const TRACK_SEEDS: TrackSeed[] = [
  { id: 1, label: "A1", box: [20, 14, 24, 26], det: [2, 1, 24, 26, 0.92] },
  { id: 2, label: "A2", box: [64, 12, 22, 24], det: [2, 2, 22, 24, 0.86] },
  { id: 3, label: "A3", box: [110, 16, 24, 24], det: null, lowDet: [2, 0, 24, 24, 0.44] },
  { id: 4, label: "A4", box: [26, 70, 26, 26], det: [2, 2, 26, 26, 0.79] },
  { id: 5, label: "A5", box: [78, 72, 24, 24], det: null, lowDet: [1, 1, 24, 24, 0.37] },
];

/** 3 个背景框：1 个低分误检、T4 的重复检测、1 个高分误检。 */
const BACKGROUND_DETS: Array<[number, number, number, number, number]> = [
  [44, 48, 18, 18, 0.19],
  [32, 72, 26, 26, 0.58],
  [136, 74, 22, 22, 0.63],
];

/**
 * 合成一帧的轨迹预测框与检测框。
 * hideTrack = 轨迹 id 时，该轨迹的所有检测都被去掉（目标被完全遮挡，只剩预测）。
 */
export function syntheticFrame({ hideTrack = -1 }: { hideTrack?: number } = {}): MotFrame {
  const tracks: TrackBox[] = TRACK_SEEDS.map((seed) => ({
    id: seed.id,
    label: seed.label,
    x: seed.box[0],
    y: seed.box[1],
    w: seed.box[2],
    h: seed.box[3],
  }));

  const dets: DetectionBox[] = [];
  let nextId = 1;
  for (const seed of TRACK_SEEDS) {
    if (seed.id === hideTrack) continue;
    const specs = [seed.det, seed.lowDet].filter(Boolean) as Array<[number, number, number, number, number]>;
    for (const [dx, dy, w, h, score] of specs) {
      dets.push({
        id: nextId,
        x: seed.box[0] + dx,
        y: seed.box[1] + dy,
        w,
        h,
        score,
      });
      nextId += 1;
    }
  }
  // 背景误检固定挂在末尾，保证坐标与 id 稳定
  const background = BACKGROUND_DETS.slice(0, 8 - dets.length);
  for (const [x, y, w, h, score] of background) {
    dets.push({ id: nextId, x, y, w, h, score });
    nextId += 1;
  }

  return { tracks, dets, hidden: hideTrack };
}

export interface IouTriple {
  iou: number[][];
  /** 用作代价的 1 - IoU。 */
  cost: number[][];
}

/** 轨迹 × 检测的 IoU 矩阵（行 = 轨迹，列 = 检测）。 */
export function iouMatrix(tracks: TrackBox[], dets: DetectionBox[]): number[][] {
  return tracks.map((track) =>
    dets.map((det) => iouBoxes({ x: track.x, y: track.y, w: track.w, h: track.h }, det)),
  );
}

/** IoU 矩阵与代价矩阵（代价 = 1 - IoU）。 */
export function costMatrix(tracks: TrackBox[], dets: DetectionBox[]): IouTriple {
  const iou = iouMatrix(tracks, dets);
  return { iou, cost: iou.map((row) => row.map((value) => 1 - value)) };
}

const GATE_PENALTY = 10;

/**
 * 匈牙利算法（最小代价最优分配，支持行数 ≠ 列数）。
 * 返回 assignment[row] = col，未分配为 -1；行数大于列数时自动转置求解。
 */
export function hungarian(cost: number[][]): number[] {
  const rows = cost.length;
  if (rows === 0) return [];
  const cols = cost[0]!.length;
  if (cols === 0) return new Array<number>(rows).fill(-1);

  const transposed = rows > cols;
  const n = transposed ? cols : rows;
  const m = transposed ? rows : cols;
  const at = (row: number, col: number): number => (transposed ? cost[col]![row]! : cost[row]![col]!);

  const u = new Array<number>(n + 1).fill(0);
  const v = new Array<number>(m + 1).fill(0);
  const p = new Array<number>(m + 1).fill(0);
  const way = new Array<number>(m + 1).fill(0);

  for (let i = 1; i <= n; i += 1) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array<number>(m + 1).fill(Number.POSITIVE_INFINITY);
    const used = new Array<boolean>(m + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0]!;
      let delta = Number.POSITIVE_INFINITY;
      let j1 = 0;
      for (let j = 1; j <= m; j += 1) {
        if (used[j]) continue;
        const current = at(i0 - 1, j - 1) - u[i0]! - v[j]!;
        if (current < minv[j]!) {
          minv[j] = current;
          way[j] = j0;
        }
        if (minv[j]! < delta) {
          delta = minv[j]!;
          j1 = j;
        }
      }
      for (let j = 0; j <= m; j += 1) {
        if (used[j]) {
          u[p[j]!] = u[p[j]!]! + delta;
          v[j] = v[j]! - delta;
        } else {
          minv[j] = minv[j]! - delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0]!;
      p[j0] = p[j1]!;
      j0 = j1;
    } while (j0 !== 0);
  }

  const assignment = new Array<number>(rows).fill(-1);
  for (let j = 1; j <= m; j += 1) {
    const row = p[j]!;
    if (row === 0) continue;
    if (transposed) assignment[j - 1] = row - 1;
    else assignment[row - 1] = j - 1;
  }
  return assignment;
}

export type AssocMode = "sort" | "bytetrack";

export interface AssocOptions {
  /** 高分阈值：score ≥ 该值的检测进入第一轮关联。 */
  highThreshold: number;
  /** IoU 门限：低于该 IoU 的配对不允许。 */
  iouGate: number;
  mode: AssocMode;
  hideTrack?: number;
}

export interface AssocPair {
  trackId: number;
  detId: number;
  iou: number;
  score: number;
  /** 1 = 高分框第一轮；2 = 低分框补救 */
  stage: 1 | 2;
}

export interface AssocResult {
  pairs: AssocPair[];
  matchedCount: number;
  unmatchedTracks: number[];
  unmatchedTrackCount: number;
  unmatchedDetCount: number;
  /** 被低分框救回的轨迹数（第二轮的匹配对数）。 */
  rescued: number;
  /** 5×8 的 IoU 矩阵。 */
  iou: number[][];
  /** 第一轮关联使用的门限化代价矩阵。 */
  cost: number[][];
  highCount: number;
  lowCount: number;
}

function gatedCost(iou: number, gate: number): number {
  return iou >= gate ? 1 - iou : GATE_PENALTY;
}

/** 在给定轨迹行与检测列的子集上跑一次最优分配，返回通过门限的匹配。 */
function match(
  trackRows: number[],
  detCols: number[],
  iou: number[][],
  gate: number,
): Array<{ track: number; det: number }> {
  if (trackRows.length === 0 || detCols.length === 0) return [];
  const cost = trackRows.map((track) => detCols.map((det) => gatedCost(iou[track]![det]!, gate)));
  const assignment = hungarian(cost);
  const pairs: Array<{ track: number; det: number }> = [];
  assignment.forEach((col, row) => {
    if (col < 0) return;
    const track = trackRows[row]!;
    const det = detCols[col]!;
    if (iou[track]![det]! < gate) return;
    pairs.push({ track, det });
  });
  return pairs;
}

export function associate({ highThreshold, iouGate, mode, hideTrack = -1 }: AssocOptions): AssocResult {
  const frame = syntheticFrame({ hideTrack });
  const { iou, cost } = costMatrix(frame.tracks, frame.dets);

  const highCols = frame.dets.flatMap((det, index) => (det.score >= highThreshold ? [index] : []));
  const lowCols = frame.dets.flatMap((det, index) => (det.score < highThreshold ? [index] : []));

  const allTracks = frame.tracks.map((_, index) => index);
  const first = match(allTracks, highCols, iou, iouGate);
  const matchedTracks = new Set(first.map((pair) => pair.track));
  const matchedDets = new Set(first.map((pair) => pair.det));
  const pairs: AssocPair[] = first.map((pair) => ({
    trackId: frame.tracks[pair.track]!.id,
    detId: frame.dets[pair.det]!.id,
    iou: iou[pair.track]![pair.det]!,
    score: frame.dets[pair.det]!.score,
    stage: 1,
  }));

  let rescued = 0;
  if (mode === "bytetrack") {
    const remainingTracks = allTracks.filter((track) => !matchedTracks.has(track));
    const second = match(remainingTracks, lowCols, iou, iouGate);
    for (const pair of second) {
      matchedTracks.add(pair.track);
      matchedDets.add(pair.det);
      rescued += 1;
      pairs.push({
        trackId: frame.tracks[pair.track]!.id,
        detId: frame.dets[pair.det]!.id,
        iou: iou[pair.track]![pair.det]!,
        score: frame.dets[pair.det]!.score,
        stage: 2,
      });
    }
  }

  const unmatchedTracks = frame.tracks.filter((_, index) => !matchedTracks.has(index)).map((track) => track.id);
  return {
    pairs,
    matchedCount: pairs.length,
    unmatchedTracks,
    unmatchedTrackCount: unmatchedTracks.length,
    unmatchedDetCount: frame.dets.length - matchedDets.size,
    rescued,
    iou,
    cost,
    highCount: highCols.length,
    lowCount: lowCols.length,
  };
}
