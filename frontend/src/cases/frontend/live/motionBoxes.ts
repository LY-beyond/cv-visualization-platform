/**
 * 帧差运动区域检测（纯函数，无 DOM 依赖）。
 *
 * 摄像头模式下没有可用的检测模型，这里用最朴素的「相邻帧差分 + 网格连通域」
 * 给出真实可解释的运动区域框：它确实由画面像素算出，但**不是模型推理结果**，
 * 页面上必须如实标注。所有坐标归一化到 0~1，换画布尺寸无需换算。
 */

export interface MotionBox {
  /** 归一化左边界（0~1）。 */
  x: number;
  y: number;
  w: number;
  h: number;
  /** 该区域的运动像素占比，用作演示分数（不是分类置信度）。 */
  score: number;
}

export interface MotionOptions {
  /** 网格边长（像素），默认 8。 */
  cellSize?: number;
  /** 灰度差阈值，默认 26。 */
  pixelThreshold?: number;
  /** 单元格被判为「有运动」的像素占比，默认 0.18。 */
  cellRatio?: number;
  /** 连通域最少单元格数，默认 2。 */
  minCells?: number;
  /** 最多返回的框数，默认 6。 */
  maxBoxes?: number;
}

function luma(data: Uint8ClampedArray, index: number): number {
  return 0.299 * data[index]! + 0.587 * data[index + 1]! + 0.114 * data[index + 2]!;
}

/** 灰度差分并二值化：true 表示该像素相对上一帧有明显变化。 */
export function changedMask(
  previous: Uint8ClampedArray,
  current: Uint8ClampedArray,
  width: number,
  height: number,
  pixelThreshold: number,
): Uint8Array {
  const mask = new Uint8Array(width * height);
  for (let index = 0; index < width * height; index += 1) {
    const offset = index * 4;
    const delta = Math.abs(luma(current, offset) - luma(previous, offset));
    mask[index] = delta >= pixelThreshold ? 1 : 0;
  }
  return mask;
}

/**
 * 计算运动区域框。
 * previous 为 null（首帧）时返回空数组——没有参照帧就不该凭空给框。
 */
export function motionBoxes(
  previous: Uint8ClampedArray | null,
  current: Uint8ClampedArray,
  width: number,
  height: number,
  options: MotionOptions = {},
): MotionBox[] {
  if (!previous || width <= 0 || height <= 0) return [];
  const cellSize = Math.max(4, options.cellSize ?? 8);
  const pixelThreshold = options.pixelThreshold ?? 26;
  const cellRatio = options.cellRatio ?? 0.18;
  const minCells = Math.max(1, options.minCells ?? 2);
  const maxBoxes = Math.max(1, options.maxBoxes ?? 6);

  const mask = changedMask(previous, current, width, height, pixelThreshold);
  const cols = Math.ceil(width / cellSize);
  const rows = Math.ceil(height / cellSize);
  const changedPerCell = new Uint16Array(cols * rows);
  const pixelsPerCell = new Uint16Array(cols * rows);

  for (let y = 0; y < height; y += 1) {
    const row = Math.floor(y / cellSize);
    for (let x = 0; x < width; x += 1) {
      const cell = row * cols + Math.floor(x / cellSize);
      pixelsPerCell[cell] = (pixelsPerCell[cell] ?? 0) + 1;
      if (mask[y * width + x]) changedPerCell[cell] = (changedPerCell[cell] ?? 0) + 1;
    }
  }

  const active = new Uint8Array(cols * rows);
  for (let cell = 0; cell < cols * rows; cell += 1) {
    const total = pixelsPerCell[cell] ?? 0;
    if (total > 0 && (changedPerCell[cell] ?? 0) / total >= cellRatio) active[cell] = 1;
  }

  // 4 邻域连通域（BFS），把相邻运动单元格合并成框
  const visited = new Uint8Array(cols * rows);
  const boxes: MotionBox[] = [];
  for (let start = 0; start < cols * rows; start += 1) {
    if (!active[start] || visited[start]) continue;
    const queue = [start];
    visited[start] = 1;
    let minCol = cols;
    let maxCol = -1;
    let minRow = rows;
    let maxRow = -1;
    let cells = 0;
    let changed = 0;
    let total = 0;
    while (queue.length) {
      const cell = queue.pop()!;
      const row = Math.floor(cell / cols);
      const col = cell % cols;
      cells += 1;
      changed += changedPerCell[cell] ?? 0;
      total += pixelsPerCell[cell] ?? 0;
      minCol = Math.min(minCol, col);
      maxCol = Math.max(maxCol, col);
      minRow = Math.min(minRow, row);
      maxRow = Math.max(maxRow, row);
      const neighbors = [cell - 1, cell + 1, cell - cols, cell + cols];
      for (const neighbor of neighbors) {
        if (neighbor < 0 || neighbor >= cols * rows || visited[neighbor] || !active[neighbor]) continue;
        // 左右邻居不能跨行串接
        const neighborRow = Math.floor(neighbor / cols);
        if (Math.abs(neighbor - cell) === 1 && neighborRow !== row) continue;
        visited[neighbor] = 1;
        queue.push(neighbor);
      }
    }
    if (cells < minCells) continue;
    const left = minCol * cellSize;
    const top = minRow * cellSize;
    const right = Math.min(width, (maxCol + 1) * cellSize);
    const bottom = Math.min(height, (maxRow + 1) * cellSize);
    boxes.push({
      x: left / width,
      y: top / height,
      w: (right - left) / width,
      h: (bottom - top) / height,
      score: total > 0 ? Math.min(1, changed / total) : 0,
    });
  }

  return boxes.sort((a, b) => b.score - a.score).slice(0, maxBoxes);
}
