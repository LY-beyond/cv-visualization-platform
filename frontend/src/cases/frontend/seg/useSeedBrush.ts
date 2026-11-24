import { useCallback, useMemo, useRef, useState } from "react";

export type SeedBrushMode = "foreground" | "background" | "erase";

export interface GridPoint {
  x: number;
  y: number;
}

export interface PointerRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface SeedEditState {
  seeds: Uint8Array;
  undoStack: Uint8Array[];
}

export const SEED_FOREGROUND = 1;
export const SEED_BACKGROUND = 2;
const HISTORY_LIMIT = 50;

/** 将 Pointer Events 的客户端坐标映射到工作网格，并拒绝画布外坐标。 */
export function mapPointerToGrid(
  clientX: number,
  clientY: number,
  rect: PointerRect,
  gridWidth: number,
  gridHeight: number,
): GridPoint | null {
  if (
    ![clientX, clientY, rect.left, rect.top, rect.width, rect.height].every(Number.isFinite)
    || rect.width <= 0
    || rect.height <= 0
    || gridWidth <= 0
    || gridHeight <= 0
  ) {
    return null;
  }
  const x = Math.floor(((clientX - rect.left) / rect.width) * gridWidth);
  const y = Math.floor(((clientY - rect.top) / rect.height) * gridHeight);
  if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) return null;
  return { x, y };
}

/** 与原实验一致：中心为前景，四角为背景。 */
export function createDefaultSeeds(width: number, height: number): Uint8Array {
  const seeds = new Uint8Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const fx = x / width;
      const fy = y / height;
      const i = y * width + x;
      if (fx > 0.38 && fx < 0.62 && fy > 0.38 && fy < 0.62) seeds[i] = SEED_FOREGROUND;
      else if ((fx < 0.08 || fx > 0.92) && (fy < 0.08 || fy > 0.92)) seeds[i] = SEED_BACKGROUND;
    }
  }
  return seeds;
}

export function seedsEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function countSeeds(seeds: Uint8Array): { foreground: number; background: number } {
  let foreground = 0;
  let background = 0;
  for (const seed of seeds) {
    if (seed === SEED_FOREGROUND) foreground += 1;
    else if (seed === SEED_BACKGROUND) background += 1;
  }
  return { foreground, background };
}

export function getSeedLists(seeds: Uint8Array): { objectSeeds: number[]; bgSeeds: number[] } {
  const objectSeeds: number[] = [];
  const bgSeeds: number[] = [];
  for (let i = 0; i < seeds.length; i += 1) {
    if (seeds[i] === SEED_FOREGROUND) objectSeeds.push(i);
    else if (seeds[i] === SEED_BACKGROUND) bgSeeds.push(i);
  }
  return { objectSeeds, bgSeeds };
}

/** 用圆形笔刷绘制一条插值路径；返回新数组，不修改输入。 */
export function paintSeedStroke(
  seeds: Uint8Array,
  width: number,
  height: number,
  points: GridPoint[],
  radius: number,
  mode: SeedBrushMode,
): Uint8Array {
  const next = new Uint8Array(seeds);
  if (points.length === 0) return next;
  const r = Number.isFinite(radius) ? Math.max(0, radius) : 0;
  const value = mode === "foreground" ? SEED_FOREGROUND : mode === "background" ? SEED_BACKGROUND : 0;

  const stamp = (cx: number, cy: number) => {
    const minY = Math.max(0, Math.floor(cy - r));
    const maxY = Math.min(height - 1, Math.ceil(cy + r));
    const minX = Math.max(0, Math.floor(cx - r));
    const maxX = Math.min(width - 1, Math.ceil(cx + r));
    for (let y = minY; y <= maxY; y += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        const dx = x - cx;
        const dy = y - cy;
        if (dx * dx + dy * dy <= r * r) next[y * width + x] = value;
      }
    }
  };

  stamp(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i += 1) {
    const from = points[i - 1];
    const to = points[i];
    const steps = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y)));
    for (let step = 1; step <= steps; step += 1) {
      const t = step / steps;
      stamp(Math.round(from.x + (to.x - from.x) * t), Math.round(from.y + (to.y - from.y) * t));
    }
  }
  return next;
}

/** 提交一次完整编辑；相同像素不会产生历史记录。 */
export function commitSeedEdit(state: SeedEditState, seeds: Uint8Array): SeedEditState {
  if (seedsEqual(state.seeds, seeds)) return state;
  return {
    seeds: new Uint8Array(seeds),
    undoStack: [...state.undoStack, new Uint8Array(state.seeds)].slice(-HISTORY_LIMIT),
  };
}

export function undoSeedEdit(state: SeedEditState): SeedEditState {
  if (state.undoStack.length === 0) return state;
  return {
    seeds: new Uint8Array(state.undoStack[state.undoStack.length - 1]),
    undoStack: state.undoStack.slice(0, -1),
  };
}

export function clearSeedEdit(state: SeedEditState, width: number, height: number): SeedEditState {
  return commitSeedEdit(state, new Uint8Array(width * height));
}

export function resetSeedEdit(state: SeedEditState, width: number, height: number): SeedEditState {
  return commitSeedEdit(state, createDefaultSeeds(width, height));
}

interface ActiveStroke {
  before: SeedEditState;
  last: GridPoint;
  changed: boolean;
}

/** 管理种子、笔刷与历史；一次 pointer 拖拽只产生一个撤销步骤。 */
export function useSeedBrush(width: number, height: number) {
  const [mode, setMode] = useState<SeedBrushMode>("foreground");
  const [radius, setRadius] = useState(4);
  const [edit, setEdit] = useState<SeedEditState>(() => ({
    seeds: createDefaultSeeds(width, height),
    undoStack: [],
  }));
  const editRef = useRef(edit);
  const strokeRef = useRef<ActiveStroke | null>(null);

  const updateEdit = useCallback((next: SeedEditState) => {
    editRef.current = next;
    setEdit(next);
  }, []);

  const beginStroke = useCallback((point: GridPoint) => {
    const before = editRef.current;
    const active: ActiveStroke = { before, last: point, changed: false };
    strokeRef.current = active;
    const painted = paintSeedStroke(before.seeds, width, height, [point], radius, mode);
    if (!seedsEqual(before.seeds, painted)) {
      active.changed = true;
      updateEdit(commitSeedEdit(before, painted));
    }
  }, [height, mode, radius, updateEdit, width]);

  const continueStroke = useCallback((point: GridPoint) => {
    const active = strokeRef.current;
    if (!active) return;
    const current = editRef.current;
    const painted = paintSeedStroke(current.seeds, width, height, [active.last, point], radius, mode);
    active.last = point;
    if (seedsEqual(current.seeds, painted)) return;
    updateEdit(active.changed
      ? { seeds: painted, undoStack: current.undoStack }
      : commitSeedEdit(active.before, painted));
    active.changed = true;
  }, [height, mode, radius, updateEdit, width]);

  const endStroke = useCallback(() => {
    strokeRef.current = null;
  }, []);

  const cancelStroke = useCallback(() => {
    const active = strokeRef.current;
    strokeRef.current = null;
    if (active?.changed) updateEdit(active.before);
  }, [updateEdit]);

  const undo = useCallback(() => {
    strokeRef.current = null;
    updateEdit(undoSeedEdit(editRef.current));
  }, [updateEdit]);

  const clear = useCallback(() => {
    strokeRef.current = null;
    updateEdit(clearSeedEdit(editRef.current, width, height));
  }, [height, updateEdit, width]);

  const resetPreset = useCallback(() => {
    strokeRef.current = null;
    updateEdit(resetSeedEdit(editRef.current, width, height));
  }, [height, updateEdit, width]);

  const counts = useMemo(() => countSeeds(edit.seeds), [edit.seeds]);

  return {
    seeds: edit.seeds,
    counts,
    canUndo: edit.undoStack.length > 0,
    mode,
    setMode,
    radius,
    setRadius,
    beginStroke,
    continueStroke,
    endStroke,
    cancelStroke,
    undo,
    clear,
    resetPreset,
  };
}
