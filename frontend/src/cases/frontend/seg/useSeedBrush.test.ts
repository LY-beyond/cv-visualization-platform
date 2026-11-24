import { describe, expect, it } from "vitest";

import {
  clearSeedEdit,
  commitSeedEdit,
  countSeeds,
  createDefaultSeeds,
  mapPointerToGrid,
  paintSeedStroke,
  resetSeedEdit,
  SEED_BACKGROUND,
  SEED_FOREGROUND,
  undoSeedEdit,
  type SeedEditState,
} from "./useSeedBrush";

describe("mapPointerToGrid", () => {
  const rect = { left: 10, top: 20, width: 200, height: 100 };

  it("按 CSS 显示尺寸缩放客户端坐标", () => {
    expect(mapPointerToGrid(60, 45, rect, 100, 50)).toEqual({ x: 25, y: 12 });
    expect(mapPointerToGrid(10, 20, rect, 100, 50)).toEqual({ x: 0, y: 0 });
    expect(mapPointerToGrid(209.9, 119.9, rect, 100, 50)).toEqual({ x: 99, y: 49 });
  });

  it("拒绝越界坐标与无效画布尺寸", () => {
    expect(mapPointerToGrid(9.9, 20, rect, 100, 50)).toBeNull();
    expect(mapPointerToGrid(210, 20, rect, 100, 50)).toBeNull();
    expect(mapPointerToGrid(20, 120, rect, 100, 50)).toBeNull();
    expect(mapPointerToGrid(20, 30, { ...rect, width: 0 }, 100, 50)).toBeNull();
  });
});

describe("种子画笔与历史", () => {
  it("生成包含前景和背景的默认预设", () => {
    const width = 96;
    const height = 72;
    const seeds = createDefaultSeeds(width, height);
    expect(seeds[36 * width + 48]).toBe(SEED_FOREGROUND);
    expect(seeds[0]).toBe(SEED_BACKGROUND);
    expect(countSeeds(seeds).foreground).toBeGreaterThan(0);
    expect(countSeeds(seeds).background).toBeGreaterThan(0);
  });

  it("插值连接拖拽路径，并支持覆盖与擦除", () => {
    const width = 9;
    const original = new Uint8Array(width * 5);
    const foreground = paintSeedStroke(original, width, 5, [{ x: 1, y: 2 }, { x: 7, y: 2 }], 0, "foreground");
    expect(Array.from({ length: 7 }, (_, x) => foreground[2 * width + x + 1])).toEqual(Array(7).fill(SEED_FOREGROUND));
    expect(original.every((value) => value === 0)).toBe(true);

    const background = paintSeedStroke(foreground, width, 5, [{ x: 4, y: 2 }], 0, "background");
    expect(background[2 * width + 4]).toBe(SEED_BACKGROUND);
    const erased = paintSeedStroke(background, width, 5, [{ x: 4, y: 2 }], 0, "erase");
    expect(erased[2 * width + 4]).toBe(0);
  });

  it("清空可撤销，连续撤销恢复编辑前状态", () => {
    const width = 5;
    const empty = new Uint8Array(width * width);
    let state: SeedEditState = { seeds: empty, undoStack: [] };
    const painted = paintSeedStroke(empty, width, width, [{ x: 2, y: 2 }], 1, "foreground");
    state = commitSeedEdit(state, painted);
    expect(state.undoStack).toHaveLength(1);

    state = clearSeedEdit(state, width, width);
    expect(countSeeds(state.seeds)).toEqual({ foreground: 0, background: 0 });
    expect(state.undoStack).toHaveLength(2);

    state = undoSeedEdit(state);
    expect(state.seeds).toEqual(painted);
    state = undoSeedEdit(state);
    expect(state.seeds).toEqual(empty);
    expect(state.undoStack).toHaveLength(0);
    expect(undoSeedEdit(state)).toBe(state);
  });

  it("默认预设本身也是可撤销编辑，空清空不制造历史", () => {
    const width = 8;
    const height = 8;
    const emptyState: SeedEditState = { seeds: new Uint8Array(width * height), undoStack: [] };
    expect(clearSeedEdit(emptyState, width, height)).toBe(emptyState);

    const presetState = resetSeedEdit(emptyState, width, height);
    expect(countSeeds(presetState.seeds).foreground).toBeGreaterThan(0);
    expect(undoSeedEdit(presetState).seeds).toEqual(emptyState.seeds);
  });
});
