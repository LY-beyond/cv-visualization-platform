/**
 * Canny 流程卡片的相位工具：把 0→1 的循环相位映射成单步动画进度。
 * 与参考站 SIFT 流水线一致：前 hold 比例播放，剩余时间停在终态，便于观察结果。
 */

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

/** 循环相位 → 单步进度；phase 恰好为 1（或超过 hold）时固定在终态。 */
export function stageProgress(phase: number, hold = 0.82): number {
  const raw = Number(phase) || 0;
  const active = Math.max(0.05, Math.min(1, hold));
  if (raw >= 1) return 1;
  const p = raw < 0 ? ((raw % 1) + 1) % 1 : raw % 1;
  return p < active ? p / active : 1;
}

/** 平滑缓动，用于扫描线与淡入淡出，避免线性推进的机械感。 */
export function easeInOut(t: number): number {
  const value = clamp01(t);
  return value * value * (3 - 2 * value);
}

/** 按进度揭示的前缀数量，用于逐像素/逐行铺开。 */
export function revealCount(progress: number, total: number): number {
  const count = Math.max(0, Math.round(total));
  return Math.min(count, Math.floor(clamp01(progress) * count));
}

/** 两色线性插值，返回 rgb 三元组，用于弱边缘被丢弃时的淡出。 */
export function mixRgb(from: [number, number, number], to: [number, number, number], t: number): [number, number, number] {
  const ratio = clamp01(t);
  return [
    Math.round(from[0] + (to[0] - from[0]) * ratio),
    Math.round(from[1] + (to[1] - from[1]) * ratio),
    Math.round(from[2] + (to[2] - from[2]) * ratio),
  ];
}
