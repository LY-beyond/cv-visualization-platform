/**
 * 实时检测演示的调度与指标（纯 TS，无 DOM 依赖）。
 *
 * 设计参考：realtime-object-detection-dashboard（仓库无 LICENSE，仅借鉴概念，代码重写）。
 * - 客户端「单帧在途」：上一帧没有返回就绝不再发，宁可丢旧帧也不排队；
 * - 服务端「最小间隔」：每帧返回后至少间隔 minIntervalMs 才接受下一帧，超过就回 throttled；
 * - 归一化坐标：所有框都用 0~1 的相对坐标，换画布尺寸无需换算；
 * - 滚动指标：延迟、帧率都放在固定容量 deque 里，累计计数与窗口统计两套语义并存。
 *
 * 注意：本演示的「检测结果」由本地合成场景生成，用于观察调度行为，不是真实模型推理。
 */

export interface RollingStats {
  count: number;
  avg: number;
  p95: number;
  min: number;
  max: number;
}

/** 固定容量滑动窗口（deque 语义：超出容量从头部丢弃）。 */
export class RollingWindow {
  private readonly buffer: number[] = [];

  constructor(private readonly capacity: number) {
    if (capacity <= 0) throw new Error("RollingWindow 容量必须为正整数");
  }

  push(value: number): void {
    if (!Number.isFinite(value)) return;
    this.buffer.push(value);
    while (this.buffer.length > this.capacity) this.buffer.shift();
  }

  get size(): number {
    return this.buffer.length;
  }

  values(): number[] {
    return [...this.buffer];
  }

  get stats(): RollingStats {
    if (this.buffer.length === 0) return { count: 0, avg: 0, p95: 0, min: 0, max: 0 };
    const sorted = [...this.buffer].sort((a, b) => a - b);
    const sum = sorted.reduce((total, value) => total + value, 0);
    const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * 0.95) - 1));
    return {
      count: sorted.length,
      avg: sum / sorted.length,
      p95: sorted[index],
      min: sorted[0],
      max: sorted[sorted.length - 1],
    };
  }

  reset(): void {
    this.buffer.length = 0;
  }
}

export interface BackpressureConfig {
  /** 每帧返回后服务端的最小空闲间隔（ms）。 */
  minIntervalMs: number;
  /** 延迟与帧率窗口容量。 */
  windowSize: number;
}

export type DispatchDecision =
  | { action: "dispatch" }
  | { action: "throttled"; reason: "in-flight" | "interval"; waitMs: number };

export interface StreamMetrics {
  seenFrames: number;
  processedFrames: number;
  droppedFrames: number;
  throttledByFlight: number;
  throttledByInterval: number;
  dropRate: number;
  sourceFps: number;
  processedFps: number;
  latency: RollingStats;
}

/** 确认式发送 + 服务端最小间隔节流的状态机（时间由调用方传入，便于测试）。 */
export class BackpressureController {
  private inFlight = false;
  private lastResponseAt = Number.NEGATIVE_INFINITY;
  private seenFrames = 0;
  private processedFrames = 0;
  private droppedFrames = 0;
  private throttledByFlight = 0;
  private throttledByInterval = 0;
  private readonly latencies: RollingWindow;
  private readonly sourceTimes: RollingWindow;
  private readonly processedTimes: RollingWindow;

  constructor(private readonly config: BackpressureConfig) {
    this.latencies = new RollingWindow(config.windowSize);
    this.sourceTimes = new RollingWindow(config.windowSize);
    this.processedTimes = new RollingWindow(config.windowSize);
  }

  /** 记录一帧到达（无论最终是否被处理）。 */
  seeFrame(now: number): void {
    this.seenFrames += 1;
    this.sourceTimes.push(now);
  }

  tryDispatch(now: number): DispatchDecision {
    if (this.inFlight) return { action: "throttled", reason: "in-flight", waitMs: 0 };
    const elapsed = now - this.lastResponseAt;
    if (elapsed < this.config.minIntervalMs) {
      return { action: "throttled", reason: "interval", waitMs: this.config.minIntervalMs - elapsed };
    }
    this.inFlight = true;
    return { action: "dispatch" };
  }

  /** 请求返回：释放在途标记、记录延迟与服务端时间戳。 */
  complete(now: number, latencyMs: number): void {
    if (!this.inFlight) return;
    this.inFlight = false;
    this.lastResponseAt = now;
    this.processedFrames += 1;
    this.processedTimes.push(now);
    this.latencies.push(latencyMs);
  }

  /** 请求失败或超时：释放在途标记，但仍要等最小间隔，避免失败后疯狂重试。 */
  fail(now: number): void {
    if (!this.inFlight) return;
    this.inFlight = false;
    this.lastResponseAt = now;
  }

  recordDrop(reason: "in-flight" | "interval"): void {
    this.droppedFrames += 1;
    if (reason === "in-flight") this.throttledByFlight += 1;
    else this.throttledByInterval += 1;
  }

  get busy(): boolean {
    return this.inFlight;
  }

  private rateOf(window: RollingWindow): number {
    const values = window.values();
    if (values.length < 2) return 0;
    const span = values[values.length - 1] - values[0];
    return span > 0 ? ((values.length - 1) * 1000) / span : 0;
  }

  snapshot(): StreamMetrics {
    return {
      seenFrames: this.seenFrames,
      processedFrames: this.processedFrames,
      droppedFrames: this.droppedFrames,
      throttledByFlight: this.throttledByFlight,
      throttledByInterval: this.throttledByInterval,
      dropRate: this.seenFrames > 0 ? this.droppedFrames / this.seenFrames : 0,
      sourceFps: this.rateOf(this.sourceTimes),
      processedFps: this.rateOf(this.processedTimes),
      latency: this.latencies.stats,
    };
  }

  reset(): void {
    this.inFlight = false;
    this.lastResponseAt = Number.NEGATIVE_INFINITY;
    this.seenFrames = 0;
    this.processedFrames = 0;
    this.droppedFrames = 0;
    this.throttledByFlight = 0;
    this.throttledByInterval = 0;
    this.latencies.reset();
    this.sourceTimes.reset();
    this.processedTimes.reset();
  }
}

/** 归一化检测框：x/y 为左上角，w/h 为宽高，全部在 0~1。 */
export interface NormalizedBox {
  label: string;
  score: number;
  x: number;
  y: number;
  w: number;
  h: number;
}

const SCENE_LABELS = ["person", "car", "bicycle", "dog"] as const;

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

/** 确定性合成场景：用 sin/cos 让目标在画面内平移动，便于复现与截图对照。 */
export function syntheticFrame(frameIndex: number): NormalizedBox[] {
  return SCENE_LABELS.map((label, index) => {
    const phase = frameIndex / 26 + index * 1.7;
    const w = 0.1 + index * 0.035;
    const h = w * 0.8;
    return {
      label,
      score: 0.55 + 0.4 * Math.abs(Math.sin(phase * 0.7)),
      x: clamp01(0.5 + 0.36 * Math.sin(phase) - w / 2),
      y: clamp01(0.5 + 0.3 * Math.cos(phase * 0.8) - h / 2),
      w,
      h,
    };
  });
}

/** 模拟往返时延带来的坐标抖动与分数波动（仍为合成数据）。 */
export function jitterDetections(boxes: NormalizedBox[], frameIndex: number): NormalizedBox[] {
  return boxes.map((box, index) => ({
    ...box,
    x: clamp01(box.x + 0.004 * Math.sin(frameIndex / 9 + index)),
    y: clamp01(box.y + 0.004 * Math.cos(frameIndex / 11 + index)),
    score: Math.max(0.05, Math.min(0.99, box.score + 0.02 * Math.sin(frameIndex / 7 + index))),
  }));
}

export function countLabels(boxes: NormalizedBox[]): { label: string; count: number }[] {
  const counts = new Map<string, number>();
  boxes.forEach((box) => counts.set(box.label, (counts.get(box.label) ?? 0) + 1));
  return [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count);
}
