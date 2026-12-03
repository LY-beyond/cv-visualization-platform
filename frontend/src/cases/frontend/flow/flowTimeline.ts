/**
 * rerun 风格的轻量「实体 / 组件 / 多时间轴」数据模型（概念移植，零依赖）。
 *
 * 借鉴 rerun（MIT OR Apache-2.0）的三个交互语义，全部用本仓库自有代码实现：
 * - 实体 / 组件分离：一个 LK 跟踪点是一个实体，位移、残差、状态是它的组件；
 * - 多时间轴：同一条逐层求解轨迹既可按「金字塔层 × 层内迭代」索引，
 *   也可按「累计迭代」索引，两条时间轴指向同一份数据；
 * - 选中即查询：选中面板在当前时刻解析出组件取值，拖动时间光标时内容随之变化。
 *
 * 不引入 rerun 的 Rust/wgpu 实现、Arrow 存储或 .rrd 格式。
 */

export interface FlowLevelSample {
  /** 层内第几次迭代；0 表示从粗层继承的初始猜测，尚未在本层评估。 */
  iteration: number;
  /** 本层坐标下的位移估计；换算到原图坐标需乘 scale。 */
  u: number;
  v: number;
  /** 该次迭代后的光度残差 RMS；初始猜测没有残差记录，为 null。 */
  residual: number | null;
}

/** pyramidLK 逐层轨迹的结构最小视图（与 FlowLevelTrace 结构兼容）。 */
export interface FlowLevelTraceInput {
  level: number;
  scale: number;
  status: string;
  iterations: number;
  samples?: FlowLevelSample[];
}

export interface FlowEntityLevel {
  level: number;
  scale: number;
  status: string;
  iterations: number;
  samples: FlowLevelSample[];
}

export interface FlowEntityTimeline {
  /** 实体标识：固定网格点在采样序列中的下标。 */
  entityId: number;
  x: number;
  y: number;
  /** 金字塔层时间轴：粗层在前、细层在后。 */
  levels: FlowEntityLevel[];
}

/** 在 (层, 层内迭代) 时刻解析出的组件取值。 */
export interface ResolvedFlowComponents {
  level: number;
  scale: number;
  /** 层内迭代序号（0 = 继承的初始猜测）。 */
  iteration: number;
  /** 累计迭代时间轴取值：跨层累加的正式迭代次数。 */
  globalIteration: number;
  /** 位移组件，已换算到原图坐标。 */
  uOriginal: number;
  vOriginal: number;
  residual: number | null;
  /** 是否为该层最后一个采样（层结束时的状态）。 */
  isLevelEnd: boolean;
}

/** 把 pyramidLK 的逐层轨迹装配成带双时间轴的实体时间线。 */
export function buildEntityTimeline(
  entityId: number,
  x: number,
  y: number,
  trajectory: FlowLevelTraceInput[],
): FlowEntityTimeline {
  return {
    entityId,
    x,
    y,
    levels: trajectory.map((trace) => ({
      level: trace.level,
      scale: trace.scale,
      status: trace.status,
      iterations: trace.iterations,
      samples: trace.samples ?? [],
    })),
  };
}

/** 某层之前累计已执行的正式迭代次数（每层样本数减去初始猜测）。 */
function formalIterationsBefore(timeline: FlowEntityTimeline, levelIndex: number): number {
  let total = 0;
  for (let index = 0; index < Math.min(levelIndex, timeline.levels.length); index += 1) {
    total += Math.max(0, timeline.levels[index].samples.length - 1);
  }
  return total;
}

/** 累计迭代时间轴的总长（全部层的正式迭代之和）。 */
export function totalIterations(timeline: FlowEntityTimeline): number {
  return formalIterationsBefore(timeline, timeline.levels.length);
}

/** 在 (层, 层内采样) 时刻解析组件；越界返回 null。 */
export function resolveAt(
  timeline: FlowEntityTimeline,
  levelIndex: number,
  sampleIndex: number,
): ResolvedFlowComponents | null {
  const trace = timeline.levels[levelIndex];
  const sample = trace?.samples[sampleIndex];
  if (!trace || !sample) return null;
  return {
    level: trace.level,
    scale: trace.scale,
    iteration: sample.iteration,
    globalIteration: formalIterationsBefore(timeline, levelIndex) + Math.max(0, sample.iteration),
    uOriginal: sample.u * trace.scale,
    vOriginal: sample.v * trace.scale,
    residual: sample.residual,
    isLevelEnd: sampleIndex === trace.samples.length - 1,
  };
}

/** 按「累计迭代」时间轴解析：把跨层累加的迭代序号映射到 (层, 层内采样)。 */
export function resolveByGlobalIteration(
  timeline: FlowEntityTimeline,
  globalIteration: number,
): ResolvedFlowComponents | null {
  if (timeline.levels.length === 0) return null;
  let remaining = Math.max(0, Math.floor(globalIteration));
  for (let levelIndex = 0; levelIndex < timeline.levels.length; levelIndex += 1) {
    const trace = timeline.levels[levelIndex];
    if (trace.samples.length === 0) continue;
    const formal = Math.max(0, trace.samples.length - 1);
    if (remaining <= formal) {
      return resolveAt(timeline, levelIndex, Math.min(remaining, trace.samples.length - 1));
    }
    remaining -= formal;
  }
  const lastIndex = timeline.levels.length - 1;
  const lastTrace = timeline.levels[lastIndex];
  if (lastTrace.samples.length === 0) return null;
  return resolveAt(timeline, lastIndex, lastTrace.samples.length - 1);
}

/** 当前层的残差密度序列（null 视为 0），供 rerun 式数据密度条使用。 */
export function residualDensity(
  timeline: FlowEntityTimeline,
  levelIndex: number,
): { iteration: number; value: number; estimated: boolean }[] {
  const trace = timeline.levels[levelIndex];
  if (!trace) return [];
  return trace.samples.map((sample) => ({
    iteration: sample.iteration,
    value: sample.residual === null ? 0 : sample.residual,
    estimated: sample.residual === null,
  }));
}
