/**
 * 训练参数预设与双路对比（借鉴 deep-vision「建议参数」面板与「多路并排」布局概念）。
 *
 * 来源仓库为 AGPL-3.0，这里只吸收交互概念并用自有代码实现：
 * - 预设 = {名称, 曲线形态参数, 适用条件, 会影响什么}，点选即回填，不承诺任何效果数值；
 * - 双路并排 = 两个方案共用同一 epoch 光标，各自给统计卡，再给出汇总差值；
 * - 曲线是预计算教学示意（factor 只改变衰减/震荡形态），UI 已显式标注，不是真实训练。
 */

export interface TrainingPreset {
  id: string;
  name: string;
  /** 曲线形态参数：>1 前期下降更快但后期可能回升，<1 收敛更慢。 */
  factor: number;
  /** 适用条件。 */
  applies: string;
  /** 会影响什么。 */
  affects: string;
}

export const TRAINING_PRESETS: TrainingPreset[] = [
  {
    id: "standard",
    name: "标准课程曲线",
    factor: 1,
    applies: "多数入门演示与常规数据集。",
    affects: "损失平稳下降，验证准确率逐步贴近训练准确率。",
  },
  {
    id: "slow-lr",
    name: "小学习率",
    factor: 0.25,
    applies: "损失几乎不降、想先排除步长过小的情况。",
    affects: "每步更新变小：达到同样的下降幅度需要更多轮次。",
  },
  {
    id: "large-lr",
    name: "较大学习率",
    factor: 1.3,
    applies: "收敛过慢、希望加快前期下降时。",
    affects: "前期下降更快，但后期更容易出现波动。",
  },
  {
    id: "diverge-lr",
    name: "过大学习率",
    factor: 1.9,
    applies: "专门观察发散风险的教学场景。",
    affects: "更新步长超过损失面曲率，后期损失回升、验证准确率震荡。",
  },
];

export function getPreset(id: string): TrainingPreset {
  return TRAINING_PRESETS.find((preset) => preset.id === id) ?? TRAINING_PRESETS[0];
}

export interface TrainingCurve {
  epochs: number[];
  loss: number[];
  train: number[];
  val: number[];
}

/** 预计算教学曲线：factor 只改变衰减与震荡形态，不来自真实训练。 */
export function curveFor(epoch: number, factor = 1): TrainingCurve {
  const points = Array.from({ length: Math.max(1, epoch) }, (_, index) => index + 1);
  const loss = points.map((value) => {
    const base = 1.9 * Math.exp(-0.13 * factor * value) + 0.11;
    const diverge = factor > 1.6 && value > 13 ? ((value - 13) / 30) * 0.9 : 0;
    return Number((base + diverge).toFixed(3));
  });
  const train = points.map((value) =>
    Number(((0.6 + 0.38 * (1 - Math.exp(-0.16 * factor * value))) * 100).toFixed(1)),
  );
  const val = points.map((value) => {
    const wobble = factor > 1.6 && value > 13 ? 0.045 * Math.sin(value / 1.5) : 0.015 * Math.sin(value / 2);
    return Number(((0.56 + 0.4 * (1 - Math.exp(-0.14 * factor * value)) - wobble) * 100).toFixed(1));
  });
  return { epochs: points, loss, train, val };
}

function lastOf(values: number[]): number {
  return values.length ? values[values.length - 1]! : Number.NaN;
}

/** 双路并排的两级统计：在共同 epoch 末端比较两方案，差值保留两位以内小数。 */
export function laneComparison(laneA: TrainingCurve, laneB: TrainingCurve): {
  epochs: number;
  lossDelta: number;
  valDelta: number;
} {
  const shared = Math.min(laneA.loss.length, laneB.loss.length);
  const tailA = laneA.loss.slice(0, shared);
  const tailB = laneB.loss.slice(0, shared);
  const valA = laneA.val.slice(0, shared);
  const valB = laneB.val.slice(0, shared);
  return {
    epochs: shared,
    lossDelta: Number((lastOf(tailA) - lastOf(tailB)).toFixed(3)),
    valDelta: Number((lastOf(valA) - lastOf(valB)).toFixed(1)),
  };
}
