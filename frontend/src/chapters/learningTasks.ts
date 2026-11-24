export interface PredictionTask {
  id: string;
  kind: "prediction";
  title: string;
  prompt: string;
  options: { id: string; label: string }[];
  correctOptionId: string;
  explanation: string;
}

export interface ExperimentTask {
  id: string;
  kind: "experiment";
  title: string;
  prompt: string;
  caseId: string;
  predictionTaskId: string;
  metric: string;
  metricLabel: string;
  comparison: "atLeast" | "atMost" | "between";
  threshold: number;
  upperThreshold?: number;
}

export interface ExplanationTask {
  id: string;
  kind: "explanation";
  title: string;
  prompt: string;
  experimentTaskId: string;
  minLength: number;
}

export type LearningTask = PredictionTask | ExperimentTask | ExplanationTask;

export interface LevelTaskSet {
  levelId: string;
  tasks: [PredictionTask, ExperimentTask, ExplanationTask];
}

export const learningTasks: Record<string, LevelTaskSet> = {
  "base-4": {
    levelId: "base-4",
    tasks: [
      {
        id: "base-4-predict-ransac",
        kind: "prediction",
        title: "预测 RANSAC 的作用",
        prompt: "特征匹配中存在外点时，RANSAC 最主要的贡献是什么？",
        options: [
          { id: "more-keypoints", label: "增加关键点数量" },
          { id: "robust-model", label: "剔除误匹配并稳健估计单应" },
          { id: "blend", label: "直接消除全景图接缝" },
        ],
        correctOptionId: "robust-model",
        explanation: "RANSAC 通过随机最小点集与内点一致性筛选，降低外点对模型估计的影响。",
      },
      {
        id: "base-4-run-ransac",
        kind: "experiment",
        title: "完成一次匹配与 RANSAC 实验",
        prompt: "记录预测后，调整任一实验参数触发新运行；成功结果至少需要 4 个内点。",
        caseId: "ransac_filter",
        predictionTaskId: "base-4-predict-ransac",
        metric: "inlierCount",
        metricLabel: "内点数量",
        comparison: "atLeast",
        threshold: 4,
      },
      {
        id: "base-4-explain-seam",
        kind: "explanation",
        title: "解释拼接接缝",
        prompt: "结合本次内点率与融合结果，说明接缝或重影可能来自哪些因素。",
        experimentTaskId: "base-4-run-ransac",
        minLength: 20,
      },
    ],
  },
  "seg-1": {
    levelId: "seg-1",
    tasks: [
      {
        id: "seg-1-predict-k",
        kind: "prediction",
        title: "预测簇数影响",
        prompt: "其他条件不变时，增大 K-Means 的 K 通常会怎样改变分割结果？",
        options: [
          { id: "fewer", label: "区域必然更少" },
          { id: "finer", label: "颜色分区通常更细" },
          { id: "edges", label: "自动获得语义边缘" },
        ],
        correctOptionId: "finer",
        explanation: "K 决定聚类中心数量，更大的 K 通常产生更细的颜色分区，但不保证语义正确。",
      },
      {
        id: "seg-1-run-kmeans",
        kind: "experiment",
        title: "运行 K-Means 分割",
        prompt: "记录预测后调整 K 或随机种子，完成一次至少迭代 1 轮的分割。",
        caseId: "kmeans_seg",
        predictionTaskId: "seg-1-predict-k",
        metric: "iterations",
        metricLabel: "实际迭代轮数",
        comparison: "atLeast",
        threshold: 1,
      },
      {
        id: "seg-1-explain-result",
        kind: "explanation",
        title: "解释颜色聚类局限",
        prompt: "说明本次结果中颜色相似但语义不同的区域可能被如何处理。",
        experimentTaskId: "seg-1-run-kmeans",
        minLength: 20,
      },
    ],
  },
  "geo-1": {
    levelId: "geo-1",
    tasks: [
      {
        id: "geo-1-predict-truth",
        kind: "prediction",
        title: "判断真实输入的可用指标",
        prompt: "对没有光流真值的真实双图输入，下列哪种评价最诚实？",
        options: [
          { id: "epe", label: "直接计算 EPE" },
          { id: "accuracy", label: "报告跟踪准确率" },
          { id: "consistency", label: "检查残差与正反向一致性" },
        ],
        correctOptionId: "consistency",
        explanation: "真实输入没有真值时不能计算 EPE；光度残差和正反向一致性可提供失败线索。",
      },
      {
        id: "geo-1-run-flow",
        kind: "experiment",
        title: "完成一次 LK 跟踪",
        prompt: "记录预测后调整窗口或金字塔参数并重新运行，至少得到 1 个有效跟踪点。",
        caseId: "optical_flow_lk",
        predictionTaskId: "geo-1-predict-truth",
        metric: "validTracks",
        metricLabel: "有效跟踪点数",
        comparison: "atLeast",
        threshold: 1,
      },
      {
        id: "geo-1-explain-error",
        kind: "explanation",
        title: "解释误差来源",
        prompt: "结合当前输入来源，说明残差、遮挡或弱纹理怎样影响跟踪结果。",
        experimentTaskId: "geo-1-run-flow",
        minLength: 20,
      },
    ],
  },
  "deep-3": {
    levelId: "deep-3",
    tasks: [
      {
        id: "deep-3-predict-gap",
        kind: "prediction",
        title: "预测曲线分叉含义",
        prompt: "训练损失持续下降而验证损失回升，最需要优先检查什么？",
        options: [
          { id: "overfit", label: "过拟合" },
          { id: "underfit", label: "欠拟合" },
          { id: "input", label: "输入尺寸必然错误" },
        ],
        correctOptionId: "overfit",
        explanation: "训练与验证表现分叉是过拟合的常见信号，但仍需结合数据与训练配置判断。",
      },
      {
        id: "deep-3-run-replay",
        kind: "experiment",
        title: "完整回放预计算训练曲线",
        prompt: "记录预测后重新回放至第 30 轮。此任务是预计算曲线分析，不冒充现场训练。",
        caseId: "training_curve",
        predictionTaskId: "deep-3-predict-gap",
        metric: "epoch",
        metricLabel: "已回放轮次",
        comparison: "atLeast",
        threshold: 30,
      },
      {
        id: "deep-3-explain-curve",
        kind: "explanation",
        title: "解释曲线与评估",
        prompt: "描述训练/验证曲线差异，并说明为什么还需混淆矩阵或错误样例。",
        experimentTaskId: "deep-3-run-replay",
        minLength: 20,
      },
    ],
  },
  "det-1": {
    levelId: "det-1",
    tasks: [
      {
        id: "det-1-predict-iou",
        kind: "prediction",
        title: "预测 IoU 变化",
        prompt: "保持框 A 不变，让框 B 逐渐远离 A，IoU 通常会如何变化？",
        options: [
          { id: "increase", label: "持续增大" },
          { id: "decrease", label: "减小，分离后为 0" },
          { id: "same", label: "始终不变" },
        ],
        correctOptionId: "decrease",
        explanation: "交集面积减小而并集面积增大，IoU 会下降；两框完全分离时为 0。",
      },
      {
        id: "det-1-run-iou",
        kind: "experiment",
        title: "计算一组相交框的 IoU",
        prompt: "记录预测后调整任一框参数，完成一次 IoU 大于 0 的计算。",
        caseId: "iou_calc",
        predictionTaskId: "det-1-predict-iou",
        metric: "iou",
        metricLabel: "IoU",
        comparison: "atLeast",
        threshold: 0.000001,
      },
      {
        id: "det-1-explain-iou",
        kind: "explanation",
        title: "解释交集与并集",
        prompt: "用本次两框的位置关系解释 IoU 的分子、分母及结果。",
        experimentTaskId: "det-1-run-iou",
        minLength: 20,
      },
    ],
  },
  "det-2": {
    levelId: "det-2",
    tasks: [
      {
        id: "det-2-predict-threshold",
        kind: "prediction",
        title: "预测置信度阈值影响",
        prompt: "其他条件不变，提高置信度阈值通常会怎样影响最终检测框？",
        options: [
          { id: "fewer", label: "低置信度框减少" },
          { id: "more", label: "检测框必然增多" },
          { id: "nms", label: "改变 NMS 的 IoU 定义" },
        ],
        correctOptionId: "fewer",
        explanation: "提高置信度阈值会过滤更多低分候选，但最终数量还受 NMS 与输入内容影响。",
      },
      {
        id: "det-2-run-detect",
        kind: "experiment",
        title: "完成一次检测结果实验",
        prompt: "记录预测后执行检测或调整后处理参数，成功结果至少保留 1 个检测框。",
        caseId: "onnx_detect",
        predictionTaskId: "det-2-predict-threshold",
        metric: "detectionCount",
        metricLabel: "最终检测框数",
        comparison: "atLeast",
        threshold: 1,
      },
      {
        id: "det-2-explain-postprocess",
        kind: "explanation",
        title: "解释后处理结果",
        prompt: "说明置信度过滤与 NMS 分别如何影响本次保留下来的检测框。",
        experimentTaskId: "det-2-run-detect",
        minLength: 20,
      },
    ],
  },
};

export function getLevelTasks(levelId: string): LevelTaskSet | undefined {
  return learningTasks[levelId];
}

export function getLearningTask(levelId: string, taskId: string): LearningTask | undefined {
  return getLevelTasks(levelId)?.tasks.find((task) => task.id === taskId);
}

export function taskEvidenceKey(levelId: string, taskId: string): string {
  return `${levelId}:${taskId}`;
}
