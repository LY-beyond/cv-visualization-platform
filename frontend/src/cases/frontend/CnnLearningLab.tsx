/**
 * CNN 学习实验室：3D 网络舞台 + 前向/反向逐层回放 + 手写数字真实推理。
 * 交互结构与参考站 cnn_visualization 对齐，3D 场景封装在 cnn/cnnScene.ts。
 */

import ReactECharts from "echarts-for-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { CNN_LAYERS, createCnnScene, layerMeta, type ActivationMap, type CnnMode, type CnnSceneHandle } from "./cnn/cnnScene";
import { loadDigitModel, predictDigit, preprocessDigitCanvas, type DigitPrediction } from "./cnn/digitModel";

interface LearningStep {
  key: string;
  title: string;
  description: string;
  latex: string;
  fallback: string;
}

const FORWARD_STEPS: LearningStep[] = [
  { key: "input", title: "输入：28×28 灰度图", description: "手写笔画被归一化为 28×28 的单通道矩阵，黑色背景、白色笔画。", latex: "x\\in[0,1]^{28\\times28}", fallback: "x ∈ [0,1]^(28×28)" },
  { key: "conv1", title: "卷积 1：32 个 3×3 核", description: "每个卷积核在整张图上滑动，输出 32 张特征图，响应边缘、端点与短笔画。", latex: "y_o=\\mathrm{ReLU}\\left(\\sum_c x_c*w_{o,c}+b_o\\right)", fallback: "y_o = ReLU(Σ_c x_c * w_oc + b_o)" },
  { key: "relu1", title: "ReLU：保留正响应", description: "负值全部置零，网络只传递“这里像某种笔画”的正证据。", latex: "\\mathrm{ReLU}(x)=\\max(0,x)", fallback: "ReLU(x) = max(0, x)" },
  { key: "pool1", title: "池化 1：空间减半", description: "2×2 最大池化把 28×28 压到 14×14，保留最强响应，降低位置敏感度。", latex: "y_{i,j}=\\max_{0\\le u,v<2}x_{2i+u,2j+v}", fallback: "y_ij = max(x_2i+u,2j+v)" },
  { key: "conv2", title: "卷积 2：组合成笔画片段", description: "64 个卷积核在 32 张特征图上组合，形成拐角、圆弧、交叉等局部结构。", latex: "y_o=\\sum_{c=1}^{32} x_c*w_{o,c}+b_o", fallback: "y_o = Σ_c x_c * w_oc + b_o" },
  { key: "relu2", title: "ReLU：第二次非线性", description: "再次过滤负响应，让特征表达更稀疏。", latex: "\\mathrm{ReLU}(x)=\\max(0,x)", fallback: "ReLU(x) = max(0, x)" },
  { key: "pool2", title: "池化 2：得到 7×7×64", description: "第二次池化后，每张特征图只剩 7×7，共 3136 个数值。", latex: "7\\times7\\times64=3136", fallback: "7×7×64 = 3136" },
  { key: "fc", title: "全连接：压缩为 128 维", description: "3136 维特征被映射为 128 维语义向量，每个神经元对应一组笔画组合。", latex: "h=\\mathrm{ReLU}(W_fx+b_f)", fallback: "h = ReLU(W_f x + b_f)" },
  { key: "softmax", title: "Softmax：输出 10 类概率", description: "10 个 logit 经 Softmax 归一化，最大概率对应的数字就是预测结果。", latex: "p_k=\\frac{e^{z_k}}{\\sum_j e^{z_j}}", fallback: "p_k = e^z_k / Σ_j e^z_j" },
];

const BACKWARD_STEPS: LearningStep[] = [
  { key: "softmax", title: "损失：交叉熵", description: "比较预测分布与真实标签的差异，得到反向传播的起点误差。", latex: "L=-\\sum_k y_k\\log p_k", fallback: "L = -Σ y_k log p_k" },
  { key: "fc", title: "全连接层梯度", description: "误差传回 128 维隐层，权重梯度等于输入与上层梯度的外积。", latex: "\\frac{\\partial L}{\\partial W_f}=h^{T}\\delta", fallback: "∂L/∂W_f = h^T δ" },
  { key: "pool2", title: "池化层梯度回传", description: "梯度只回传给窗口内取值最大的位置，其余位置为零。", latex: "\\delta_{i,j}=\\delta_{i,j}\\cdot\\mathbb{1}[x_{i,j}=\\max]", fallback: "梯度只回传最大值位置" },
  { key: "conv2", title: "卷积 2 梯度", description: "卷积核梯度由输入特征图与上层误差做相关得到，同时把误差继续向前传。", latex: "\\frac{\\partial L}{\\partial w}=\\sum x*\\delta", fallback: "∂L/∂w = Σ x * δ" },
  { key: "relu2", title: "ReLU 梯度", description: "前向为正的位置梯度原样通过，被置零的位置梯度也为零。", latex: "\\delta'=\\delta\\cdot\\mathbb{1}[x>0]", fallback: "δ' = δ · 1[x>0]" },
  { key: "pool1", title: "池化 1 梯度回传", description: "按最大值位置把误差散回 28×28 的特征图。", latex: "\\delta_{2i+u,2j+v}=\\delta_{i,j}", fallback: "误差散回最大值位置" },
  { key: "conv1", title: "卷积 1 梯度", description: "第一层卷积核学习最基础的笔画方向与边缘模式。", latex: "\\frac{\\partial L}{\\partial w_1}=\\sum x*\\delta_1", fallback: "∂L/∂w₁ = Σ x * δ₁" },
  { key: "relu1", title: "ReLU 梯度", description: "只让前向激活为正的通道参与更新。", latex: "\\delta'=\\delta\\cdot\\mathbb{1}[x>0]", fallback: "δ' = δ · 1[x>0]" },
  { key: "input", title: "到达输入：更新参数", description: "误差传遍全网络后，各层按学习率更新权重，完成一次训练迭代。", latex: "w\\leftarrow w-\\eta\\frac{\\partial L}{\\partial w}", fallback: "w ← w - η·∂L/∂w" },
];

const LAYER_ORDER = CNN_LAYERS.map((layer) => layer.key);

function toActivationMaps(prediction: DigitPrediction): Record<string, ActivationMap> {
  const { activations } = prediction;
  const conv1 = { data: activations.conv0, channels: 32, height: 28, width: 28 };
  const conv2 = { data: activations.conv1, channels: 64, height: 14, width: 14 };
  return {
    input: { data: activations.input, channels: 1, height: 28, width: 28 },
    conv1,
    relu1: conv1,
    pool1: { data: activations.pool0, channels: 32, height: 14, width: 14 },
    conv2,
    relu2: conv2,
    pool2: { data: activations.pool1, channels: 64, height: 7, width: 7 },
    fc: { data: activations.fc0, channels: 1, height: 1, width: 128 },
    softmax: { data: Float32Array.from(prediction.probabilities), channels: 1, height: 1, width: 10 },
  };
}

function lossCurve(epochs: number, factor: number): number[] {
  return Array.from({ length: epochs }, (_, index) => {
    const base = 2.35 * Math.exp(-index / (3.1 * factor)) + 0.035;
    if (factor > 1.6 && index > 13) return base + ((index - 13) / epochs) * 0.9;
    return base;
  });
}

const MODE_LABELS: Record<CnnMode, string> = {
  overview: "总览",
  forward: "前向传播",
  backward: "反向传播",
};

export default function CnnLearningLab({ meta }: { meta: CaseMeta }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sceneRef = useRef<CnnSceneHandle | null>(null);
  const modeRef = useRef<CnnMode>("overview");
  const drawingRef = useRef(false);
  const predictTimer = useRef<number>(0);

  const [mode, setMode] = useState<CnnMode>("overview");
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [probeKey, setProbeKey] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<DigitPrediction | null>(null);
  const [modelState, setModelState] = useState<"loading" | "ready" | "error">("loading");
  const [status, setStatus] = useState("正在加载 MNIST CNN 权重…");
  const [hiddenGroups, setHiddenGroups] = useState<Record<string, boolean>>({});
  const [connections, setConnections] = useState(true);
  const [trainingOpen, setTrainingOpen] = useState(false);
  const [lrCompare, setLrCompare] = useState(false);

  const steps = mode === "backward" ? BACKWARD_STEPS : FORWARD_STEPS;

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  // 3D 场景只创建一次，点击层时同步步骤与探针
  useEffect(() => {
    if (!mountRef.current) return;
    const scene = createCnnScene(mountRef.current, {
      onLayerClick: (key) => {
        setProbeKey(key);
        setPlaying(false);
        if (key) {
          const index = LAYER_ORDER.indexOf(key);
          if (index >= 0) {
            setStepIndex(index);
            scene.setStep(index, modeRef.current);
          }
        }
      },
    });
    sceneRef.current = scene;
    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  const activationMaps = useMemo(
    () => (prediction ? toActivationMaps(prediction) : null),
    [prediction],
  );

  useEffect(() => {
    sceneRef.current?.setStep(stepIndex, mode);
  }, [stepIndex, mode]);

  useEffect(() => {
    sceneRef.current?.setProbeOpen(Boolean(probeKey));
  }, [probeKey]);

  useEffect(() => {
    sceneRef.current?.setOptions({ connections });
  }, [connections]);

  const runPrediction = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !sceneRef.current) return;
    try {
      const input = preprocessDigitCanvas(canvas);
      const result = predictDigit(input);
      setPrediction(result);
      sceneRef.current.setActivations(toActivationMaps(result));
      setStatus(
        `已识别 ${result.prediction} · 置信度 ${(result.confidence * 100).toFixed(1)}% · 前向耗时 ${result.elapsedMs.toFixed(2)} ms`,
      );
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "推理失败");
    }
  }, []);

  const paintBlank = useCallback(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.strokeStyle = "#111827";
    context.lineWidth = 22;
    context.lineCap = "round";
    context.lineJoin = "round";
  }, []);

  const drawSample = useCallback(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    paintBlank();
    context.beginPath();
    context.moveTo(96, 66);
    context.bezierCurveTo(150, 38, 196, 66, 158, 112);
    context.bezierCurveTo(206, 126, 208, 196, 152, 216);
    context.bezierCurveTo(116, 226, 92, 210, 84, 190);
    context.stroke();
    window.clearTimeout(predictTimer.current);
    predictTimer.current = window.setTimeout(runPrediction, 120);
  }, [paintBlank, runPrediction]);

  // 初始化画布与模型权重
  useEffect(() => {
    paintBlank();
    let cancelled = false;
    loadDigitModel()
      .then(() => {
        if (cancelled) return;
        setModelState("ready");
        drawSample();
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setModelState("error");
        setStatus(error instanceof Error ? error.message : "权重加载失败");
      });
    return () => {
      cancelled = true;
      window.clearTimeout(predictTimer.current);
    };
  }, [drawSample, paintBlank]);

  useEffect(() => {
    if (!playing || mode === "overview") return;
    const total = steps.length;
    const timer = window.setInterval(() => {
      setStepIndex((previous) => (previous + 1) % total);
    }, Math.max(420, 1250 / speed));
    return () => window.clearInterval(timer);
  }, [playing, mode, speed, steps.length]);

  const changeMode = (next: CnnMode) => {
    const nextSteps = next === "backward" ? BACKWARD_STEPS : FORWARD_STEPS;
    setPlaying(false);
    setMode(next);
    setStepIndex(0);
    setProbeKey(next === "overview" ? null : nextSteps[0].key);
    sceneRef.current?.setMode(next);
  };

  const selectStep = (index: number) => {
    setPlaying(false);
    setStepIndex(index);
    setProbeKey(steps[index].key);
  };

  const pointFor = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const startDraw = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const context = event.currentTarget.getContext("2d");
    if (!context) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drawingRef.current = true;
    const point = pointFor(event);
    paintBlank();
    context.beginPath();
    context.moveTo(point.x, point.y);
    setProbeKey(null);
  };

  const moveDraw = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    event.preventDefault();
    const context = event.currentTarget.getContext("2d");
    if (!context) return;
    const point = pointFor(event);
    context.lineTo(point.x, point.y);
    context.stroke();
  };

  const endDraw = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    event.currentTarget.getContext("2d")?.closePath();
    window.clearTimeout(predictTimer.current);
    predictTimer.current = window.setTimeout(runPrediction, 260);
    setStatus("正在计算各层激活…");
  };

  const toggleGroup = (group: string) => {
    const next = !hiddenGroups[group];
    setHiddenGroups((previous) => ({ ...previous, [group]: next }));
    if (group === "head") {
      sceneRef.current?.setLayerVisibility("head", !next);
      sceneRef.current?.setLayerVisibility("output", !next);
    } else {
      sceneRef.current?.setLayerVisibility(group, !next);
    }
  };

  const probe = probeKey ? layerMeta(probeKey) : null;
  const probeStats = useMemo(() => {
    if (!probe || !activationMaps) return null;
    const map = activationMaps[probe.key];
    if (!map) return null;
    let max = 0;
    let sum = 0;
    let active = 0;
    for (const value of map.data) {
      if (value > max) max = value;
      sum += value;
      if (Math.abs(value) > 0.01) active += 1;
    }
    return {
      max,
      mean: sum / Math.max(1, map.data.length),
      activeRatio: active / Math.max(1, map.data.length),
      count: map.data.length,
    };
  }, [activationMaps, probe]);

  const currentStep = mode === "overview" ? null : steps[Math.min(stepIndex, steps.length - 1)];

  const trainingOption = useMemo(() => {
    const epochs = Array.from({ length: 30 }, (_, index) => index + 1);
    const series = [
      { name: "训练损失", data: lossCurve(30, 1), color: "#6366f1" },
      { name: "验证损失", data: lossCurve(30, 0.82), color: "#22d3ee" },
    ];
    if (lrCompare) {
      series.push(
        { name: "学习率 0.1×", data: lossCurve(30, 0.25), color: "#f59e0b" },
        { name: "学习率 4×", data: lossCurve(30, 1.9), color: "#f43f5e" },
      );
    }
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      legend: { textStyle: { color: "#94a3b8", fontSize: 11 }, top: 0 },
      grid: { left: 40, right: 16, top: 36, bottom: 28 },
      xAxis: {
        type: "category",
        data: epochs,
        name: "epoch",
        nameTextStyle: { color: "#94a3b8", fontSize: 10 },
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        axisLine: { lineStyle: { color: "#334155" } },
      },
      yAxis: {
        type: "value",
        name: "loss",
        nameTextStyle: { color: "#94a3b8", fontSize: 10 },
        axisLabel: { color: "#94a3b8", fontSize: 10 },
        splitLine: { lineStyle: { color: "rgba(148,163,184,0.15)" } },
      },
      series: series.map((item) => ({
        name: item.name,
        type: "line",
        smooth: true,
        showSymbol: false,
        lineStyle: { width: 2, color: item.color },
        itemStyle: { color: item.color },
        data: item.data.map((value) => Number(value.toFixed(4))),
      })),
    };
  }, [lrCompare]);

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[290px_minmax(0,1fr)]">
        <div className="space-y-3">
          <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <div className="mb-2 flex items-center justify-between">
              <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">手写一个数字</p>
              <span className="text-[10px] text-slate-400">松开后自动推理</span>
            </div>
            <canvas
              ref={canvasRef}
              width={280}
              height={280}
              onPointerDown={startDraw}
              onPointerMove={moveDraw}
              onPointerUp={endDraw}
              onPointerCancel={endDraw}
              className="mx-auto block w-full max-w-[280px] cursor-crosshair touch-none rounded-lg border border-slate-200 bg-white"
            />
            <div className="mt-2 flex items-center gap-2">
              <button
                type="button"
                onClick={drawSample}
                className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 hover:text-brand-700 dark:border-slate-700 dark:text-slate-300"
              >
                示例数字
              </button>
              <button
                type="button"
                onClick={() => {
                  paintBlank();
                  setPrediction(null);
                  setStatus("画布已清空");
                }}
                className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-rose-300 hover:text-rose-600 dark:border-slate-700 dark:text-slate-300"
              >
                清空
              </button>
              <span
                className={`ml-auto text-[10px] ${
                  modelState === "error" ? "text-rose-500" : modelState === "ready" ? "text-emerald-600 dark:text-emerald-400" : "text-amber-500"
                }`}
              >
                {modelState === "loading" ? "加载权重…" : modelState === "ready" ? "浏览器端推理" : "模型不可用"}
              </span>
            </div>
            <p className="mt-2 break-words text-[11px] leading-relaxed text-slate-400">{status}</p>
          </div>

          {prediction && (
            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
              <div className="flex items-end justify-between">
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-slate-400">预测结果</p>
                  <p className="text-3xl font-bold text-brand-600 dark:text-brand-300">{prediction.prediction}</p>
                </div>
                <div className="text-right">
                  <p className="text-[10px] uppercase tracking-wider text-slate-400">置信度</p>
                  <p className="text-lg font-semibold text-slate-700 dark:text-slate-200">
                    {(prediction.confidence * 100).toFixed(1)}%
                  </p>
                </div>
              </div>
              <div className="mt-2 grid grid-cols-10 gap-0.5">
                {prediction.probabilities.map((value, index) => (
                  <div key={index} className="flex flex-col items-center gap-0.5">
                    <div className="flex h-8 w-full items-end rounded-sm bg-slate-100 dark:bg-slate-800">
                      <div
                        className={`w-full rounded-sm ${index === prediction.prediction ? "bg-brand-500" : "bg-slate-300 dark:bg-slate-600"}`}
                        style={{ height: `${Math.max(2, value * 100)}%` }}
                      />
                    </div>
                    <span className={`text-[9px] ${index === prediction.prediction ? "text-brand-600 dark:text-brand-300" : "text-slate-400"}`}>
                      {index}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">显示控制</p>
            <div className="space-y-1.5 text-xs text-slate-500 dark:text-slate-400">
              {[
                { group: "input", label: "输入层" },
                { group: "conv1", label: "卷积/池化 1" },
                { group: "conv2", label: "卷积/池化 2" },
                { group: "head", label: "全连接与输出" },
              ].map((item) => (
                <label key={item.group} className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={!hiddenGroups[item.group]}
                    onChange={() => toggleGroup(item.group)}
                    className="h-3 w-3 rounded border-slate-300"
                  />
                  {item.label}
                </label>
              ))}
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={connections}
                  onChange={(event) => setConnections(event.target.checked)}
                  className="h-3 w-3 rounded border-slate-300"
                />
                层间连线与粒子
              </label>
            </div>
            <p className="mt-2 text-[10px] leading-relaxed text-slate-400">点击 3D 舞台中的任意层，可查看该层结构与当前激活统计。</p>
          </div>
        </div>

        <div className="min-w-0 space-y-3">
          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900">
            <div className="flex rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
              {(Object.keys(MODE_LABELS) as CnnMode[]).map((item) => (
                <button
                  key={item}
                  type="button"
                  onClick={() => changeMode(item)}
                  className={`rounded-md px-2.5 py-1 text-xs transition-colors ${
                    mode === item
                      ? "bg-white font-semibold text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300"
                      : "text-slate-500 dark:text-slate-400"
                  }`}
                >
                  {MODE_LABELS[item]}
                </button>
              ))}
            </div>
            <button
              type="button"
              disabled={mode === "overview"}
              onClick={() => setPlaying((previous) => !previous)}
              className="rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-40"
            >
              {playing ? "暂停" : "播放"}
            </button>
            <label className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
              速度
              <input
                type="range"
                min={0.5}
                max={2}
                step={0.5}
                value={speed}
                onChange={(event) => setSpeed(Number(event.target.value))}
                className="w-16"
              />
              {speed}×
            </label>
            <button
              type="button"
              onClick={() => {
                sceneRef.current?.resetView();
                setProbeKey(null);
              }}
              className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
            >
              重置视角
            </button>
            <button
              type="button"
              onClick={() => setTrainingOpen(true)}
              className="ml-auto rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
            >
              训练轨迹
            </button>
          </div>

          <div
            className="relative overflow-hidden rounded-xl border border-slate-200 shadow-inner dark:border-slate-700"
            style={{ background: "linear-gradient(180deg,#e9f2ff 0%,#ffffff 52%,#eef2f9 100%)" }}
          >
            <div ref={mountRef} className="h-[360px] w-full sm:h-[440px] lg:h-[500px]" />
            <div className="pointer-events-none absolute left-3 top-2 text-[10px] text-slate-500">
              拖拽旋转 · 滚轮缩放 · 点击层查看细节
            </div>

            {probe && (
              <div className="absolute bottom-3 left-3 max-h-[70%] w-[min(270px,72%)] overflow-y-auto rounded-xl border border-brand-200 bg-white/95 p-3 shadow-lg backdrop-blur dark:border-brand-800 dark:bg-slate-900/95">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="text-xs font-semibold text-slate-800 dark:text-slate-100">{probe.name}</p>
                    <p className="text-[10px] text-slate-400">{probe.shape} · {probe.label}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setProbeKey(null)}
                    className="text-xs text-slate-400 hover:text-rose-500"
                  >
                    ✕
                  </button>
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{probe.role}</p>
                <Formula latex={probe.formula} fallback={probe.formula} displayMode={false} className="mt-1.5 text-[11px]" />
                <p className="mt-1.5 text-[10px] text-slate-400">实现：{probe.implementation}</p>
                {probeStats && (
                  <div className="mt-2 grid grid-cols-3 gap-1 text-center">
                    {[
                      { label: "最大值", value: probeStats.max.toFixed(2) },
                      { label: "均值", value: probeStats.mean.toFixed(3) },
                      { label: "非零占比", value: `${(probeStats.activeRatio * 100).toFixed(0)}%` },
                    ].map((item) => (
                      <div key={item.label} className="rounded-md bg-slate-50 py-1 dark:bg-slate-800">
                        <p className="text-[9px] text-slate-400">{item.label}</p>
                        <p className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">{item.value}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            {currentStep ? (
              <>
                <div className="flex items-center gap-2">
                  <span className="rounded-full bg-brand-50 px-2 py-0.5 text-[10px] font-semibold text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
                    {mode === "backward" ? "反向" : "前向"} {stepIndex + 1}/{steps.length}
                  </span>
                  <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">{currentStep.title}</p>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{currentStep.description}</p>
                <Formula latex={currentStep.latex} fallback={currentStep.fallback} displayMode={false} className="mt-1 text-[11px]" />
              </>
            ) : (
              <>
                <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">总览：一个 9 层 CNN 的完整数据流</p>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  左侧手写数字后，真实权重会在浏览器端完成一次前向，各层纹理就是这次输入的激活。
                  切换到“前向传播”或“反向传播”可逐步回放，也可以在 3D 舞台中直接点击某一层。
                </p>
              </>
            )}
          </div>

          {mode !== "overview" && (
            <div className="scrollbar-thin flex gap-1.5 overflow-x-auto pb-1">
              {steps.map((item, index) => (
                <button
                  key={`${mode}-${item.key}`}
                  type="button"
                  onClick={() => selectStep(index)}
                  className={`shrink-0 rounded-full border px-2.5 py-1 text-[10px] transition-colors ${
                    index === stepIndex
                      ? "border-brand-400 bg-brand-50 font-semibold text-brand-700 dark:border-brand-600 dark:bg-brand-900/30 dark:text-brand-300"
                      : "border-slate-200 text-slate-500 hover:border-brand-200 dark:border-slate-700 dark:text-slate-400"
                  }`}
                >
                  {index + 1}. {layerMeta(item.key)?.label ?? item.key}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {trainingOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4"
          onClick={(event) => {
            if (event.target === event.currentTarget) setTrainingOpen(false);
          }}
        >
          <div className="w-full max-w-2xl rounded-2xl border border-slate-200 bg-white p-4 shadow-2xl dark:border-slate-700 dark:bg-slate-900">
            <div className="flex items-center justify-between gap-3">
              <div>
                <p className="text-sm font-semibold text-slate-800 dark:text-slate-100">训练轨迹</p>
                <p className="text-[11px] text-slate-400">示意数据，用于讲解学习率对收敛与发散的影响</p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setLrCompare((previous) => !previous)}
                  className={`rounded-lg border px-2 py-1 text-[11px] ${
                    lrCompare
                      ? "border-brand-300 bg-brand-50 text-brand-700 dark:border-brand-700 dark:bg-brand-900/30 dark:text-brand-300"
                      : "border-slate-200 text-slate-500 dark:border-slate-700 dark:text-slate-400"
                  }`}
                >
                  对比学习率
                </button>
                <button
                  type="button"
                  onClick={() => setTrainingOpen(false)}
                  className="rounded-lg px-2 py-1 text-xs text-slate-400 hover:text-rose-500"
                >
                  ✕
                </button>
              </div>
            </div>
            <ReactECharts option={trainingOption} style={{ height: 300 }} notMerge />
            <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
              曲线为教学示意：学习率过小收敛慢，过大则震荡甚至发散；真实训练中还会配合动量、权重衰减与学习率调度。
            </p>
          </div>
        </div>
      )}
    </CaseFrame>
  );
}
