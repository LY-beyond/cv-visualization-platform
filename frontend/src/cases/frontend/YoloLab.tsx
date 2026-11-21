import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import { loadYoloModel, runYolo } from "../../inference/yolo";
import {
  COCO_CLASSES,
  SAMPLE_COLORS,
  YOLO,
  classCn,
  colorForClass,
  loadRcnnDemo,
  loadYoloSamples,
  runNms,
  type ModelLoadInfo,
  type RcnnDemo,
  type YoloBox,
  type YoloResult,
  type YoloSample,
} from "../../inference/yoloConfig";
import CaseFrame from "../CaseFrame";
import "../segformerLab.css";
import "../yoloLab.css";

type Mode = "yolo" | "rcnn";
type Source = "model" | "preset";

const MAX_SIDE = 1280;

const YOLO_STEPS = [
  {
    key: "input",
    label: "输入图像",
    formula: "H × W × 3",
    desc: "原始图像进入检测器前只做尺寸对齐，不裁剪内容，保证框坐标可逆映射回原图。",
  },
  {
    key: "letterbox",
    label: "Letterbox",
    formula: "s = min(640/W, 640/H)；pad = (640 − s·W, 640 − s·H)/2",
    desc: "等比缩放后居中填充到 640×640，左右/上下灰边即为 letterbox 填充区域。",
  },
  {
    key: "forward",
    label: "前向输出",
    formula: "output: [1, 84, 8400] = 4 box + 80 类",
    desc: "YOLO11n 在三个尺度上共产生 8400 个 anchor，每个 anchor 直接回归 4 个归一化坐标与 80 类得分。",
  },
  {
    key: "confidence",
    label: "置信度过滤",
    formula: "score = max_c P(c | anchor) ≥ t_conf",
    desc: "YOLO11 没有独立 objectness，直接取 80 类最大得分作为置信度，低于阈值的候选在此丢弃。",
  },
  {
    key: "decode",
    label: "解码坐标",
    formula: "x₁ = cx − w/2，再减去 padding 并除以缩放比 s",
    desc: "模型输出为归一化 center-xywh；乘 640 得到输入像素坐标，再逆变换回原图。",
  },
  {
    key: "nms",
    label: "NMS 抑制",
    formula: "IoU(A, B) > t_iou ⇒ 删除低分框 B",
    desc: "同一类别内按分数排序，保留高分框并抑制与其重叠过大的重复框，抑制过程在画布上闪烁后淡出。",
  },
  {
    key: "final",
    label: "绘制结果",
    formula: "K = |kept|，标签取 argmax 类别",
    desc: "最终框按类别着色并标注类别与置信度，可在右侧观察窗查看分布与直方图。",
  },
];

const PHASE_LABEL = ["图像", "填充", "前向", "过滤", "解码", "NMS", "结果"];

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const element = new Image();
    element.onload = () => resolve(element);
    element.onerror = () => reject(new Error("示例图片加载失败"));
    element.src = url;
  });
}

function toPresetBoxes(sample: YoloSample): YoloBox[] {
  return sample.boxes.map((box) => ({
    x1: box.bbox[0],
    y1: box.bbox[1],
    x2: box.bbox[2],
    y2: box.bbox[3],
    score: box.score,
    classId: Math.max(0, COCO_CLASSES.indexOf(box.label)),
    label: box.label,
    color: SAMPLE_COLORS[box.label],
  }));
}

function colorOf(box: YoloBox): string {
  return box.color ?? colorForClass(box.classId);
}

function rgba(hex: string, alpha: number): string {
  const value = hex.replace("#", "");
  const normalized =
    value.length === 3
      ? value
          .split("")
          .map((char) => `${char}${char}`)
          .join("")
      : value;
  const parsed = Number.parseInt(normalized, 16);
  return `rgba(${(parsed >> 16) & 255}, ${(parsed >> 8) & 255}, ${parsed & 255}, ${alpha})`;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
) {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

function drawTag(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  color: string,
) {
  ctx.font = "600 11px ui-sans-serif, system-ui, sans-serif";
  const width = ctx.measureText(text).width + 10;
  const height = 17;
  const left = Math.max(2, Math.min(x, ctx.canvas.width - width - 2));
  const top = y - height < 2 ? y + 2 : y - height;
  ctx.fillStyle = color;
  roundRect(ctx, left, top, width, height, 4);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.textBaseline = "middle";
  ctx.fillText(text, left + 5, top + height / 2 + 0.5);
}

function drawBox(
  ctx: CanvasRenderingContext2D,
  box: { x1: number; y1: number; x2: number; y2: number },
  scale: number,
  color: string,
  options: { dash?: number[]; width?: number; alpha?: number; tag?: string; cross?: boolean },
) {
  const x = box.x1 * scale;
  const y = box.y1 * scale;
  const width = Math.max(1, (box.x2 - box.x1) * scale);
  const height = Math.max(1, (box.y2 - box.y1) * scale);
  ctx.save();
  ctx.globalAlpha = options.alpha ?? 1;
  ctx.strokeStyle = color;
  ctx.lineWidth = options.width ?? 2;
  ctx.setLineDash(options.dash ?? []);
  ctx.strokeRect(x, y, width, height);
  ctx.setLineDash([]);
  if (options.cross) {
    ctx.beginPath();
    ctx.moveTo(x + width / 2 - 4, y + height / 2);
    ctx.lineTo(x + width / 2 + 4, y + height / 2);
    ctx.moveTo(x + width / 2, y + height / 2 - 4);
    ctx.lineTo(x + width / 2, y + height / 2 + 4);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  if (options.tag) drawTag(ctx, options.tag, x, y, rgba(color, 0.92));
  ctx.restore();
}

export default function YoloLab({ meta }: { meta: CaseMeta }) {
  const [samples, setSamples] = useState<YoloSample[]>([]);
  const [rcnn, setRcnn] = useState<RcnnDemo | null>(null);
  const [sampleId, setSampleId] = useState("");
  const [uploadUrl, setUploadUrl] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState("");
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [mode, setMode] = useState<Mode>("yolo");
  const [source, setSource] = useState<Source>("model");
  const [conf, setConf] = useState(0.45);
  const [iou, setIou] = useState(0.45);
  const [showLabels, setShowLabels] = useState(true);
  const [showSuppressed, setShowSuppressed] = useState(true);
  const [showLetterbox, setShowLetterbox] = useState(true);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [result, setResult] = useState<YoloResult | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelLoadInfo | null>(null);
  const [modelState, setModelState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [inferState, setInferState] = useState<"idle" | "running" | "done" | "error">("idle");
  const [error, setError] = useState<string | null>(null);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [reveal, setReveal] = useState(1);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const miniRef = useRef<HTMLCanvasElement | null>(null);
  const modelRef = useRef<"idle" | "loading" | "ready" | "error">("idle");
  const runSeq = useRef(0);

  const sample = useMemo(() => samples.find((item) => item.id === sampleId) ?? null, [samples, sampleId]);
  const steps = mode === "yolo" ? YOLO_STEPS : (rcnn?.rcnnSteps ?? []).map((item) => ({
    key: item.id,
    label: item.title,
    formula: "",
    desc: item.detail,
  }));
  const stepIndex = Math.min(step, Math.max(0, steps.length - 1));
  const activeStep = steps[stepIndex];

  const presetBoxes = useMemo(() => (sample ? toPresetBoxes(sample) : []), [sample]);
  const pool = useMemo(() => {
    if (source === "model" && result) return result.candidates;
    return presetBoxes;
  }, [source, result, presetBoxes]);
  const aboveConf = useMemo(() => pool.filter((box) => box.score >= conf), [pool, conf]);
  const nms = useMemo(() => runNms(aboveConf, iou), [aboveConf, iou]);
  const visibleKept = useMemo(
    () => nms.kept.filter((box) => !hidden.has(box.label)),
    [nms.kept, hidden],
  );
  const visibleSuppressed = useMemo(
    () => nms.suppressed.filter((box) => !hidden.has(box.label)),
    [nms.suppressed, hidden],
  );

  const classTotals = useMemo(() => {
    const counts = new Map<string, { label: string; count: number; color: string }>();
    aboveConf.forEach((box) => {
      const entry = counts.get(box.label) ?? { label: box.label, count: 0, color: colorOf(box) };
      entry.count += 1;
      counts.set(box.label, entry);
    });
    return [...counts.values()].sort((a, b) => b.count - a.count);
  }, [aboveConf]);

  const histogram = useMemo(() => {
    const buckets = new Array(10).fill(0) as number[];
    aboveConf.forEach((box) => {
      buckets[Math.min(9, Math.floor(box.score * 10))] += 1;
    });
    return buckets;
  }, [aboveConf]);
  const maxBucket = Math.max(1, ...histogram);

  const inRcnn = mode === "rcnn";

  useEffect(() => {
    let cancelled = false;
    Promise.all([loadYoloSamples(), loadRcnnDemo()])
      .then(([items, demo]) => {
        if (cancelled) return;
        setSamples(items);
        setRcnn(demo);
        const initial = items.find((item) => item.id === "bangkok_traffic") ?? items[0];
        if (initial) {
          setSampleId(initial.id);
          setImageUrl(initial.image);
          setConf(initial.confidence_threshold);
          setIou(initial.nms_iou_threshold);
        }
      })
      .catch((loadError) => {
        if (!cancelled) setError(loadError instanceof Error ? loadError.message : "检测数据加载失败");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (modelRef.current !== "idle") return;
    modelRef.current = "loading";
    setModelState("loading");
    loadYoloModel()
      .then((info) => {
        setModelInfo(info);
        setModelState("ready");
        modelRef.current = "ready";
      })
      .catch((loadError) => {
        setModelState("error");
        modelRef.current = "error";
        setError(loadError instanceof Error ? loadError.message : "YOLO 模型加载失败");
        setSource("preset");
      });
  }, []);

  const runModel = useCallback(async (url: string) => {
    if (modelRef.current !== "ready" || !url) return;
    const seq = runSeq.current + 1;
    runSeq.current = seq;
    setInferState("running");
    setError(null);
    try {
      const blob = await fetch(url).then((response) => response.blob());
      const bitmap = await createImageBitmap(blob);
      const output = await runYolo(bitmap);
      if (seq !== runSeq.current) return;
      setResult(output);
      setInferState("done");
      setSource("model");
      setStep(YOLO_STEPS.length - 1);
    } catch (inferError) {
      if (seq !== runSeq.current) return;
      setInferState("error");
      setError(inferError instanceof Error ? inferError.message : "YOLO 推理失败");
      setSource("preset");
    }
  }, []);

  useEffect(() => {
    if (!imageUrl) return;
    let cancelled = false;
    loadImage(imageUrl)
      .then((loaded) => {
        if (cancelled) return;
        setImage(loaded);
      })
      .catch(() => setError("示例图片加载失败"));
    return () => {
      cancelled = true;
    };
  }, [imageUrl]);

  // 模型晚于图片就绪时补一次自动推理
  useEffect(() => {
    if (mode !== "yolo" || modelState !== "ready" || !imageUrl) return;
    if (result || inferState === "running" || source !== "model") return;
    void runModel(imageUrl);
  }, [modelState, imageUrl, mode, result, inferState, source, runModel]);

  // 结果到达后播放一次框出现 / 抑制淡出动画
  useEffect(() => {
    if (!result) return;
    let frame = 0;
    const start = performance.now();
    const tick = () => {
      const progress = Math.min(1, (performance.now() - start) / 700);
      setReveal(progress);
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [result]);

  // 自动播放步骤
  useEffect(() => {
    if (!playing) return;
    if (stepIndex >= steps.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setStep((value) => value + 1), 950);
    return () => window.clearTimeout(timer);
  }, [playing, stepIndex, steps.length]);

  // 主画布
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !image) return;
    const scale = Math.min(1, MAX_SIDE / Math.max(image.naturalWidth, image.naturalHeight));
    const width = Math.max(1, Math.round(image.naturalWidth * scale));
    const height = Math.max(1, Math.round(image.naturalHeight * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(image, 0, 0, width, height);

    if (inRcnn && rcnn) {
      const scaled = (box: [number, number, number, number]) => ({
        x1: box[0],
        y1: box[1],
        x2: box[2],
        y2: box[3],
      });
      if (stepIndex >= 5) {
        rcnn.groundTruth.forEach((item) =>
          drawBox(ctx, scaled(item.bbox), scale, item.color, { width: 2, tag: `GT ${item.class}` }),
        );
      }
      rcnn.proposals.forEach((proposal) => {
        const color = proposal.class === "background" ? "#94a3b8" : (SAMPLE_COLORS[proposal.class] ?? "#f97316");
        const active = stepIndex >= 1;
        if (!active) return;
        drawBox(ctx, scaled(proposal.bbox), scale, color, {
          dash: stepIndex >= 5 ? [] : [6, 4],
          width: stepIndex >= 5 ? 2 : 1.4,
          alpha: proposal.class === "background" ? 0.5 : 0.9,
          tag: stepIndex >= 4 ? `${proposal.class} ${proposal.score.toFixed(2)}` : proposal.id,
        });
        if (stepIndex >= 5) {
          drawBox(ctx, scaled(proposal.refined), scale, "#22c55e", { dash: [3, 3], width: 1.2 });
        }
      });
      return;
    }

    if (stepIndex >= 1) {
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.55)";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
      ctx.restore();
    }

    if (stepIndex === 3) {
      aboveConf.forEach((box) =>
        drawBox(ctx, box, scale, "#94a3b8", { width: 1, dash: [2, 3], alpha: 0.8 }),
      );
    }

    if (stepIndex === 4) {
      aboveConf.forEach((box) =>
        drawBox(ctx, box, scale, "#22d3ee", { width: 1.2, dash: [4, 3], alpha: 0.9, cross: true }),
      );
    }

    if (stepIndex >= 5) {
      if (showSuppressed) {
        visibleSuppressed.forEach((box) => {
          const alpha = 0.2 + 0.55 * (1 - reveal);
          drawBox(ctx, box, scale, "#ef4444", {
            width: 1.6,
            dash: [5, 4],
            alpha,
            tag: showLabels ? `${classCn(box.label)} ${box.score.toFixed(2)}` : undefined,
          });
        });
      }
      visibleKept.forEach((box) => {
        drawBox(ctx, box, scale, colorOf(box), {
          width: 2.2,
          alpha: 0.35 + 0.65 * reveal,
          tag: showLabels ? `${classCn(box.label)} ${box.score.toFixed(2)}` : undefined,
        });
      });
    }
  }, [
    image,
    inRcnn,
    rcnn,
    stepIndex,
    reveal,
    aboveConf,
    visibleKept,
    visibleSuppressed,
    showLabels,
    showSuppressed,
  ]);

  // Letterbox 输入预览
  useEffect(() => {
    const canvas = miniRef.current;
    if (!canvas || !image || inRcnn) return;
    const size = 132;
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const scale = Math.min(size / image.naturalWidth, size / image.naturalHeight);
    const drawWidth = image.naturalWidth * scale;
    const drawHeight = image.naturalHeight * scale;
    const padX = (size - drawWidth) / 2;
    const padY = (size - drawHeight) / 2;
    ctx.fillStyle = "#4b5563";
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(image, padX, padY, drawWidth, drawHeight);
    ctx.strokeStyle = "rgba(56,189,248,0.9)";
    ctx.setLineDash([3, 3]);
    ctx.lineWidth = 1;
    ctx.strokeRect(padX + 0.5, padY + 0.5, drawWidth - 1, drawHeight - 1);
    ctx.setLineDash([]);
  }, [image, inRcnn, showLetterbox]);

  const pickSample = (item: YoloSample) => {
    setSampleId(item.id);
    setUploadUrl(null);
    setImageUrl(item.image);
    setConf(item.confidence_threshold);
    setIou(item.nms_iou_threshold);
    setHidden(new Set());
    setResult(null);
    setStep(0);
    setSource(modelRef.current === "ready" ? "model" : "preset");
  };

  const onUpload = (file: File | null) => {
    if (!file) return;
    if (uploadUrl) URL.revokeObjectURL(uploadUrl);
    const url = URL.createObjectURL(file);
    setUploadUrl(url);
    setImageUrl(url);
    setResult(null);
    setStep(0);
  };

  const switchMode = (next: Mode) => {
    if (next === mode) return;
    setMode(next);
    setStep(0);
    setPlaying(false);
    if (next === "rcnn") {
      const target = samples.find((item) => item.id === (rcnn?.image.sampleId ?? "crosswalk_people")) ?? samples[0];
      if (target) {
        setSampleId(target.id);
        setImageUrl(target.image);
        setResult(null);
      }
    } else if ((sampleId === "crosswalk_people" || !sampleId) && samples[0]) {
      const target = samples.find((item) => item.id === sampleId) ?? samples[0];
      setSampleId(target.id);
      setImageUrl(target.image);
    }
  };

  const toggleClass = (label: string) => {
    const next = new Set(hidden);
    if (next.has(label)) next.delete(label);
    else next.add(label);
    setHidden(next);
  };

  const inferenceMs = result?.timings;

  return (
    <CaseFrame meta={meta}>
      <div className="sem-lab yolo-lab">
        <aside className="sem-col sem-col--left">
          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Samples</span>
                <h4>检测样例</h4>
              </div>
              <small>{samples.length} 张</small>
            </header>
            <div className="sem-samples">
              {samples.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`sem-sample${item.id === sampleId ? " is-active" : ""}`}
                  onClick={() => pickSample(item)}
                >
                  <img src={item.image} alt={item.name} />
                  <span>{item.name}</span>
                  <em>{item.boxes.length} 个框</em>
                </button>
              ))}
            </div>
            <label className="sem-upload">
              上传图片
              <input type="file" accept="image/*" onChange={(event) => onUpload(event.target.files?.[0] ?? null)} />
            </label>
            {inRcnn && <p className="sem-hint">R-CNN 回放固定使用 Crosswalk People 示例。</p>}
          </section>

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Architecture</span>
                <h4>检测范式</h4>
              </div>
            </header>
            <div className="sem-segment">
              <button type="button" className={mode === "yolo" ? "is-active" : ""} onClick={() => switchMode("yolo")}>
                YOLO11 单阶段
              </button>
              <button type="button" className={mode === "rcnn" ? "is-active" : ""} onClick={() => switchMode("rcnn")}>
                R-CNN 两阶段
              </button>
            </div>
            {!inRcnn && (
              <div className="sem-segment" style={{ marginTop: 8 }}>
                <button
                  type="button"
                  className={source === "model" ? "is-active" : ""}
                  disabled={modelState !== "ready"}
                  onClick={() => setSource("model")}
                >
                  模型推理
                </button>
                <button
                  type="button"
                  className={source === "preset" ? "is-active" : ""}
                  onClick={() => setSource("preset")}
                >
                  预设框
                </button>
              </div>
            )}
            {!inRcnn && inferState === "running" && <p className="sem-hint">正在浏览器内执行 YOLO11n 前向…</p>}
            {!inRcnn && modelState === "error" && (
              <p className="sem-hint sem-hint--warn">模型不可用，已自动切换到预设框。</p>
            )}
          </section>

          {!inRcnn && (
            <section className="sem-card">
              <header className="sem-card-head">
                <div>
                  <span className="sem-eyebrow">Thresholds</span>
                  <h4>双阈值联动</h4>
                </div>
                <small>{visibleKept.length} 框</small>
              </header>
              <label className="sem-range">
                <span>
                  置信度阈值 <b>{(conf * 100).toFixed(0)}%</b>
                </span>
                <input
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.01}
                  value={conf}
                  onChange={(event) => setConf(Number(event.target.value))}
                />
              </label>
              <label className="sem-range">
                <span>
                  NMS IoU <b>{iou.toFixed(2)}</b>
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.01}
                  value={iou}
                  onChange={(event) => setIou(Number(event.target.value))}
                />
              </label>
              <label className="sem-switch">
                <input
                  type="checkbox"
                  checked={showSuppressed}
                  onChange={(event) => setShowSuppressed(event.target.checked)}
                />
                <span>显示被抑制框</span>
              </label>
              <label className="sem-switch">
                <input
                  type="checkbox"
                  checked={showLabels}
                  onChange={(event) => setShowLabels(event.target.checked)}
                />
                <span>绘制类别标签</span>
              </label>
              <label className="sem-switch">
                <input
                  type="checkbox"
                  checked={showLetterbox}
                  onChange={(event) => setShowLetterbox(event.target.checked)}
                />
                <span>显示 letterbox 预览</span>
              </label>
            </section>
          )}

          {!inRcnn && (
            <section className="sem-card">
              <header className="sem-card-head">
                <div>
                  <span className="sem-eyebrow">Filter</span>
                  <h4>类别过滤</h4>
                </div>
                <button type="button" className="sem-link" onClick={() => setHidden(new Set())}>
                  全部显示
                </button>
              </header>
              <div className="sem-chips">
                {classTotals.slice(0, 10).map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    className={`sem-chip${hidden.has(item.label) ? " is-off" : ""}`}
                    onClick={() => toggleClass(item.label)}
                    title={classCn(item.label)}
                  >
                    <i style={{ background: item.color }} />
                    {classCn(item.label)}
                    <em>{item.count}</em>
                  </button>
                ))}
                {classTotals.length === 0 && <p className="sem-hint">暂无类别统计</p>}
              </div>
            </section>
          )}

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Model</span>
                <h4>模型状态</h4>
              </div>
              <b
                className={`sem-status ${
                  modelState === "ready"
                    ? "sem-status--ready"
                    : modelState === "error"
                      ? "sem-status--error"
                      : "sem-status--loading"
                }`}
              >
                {modelState === "ready" ? "就绪" : modelState === "error" ? "失败" : "加载中"}
              </b>
            </header>
            <dl className="sem-kv">
              <div>
                <dt>权重</dt>
                <dd>{modelInfo ? "YOLO11n · 12.2 MB" : "—"}</dd>
              </div>
              <div>
                <dt>后端</dt>
                <dd>{modelInfo?.backend.toUpperCase() ?? "—"}</dd>
              </div>
              <div>
                <dt>加载</dt>
                <dd>{modelInfo ? `${modelInfo.loadMs} ms` : "—"}</dd>
              </div>
              <div>
                <dt>前向</dt>
                <dd>{inferenceMs ? `${inferenceMs.inference} ms` : "—"}</dd>
              </div>
              <div>
                <dt>预处理</dt>
                <dd>{inferenceMs ? `${inferenceMs.preprocess} ms` : "—"}</dd>
              </div>
            </dl>
          </section>
        </aside>

        <main className="sem-col sem-col--stage">
          <section className="sem-stage-card">
            <header className="sem-stage-head">
              <div>
                <span className="sem-eyebrow">{inRcnn ? "Two-stage · Proposal Lifecycle" : "One-stage · COCO 80"}</span>
                <h3>{inRcnn ? "R-CNN 候选框生命周期" : "YOLO11n 目标检测实验室"}</h3>
              </div>
              <div className="sem-stage-badges">
                <b className="sem-badge sem-badge--model">{inRcnn ? "R-CNN" : "YOLO11n"}</b>
                <b className="sem-badge">{inRcnn ? "5 proposals" : "80 classes"}</b>
                <b className="sem-badge">{inRcnn ? "ROI 3×3" : "640²"}</b>
              </div>
            </header>

            <div className="sem-statusbar">
              <div>
                <span>候选框</span>
                <strong>{inRcnn ? (rcnn?.proposals.length ?? 0) : result?.rawCount ?? 0}</strong>
              </div>
              <div>
                <span>过阈值</span>
                <strong>{inRcnn ? (rcnn?.proposals.length ?? 0) : aboveConf.length}</strong>
              </div>
              <div>
                <span>NMS 保留</span>
                <strong>{inRcnn ? 3 : visibleKept.length}</strong>
              </div>
              <div>
                <span>抑制</span>
                <strong>{inRcnn ? 0 : visibleSuppressed.length}</strong>
              </div>
              <div>
                <span>总耗时</span>
                <strong>{inferenceMs ? `${inferenceMs.preprocess + inferenceMs.inference + inferenceMs.decode} ms` : "—"}</strong>
              </div>
            </div>

            <div className="sem-filmstrip">
              {steps.map((item, index) => (
                <button
                  key={`${mode}-${item.key}`}
                  type="button"
                  className={`sem-film${index < stepIndex ? " is-done" : ""}${index === stepIndex ? " is-active" : ""}`}
                  onClick={() => {
                    setStep(index);
                    setPlaying(false);
                  }}
                >
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  <strong>{item.label}</strong>
                  <em>{index === stepIndex ? "当前步骤" : PHASE_LABEL[index] ?? "步骤"}</em>
                </button>
              ))}
            </div>

            <div className="sem-stage">
              <div className="sem-canvas-wrap">
                <canvas ref={canvasRef} />
                {!image && <p className="sem-hint">正在载入图片…</p>}
                {!inRcnn && showLetterbox && (
                  <div className="yolo-mini">
                    <canvas ref={miniRef} />
                    <small>
                      letterbox 640×640 · s={((result?.letterbox.scale ?? 1) * 100).toFixed(0)}%
                    </small>
                  </div>
                )}
                <div className="sem-stage-tools">
                  <span>
                    {showLabels ? "类别 + 置信度" : "仅框"} · {visibleKept.length} 保留 /{" "}
                    {visibleSuppressed.length} 抑制
                  </span>
                  <button
                    type="button"
                    className="sem-run"
                    disabled={inRcnn || inferState === "running" || modelState !== "ready"}
                    onClick={() => runModel(imageUrl)}
                  >
                    {inferState === "running" ? "推理中…" : "重新推理"}
                  </button>
                </div>
              </div>

              <aside className="sem-notes">
                <div className="sem-note-head">
                  <span>{inRcnn ? "R-CNN STEP" : "PIPELINE STEP"}</span>
                  <h4>{activeStep?.label ?? "步骤"}</h4>
                </div>
                {activeStep?.formula && <p className="sem-formula">{activeStep.formula}</p>}
                <p className="sem-desc">{activeStep?.desc}</p>
                <div className="sem-note-actions">
                  <button type="button" onClick={() => setStep(Math.max(0, stepIndex - 1))}>
                    上一步
                  </button>
                  <button type="button" onClick={() => setPlaying(!playing)}>
                    {playing ? "暂停" : "自动播放"}
                  </button>
                  <button type="button" onClick={() => setStep(Math.min(steps.length - 1, stepIndex + 1))}>
                    下一步
                  </button>
                </div>
                {!inRcnn && (
                  <div className="yolo-tensor-list">
                    <div>
                      <span>输入张量</span>
                      <strong>1×3×640×640</strong>
                    </div>
                    <div>
                      <span>输出张量</span>
                      <strong>1×84×8400</strong>
                    </div>
                    <div>
                      <span>有效候选</span>
                      <strong>{aboveConf.length}</strong>
                    </div>
                  </div>
                )}
              </aside>
            </div>
          </section>

          {!inRcnn && stepIndex >= 5 && (
            <section className="sem-card">
              <header className="sem-card-head">
                <div>
                  <span className="sem-eyebrow">Lifecycle</span>
                  <h4>候选框生命周期</h4>
                </div>
                <small>保留 {nms.kept.length} · 抑制 {nms.suppressed.length}</small>
              </header>
              <div className="yolo-life">
                {nms.kept.slice(0, 6).map((box) => (
                  <div key={`k-${box.classId}-${box.x1}-${box.y1}-${box.score}`} className="yolo-life-row">
                    <i style={{ background: colorOf(box) }} />
                    <span>
                      {classCn(box.label)} <em>IoU {box.bestIou.toFixed(2)}</em>
                    </span>
                    <strong>
                      {box.score.toFixed(3)} <span className="yolo-state yolo-state--kept">保留</span>
                    </strong>
                  </div>
                ))}
                {nms.suppressed.slice(0, 4).map((box) => (
                  <div
                    key={`d-${box.classId}-${box.x1}-${box.y1}-${box.score}`}
                    className="yolo-life-row is-drop"
                  >
                    <i style={{ background: "#ef4444" }} />
                    <span>
                      {classCn(box.label)} <em>与高分框 IoU {box.bestIou.toFixed(2)}</em>
                    </span>
                    <strong>
                      {box.score.toFixed(3)} <span className="yolo-state yolo-state--drop">抑制</span>
                    </strong>
                  </div>
                ))}
                {nms.kept.length === 0 && <p className="sem-hint">当前阈值下没有保留框。</p>}
              </div>
            </section>
          )}

          {!inRcnn && (
            <section className="sem-card">
              <header className="sem-card-head">
                <div>
                  <span className="sem-eyebrow">Error Analysis</span>
                  <h4>易错样例</h4>
                </div>
                <small>点击可定位阈值</small>
              </header>
              <div className="yolo-err-grid">
                <article className="yolo-err yolo-err--miss">
                  <b>
                    漏检 <span>FN</span>
                  </b>
                  <p>低分行人（0.42）被高置信度阈值过滤：把阈值降到 0.40 才能召回，但会引入更多误检。</p>
                  <button
                    type="button"
                    onClick={() => {
                      setConf(0.4);
                      setStep(3);
                      setPlaying(false);
                    }}
                  >
                    把阈值调到 0.40
                  </button>
                </article>
                <article className="yolo-err yolo-err--false">
                  <b>
                    重复框 <span>FP</span>
                  </b>
                  <p>同一辆车出现两个高度重叠的框，IoU 约 0.8：调低 IoU 阈值到 0.35 可抑制重复框。</p>
                  <button
                    type="button"
                    onClick={() => {
                      setIou(0.35);
                      setStep(5);
                      setPlaying(false);
                    }}
                  >
                    把 IoU 调到 0.35
                  </button>
                </article>
              </div>
            </section>
          )}
        </main>

        <aside className="sem-col sem-col--right">
          {!inRcnn ? (
            <section className="sem-card">
              <header className="sem-card-head">
                <div>
                  <span className="sem-eyebrow">Observer</span>
                  <h4>模型内部观察窗</h4>
                </div>
              </header>
              <div className="yolo-observer">
                <div className="yolo-block-title">
                  <span>类别分布</span>
                  <span>{classTotals.length} 类</span>
                </div>
                <div className="yolo-bars">
                  {classTotals.slice(0, 6).map((item) => (
                    <div key={item.label} className="yolo-bar">
                      <span title={item.label}>{classCn(item.label)}</span>
                      <i>
                        <b
                          style={{
                            width: `${Math.max(6, (item.count / Math.max(1, classTotals[0].count)) * 100)}%`,
                            background: item.color,
                          }}
                        />
                      </i>
                      <strong>{item.count}</strong>
                    </div>
                  ))}
                  {classTotals.length === 0 && <p className="sem-hint">推理完成后展示类别统计。</p>}
                </div>

                <div className="yolo-block-title">
                  <span>置信度直方图</span>
                  <span>0.0 → 1.0</span>
                </div>
                <div className="yolo-hist">
                  {histogram.map((count, index) => (
                    <i key={index} style={{ height: `${Math.max(2, (count / maxBucket) * 52)}px` }} />
                  ))}
                </div>
                <div className="yolo-hist-axis">
                  <span>0.0</span>
                  <span>0.5</span>
                  <span>1.0</span>
                </div>

                <div className="yolo-block-title">
                  <span>解码前 5 行</span>
                  <span>归一化 xywh</span>
                </div>
                <table className="yolo-table">
                  <thead>
                    <tr>
                      <th>类别</th>
                      <th>cx</th>
                      <th>cy</th>
                      <th>w</th>
                      <th>h</th>
                      <th>score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(result?.decodeRows ?? []).slice(0, 5).map((row, index) => (
                      <tr key={index}>
                        <td>{COCO_CLASSES[row.classId] ?? row.classId}</td>
                        <td>{(row.cx / YOLO.input).toFixed(3)}</td>
                        <td>{(row.cy / YOLO.input).toFixed(3)}</td>
                        <td>{(row.w / YOLO.input).toFixed(3)}</td>
                        <td>{(row.h / YOLO.input).toFixed(3)}</td>
                        <td>{row.score.toFixed(3)}</td>
                      </tr>
                    ))}
                    {(result?.decodeRows ?? []).length === 0 && (
                      <tr>
                        <td colSpan={6}>等待推理…</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          ) : (
            <section className="sem-card">
              <header className="sem-card-head">
                <div>
                  <span className="sem-eyebrow">Proposals</span>
                  <h4>候选区域与回归</h4>
                </div>
                <small>{rcnn?.proposals.length ?? 0} 个</small>
              </header>
              <table className="yolo-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>类别</th>
                    <th>分数</th>
                    <th>dx</th>
                    <th>dy</th>
                    <th>dw</th>
                    <th>dh</th>
                  </tr>
                </thead>
                <tbody>
                  {(rcnn?.proposals ?? []).map((proposal) => (
                    <tr key={proposal.id}>
                      <td>{proposal.id}</td>
                      <td>{proposal.class}</td>
                      <td>{proposal.score.toFixed(2)}</td>
                      <td>{proposal.offset.dx.toFixed(2)}</td>
                      <td>{proposal.offset.dy.toFixed(2)}</td>
                      <td>{proposal.offset.dw.toFixed(2)}</td>
                      <td>{proposal.offset.dh.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="sem-hint">
                虚线为 Selective Search 生成的粗候选，绿色虚线为 bbox 回归后的位置。
              </p>
              <div className="yolo-block-title">
                <span>ROI Pooling</span>
                <span>stride {rcnn?.roiPooling.featureStride ?? 16}</span>
              </div>
              <div className="yolo-roi-grid">
                {(rcnn?.roiPooling.bins ?? []).map((bin) => (
                  <b key={bin.id} title={bin.range}>
                    {bin.max.toFixed(2)}
                  </b>
                ))}
              </div>
            </section>
          )}

          <section className="sem-card">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Principle</span>
                <h4>{inRcnn ? "两阶段为什么慢" : "单阶段为什么快"}</h4>
              </div>
            </header>
            {!inRcnn ? (
              <ul className="yolo-note-list">
                <li>
                  <b>一次前向直接出框</b>
                  <span>8400 个 anchor 同时回归坐标与类别，无需独立的候选生成阶段。</span>
                </li>
                <li>
                  <b>标签分配</b>
                  <span>训练时用 TAL 动态为 anchor 分配正样本，兼顾分类与回归质量。</span>
                </li>
                <li>
                  <b>后处理仍关键</b>
                  <span>置信度阈值决定召回/误检，NMS IoU 决定重复框是否被抑制。</span>
                </li>
              </ul>
            ) : (
              <ul className="yolo-note-list">
                <li>
                  <b>Proposal 先行</b>
                  <span>Selective Search 与类别无关，产生大量候选，后续逐区域分类。</span>
                </li>
                <li>
                  <b>逐区域 CNN</b>
                  <span>每个 proposal 单独过 CNN，重复计算多，是 R-CNN 速度瓶颈。</span>
                </li>
                <li>
                  <b>回归修正</b>
                  <span>dx/dy/dw/dh 把粗候选修正到目标边界，最后仍需 NMS。</span>
                </li>
              </ul>
            )}
          </section>

          <section className="sem-card sem-card--accent">
            <header className="sem-card-head">
              <div>
                <span className="sem-eyebrow">Data</span>
                <h4>当前样本</h4>
              </div>
            </header>
            <dl className="sem-kv">
              <div>
                <dt>图像尺寸</dt>
                <dd>{image ? `${image.naturalWidth}×${image.naturalHeight}` : "—"}</dd>
              </div>
              <div>
                <dt>缩放 / 填充</dt>
                <dd>
                  {result
                    ? `${result.letterbox.scale.toFixed(2)} · ${result.letterbox.padX}/${result.letterbox.padY}`
                    : "—"}
                </dd>
              </div>
              <div>
                <dt>预设框</dt>
                <dd>{sample?.boxes.length ?? 0} 个</dd>
              </div>
              {uploadUrl && (
                <div>
                  <dt>来源</dt>
                  <dd>本地上传</dd>
                </div>
              )}
            </dl>
          </section>

          {error && <p className="sem-error">{error}</p>}
        </aside>
      </div>
    </CaseFrame>
  );
}
