import { useCallback, useEffect, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import { loadSamDecoder, runSamPrompt, setSamEmbedding, buildEmbeddingUrl } from "../../inference/sam";
import {
  SAM,
  loadSamSamples,
  type SamCandidate,
  type SamDecoderInfo,
  type SamInferenceResult,
  type SamPrompt,
  type SamSamplePreset,
} from "../../inference/samConfig";
import CaseFrame from "../CaseFrame";
import { MASK_COLOR, parseColor, withAlpha } from "./shared/annotate";
import "../samLab.css";
import "../segformerLab.css";

const MASK_RGB = parseColor(MASK_COLOR);

const CASE: CaseMeta = {
  id: "sam_prompt",
  name: "SAM 提示分割实验室",
  chapter: "ch4",
  description: "浏览器内运行 SAM ViT-B Mask Decoder：离线 Image Embedding + 点/框提示 → 3 个候选 mask 与 IoU 分数，可实时调整阈值、切换候选与叠加模式。",
  implementation: "frontend",
  params: [],
  implemented: true,
  supported_inputs: [],
};

const STEPS = [
  { key: "image", label: "输入图像", formula: "H × W × 3", desc: "图像以长边 1024 缩放后进入 Image Encoder，得到 [1, 256, 64, 64] embedding。" },
  { key: "prompt", label: "提示输入", formula: "点 / 框 / 空", desc: "正点包含目标，负点排除区域，框限定搜索范围；编码为 coords + labels 张量。" },
  { key: "decode", label: "Mask Decoder", formula: "Mask = Decoder(E_img, E_prompt)", desc: "Decoder 融合 image embedding 与 prompt embedding，输出 3 个候选 mask + IoU 预测。" },
  { key: "candidates", label: "候选选择", formula: "M₁, M₂, M₃ = Rank(logits)", desc: "多候选用于表达提示歧义，IoU 分数越高表示候选越符合模型预期。" },
  { key: "threshold", label: "阈值二值化", formula: "mask(x) = sigmoid(logit(x)) ≥ t", desc: "原始 logit 经 sigmoid 转为概率，阈值可实时调整观察 mask 边界变化。" },
  { key: "output", label: "结构化输出", formula: "{mask, bbox, score, area}", desc: "输出包含二值 mask、bbox、面积、轮廓长度与稳定性，可继续进入下游编辑或测量。" },
];

type SampleImageState = {
  element: HTMLImageElement;
  width: number;
  height: number;
  url: string;
};

type CanvasPoint = { x: number; y: number };
type CanvasBox = [number, number, number, number] | null;

type ModelState = "idle" | "loading" | "ready" | "error";
type InferenceMode = "preset" | "real_decoder";

export default function SamLab() {
  const [samples, setSamples] = useState<SamSamplePreset[]>([]);
  const [currentSampleId, setCurrentSampleId] = useState("");
  const [sampleImage, setSampleImage] = useState<SampleImageState | null>(null);

  const [modelState, setModelState] = useState<ModelState>("idle");
  const [decoderInfo, setDecoderInfo] = useState<SamDecoderInfo | null>(null);
  const [embeddingState, setEmbeddingState] = useState<ModelState>("idle");
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>("preset");

  const [positivePoints, setPositivePoints] = useState<CanvasPoint[]>([]);
  const [negativePoints, setNegativePoints] = useState<CanvasPoint[]>([]);
  const [box, setBox] = useState<CanvasBox>(null);

  const [threshold, setThreshold] = useState(SAM.defaultThreshold);
  const [alpha, setAlpha] = useState(SAM.defaultAlpha);
  const [showContour, setShowContour] = useState(true);
  const [selectedCandidateIndex, setSelectedCandidateIndex] = useState(0);

  const [realResult, setRealResult] = useState<SamInferenceResult | null>(null);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  const [stepIndex, setStepIndex] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const dragStartRef = useRef<CanvasPoint | null>(null);
  const [draftBox, setDraftBox] = useState<CanvasBox>(null);

  // 加载样例清单
  useEffect(() => {
    loadSamSamples()
      .then((list) => {
        setSamples(list);
        if (list.length > 0) setCurrentSampleId(list[0].id);
      })
      .catch(() => { /* 使用硬编码 fallback */ });
  }, []);

  // 切换样例 → 加载图片 + 重置 prompt
  const loadSampleImage = useCallback(async (sample: SamSamplePreset) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    const url = sample.realImage || sample.image;
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("样例图加载失败"));
      img.src = url;
    });
    setSampleImage({ element: img, width: img.naturalWidth, height: img.naturalHeight, url });
    setPositivePoints([]);
    setNegativePoints([]);
    setBox(null);
    setDraftBox(null);
    setRealResult(null);
    setSelectedCandidateIndex(0);
    setInferenceMode("preset");

    // 尝试加载该样例的 embedding
    if (sample.embedding) {
      setEmbeddingState("loading");
      try {
        await setSamEmbedding({
          embeddingUrl: buildEmbeddingUrl(sample.embedding),
          shape: sample.embeddingShape ?? [...SAM.embeddingShape],
          dtype: sample.embeddingDtype ?? SAM.embeddingDtype,
          imageSize: sample.size,
          sampleId: sample.id,
        });
        setEmbeddingState("ready");
      } catch {
        setEmbeddingState("error");
      }
    }
  }, []);

  useEffect(() => {
    const sample = samples.find((s) => s.id === currentSampleId);
    if (sample) {
      void loadSampleImage(sample);
    }
  }, [currentSampleId, samples, loadSampleImage]);

  // 加载 Decoder
  const onLoadDecoder = useCallback(async () => {
    setModelState("loading");
    try {
      const info = await loadSamDecoder();
      setDecoderInfo(info);
      setModelState("ready");
    } catch (error) {
      setModelState("error");
      void error;
    }
  }, []);

  // 自动尝试加载 Decoder（首次渲染后）
  useEffect(() => {
    const timer = setTimeout(onLoadDecoder, 300);
    return () => clearTimeout(timer);
  }, [onLoadDecoder]);

  // 构造 prompt 并运行推理
  const runPrompt = useCallback(async () => {
    if (!sampleImage || modelState !== "ready" || embeddingState !== "ready") return;
    const prompt: SamPrompt = {
      positivePoints: positivePoints.map((p) => [p.x, p.y]),
      negativePoints: negativePoints.map((p) => [p.x, p.y]),
      box,
      threshold,
    };
    const token = performance.now();
    try {
      const result = await runSamPrompt(prompt, [sampleImage.width, sampleImage.height]);
      void token;
      setRealResult(result);
      setSelectedCandidateIndex(0);
      setInferenceMode("real_decoder");
      setInferenceMs(result.meta.inferenceTime);
    } catch {
      setInferenceMode("preset");
    }
  }, [sampleImage, modelState, embeddingState, positivePoints, negativePoints, box, threshold]);

  // 提示或阈值变化时触发推理（带 debounce）
  useEffect(() => {
    if (modelState !== "ready" || embeddingState !== "ready") return;
    const timer = setTimeout(() => {
      void runPrompt();
    }, 250);
    return () => clearTimeout(timer);
  }, [runPrompt, modelState, embeddingState]);

  // 渲染画布
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container || !sampleImage) return;

    const rect = container.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const maxW = Math.max(320, rect.width - 24);
    const maxH = Math.max(280, Math.min(480, rect.height - 24));
    const scale = Math.min(maxW / sampleImage.width, maxH / sampleImage.height);
    const cssW = Math.round(sampleImage.width * scale);
    const cssH = Math.round(sampleImage.height * scale);

    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    ctx.clearRect(0, 0, sampleImage.width, sampleImage.height);

    // 1. 原图
    ctx.drawImage(sampleImage.element, 0, 0);

    // 2. Grid 参考线
    ctx.strokeStyle = "rgba(148,163,184,0.25)";
    ctx.lineWidth = 1 / scale;
    for (let i = 1; i < 10; i += 1) {
      const x = (sampleImage.width / 10) * i;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, sampleImage.height); ctx.stroke();
    }
    for (let i = 1; i < 7; i += 1) {
      const y = (sampleImage.height / 7) * i;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(sampleImage.width, y); ctx.stroke();
    }

    // 3. Mask overlay
    if (realResult && inferenceMode === "real_decoder") {
      const candidate = realResult.candidates[Math.min(selectedCandidateIndex, realResult.candidates.length - 1)];
      if (candidate?.mask) {
        drawMask(ctx, candidate.mask.data, candidate.mask.width, candidate.mask.height, alpha, showContour);
      }
    } else {
      // Preset fallback
      const sample = samples.find((s) => s.id === currentSampleId);
      const object = sample?.objects.find((o) => o.id === sample.defaultObjectId) ?? sample?.objects[0];
      const preset = object?.candidates[selectedCandidateIndex] ?? object?.candidates[0];
      const poly = preset?.polygon;
      if (poly && poly.length >= 3) {
        ctx.save();
        ctx.fillStyle = `rgba(8,145,178,${alpha})`;
        ctx.strokeStyle = "rgba(56,189,248,0.9)";
        ctx.lineWidth = 3 / scale;
        ctx.beginPath();
        ctx.moveTo(poly[0][0], poly[0][1]);
        for (let i = 1; i < poly.length; i += 1) {
          ctx.lineTo(poly[i][0], poly[i][1]);
        }
        ctx.closePath();
        ctx.fill();
        if (showContour) ctx.stroke();
        ctx.restore();
      }
    }

    // 4. 框
    if (box) {
      ctx.strokeStyle = "#f43f5e";
      ctx.fillStyle = "rgba(244,63,94,0.08)";
      ctx.lineWidth = 2 / scale;
      ctx.fillRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
      ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
      // 四个角 handle
      for (const hx of [box[0], box[2]]) {
        for (const hy of [box[1], box[3]]) {
          ctx.beginPath(); ctx.arc(hx, hy, 4 / scale, 0, Math.PI * 2); ctx.fillStyle = "#f43f5e"; ctx.fill();
        }
      }
    }
    if (draftBox) {
      ctx.setLineDash([6 / scale, 4 / scale]);
      ctx.strokeStyle = "rgba(244,63,94,0.7)";
      ctx.lineWidth = 2 / scale;
      ctx.strokeRect(draftBox[0], draftBox[1], draftBox[2] - draftBox[0], draftBox[3] - draftBox[1]);
      ctx.setLineDash([]);
    }

    // 5. 正点/负点
    const drawPoint = (pt: CanvasPoint, type: "positive" | "negative") => {
      const color = type === "positive" ? "#22c55e" : "#ef4444";
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 9 / scale, 0, Math.PI * 2); ctx.strokeStyle = color; ctx.lineWidth = 2 / scale; ctx.stroke();
      ctx.beginPath(); ctx.arc(pt.x, pt.y, 5 / scale, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
    };
    positivePoints.forEach((p) => drawPoint(p, "positive"));
    negativePoints.forEach((p) => drawPoint(p, "negative"));
  }, [sampleImage, positivePoints, negativePoints, box, draftBox, realResult, inferenceMode, selectedCandidateIndex, threshold, alpha, showContour, samples, currentSampleId]);

  const onCanvasPointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!canvasRef.current || !sampleImage) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * sampleImage.width;
    const y = ((event.clientY - rect.top) / rect.height) * sampleImage.height;

    // Shift 或右键 → 负点；开始拖拽框 → 如果按 Shift 用框模式
    if (event.shiftKey) {
      dragStartRef.current = { x, y };
      canvasRef.current.setPointerCapture(event.pointerId);
      return;
    }

    // 左键 → 正点
    if (event.button === 0) {
      setPositivePoints((prev) => [...prev, { x, y }]);
    } else if (event.button === 2) {
      setNegativePoints((prev) => [...prev, { x, y }]);
    }
  };

  const onCanvasPointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStartRef.current || !canvasRef.current || !sampleImage) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * sampleImage.width;
    const y = ((event.clientY - rect.top) / rect.height) * sampleImage.height;
    const sx = dragStartRef.current;
    setDraftBox([Math.min(sx.x, x), Math.min(sx.y, y), Math.max(sx.x, x), Math.max(sx.y, y)]);
  };

  const onCanvasPointerUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragStartRef.current) return;
    if (!canvasRef.current || !sampleImage) {
      dragStartRef.current = null;
      setDraftBox(null);
      return;
    }
    const rect = canvasRef.current.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * sampleImage.width;
    const y = ((event.clientY - rect.top) / rect.height) * sampleImage.height;
    const sx = dragStartRef.current;
    const finalBox: CanvasBox = [Math.min(sx.x, x), Math.min(sx.y, y), Math.max(sx.x, x), Math.max(sx.y, y)];
    dragStartRef.current = null;
    setDraftBox(null);
    if (finalBox[2] - finalBox[0] > 4 && finalBox[3] - finalBox[1] > 4) {
      setBox(finalBox);
    }
  };

  const clearPoints = () => { setPositivePoints([]); setNegativePoints([]); setBox(null); setDraftBox(null); };
  const undoPositive = () => setPositivePoints((prev) => prev.slice(0, -1));
  const undoNegative = () => setNegativePoints((prev) => prev.slice(0, -1));

  const candidates: SamCandidate[] = inferenceMode === "real_decoder" && realResult
    ? realResult.candidates
    : (samples.find((s) => s.id === currentSampleId)?.objects[0]?.candidates ?? []).map((c) => ({
        ...c,
        source: "preset_polygon_fallback" as const,
      }));

  const currentCandidate = candidates[Math.min(selectedCandidateIndex, candidates.length - 1)];

  const sourceLabel = inferenceMode === "real_decoder" ? "真实推理 · ONNX Mask Decoder" : "预设样例 · polygon fallback";
  const modelReady = modelState === "ready" && embeddingState === "ready";

  return (
    <CaseFrame meta={CASE}>
      <div className="sem-lab sam-frame">
        <aside className="sem-col sem-col--left">
          <section className="sem-card">
            <header className="sem-card-head">
              <span>输入与画布</span>
              <small>{sampleImage ? `${sampleImage.width}×${sampleImage.height}` : "加载中..."}</small>
            </header>
            <div ref={containerRef} className="relative flex flex-col gap-3">
              <div className="sam-canvas-wrap">
                <canvas
                  ref={canvasRef}
                  className="sam-canvas"
                  onPointerDown={onCanvasPointerDown}
                  onPointerMove={onCanvasPointerMove}
                  onPointerUp={onCanvasPointerUp}
                  onPointerCancel={onCanvasPointerUp}
                  onContextMenu={(e) => e.preventDefault()}
                />
                <span className={`sam-stage-badge ${inferenceMode === "real_decoder" ? "is-real" : "is-preset"}`}>
                  {sourceLabel}
                </span>
              </div>
              <div className="sam-controls grid grid-cols-2 gap-2 text-xs">
                <select value={currentSampleId} onChange={(e) => setCurrentSampleId(e.target.value)}>
                  {samples.map((s) => (
                    <option key={s.id} value={s.id}>{s.title}</option>
                  ))}
                </select>
                <button onClick={onLoadDecoder} disabled={modelState === "loading" || modelState === "ready"}>
                  {modelState === "loading" ? "加载中..." : modelState === "ready" ? "已就绪" : "加载 Decoder"}
                </button>
                <button onClick={undoPositive} disabled={positivePoints.length === 0}>撤销正点</button>
                <button onClick={undoNegative} disabled={negativePoints.length === 0}>撤销负点</button>
                <button onClick={() => setBox(null)} disabled={!box}>清除框</button>
                <button onClick={clearPoints}>清空提示</button>
              </div>
              <div className="text-xs text-slate-500 leading-relaxed">
                <div>🖱️ 左键 = 正点，右键 = 负点</div>
                <div>Shift + 拖拽 = 框提示</div>
                <div>Model: {modelReady ? "✓ 就绪" : "×"} | Embedding: {embeddingState === "ready" ? "✓" : "×"}</div>
              </div>
            </div>
          </section>
        </aside>
        <aside className="sem-col sem-col--mid">
          <section className="sem-card">
            <header className="sem-card-head">
              <span>候选选择</span>
              <small>{candidates.length} 候选</small>
            </header>
            <div className="sam-candidates">
              {candidates.map((c, i) => (
                <button
                  key={`${c.id}-${i}`}
                  className={`sam-mask-card ${i === selectedCandidateIndex ? "is-active" : ""} ${c.source === "onnx_decoder" ? "is-real" : ""}`}
                  onClick={() => setSelectedCandidateIndex(i)}
                >
                  <div className="sam-cand-thumb">
                    {c.mask ? (
                      <CandidateThumbMask candidate={c} />
                    ) : c.polygon && c.polygon.length >= 3 ? (
                      <CandidateThumbPolygon points={c.polygon} />
                    ) : null}
                  </div>
                  <div className="sam-cand-meta">
                    <strong>{c.name ?? `Mask ${i + 1}`}</strong>
                    <span>IoU {c.score?.toFixed(2)} · 稳定 {(c.stability ?? 0.5).toFixed(2)}</span>
                    <span>面积 {((c.areaRatio ?? 0) * 100).toFixed(1)}%</span>
                  </div>
                </button>
              ))}
            </div>
          </section>
          <section className="sem-card">
            <header className="sem-card-head">
              <span>阈值与透明度</span>
            </header>
            <div className="flex flex-col gap-2 px-2">
              <div className="flex items-center gap-2 text-xs">
                <span className="w-14">阈值 t</span>
                <input type="range" min={0.1} max={0.9} step={0.01} value={threshold}
                  onChange={(e) => setThreshold(parseFloat(e.target.value))} className="flex-1" />
                <span className="w-10 text-right">{threshold.toFixed(2)}</span>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <span className="w-14">透明度</span>
                <input type="range" min={0.15} max={0.8} step={0.02} value={alpha}
                  onChange={(e) => setAlpha(parseFloat(e.target.value))} className="flex-1" />
                <span className="w-10 text-right">{alpha.toFixed(2)}</span>
              </div>
              <label className="flex items-center gap-2 text-xs cursor-pointer">
                <input type="checkbox" checked={showContour} onChange={(e) => setShowContour(e.target.checked)} />
                <span>显示轮廓</span>
              </label>
            </div>
          </section>
          <section className="sem-card">
            <header className="sem-card-head">
              <span>流程步骤</span>
            </header>
            <div className="flex flex-col gap-1 px-1">
              {STEPS.map((step, i) => (
                <button
                  key={step.key}
                  className={`sam-flow-card ${i === stepIndex ? "is-active" : ""}`}
                  onClick={() => setStepIndex(i)}
                >
                  <span className="font-mono text-[10px] text-slate-400">{String(i + 1).padStart(2, "0")}</span>
                  <div className="flex-1 text-left">
                    <strong className="text-xs">{step.label}</strong>
                    <small className="block text-[10px] text-slate-400 font-mono truncate">{step.formula}</small>
                  </div>
                </button>
              ))}
            </div>
          </section>
        </aside>
        <aside className="sem-col sem-col--right">
          <section className="sem-card">
            <header className="sem-card-head">
              <span>输出结构</span>
              {inferenceMs !== null && <small>推理 {inferenceMs} ms</small>}
            </header>
            <div className="flex flex-wrap gap-1.5 px-1">
              <span className="badge bg-cyan-500 text-white">IoU {currentCandidate?.score?.toFixed(3) ?? "--"}</span>
              <span className="badge bg-violet-500 text-white">稳定 {(currentCandidate?.stability ?? 0).toFixed(3)}</span>
              <span className="badge bg-emerald-500 text-white">面积 {((currentCandidate?.areaRatio ?? 0) * 100).toFixed(1)}%</span>
              <span className="badge bg-amber-500 text-white">轮廓 {currentCandidate?.contourLength ?? 0}</span>
            </div>
          </section>
          <section className="sem-card">
            <header className="sem-card-head">
              <span>步骤说明</span>
            </header>
            <div className="px-3 py-2 rounded-lg bg-slate-50 dark:bg-slate-900/50 text-xs leading-relaxed">
              <div className="font-semibold mb-1 text-sm">{STEPS[stepIndex].label}</div>
              <div className="font-mono text-[11px] text-cyan-600 dark:text-cyan-400 mb-1">{STEPS[stepIndex].formula}</div>
              <div className="text-slate-600 dark:text-slate-300">{STEPS[stepIndex].desc}</div>
            </div>
          </section>
          <section className="sem-card">
            <header className="sem-card-head">
              <span>结构化 JSON</span>
            </header>
            <pre className="sam-output-json">{JSON.stringify({
              source: sourceLabel,
              sampleId: currentSampleId,
              prompt: { positive: positivePoints.length, negative: negativePoints.length, hasBox: box !== null },
              selected: {
                id: currentCandidate?.id,
                score: currentCandidate?.score,
                stability: currentCandidate?.stability,
                bbox: currentCandidate?.bbox,
                areaRatio: currentCandidate?.areaRatio,
              },
              meta: decoderInfo ? { backend: decoderInfo.backend, outputShape: realResult?.meta?.outputShape } : null,
            }, null, 2)}</pre>
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}

// ======== helpers ========

function drawMask(
  ctx: CanvasRenderingContext2D,
  data: Uint8Array,
  width: number,
  height: number,
  alpha: number,
  showContour: boolean,
) {
  // 用 ImageData 直接写入遮罩
  const imgData = ctx.createImageData(width, height);
  const { r, g, b } = MASK_RGB;
  for (let i = 0; i < data.length; i += 1) {
    const on = data[i] ? 1 : 0;
    imgData.data[i * 4] = r;
    imgData.data[i * 4 + 1] = g;
    imgData.data[i * 4 + 2] = b;
    imgData.data[i * 4 + 3] = on ? 255 * alpha : 0;
  }
  ctx.putImageData(imgData, 0, 0);

  if (showContour) {
    // 轮廓：扫描 mask 边界
    ctx.strokeStyle = withAlpha(MASK_COLOR, 0.95);
    ctx.lineWidth = 2 / (ctx.canvas.clientWidth / width);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const idx = y * width + x;
        if (!data[idx]) continue;
        const isEdge = x === 0 || !data[idx - 1] || x === width - 1 || !data[idx + 1]
          || y === 0 || !data[idx - width] || y === height - 1 || !data[idx + width];
        if (isEdge) {
          ctx.beginPath();
          ctx.arc(x + 0.5, y + 0.5, 0.8, 0, Math.PI * 2);
          ctx.fillStyle = withAlpha(MASK_COLOR, 0.95);
          ctx.fill();
        }
      }
    }
  }
}

function CandidateThumbMask({ candidate }: { candidate: SamCandidate }) {
  if (!candidate.mask) return null;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = candidate.mask!.width;
    canvas.height = candidate.mask!.height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const imgData = ctx.createImageData(candidate.mask!.width, candidate.mask!.height);
    for (let i = 0; i < candidate.mask!.data.length; i += 1) {
      const on = candidate.mask!.data[i] ? 1 : 0;
      imgData.data[i * 4] = MASK_RGB.r;
      imgData.data[i * 4 + 1] = MASK_RGB.g;
      imgData.data[i * 4 + 2] = MASK_RGB.b;
      imgData.data[i * 4 + 3] = on ? 220 : 0;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [candidate]);
  return <canvas ref={canvasRef} className="w-full h-full" />;
}

function CandidateThumbPolygon({ points }: { points: number[][] }) {
  const d = points.map((p, i) => `${i === 0 ? "M" : "L"}${p[0]},${p[1]}`).join(" ") + " Z";
  const bbox = points.reduce(
    (acc, p) => [Math.min(acc[0], p[0]), Math.min(acc[1], p[1]), Math.max(acc[2], p[0]), Math.max(acc[3], p[1])],
    [Infinity, Infinity, -Infinity, -Infinity],
  );
  const [x1, y1, x2, y2] = bbox;
  const w = Math.max(1, x2 - x1);
  const h = Math.max(1, y2 - y1);
  const pointsStr = points.map((p) => `${((p[0] - x1) / w) * 100},${((p[1] - y1) / h) * 100}`).join(" ");
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="w-full h-full">
      <polygon points={pointsStr} fill="rgba(8,145,178,0.55)" stroke="rgba(56,189,248,0.95)" strokeWidth={2} />
      <path d={d} opacity={0} />
    </svg>
  );
}
