import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { EChartsOption } from "echarts";

import type { CaseMeta } from "../../api/types";
import {
  DEFAULT_SPECS,
  MODEL_ORDER,
  buildPresetResult,
  displayLabel,
  loadClassificationConfig,
  loadClassificationModel,
  runClassification,
  type ClassModelKey,
  type ClassificationModelInfo,
  type ClassificationModelSpec,
  type ClassificationResult,
} from "../../inference/classification";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import ThemedChart from "../../viz/ThemedChart";
import CaseFrame from "../CaseFrame";

type ModelState = "idle" | "loading" | "ready" | "error";

interface SampleDef {
  id: string;
  name: string;
  image: string;
  kind: "flower" | "scene";
}

const MODELS_ROOT = `${import.meta.env.BASE_URL}models`;

const SAMPLES: SampleDef[] = [
  { id: "sunflower_01", name: "向日葵", image: `${MODELS_ROOT}/classification/samples/sunflower_01.jpg`, kind: "flower" },
  { id: "daisy_01", name: "雏菊", image: `${MODELS_ROOT}/classification/samples/daisy_01.jpg`, kind: "flower" },
  { id: "tulip_01", name: "郁金香", image: `${MODELS_ROOT}/classification/samples/tulip_01.jpg`, kind: "flower" },
  { id: "windflower_01", name: "银莲花", image: `${MODELS_ROOT}/classification/samples/windflower_01.jpg`, kind: "flower" },
  { id: "bangkok_traffic", name: "曼谷街景", image: `${MODELS_ROOT}/yolo/bangkok_traffic.jpg`, kind: "scene" },
  { id: "crosswalk_people", name: "斑马线行人", image: `${MODELS_ROOT}/yolo/crosswalk_people.jpg`, kind: "scene" },
  { id: "classroom_students", name: "课堂学生", image: `${MODELS_ROOT}/yolo/classroom_students.jpg`, kind: "scene" },
  { id: "classroom_equipment", name: "教室设备", image: `${MODELS_ROOT}/yolo/classroom_equipment.jpg`, kind: "scene" },
];

const PIPELINE = ["中心裁剪", "归一化", "网络前向", "Softmax", "Top-K"];

const MAX_SIDE = 1600;

const INITIAL_STATES: Record<ClassModelKey, ModelState> = {
  mobilenetv2: "idle",
  squeezenet: "idle",
  flowers17: "idle",
};

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const element = new Image();
    element.onload = () => resolve(element);
    element.onerror = () => reject(new Error("图片加载失败，请更换示例或上传文件"));
    element.src = url;
  });
}

function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export default function ClassificationOnnxLab({ meta }: { meta: CaseMeta }) {
  const [specs, setSpecs] = useState<ClassificationModelSpec[]>(DEFAULT_SPECS);
  const [selectedModel, setSelectedModel] = useState<ClassModelKey>("mobilenetv2");
  const [samples] = useState<SampleDef[]>(SAMPLES);
  const [sampleId, setSampleId] = useState<string>(SAMPLES[0].id);
  const [uploadUrl, setUploadUrl] = useState<string | null>(null);
  const [imageUrl, setImageUrl] = useState<string>(SAMPLES[0].image);
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [topK, setTopK] = useState(5);
  const [showBadge, setShowBadge] = useState(true);
  const [showPreview, setShowPreview] = useState(true);
  const [results, setResults] = useState<Partial<Record<ClassModelKey, ClassificationResult>>>({});
  const [modelStates, setModelStates] = useState<Record<ClassModelKey, ModelState>>(INITIAL_STATES);
  const [modelInfos, setModelInfos] = useState<Partial<Record<ClassModelKey, ClassificationModelInfo>>>({});
  const [running, setRunning] = useState<ClassModelKey | null>(null);
  const [batching, setBatching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [replayStep, setReplayStep] = useState(0);

  const resultsRef = useRef<Partial<Record<ClassModelKey, ClassificationResult>>>({});
  const statesRef = useRef<Record<ClassModelKey, ModelState>>({ ...INITIAL_STATES });
  const specsRef = useRef<ClassificationModelSpec[]>(DEFAULT_SPECS);
  const imageUrlRef = useRef<string>(SAMPLES[0].image);
  const imageSeq = useRef(0);
  const runningRef = useRef<ClassModelKey | null>(null);
  const batchRef = useRef(false);
  const uploadRef = useRef<string | null>(null);
  const loadRef = useRef(new Map<ClassModelKey, Promise<boolean>>());
  const previewRef = useRef<HTMLCanvasElement | null>(null);

  const specByKey = useCallback(
    (key: ClassModelKey): ClassificationModelSpec =>
      specs.find((item) => item.key === key) ?? DEFAULT_SPECS.find((item) => item.key === key) ?? DEFAULT_SPECS[0],
    [specs],
  );

  const activeSpec = useMemo(() => specByKey(selectedModel), [specByKey, selectedModel]);
  const currentResult = results[selectedModel];
  const top1 = currentResult?.top[0];
  const busy = running !== null || batching;

  const putResult = useCallback((key: ClassModelKey, value: ClassificationResult) => {
    resultsRef.current = { ...resultsRef.current, [key]: value };
    setResults(resultsRef.current);
  }, []);

  const markState = useCallback((key: ClassModelKey, state: ModelState) => {
    statesRef.current = { ...statesRef.current, [key]: state };
    setModelStates(statesRef.current);
  }, []);

  // 模型配置加载失败时仍使用内置兜底规格，页面照常可用
  useEffect(() => {
    let active = true;
    loadClassificationConfig()
      .then((items) => {
        if (!active) return;
        specsRef.current = items;
        setSpecs(items);
      })
      .catch(() => {
        if (!active) return;
        specsRef.current = DEFAULT_SPECS;
        setSpecs(DEFAULT_SPECS);
      });
    return () => {
      active = false;
    };
  }, []);

  const ensureModel = useCallback(
    (key: ClassModelKey): Promise<boolean> => {
      if (statesRef.current[key] === "ready") return Promise.resolve(true);
      const pendingLoad = loadRef.current.get(key);
      if (pendingLoad) return pendingLoad;
      const spec = specsRef.current.find((item) => item.key === key) ?? DEFAULT_SPECS[0];
      markState(key, "loading");
      const promise = loadClassificationModel(key, spec)
        .then((info) => {
          setModelInfos((previous) => ({ ...previous, [key]: info }));
          markState(key, "ready");
          setError(null);
          return true;
        })
        .catch((loadError: unknown) => {
          const message = loadError instanceof Error ? loadError.message : "未知错误";
          markState(key, "error");
          setError(`模型加载失败：${message}。已回退到预设 Top-K 回放。`);
          putResult(key, buildPresetResult(key, spec, `模型加载失败（${message}）`));
          return false;
        })
        .finally(() => {
          loadRef.current.delete(key);
        });
      loadRef.current.set(key, promise);
      return promise;
    },
    [markState, putResult],
  );

  // 图片变化：清空三个模型的旧结果，避免把上一张图的概率当作当前图
  useEffect(() => {
    imageSeq.current += 1;
    imageUrlRef.current = imageUrl;
    // 已加载失败的模型为新图片直接准备预设回放，避免出现空白结果
    const fallback: Partial<Record<ClassModelKey, ClassificationResult>> = {};
    MODEL_ORDER.forEach((key) => {
      if (statesRef.current[key] !== "error") return;
      const spec = specsRef.current.find((item) => item.key === key) ?? DEFAULT_SPECS[0];
      fallback[key] = buildPresetResult(key, spec, "模型不可用");
    });
    resultsRef.current = fallback;
    setResults(fallback);
    setImage(null);
    setReplayStep(0);
    let active = true;
    loadImage(imageUrl)
      .then((loaded) => {
        if (active) setImage(loaded);
      })
      .catch((loadError: unknown) => {
        if (!active) return;
        setError(loadError instanceof Error ? loadError.message : "图片加载失败");
      });
    return () => {
      active = false;
    };
  }, [imageUrl]);

  useEffect(() => {
    void ensureModel(selectedModel);
  }, [selectedModel, ensureModel, specs]);

  const runModel = useCallback(
    async (key: ClassModelKey) => {
      if (statesRef.current[key] !== "ready") return;
      if (runningRef.current) return;
      const seq = imageSeq.current;
      runningRef.current = key;
      setRunning(key);
      try {
        const response = await fetch(imageUrlRef.current);
        if (!response.ok) throw new Error("图片读取失败");
        const blob = await response.blob();
        let bitmap = await createImageBitmap(blob);
        if (seq !== imageSeq.current) {
          bitmap.close();
          return;
        }
        const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
        if (scale < 1) {
          const resized = await createImageBitmap(bitmap, {
            resizeWidth: Math.max(1, Math.round(bitmap.width * scale)),
            resizeHeight: Math.max(1, Math.round(bitmap.height * scale)),
            resizeQuality: "high",
          });
          bitmap.close();
          bitmap = resized;
        }
        const output = await runClassification(bitmap, key);
        if (seq !== imageSeq.current) return;
        putResult(key, output);
        setError(null);
      } catch (inferError: unknown) {
        if (seq !== imageSeq.current) return;
        const message = inferError instanceof Error ? inferError.message : "未知错误";
        const spec = specsRef.current.find((item) => item.key === key) ?? DEFAULT_SPECS[0];
        putResult(key, buildPresetResult(key, spec, `推理失败（${message}）`));
        setError(`分类推理失败：${message}。已回退到预设 Top-K 回放。`);
      } finally {
        runningRef.current = null;
        setRunning(null);
      }
    },
    [putResult],
  );

  // 当前模型就绪且没有结果时自动推理一次；切换模型保留其他模型结果
  useEffect(() => {
    if (batchRef.current) return;
    if (!image || !imageUrl) return;
    if (modelStates[selectedModel] !== "ready") return;
    if (resultsRef.current[selectedModel]) return;
    if (runningRef.current) return;
    void runModel(selectedModel);
  }, [image, imageUrl, selectedModel, modelStates, running, runModel]);

  const runAll = useCallback(async () => {
    if (batchRef.current) return;
    batchRef.current = true;
    setBatching(true);
    try {
      for (const key of MODEL_ORDER) {
        const ok = await ensureModel(key);
        if (!ok) continue;
        await runModel(key);
      }
    } finally {
      batchRef.current = false;
      setBatching(false);
    }
  }, [ensureModel, runModel]);

  // 预处理预览：与 Worker 内一致的中心裁剪 + 双线性缩放
  useEffect(() => {
    const canvas = previewRef.current;
    if (!canvas || !showPreview) return;
    const size = activeSpec.inputSize;
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, size, size);
    if (!image) return;
    const crop = Math.min(image.naturalWidth, image.naturalHeight);
    const sx = Math.max(0, Math.round((image.naturalWidth - crop) / 2));
    const sy = Math.max(0, Math.round((image.naturalHeight - crop) / 2));
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(image, sx, sy, crop, crop, 0, 0, size, size);
  }, [image, activeSpec, showPreview]);

  useEffect(
    () => () => {
      imageSeq.current += 1;
      if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    },
    [],
  );

  const pickSample = (sample: SampleDef) => {
    if (sample.id === sampleId && !uploadUrl) return;
    imageSeq.current += 1;
    if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    uploadRef.current = null;
    setUploadUrl(null);
    setSampleId(sample.id);
    setImageUrl(sample.image);
    setError(null);
  };

  const onUpload = (file: File | null) => {
    if (!file) return;
    imageSeq.current += 1;
    if (uploadRef.current) URL.revokeObjectURL(uploadRef.current);
    const url = URL.createObjectURL(file);
    uploadRef.current = url;
    setUploadUrl(url);
    setSampleId("");
    setImageUrl(url);
    setError(null);
  };

  const selectModel = (key: ClassModelKey) => {
    setSelectedModel(key);
    setReplayStep(0);
  };

  const handleReplayStep = useCallback((_step: StepPlayerStep, index: number) => {
    setReplayStep(index);
  }, []);

  const topItems = useMemo(
    () => (currentResult ? currentResult.top.slice(0, topK) : []),
    [currentResult, topK],
  );

  const chartOption = useMemo<EChartsOption>(() => {
    const items = [...topItems].reverse();
    return {
      grid: { left: 4, right: 18, top: 8, bottom: 4, containLabel: true },
      xAxis: {
        type: "value",
        min: 0,
        max: 1,
        axisLabel: { formatter: (value: number) => `${Math.round(value * 100)}%` },
      },
      yAxis: {
        type: "category",
        data: items.map(
          (item) => `${displayLabel(item.label, activeSpec.classCount)} · ${(item.score * 100).toFixed(1)}%`,
        ),
        axisLabel: { width: 180, overflow: "truncate", fontSize: 11 },
      },
      series: [
        {
          type: "bar",
          barMaxWidth: 20,
          data: items.map((item, index) => ({
            value: Number(item.score.toFixed(4)),
            itemStyle: {
              color: index === items.length - 1 ? "#8b5cf6" : "#3385fb",
              borderRadius: [0, 4, 4, 0],
            },
          })),
        },
      ],
    };
  }, [topItems, activeSpec.classCount]);

  const steps = useMemo<StepPlayerStep[]>(() => {
    const spec = activeSpec;
    const result = currentResult;
    const best = result?.top[0];
    const crop = image ? Math.min(image.naturalWidth, image.naturalHeight) : null;
    const backendText = result?.backend === "webgpu" ? "WebGPU" : result?.backend === "wasm" ? "WASM" : "预设";
    return [
      {
        title: "预处理 · 中心裁剪与缩放",
        formula: `crop = min(W, H) → resize → ${spec.inputSize}×${spec.inputSize}`,
        description: image
          ? `原图 ${image.naturalWidth}×${image.naturalHeight}，取中心 ${crop}×${crop} 正方形后双线性缩放到 ${spec.inputSize}×${spec.inputSize}，保持长宽比、不拉伸内容。`
          : "等待图片载入后展示中心裁剪尺寸与缩放结果。",
      },
      {
        title: "归一化 · ImageNet 统计量",
        formula: "x = (p / 255 − μ) / σ，μ=(0.485, 0.456, 0.406)，σ=(0.229, 0.224, 0.225)",
        description: `RGB 三通道分别归一化，按 NCHW 排成 [1, 3, ${spec.inputSize}, ${spec.inputSize}] 的 float32 张量；三个模型共用这套预处理。`,
      },
      {
        title: "网络前向",
        formula: `${spec.name}：输入 [1, 3, ${spec.inputSize}, ${spec.inputSize}] → 输出 [1, ${result?.classCount ?? spec.classCount}]`,
        description: result?.source === "model"
          ? `ONNX Runtime ${backendText} 完成前向，本次 ${result.timings.inference} ms；输出 ${result.outputDims.length ? `[${result.outputDims.join(", ")}]` : "—"} 维 logits。`
          : `模型就绪后由 ONNX Runtime 在浏览器内执行 ${spec.name} 前向；当前展示预设回放。`,
      },
      {
        title: "Softmax · logits → 概率",
        formula: "p_i = exp(z_i − max z) / Σ_j exp(z_j − max z)",
        description: best
          ? `对 ${result?.classCount ?? spec.classCount} 维 logits 做数值稳定 softmax；Top-1 的原始 logit 为 ${best.logit.toFixed(2)}，概率 ${percent(best.score)}。`
          : "softmax 先减去最大值防止指数溢出，再把 logits 转成总和为 1 的概率。",
      },
      {
        title: "Top-K 解读",
        formula: `Top-${topK} = argsort(p)[0 : ${topK}]`,
        description: best
          ? `当前 Top-1 为 ${displayLabel(best.label, result?.classCount ?? spec.classCount)}（${percent(best.score)}）；调整 Top-K 只改变展示条数，不会重复执行前向。`
          : "概率排序后取前 K 名，条形图与右侧明细表同步更新。",
      },
    ];
  }, [activeSpec, currentResult, image, topK]);

  const stateText = (key: ClassModelKey): string => {
    if (running === key) return "推理中";
    if (modelStates[key] === "loading") return "加载中";
    if (modelStates[key] === "error") return "不可用";
    const result = results[key];
    if (result?.source === "model") return "实时";
    if (result?.source === "preset") return "预设";
    if (modelStates[key] === "ready") return "就绪";
    return "待加载";
  };

  const stateTone = (text: string): string => {
    if (text === "实时" || text === "就绪") return "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300";
    if (text === "预设" || text === "推理中" || text === "加载中") return "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300";
    if (text === "不可用") return "bg-rose-100 text-rose-700 dark:bg-rose-900/40 dark:text-rose-300";
    return "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-300";
  };

  const activeInfo = modelInfos[selectedModel];
  const activeBackend = currentResult?.backend === "webgpu"
    ? "WebGPU"
    : currentResult?.backend === "wasm"
      ? "WASM"
      : activeInfo?.backend === "webgpu"
        ? "WebGPU"
        : activeInfo
          ? "WASM"
          : "—";

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[240px_minmax(0,1fr)] xl:grid-cols-[240px_minmax(0,1fr)_300px]">
        <aside className="space-y-4">
          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">模型选择</h4>
              <span className="text-xs text-slate-400">3 个</span>
            </div>
            <div className="space-y-2">
              {MODEL_ORDER.map((key) => {
                const spec = specs.find((item) => item.key === key) ?? DEFAULT_SPECS[0];
                const label = stateText(key);
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => selectModel(key)}
                    className={`w-full rounded-lg border p-2.5 text-left transition-colors ${
                      key === selectedModel
                        ? "border-brand-400 bg-brand-50 dark:border-brand-600 dark:bg-brand-900/25"
                        : "border-slate-200 hover:border-brand-300 dark:border-slate-700 dark:hover:border-brand-700"
                    }`}
                  >
                    <span className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-bold text-slate-700 dark:text-slate-200">{spec.name}</span>
                      <span className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-semibold ${stateTone(label)}`}>{label}</span>
                    </span>
                    <span className="mt-1 block text-[10px] text-slate-400">{spec.datasetCn} · {spec.params}</span>
                  </button>
                );
              })}
            </div>
            <p className="mt-3 rounded-lg bg-amber-50 px-2.5 py-2 text-[11px] leading-relaxed text-amber-700 dark:bg-amber-900/20 dark:text-amber-200">
              <b>Flowers17 仅适用于花卉照片</b>：它在 17 类花卉上微调，非花卉图片也会被强行归类。
            </p>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">示例图片</h4>
              <span className="text-xs text-slate-400">{samples.length} 张</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {samples.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => pickSample(sample)}
                  className={`overflow-hidden rounded-lg border text-left transition-colors ${
                    sample.id === sampleId && !uploadUrl
                      ? "border-brand-400 dark:border-brand-600"
                      : "border-slate-200 hover:border-brand-300 dark:border-slate-700 dark:hover:border-brand-700"
                  }`}
                  title={sample.kind === "flower" ? "花卉示例" : "场景示例"}
                >
                  <img src={sample.image} alt={sample.name} className="h-16 w-full object-cover" loading="lazy" />
                  <span className="flex items-center justify-between gap-1 px-1.5 py-1">
                    <span className="truncate text-[10px] font-semibold text-slate-600 dark:text-slate-300">{sample.name}</span>
                    <span className="shrink-0 text-[9px] text-slate-400">{sample.kind === "flower" ? "花卉" : "场景"}</span>
                  </span>
                </button>
              ))}
            </div>
            <label className="mt-3 block cursor-pointer rounded-lg border border-dashed border-slate-300 px-3 py-2 text-center text-xs font-semibold text-slate-600 transition-colors hover:border-brand-400 hover:text-brand-600 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-600">
              上传图片
              <input className="sr-only" type="file" accept="image/*" onChange={(event) => onUpload(event.target.files?.[0] ?? null)} />
            </label>
            {uploadUrl && <p className="mt-2 text-[11px] text-slate-400">当前来源：本地上传</p>}
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="mb-4 text-sm font-bold text-slate-900 dark:text-white">显示参数</h4>
            <label className="block text-xs text-slate-600 dark:text-slate-300">
              <span className="mb-2 flex justify-between">
                Top-K 条数 <b className="tabular-nums text-brand-600 dark:text-brand-300">{topK}</b>
              </span>
              <input
                className="w-full accent-brand-500"
                type="range"
                min={1}
                max={10}
                step={1}
                value={topK}
                onChange={(event) => setTopK(Number(event.target.value))}
              />
            </label>
            <label className="mt-4 flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
              <span>显示 Top-1 徽标</span>
              <input
                type="checkbox"
                className="h-4 w-4 accent-brand-500"
                checked={showBadge}
                onChange={(event) => setShowBadge(event.target.checked)}
              />
            </label>
            <label className="mt-3 flex items-center justify-between text-xs text-slate-600 dark:text-slate-300">
              <span>显示预处理预览</span>
              <input
                type="checkbox"
                className="h-4 w-4 accent-brand-500"
                checked={showPreview}
                onChange={(event) => setShowPreview(event.target.checked)}
              />
            </label>
            <p className="mt-3 text-[11px] leading-relaxed text-slate-400">Top-K 与徽标只影响展示，不重新执行网络前向。</p>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="mb-3 text-sm font-bold text-slate-900 dark:text-white">当前模型</h4>
            <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">{activeSpec.name}</p>
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{activeSpec.usage}</p>
            <dl className="mt-3 space-y-2 text-[11px]">
              {[
                ["权重文件", activeSpec.file],
                ["输入尺寸", `${activeSpec.inputSize} × ${activeSpec.inputSize}`],
                ["输出类别", `${activeSpec.classCount}`],
                ["归一化", "ImageNet μ/σ"],
              ].map(([label, value]) => (
                <div key={label} className="flex justify-between gap-2">
                  <dt className="shrink-0 text-slate-400">{label}</dt>
                  <dd className="break-all text-right font-medium text-slate-700 dark:text-slate-200">{value}</dd>
                </div>
              ))}
            </dl>
          </section>
        </aside>

        <main className="min-w-0 space-y-4">
          <section className="overflow-hidden rounded-xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 p-4 dark:border-slate-800">
              <div>
                <p className="text-[10px] font-bold uppercase tracking-widest text-brand-500">
                  ONNX Runtime · {activeSpec.dataset}
                </p>
                <h4 className="mt-1 text-base font-bold text-slate-900 dark:text-white">通用图像分类 ONNX 实验室</h4>
                <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                  三个模型共享同一预处理，差别在架构与类别体系；切换模型会保留同一图片的上一次结果。
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <span className={`rounded-md px-2 py-1 text-[10px] font-bold ${
                  currentResult?.source === "model"
                    ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                    : currentResult?.source === "preset"
                      ? "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
                      : "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-300"
                }`}>
                  {currentResult?.source === "model"
                    ? "ONNX 实时推理"
                    : currentResult?.source === "preset"
                      ? "预设回放"
                      : running === selectedModel || batching
                        ? "推理中"
                        : "等待推理"}
                </span>
                <button
                  type="button"
                  disabled={busy || !image || modelStates[selectedModel] !== "ready"}
                  onClick={() => void runModel(selectedModel)}
                  className="rounded-lg bg-gradient-to-r from-brand-500 to-violet-500 px-3 py-1.5 text-xs font-semibold text-white disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {running === selectedModel ? "推理中…" : "重新推理"}
                </button>
                <button
                  type="button"
                  disabled={busy || !image}
                  onClick={() => void runAll()}
                  className="rounded-lg border border-brand-200 px-3 py-1.5 text-xs font-semibold text-brand-600 transition-colors hover:bg-brand-50 disabled:cursor-not-allowed disabled:opacity-40 dark:border-brand-800 dark:text-brand-300 dark:hover:bg-brand-900/20"
                >
                  {batching ? "对比中…" : "三模型对比"}
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-px bg-slate-100 dark:bg-slate-800 sm:grid-cols-4">
              {[
                ["输入尺寸", `${activeSpec.inputSize} × ${activeSpec.inputSize}`],
                ["类别数", String(activeSpec.classCount)],
                ["Top-1 置信度", top1 ? percent(top1.score) : "—"],
                ["前向耗时", currentResult?.source === "model" ? `${currentResult.timings.inference} ms` : "预设不计时"],
              ].map(([label, value]) => (
                <div key={label} className="bg-slate-50 px-2 py-3 text-center dark:bg-slate-900">
                  <p className="text-[10px] text-slate-400">{label}</p>
                  <p className="mt-1 text-sm font-bold tabular-nums text-slate-800 dark:text-slate-100">{value}</p>
                </div>
              ))}
            </div>

            <div className="p-4">
              <div className="mb-3 flex flex-wrap items-center gap-1.5">
                {PIPELINE.map((label, index) => (
                  <span
                    key={label}
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold transition-colors ${
                      index === replayStep
                        ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white"
                        : index < replayStep
                          ? "bg-brand-100 text-brand-700 dark:bg-brand-900/40 dark:text-brand-300"
                          : "bg-slate-100 text-slate-400 dark:bg-slate-800 dark:text-slate-500"
                    }`}
                  >
                    {index + 1} {label}
                  </span>
                ))}
                <span className="ml-auto text-[11px] text-slate-400">步骤回放见下方</span>
              </div>

              <div className="grid gap-3 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
                <div className="relative min-h-[240px] overflow-hidden rounded-xl bg-slate-950 p-2">
                  <img
                    src={imageUrl}
                    alt="分类输入"
                    className="mx-auto block max-h-[400px] w-auto max-w-full object-contain"
                  />
                  {!image && <p className="absolute inset-0 flex items-center justify-center text-sm text-slate-400">正在载入图片…</p>}
                  {showBadge && top1 && (
                    <div className="absolute left-4 top-4 max-w-[70%] rounded-lg border border-white/10 bg-slate-950/85 px-3 py-2 shadow-lg backdrop-blur">
                      <p className="text-[10px] font-bold uppercase tracking-widest text-brand-300">Top-1</p>
                      <p className="mt-0.5 truncate text-sm font-bold text-white" title={top1.label}>
                        {displayLabel(top1.label, activeSpec.classCount)}
                      </p>
                      <p className="text-xs font-semibold text-violet-300">{percent(top1.score)}</p>
                    </div>
                  )}
                  {(running === selectedModel || batching) && (
                    <div className="absolute right-3 top-3 rounded-md bg-slate-900/80 px-2 py-1 text-[10px] text-brand-300">
                      {batching ? "批量对比中…" : "前向计算中…"}
                    </div>
                  )}
                </div>

                <div className="rounded-xl border border-slate-200 p-2 dark:border-slate-800">
                  <div className="mb-1 flex items-center justify-between px-1">
                    <span className="text-xs font-bold text-slate-700 dark:text-slate-200">Top-K 概率</span>
                    <span className="text-[10px] text-slate-400">{activeSpec.name} · {topItems.length} 条</span>
                  </div>
                  {topItems.length > 0 ? (
                    <ThemedChart option={chartOption} height={Math.max(220, topK * 30 + 40)} />
                  ) : (
                    <div className="flex h-[240px] items-center justify-center text-xs text-slate-400">等待推理结果…</div>
                  )}
                </div>
              </div>

              {showPreview && (
                <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                  <canvas
                    ref={previewRef}
                    className="h-24 w-24 rounded-lg border border-slate-300 bg-slate-950 object-contain dark:border-slate-700"
                    role="img"
                    aria-label="预处理后的 224 输入预览"
                  />
                  <div className="min-w-0 flex-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                    <p className="text-xs font-bold text-slate-700 dark:text-slate-200">预处理后的 {activeSpec.inputSize}×{activeSpec.inputSize} 输入</p>
                    <p className="mt-1">
                      中心裁剪 {image ? `${Math.min(image.naturalWidth, image.naturalHeight)}×${Math.min(image.naturalWidth, image.naturalHeight)}` : "—"}
                      {" → "}双线性缩放 → NCHW [1, 3, {activeSpec.inputSize}, {activeSpec.inputSize}]
                    </p>
                    <p>RGB 三通道按 μ=(0.485, 0.456, 0.406)、σ=(0.229, 0.224, 0.225) 归一化。</p>
                  </div>
                  <div className="rounded-lg bg-slate-100 px-2.5 py-1.5 text-[10px] text-slate-500 dark:bg-slate-800 dark:text-slate-300">
                    后端 <b>{activeBackend}</b>
                  </div>
                </div>
              )}

              {currentResult?.source === "preset" && (
                <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs leading-relaxed text-amber-800 dark:border-amber-800/60 dark:bg-amber-900/20 dark:text-amber-200">
                  {currentResult.message ?? "当前使用预设 Top-K 回放。"}
                </div>
              )}
              {error && (
                <p role="alert" className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs leading-relaxed text-rose-700 dark:bg-rose-900/20 dark:text-rose-300">
                  {error}
                </p>
              )}
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">三模型并列对比</h4>
                <p className="mt-1 text-[11px] text-slate-400">同一张图片各自推理；切换模型不会清空其他模型结果。</p>
              </div>
              <span className="text-xs text-slate-400">{Object.keys(results).length} / 3 已有结果</span>
            </div>
            <div className="grid gap-3 sm:grid-cols-3">
              {MODEL_ORDER.map((key) => {
                const spec = specs.find((item) => item.key === key) ?? DEFAULT_SPECS[0];
                const result = results[key];
                const best = result?.top[0];
                const label = stateText(key);
                return (
                  <article
                    key={key}
                    className={`rounded-xl border p-3 transition-colors ${
                      key === selectedModel
                        ? "border-brand-400 bg-brand-50/60 dark:border-brand-700 dark:bg-brand-900/20"
                        : "border-slate-200 dark:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-bold text-slate-700 dark:text-slate-200">{spec.name}</span>
                      <span className={`shrink-0 rounded-full px-1.5 py-0.5 text-[9px] font-semibold ${stateTone(label)}`}>{label}</span>
                    </div>
                    <p className={`mt-2 truncate text-sm font-bold ${best ? "text-slate-800 dark:text-slate-100" : "text-slate-400"}`} title={best?.label}>
                      {best ? displayLabel(best.label, spec.classCount) : "等待结果"}
                    </p>
                    <p className="text-xs font-semibold text-brand-600 dark:text-brand-300">
                      {best ? percent(best.score) : "—"}
                    </p>
                    <div className="mt-2 space-y-1">
                      {(result?.top ?? []).slice(0, 3).map((item) => (
                        <div key={item.classId} className="flex items-center gap-1.5">
                          <span className="w-16 shrink-0 truncate text-[10px] text-slate-500 dark:text-slate-400" title={item.label}>
                            {item.label}
                          </span>
                          <span className="h-1 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                            <span className="block h-full rounded-full bg-brand-400" style={{ width: `${Math.max(2, item.score * 100)}%` }} />
                          </span>
                          <span className="w-9 shrink-0 text-right text-[10px] tabular-nums text-slate-400">{(item.score * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                      {!result && <p className="py-1 text-[10px] text-slate-400">尚未推理</p>}
                    </div>
                    <div className="mt-2 flex items-center justify-between">
                      <span className="text-[10px] text-slate-400">
                        {result?.source === "model"
                          ? `${result.timings.inference} ms · ${result.backend === "webgpu" ? "WebGPU" : "WASM"}`
                          : result?.source === "preset"
                            ? "预设回放"
                            : "—"}
                      </span>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => selectModel(key)}
                        className="rounded-md px-2 py-0.5 text-[10px] font-semibold text-brand-600 hover:bg-brand-50 disabled:opacity-40 dark:text-brand-300 dark:hover:bg-brand-900/30"
                      >
                        查看
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          </section>

          <StepPlayer key={imageUrl} steps={steps} showImages={false} interval={1600} onStepChange={handleReplayStep} />
        </main>

        <aside className="space-y-4 lg:col-span-2 xl:col-span-1">
          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">运行状态</h4>
              <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${stateTone(stateText(selectedModel))}`}>
                {stateText(selectedModel)}
              </span>
            </div>
            <dl className="space-y-2 text-[11px]">
              {[
                ["权重文件", activeSpec.file],
                ["后端", activeBackend],
                ["输入", currentResult ? `[${currentResult.inputDims.join(", ")}]` : `[1, 3, ${activeSpec.inputSize}, ${activeSpec.inputSize}]`],
                ["输出", currentResult ? `[${currentResult.outputDims.join(", ")}]` : `[1, ${activeSpec.classCount}]`],
                ["模型加载", currentResult?.source === "model" ? `${currentResult.loadMs} ms` : activeInfo ? `${activeInfo.loadMs} ms` : "—"],
                ["预处理", currentResult?.source === "model" ? `${currentResult.timings.preprocess} ms` : "—"],
                ["前向", currentResult?.source === "model" ? `${currentResult.timings.inference} ms` : "—"],
                ["Softmax / Top-K", currentResult?.source === "model" ? `${currentResult.timings.postprocess} ms` : "—"],
                ["总耗时", currentResult?.source === "model" ? `${currentResult.timings.total} ms` : "预设不计时"],
              ].map(([label, value]) => (
                <div key={label} className="flex items-start justify-between gap-3">
                  <dt className="shrink-0 text-slate-400">{label}</dt>
                  <dd className="break-all text-right font-mono text-slate-600 dark:text-slate-300">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="mt-3 border-t border-slate-100 pt-2 text-[10px] text-slate-400 dark:border-slate-800">
              输入张量名称：{currentResult?.inputName ?? activeInfo?.inputName ?? "—"} · 输出：{currentResult?.outputName ?? activeInfo?.outputName ?? "—"}
            </p>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">Top-K 明细</h4>
              <span className="text-xs text-slate-400">前 {topK} 名</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[220px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-400 dark:border-slate-700">
                    <th className="px-1 py-2">#</th>
                    <th className="px-1 py-2">类别</th>
                    <th className="px-1 py-2 text-right">概率</th>
                    <th className="px-1 py-2 text-right">logit</th>
                  </tr>
                </thead>
                <tbody>
                  {topItems.map((item, index) => (
                    <tr key={item.classId} className="border-b border-slate-100 last:border-0 dark:border-slate-800">
                      <td className="px-1 py-2 font-mono text-slate-400">{index + 1}</td>
                      <td className="max-w-[120px] truncate px-1 py-2 text-slate-600 dark:text-slate-300" title={item.label}>
                        {displayLabel(item.label, activeSpec.classCount)}
                      </td>
                      <td className="px-1 py-2 text-right font-mono tabular-nums text-slate-700 dark:text-slate-200">
                        {(item.score * 100).toFixed(2)}%
                      </td>
                      <td className="px-1 py-2 text-right font-mono text-[10px] tabular-nums text-slate-400">
                        {item.logit.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                  {topItems.length === 0 && (
                    <tr>
                      <td colSpan={4} className="px-2 py-8 text-center text-slate-400">等待推理结果…</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">三个模型为什么不同</h4>
            <ul className="mt-3 space-y-2.5 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              <li><b className="text-slate-700 dark:text-slate-200">MobileNetV2</b>：深度可分离卷积 + 倒残差结构，精度与体积较均衡（1000 类）。</li>
              <li><b className="text-slate-700 dark:text-slate-200">SqueezeNet 1.1</b>：Fire 模块用 1×1 卷积压缩通道，权重仅 4.7 MB，速度最快（1000 类）。</li>
              <li><b className="text-slate-700 dark:text-slate-200">Flowers17 CNN</b>：在 17 类花卉上微调，输出维度不同，不能与 ImageNet 结果直接比较类别。</li>
              <li>三者共享同一套中心裁剪与 ImageNet 归一化，因此差异主要来自网络结构与训练数据。</li>
            </ul>
          </section>

          <section className="rounded-xl border border-brand-100 bg-gradient-to-br from-brand-50 to-violet-50 p-4 dark:border-brand-900/50 dark:from-brand-900/20 dark:to-violet-900/10">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">读图提示</h4>
            <ul className="mt-3 space-y-2 text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">
              <li>ImageNet 模型对花卉只能给出近似的 1000 类标签，Flowers17 才能区分具体花种。</li>
              <li>Top-1 高置信度不代表一定正确；可切换 Top-10 观察相近类别。</li>
              <li>模型加载失败时页面会自动展示预设 Top-K，并明确标注“预设回放”。</li>
            </ul>
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}
