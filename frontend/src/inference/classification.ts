/**
 * 通用图像分类 ONNX 推理客户端。
 * 三个模型共享同一套「中心裁剪 → 224×224 → ImageNet 归一化」流程，
 * 仅网络结构与输出维度（1000 / 17）不同；推理在 Worker 内完成。
 */

export const CLASSIFICATION_ROOT = `${import.meta.env.BASE_URL}models/classification/`;

export type ClassModelKey = "mobilenetv2" | "squeezenet" | "flowers17";

export type ClassificationBackend = "wasm" | "webgpu";

export type ClassificationSource = "model" | "preset";

export interface ClassificationModelSpec {
  key: ClassModelKey;
  name: string;
  file: string;
  labelsFile: string;
  dataset: string;
  datasetCn: string;
  inputSize: number;
  mean: [number, number, number];
  std: [number, number, number];
  classCount: number;
  outputSize: number;
  params: string;
  usage: string;
}

export interface ClassPrediction {
  classId: number;
  label: string;
  score: number;
  logit: number;
}

export interface ClassificationTimings {
  preprocess: number;
  inference: number;
  postprocess: number;
  total: number;
}

export interface ClassificationResult {
  source: ClassificationSource;
  modelKey: ClassModelKey;
  modelName: string;
  backend: ClassificationBackend | "preset";
  inputSize: number;
  classCount: number;
  top: ClassPrediction[];
  timings: ClassificationTimings;
  loadMs: number;
  inputName: string;
  outputName: string;
  inputDims: number[];
  outputDims: number[];
  message?: string;
}

export interface ClassificationModelInfo {
  key: ClassModelKey;
  modelName: string;
  backend: ClassificationBackend;
  loadMs: number;
  file: string;
  inputSize: number;
  classCount: number;
  inputName: string;
  outputName: string;
  inputDims: number[];
  outputDims: number[];
}

/** 配置缺失时的兜底规格，保证 UI 不会白屏。 */
export const DEFAULT_SPECS: ClassificationModelSpec[] = [
  {
    key: "mobilenetv2",
    name: "MobileNetV2",
    file: "mobilenetv2-10.onnx",
    labelsFile: "imagenet_labels.json",
    dataset: "ImageNet-1K",
    datasetCn: "ImageNet 1000 类",
    inputSize: 224,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    classCount: 1000,
    outputSize: 1000,
    params: "约 3.5M 参数 · 13.3 MB",
    usage: "适用于日常物体、动物、交通工具与场景，输出 ImageNet 1000 类概率。",
  },
  {
    key: "squeezenet",
    name: "SqueezeNet 1.1",
    file: "squeezenet1_1.onnx",
    labelsFile: "imagenet_labels.json",
    dataset: "ImageNet-1K",
    datasetCn: "ImageNet 1000 类",
    inputSize: 224,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    classCount: 1000,
    outputSize: 1000,
    params: "约 1.24M 参数 · 4.7 MB",
    usage: "Fire 模块压缩卷积计算量，体积最小、速度最快，输出 ImageNet 1000 类概率。",
  },
  {
    key: "flowers17",
    name: "Flowers17 CNN",
    file: "flowers17_cnn.onnx",
    labelsFile: "flowers17_labels.json",
    dataset: "Oxford Flowers17",
    datasetCn: "17 类花卉",
    inputSize: 224,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    classCount: 17,
    outputSize: 17,
    params: "SqueezeNet1.1 微调 · 2.8 MB",
    usage: "仅在 17 种花卉上微调，请上传花卉照片；非花卉图片也会被强行归入这 17 类。",
  },
];

export const MODEL_ORDER: ClassModelKey[] = ["mobilenetv2", "squeezenet", "flowers17"];

/** 花卉类别中文名，便于在 Top-K 列表里与英文标签对照。 */
export const FLOWER_CN: Record<string, string> = {
  daffodil: "水仙",
  snowdrop: "雪滴花",
  lily_of_the_valley: "铃兰",
  bluebell: "蓝铃花",
  crocus: "番红花",
  iris: "鸢尾",
  tigerlily: "卷丹百合",
  tulip: "郁金香",
  fritillary: "贝母",
  sunflower: "向日葵",
  daisy: "雏菊",
  coltsfoot: "款冬",
  dandelion: "蒲公英",
  cowslip: "黄花九轮草",
  buttercup: "毛茛",
  windflower: "银莲花",
  pansy: "三色堇",
};

export function displayLabel(label: string, classCount: number): string {
  if (classCount <= 17 && FLOWER_CN[label]) return `${FLOWER_CN[label]} ${label}`;
  return label;
}

export async function loadClassificationConfig(): Promise<ClassificationModelSpec[]> {
  const response = await fetch(`${CLASSIFICATION_ROOT}config.json`);
  if (!response.ok) throw new Error("分类模型配置加载失败");
  const payload = (await response.json()) as { models?: Partial<ClassificationModelSpec>[] };
  const models = payload.models ?? [];
  return DEFAULT_SPECS.map((fallback) => {
    const found = models.find((item) => item.key === fallback.key);
    if (!found) return fallback;
    return {
      ...fallback,
      ...found,
      mean: (found.mean as [number, number, number] | undefined) ?? fallback.mean,
      std: (found.std as [number, number, number] | undefined) ?? fallback.std,
    };
  });
}

/** 预设回放：模型不可用时展示的静态 Top-K，明确标注不是本图推理结果。 */
const PRESET_TOPS: Record<ClassModelKey, { label: string; score: number }[]> = {
  mobilenetv2: [
    { label: "golden retriever", score: 0.512 },
    { label: "Labrador retriever", score: 0.214 },
    { label: "tennis ball", score: 0.086 },
    { label: "kite", score: 0.041 },
    { label: "collie", score: 0.028 },
  ],
  squeezenet: [
    { label: "golden retriever", score: 0.462 },
    { label: "Labrador retriever", score: 0.241 },
    { label: "cocker spaniel", score: 0.072 },
    { label: "tennis ball", score: 0.053 },
    { label: "English setter", score: 0.031 },
  ],
  flowers17: [
    { label: "sunflower", score: 0.742 },
    { label: "daisy", score: 0.131 },
    { label: "dandelion", score: 0.052 },
    { label: "tulip", score: 0.027 },
    { label: "buttercup", score: 0.016 },
  ],
};

export function buildPresetResult(
  key: ClassModelKey,
  spec: ClassificationModelSpec,
  reason: string,
): ClassificationResult {
  const base = PRESET_TOPS[key];
  return {
    source: "preset",
    modelKey: key,
    modelName: spec.name,
    backend: "preset",
    inputSize: spec.inputSize,
    classCount: spec.classCount,
    top: base.map((item, index) => ({
      classId: index,
      label: item.label,
      score: item.score,
      logit: Math.log(item.score),
    })),
    timings: { preprocess: 0, inference: 0, postprocess: 0, total: 0 },
    loadMs: 0,
    inputName: "—",
    outputName: "—",
    inputDims: [1, 3, spec.inputSize, spec.inputSize],
    outputDims: [1, spec.classCount],
    message: `预设回放：${reason}。以下 Top-K 为内置示例，并非本张图片的实时推理结果。`,
  };
}

interface WorkerResponse {
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
}

interface Pending {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();
const loadPromises = new Map<ClassModelKey, Promise<ClassificationModelInfo>>();

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./classification.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const task = pending.get(event.data.id);
    if (!task) return;
    pending.delete(event.data.id);
    if (event.data.ok) task.resolve(event.data.result);
    else task.reject(new Error(event.data.error ?? "图像分类推理失败"));
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "分类 Worker 运行失败");
    pending.forEach((task) => task.reject(error));
    pending.clear();
    worker?.terminate();
    worker = null;
    loadPromises.clear();
  };
  return worker;
}

function request<T>(payload: Record<string, unknown>, transfer: Transferable[] = []): Promise<T> {
  const id = nextId;
  nextId += 1;
  return new Promise<T>((resolve, reject) => {
    pending.set(id, { resolve: resolve as (value: unknown) => void, reject });
    getWorker().postMessage({ id, ...payload }, transfer);
  });
}

export function loadClassificationModel(
  key: ClassModelKey,
  spec: ClassificationModelSpec,
): Promise<ClassificationModelInfo> {
  const cached = loadPromises.get(key);
  if (cached) return cached;
  const promise = request<ClassificationModelInfo>({
    type: "load",
    key,
    wasmDir: `${import.meta.env.BASE_URL.replace(/\/$/, "")}/models/ort/`,
    modelUrl: `${CLASSIFICATION_ROOT}${spec.file}`,
    labelsUrl: `${CLASSIFICATION_ROOT}${spec.labelsFile}`,
    inputSize: spec.inputSize,
    mean: spec.mean,
    std: spec.std,
  }).catch((error: Error) => {
    loadPromises.delete(key);
    throw error;
  });
  loadPromises.set(key, promise);
  return promise;
}

/** 位图所有权转移给 Worker，推理完成后由 Worker 释放。 */
export function runClassification(bitmap: ImageBitmap, key: ClassModelKey): Promise<ClassificationResult> {
  return request<ClassificationResult>({ type: "infer", key, bitmap }, [bitmap]);
}

export function disposeClassificationWorker(): void {
  worker?.terminate();
  worker = null;
  pending.clear();
  loadPromises.clear();
}
