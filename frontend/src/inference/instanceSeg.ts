/** YOLO11n-seg 浏览器推理客户端：模型、前向输出与原型均保留在 Worker 内。 */

export const INSTANCE_SEG = {
  input: 640,
  numClasses: 80,
  maskCoefficients: 32,
  confFloor: 0.02,
  maxCandidates: 260,
  maxInstances: 14,
} as const;

export const INSTANCE_COLORS = [
  "#2563eb", "#f97316", "#22c55e", "#8b5cf6", "#eab308", "#ec4899",
  "#06b6d4", "#ef4444", "#14b8a6", "#a855f7", "#84cc16", "#64748b",
];

export function colorForInstance(index: number): string {
  return INSTANCE_COLORS[index % INSTANCE_COLORS.length];
}

export type InstanceBBox = [number, number, number, number];

export interface InstanceSegOptions {
  confidence: number;
  iou: number;
  maskThreshold: number;
}

export interface LetterboxInfo {
  size: number;
  scale: number;
  padX: number;
  padY: number;
  resizedWidth: number;
  resizedHeight: number;
}

export interface InstanceDetection {
  classId: number;
  className: string;
  score: number;
  bbox: InstanceBBox;
  bestIou?: number;
}

export interface InstanceMask {
  width: number;
  height: number;
  data: Uint8Array;
}

export interface InstanceObject extends InstanceDetection {
  id: number;
  color: string;
  mask: InstanceMask;
  maskArea: number;
  boxArea: number;
  maskBoxRatio: number;
  center: [number, number];
  maskDecodeFailed: boolean;
}

export interface InstanceSegResult {
  source: "model" | "preset";
  modelName: string;
  backend: "wasm" | "preset";
  width: number;
  height: number;
  letterbox: LetterboxInfo;
  instances: InstanceObject[];
  candidates: InstanceDetection[];
  suppressed: InstanceDetection[];
  rawCount: number;
  decodedCount: number;
  filteredCount: number;
  predictionShape: number[];
  prototypeShape: number[];
  timings: {
    preprocess: number;
    inference: number;
    postprocess: number;
    total: number;
  };
  loadMs: number;
}

export interface InstanceModelInfo {
  backend: "wasm";
  loadMs: number;
  file: string;
  modelName: string;
  inputSize: number;
  classCount: number;
  inputNames: string[];
  outputNames: string[];
}

interface Pending {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
}

interface WorkerResponse {
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
}

let worker: Worker | null = null;
let nextId = 1;
let loadPromise: Promise<InstanceModelInfo> | null = null;
const pending = new Map<number, Pending>();

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./instanceSeg.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const task = pending.get(event.data.id);
    if (!task) return;
    pending.delete(event.data.id);
    if (event.data.ok) task.resolve(event.data.result);
    else task.reject(new Error(event.data.error ?? "实例分割推理失败"));
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "实例分割 Worker 运行失败");
    pending.forEach((task) => task.reject(error));
    pending.clear();
    worker?.terminate();
    worker = null;
    loadPromise = null;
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

/** 单例加载 ONNX、COCO 标签与模型配置。 */
export function loadInstanceSegModel(): Promise<InstanceModelInfo> {
  if (loadPromise) return loadPromise;
  const root = `${import.meta.env.BASE_URL}models/instance/`;
  loadPromise = request<InstanceModelInfo>({
    type: "load",
    wasmDir: `${import.meta.env.BASE_URL}models/ort/`,
    modelUrl: `${root}yolo11n-seg.onnx`,
    labelsUrl: `${root}labels_coco.json`,
    configUrl: `${root}model_config.json`,
  }).catch((error: Error) => {
    loadPromise = null;
    throw error;
  });
  return loadPromise;
}

/** 新图片执行一次前向；位图所有权转移给 Worker。 */
export async function runInstanceSegmentation(
  bitmap: ImageBitmap,
  options: InstanceSegOptions,
): Promise<InstanceSegResult> {
  await loadInstanceSegModel();
  return request<InstanceSegResult>({ type: "infer", bitmap, options }, [bitmap]);
}

/** 阈值变化仅重放 NMS 与 mask 后处理，复用上一次原型和候选系数。 */
export function refineInstanceSegmentation(options: InstanceSegOptions): Promise<InstanceSegResult> {
  return request<InstanceSegResult>({ type: "postprocess", options });
}

export function disposeInstanceSegWorker(): void {
  worker?.terminate();
  worker = null;
  loadPromise = null;
  pending.clear();
}
