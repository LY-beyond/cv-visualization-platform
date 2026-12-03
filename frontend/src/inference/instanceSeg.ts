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
  timer: number;
}

interface WorkerResponse {
  id: number;
  ok: boolean;
  result?: unknown;
  error?: string;
  code?: string;
}

const LOAD_TIMEOUT_MS = 90_000;
const INFER_TIMEOUT_MS = 20_000;

/** 上一帧尚未返回时的明确错误，调用方据此静默丢弃本帧。 */
export class InstanceSegBusyError extends Error {
  readonly code = "BUSY";

  constructor(message = "上一帧实例分割尚未结束") {
    super(message);
    this.name = "InstanceSegBusyError";
  }
}

/** 请求超时错误，调用方应回退到上一次结果或预设。 */
export class InstanceSegTimeoutError extends Error {
  readonly code = "TIMEOUT";

  constructor(message = "实例分割超时，已重置 Worker") {
    super(message);
    this.name = "InstanceSegTimeoutError";
  }
}

let worker: Worker | null = null;
let nextId = 1;
let loadPromise: Promise<InstanceModelInfo> | null = null;
let inferenceBusy = false;
const pending = new Map<number, Pending>();

function resetWorker(): void {
  worker?.terminate();
  worker = null;
  loadPromise = null;
  inferenceBusy = false;
  pending.forEach((entry) => window.clearTimeout(entry.timer));
  pending.clear();
}

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./instanceSeg.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const task = pending.get(event.data.id);
    if (!task) return;
    pending.delete(event.data.id);
    window.clearTimeout(task.timer);
    if (event.data.ok) {
      task.resolve(event.data.result);
    } else if (event.data.code === "BUSY") {
      task.reject(new InstanceSegBusyError(event.data.error));
    } else {
      task.reject(new Error(event.data.error ?? "实例分割推理失败"));
    }
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "实例分割 Worker 运行失败");
    pending.forEach((task) => {
      window.clearTimeout(task.timer);
      task.reject(error);
    });
    pending.clear();
    resetWorker();
  };
  return worker;
}

function request<T>(payload: Record<string, unknown>, timeoutMs: number, transfer: Transferable[] = []): Promise<T> {
  const id = nextId;
  nextId += 1;
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => {
      pending.delete(id);
      reject(new InstanceSegTimeoutError());
      resetWorker();
    }, timeoutMs);
    pending.set(id, { resolve: resolve as (value: unknown) => void, reject, timer });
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
  }, LOAD_TIMEOUT_MS).catch((error: Error) => {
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
  if (inferenceBusy) {
    bitmap.close();
    throw new InstanceSegBusyError();
  }
  inferenceBusy = true;
  try {
    await loadInstanceSegModel();
    return await request<InstanceSegResult>({ type: "infer", bitmap, options }, INFER_TIMEOUT_MS, [bitmap]);
  } finally {
    inferenceBusy = false;
  }
}

/** 阈值变化仅重放 NMS 与 mask 后处理，复用上一次原型和候选系数。 */
export function refineInstanceSegmentation(options: InstanceSegOptions): Promise<InstanceSegResult> {
  // 拖动阈值时可能刚好撞上前向在途：短暂等待后重试，避免把用户操作直接判错
  const attempt = (remaining: number): Promise<InstanceSegResult> =>
    request<InstanceSegResult>({ type: "postprocess", options }, INFER_TIMEOUT_MS).catch((error: unknown) => {
      if (error instanceof InstanceSegBusyError && remaining > 1) {
        return new Promise<InstanceSegResult>((resolve, reject) => {
          window.setTimeout(() => {
            attempt(remaining - 1).then(resolve, reject);
          }, 120);
        });
      }
      throw error;
    });
  return attempt(3);
}

export function disposeInstanceSegWorker(): void {
  resetWorker();
}
