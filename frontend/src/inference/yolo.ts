/**
 * YOLO11n 推理客户端：单例 Worker，负责模型加载与请求复用。
 *
 * 调度约束（参考 dlabflow 的「单在途 + 超时回退」思路，代码自行实现）：
 * - 同一时刻只允许一次前向，重复请求直接返回 BusyError，由调用方决定跳过或重试；
 * - 每个请求都带超时，超时后终止 Worker，下次调用会重建会话，避免卡死。
 */

import type { ModelLoadInfo, YoloResult } from "./yoloConfig";
import { YOLO, assetsRoot } from "./yoloConfig";

const LOAD_TIMEOUT_MS = 90_000;
const INFER_TIMEOUT_MS = 20_000;

interface Pending {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: number;
}

/** 上一帧尚未返回时的明确错误，调用方据此静默丢弃本帧。 */
export class BusyError extends Error {
  readonly code = "BUSY";

  constructor(message = "上一帧推理尚未结束") {
    super(message);
    this.name = "BusyError";
  }
}

/** 请求超时错误，调用方应回退到预设结果或提示用户重试。 */
export class TimeoutError extends Error {
  readonly code = "TIMEOUT";

  constructor(message = "推理超时，已重置 Worker") {
    super(message);
    this.name = "TimeoutError";
  }
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();
let loadPromise: Promise<ModelLoadInfo> | null = null;
let inferenceBusy = false;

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
  worker = new Worker(new URL("./yolo.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<{ id: number; ok: boolean; result?: unknown; error?: string; code?: string }>) => {
    const entry = pending.get(event.data.id);
    if (!entry) return;
    pending.delete(event.data.id);
    window.clearTimeout(entry.timer);
    if (event.data.ok) {
      entry.resolve(event.data.result);
    } else if (event.data.code === "BUSY") {
      entry.reject(new BusyError(event.data.error));
    } else {
      entry.reject(new Error(event.data.error ?? "YOLO 推理失败"));
    }
  };
  worker.onerror = (event) => {
    const error = new Error(event.message || "YOLO Worker 运行失败");
    pending.forEach((entry) => {
      window.clearTimeout(entry.timer);
      entry.reject(error);
    });
    pending.clear();
    resetWorker();
  };
  return worker;
}

function call<T>(payload: Record<string, unknown>, timeoutMs: number, transfer: Transferable[] = []): Promise<T> {
  const id = nextId;
  nextId += 1;
  return new Promise<T>((resolve, reject) => {
    const timer = window.setTimeout(() => {
      pending.delete(id);
      reject(new TimeoutError());
      resetWorker();
    }, timeoutMs);
    pending.set(id, { resolve: resolve as (value: unknown) => void, reject, timer });
    getWorker().postMessage({ id, ...payload }, transfer);
  });
}

export function loadYoloModel(): Promise<ModelLoadInfo> {
  if (loadPromise) return loadPromise;
  loadPromise = call<ModelLoadInfo>({
    type: "load",
    wasmDir: `${import.meta.env.BASE_URL}models/ort/`,
    modelUrl: `${assetsRoot}/yolo_detection.onnx`,
  }, LOAD_TIMEOUT_MS).catch((error: Error) => {
    loadPromise = null;
    throw error;
  });
  return loadPromise;
}

export async function runYolo(bitmap: ImageBitmap): Promise<YoloResult> {
  if (inferenceBusy) {
    bitmap.close();
    throw new BusyError();
  }
  inferenceBusy = true;
  try {
    await loadYoloModel();
    return await call<YoloResult>(
      { type: "infer", bitmap, confFloor: YOLO.confFloor },
      INFER_TIMEOUT_MS,
      [bitmap],
    );
  } finally {
    inferenceBusy = false;
  }
}

export function disposeYoloWorker(): void {
  resetWorker();
}
