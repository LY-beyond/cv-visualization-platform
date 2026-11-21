/**
 * SegFormer-B0（ADE20K 150 类）浏览器推理客户端。
 *
 * 与参考站保持同一套参数：512×512、ImageNet 均值方差、logits 1×150×128×128，
 * 在 Web Worker 内完成预处理、前向与 argmax，主线程只负责渲染。
 */

import type { ModelLoadInfo } from "./segformerConfig";

export interface SegformerMeta {
  modelName: string;
  backend: string;
  inputSize: string;
  rawOutputShape: number[];
  lowResMaskSize: string;
  classCount: number;
  preprocessTime: number;
  inferenceTime: number;
  postprocessTime: number;
  totalTime: number;
}

export interface SegformerDistributionItem {
  id: number;
  name: string;
  count: number;
  ratio: number;
}

export interface SegformerClassInfo {
  id: number;
  name: string;
  color: string;
}

export interface SegformerResult {
  source: "model";
  width: number;
  height: number;
  classMap: Uint16Array;
  scoreMap: Float32Array;
  classes: SegformerClassInfo[];
  distribution: SegformerDistributionItem[];
  meta: SegformerMeta;
}

export type SegformerStage = "loading" | "preprocessing" | "inference" | "postprocess" | "done";

interface WorkerRequest {
  id: number;
  type: "load" | "run";
  payload?: { image?: ImageBitmap };
}

interface WorkerResponse {
  id: number;
  type: "loaded" | "result" | "error";
  payload?: ModelLoadInfo & SegformerResult;
  error?: { message: string; code?: string };
}

type ProgressHandler = (stage: SegformerStage, message?: string) => void;

let worker: Worker | null = null;
let sequence = 0;
let loadPromise: Promise<ModelLoadInfo> | null = null;
const pending = new Map<
  number,
  { resolve: (value: never) => void; reject: (error: Error) => void }
>();

function ensureWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./segformer.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
    const response = event.data;
    const task = pending.get(response.id);
    if (!task) return;
    pending.delete(response.id);
    if (response.type === "error") {
      task.reject(new Error(response.error?.message ?? "SegFormer 推理失败"));
      return;
    }
    (task.resolve as (value: unknown) => void)(response.payload);
  };
  worker.onerror = (event) => {
    pending.forEach((task) => task.reject(new Error(event.message || "SegFormer Worker 异常")));
    pending.clear();
    worker?.terminate();
    worker = null;
  };
  return worker;
}

function request<T>(type: "load" | "run", payload?: { image?: ImageBitmap }, transfer: Transferable[] = []): Promise<T> {
  const id = sequence + 1;
  sequence = id;
  const wasmPaths = `${import.meta.env.BASE_URL.replace(/\/$/, "")}/models/ort/`;
  return new Promise<T>((resolve, reject) => {
    const current = ensureWorker();
    pending.set(id, { resolve: resolve as (value: never) => void, reject });
    const message: WorkerRequest & { wasmPaths?: string; baseUrl?: string } = {
      id,
      type,
      payload,
      wasmPaths,
      baseUrl: `${import.meta.env.BASE_URL.replace(/\/$/, "")}/models/segformer_b0_ade/`,
    };
    current.postMessage(message, transfer);
  });
}

/** 懒加载模型；并发调用复用同一个 Promise，避免重复下载 7MB 权重。 */
export function loadSegformerModel(onProgress?: ProgressHandler): Promise<ModelLoadInfo> {
  if (!loadPromise) {
    onProgress?.("loading", "正在下载 SegFormer-B0 ONNX 权重…");
    loadPromise = request<ModelLoadInfo>("load").then(
      (info) => {
        onProgress?.("loading", `模型就绪（${info.backend.toUpperCase()}）`);
        return info;
      },
      (error) => {
        loadPromise = null;
        throw error;
      },
    );
  }
  return loadPromise;
}

/** 对一张已解码的图片执行语义分割；位图所有权转移给 Worker。 */
export async function runSegformer(
  bitmap: ImageBitmap,
  onProgress?: ProgressHandler,
): Promise<SegformerResult> {
  onProgress?.("preprocessing", "缩放到 512×512 并归一化");
  onProgress?.("inference", "MiT 编码器 + All-MLP 解码器前向");
  const result = await request<SegformerResult>("run", { image: bitmap }, [bitmap]);
  onProgress?.("postprocess", "argmax 与上采样还原");
  onProgress?.("done", "语义掩码生成完成");
  return result;
}

export function disposeSegformerWorker(): void {
  worker?.terminate();
  worker = null;
  loadPromise = null;
  pending.clear();
}
