/**
 * SAM ViT-B Mask Decoder 实验室共享配置与类型。
 * 参考站策略：Image Encoder 离线预计算 embedding，浏览器只跑 Mask Decoder。
 */

export const assetsRoot = `${import.meta.env.BASE_URL}models/sam`;

export const SAM_MANIFEST_URL = `${assetsRoot}/model/sam_model_manifest.json`;
export const DECODER_URL = `${assetsRoot}/model/sam_vit_b_mask_decoder.onnx`;
export const SAMPLES_URL = `${assetsRoot}/sam_samples.json`;

/** SAM ViT-B 架构的关键参数。 */
export const SAM = {
  encoderLongSide: 1024,
  embeddingShape: [1, 256, 64, 64] as const,
  embeddingDtype: "float16" as const,
  maskInputShape: [1, 1, 256, 256] as const,
  defaultThreshold: 0.55,
  defaultAlpha: 0.48,
  numCandidates: 3,
};

export interface SamManifest {
  version: string;
  modelName: string;
  modelUrl: string;
  modelAvailable: boolean;
  defaultBackend: "wasm" | "webgpu";
  imageEncoderLongSide: number;
  embeddingShape: number[];
  embeddingDtype: "float16" | "float32";
  maskInputShape: number[];
  inputs: Record<string, string>;
  outputs: Record<string, string>;
  samples: Record<string, SamManifestSample>;
}

export interface SamManifestSample {
  image: string;
  embedding: string;
  embeddingAvailable: boolean;
}

export interface SamCandidate {
  id: string;
  name: string;
  source: "onnx_decoder" | "preset_polygon_fallback";
  score: number;
  stability: number;
  area: number;
  areaRatio: number;
  contourLength: number;
  bbox: [number, number, number, number];
  polygon: number[][];
  mask?: { width: number; height: number; data: Uint8Array };
}

export interface SamObjectPreset {
  id: string;
  label: string;
  bbox: [number, number, number, number];
  positive_points: number[][];
  negative_points: number[][];
  candidates: Omit<SamCandidate, "source" | "mask">[];
}

export interface SamSamplePreset {
  id: string;
  title: string;
  image: string;
  fallbackImage?: string;
  realImage?: string;
  embedding?: string;
  embeddingShape?: number[];
  embeddingDtype?: "float16" | "float32";
  realInferenceReady?: boolean;
  scene: string;
  size: [number, number];
  defaultObjectId: string;
  objects: SamObjectPreset[];
}

export interface SamPrompt {
  positivePoints: number[][];
  negativePoints: number[][];
  box: [number, number, number, number] | null;
  threshold: number;
}

export interface SamResultMeta {
  backend: string;
  inputNames: string[];
  outputNames: string[];
  outputShape: number[];
  inferenceTime: number;
  embeddingShape: number[];
  embeddingDtype: string;
}

export interface SamInferenceResult {
  source: "onnx_decoder";
  sampleId: string;
  width: number;
  height: number;
  threshold: number;
  promptCount: number;
  candidates: SamCandidate[];
  meta: SamResultMeta;
}

export interface SamDecoderInfo {
  backend: string;
  modelName: string;
  inputNames: string[];
  outputNames: string[];
  manifestVersion: string;
}

/** 把点/框 prompt 编码为 SAM Decoder 需要的 coords + labels 张量。 */
export function encodePrompt(
  prompt: SamPrompt,
  imageWidth: number,
  imageHeight: number,
): { coords: Float32Array; labels: Float32Array; count: number; scale: number } {
  const scale = SAM.encoderLongSide / Math.max(imageWidth, imageHeight);
  const rawCoords: number[] = [];
  const labels: number[] = [];

  for (const point of prompt.positivePoints) {
    rawCoords.push(point[0] * scale, point[1] * scale);
    labels.push(1);
  }
  for (const point of prompt.negativePoints) {
    rawCoords.push(point[0] * scale, point[1] * scale);
    labels.push(0);
  }
  if (prompt.box) {
    const [x1, y1, x2, y2] = prompt.box;
    rawCoords.push(x1 * scale, y1 * scale, x2 * scale, y2 * scale);
    labels.push(2, 3);
  }
  if (labels.length === 0) {
    rawCoords.push(0, 0);
    labels.push(-1);
  }
  return { coords: new Float32Array(rawCoords), labels: new Float32Array(labels), count: labels.length, scale };
}

export function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

export async function loadSamManifest(): Promise<SamManifest> {
  const response = await fetch(SAM_MANIFEST_URL);
  if (!response.ok) throw new Error(`SAM manifest 加载失败: ${response.status}`);
  return (await response.json()) as SamManifest;
}

export async function loadSamSamples(): Promise<SamSamplePreset[]> {
  const response = await fetch(SAMPLES_URL);
  if (!response.ok) throw new Error(`SAM 样例清单加载失败: ${response.status}`);
  const payload = (await response.json()) as { samples: SamSamplePreset[] };
  return payload.samples.map((sample) => ({
    ...sample,
    image: `${assetsRoot}${sample.image.replace(/^.*\/sam/, "")}`,
    realImage: sample.realImage ? `${assetsRoot}${sample.realImage.replace(/^.*\/sam/, "")}` : undefined,
    embedding: sample.embedding ? `${assetsRoot}${sample.embedding.replace(/^.*\/sam/, "")}` : undefined,
  }));
}
