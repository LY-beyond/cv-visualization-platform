/**
 * CLIP 图文对齐实验室：预设 512 维向量、余弦相似度、温度 softmax 与训练产物加载。
 *
 * 参考站的做法是用 hash 生成的“语义锚点 + 噪声”向量模拟双塔输出：
 * - 每个标签在某个固定维度上有 2.2 的锚点，保证同标签的图文天然更接近；
 * - 图像向量额外叠加场景噪声，文本向量叠加 prompt 噪声；
 * - 相似度矩阵用 512 维向量真实计算 cosine，而不是把分数写死。
 *
 * 本平台在保留这套预设演示的同时，支持加载后端 `clip_dual_encoder` 训练后导出的
 * `storage/exports/clip_embeddings.json`，用于展示本平台训练模型的真实图文向量。
 */

export const CLIP_PRESET_URL = `${import.meta.env.BASE_URL}models/clip/clip_samples.json`;
export const CLIP_TRAINED_URL = "/api/exports/clip_embeddings.json";

export interface ClipSample {
  id: string;
  label: string;
  title: string;
  scene: string;
  text: string;
  position: [number, number];
  summary: string;
}

export interface ClipDataset {
  embeddingDim: number;
  defaultSample: string;
  promptTemplates: string[];
  samples: ClipSample[];
  source?: string;
}

export interface ClipCell {
  image: ClipSample;
  text: ClipSample;
  score: number;
}

export interface ClipRankItem {
  label: string;
  prompt: string;
  score: number;
  probability: number;
}

export interface ClipTrainedImage {
  label: string;
  name: string;
  vector: number[];
}

export interface ClipTrainedText {
  label: string;
  prompt: string;
  vector: number[];
}

export interface ClipEmbeddingBundle {
  meta: {
    dataset?: string;
    model?: string;
    dim?: number;
    epochs?: number;
    accuracy?: number;
    note?: string;
  };
  images: ClipTrainedImage[];
  texts: ClipTrainedText[];
}

export const DEFAULT_CLIP_DATASET: ClipDataset = {
  embeddingDim: 512,
  defaultSample: "dog",
  source: "preset",
  promptTemplates: [
    "a photo of a {label}",
    "an image of {label}",
    "a close-up photo of {label}",
    "a visual scene containing {label}",
  ],
  samples: [
    { id: "dog", label: "dog", title: "草地上的狗", scene: "animal", text: "a photo of a dog", position: [24, 66], summary: "动物主体和草地背景更接近 dog prompt。" },
    { id: "street", label: "street", title: "街道与车辆", scene: "street", text: "a photo of a street", position: [43, 38], summary: "道路、车辆和建筑使图像靠近 street prompt。" },
    { id: "flower", label: "flower", title: "花朵近景", scene: "flower", text: "a photo of a flower", position: [67, 72], summary: "主体颜色和近景形态使图像靠近 flower prompt。" },
    { id: "classroom", label: "classroom", title: "教室场景", scene: "classroom", text: "a classroom scene", position: [75, 30], summary: "桌椅、黑板和室内结构使图像靠近 classroom prompt。" },
    { id: "food", label: "food", title: "餐盘食物", scene: "food", text: "a plate of food", position: [34, 24], summary: "盘子和食物区域使图像靠近 food prompt。" },
  ],
};

export function hashString(value: string): number {
  let hash = 2166136261;
  const text = String(value);
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function randomUnit(seed: number, index: number): number {
  const x = Math.sin((seed + index * 1013) * 0.00123) * 43758.5453;
  return (x - Math.floor(x)) * 2 - 1;
}

export function normalizeVector(vector: number[]): number[] {
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)) || 1;
  return vector.map((value) => value / norm);
}

function mixedVector(base: number[], noise: number[]): number[] {
  return normalizeVector(base.map((value, index) => value + (noise[index] || 0)));
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const length = Math.min(a.length, b.length);
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let index = 0; index < length; index += 1) {
    dot += a[index] * b[index];
    na += a[index] * a[index];
    nb += b[index] * b[index];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

/** 把 cosine（-1..1）映射为 0–100 的百分比，用于进度条与热力图。 */
export function scorePercent(score: number): number {
  return Math.round(Math.max(0, Math.min(1, (score + 1) / 2)) * 100);
}

/** 热力图底色：低相似度偏蓝，高相似度偏绿。 */
export function scoreColor(score: number): string {
  const t = Math.max(0, Math.min(1, (score + 1) / 2));
  const hue = 214 - t * 58;
  const saturation = 62 + t * 24;
  const lightness = 40 + t * 16;
  return `hsl(${hue.toFixed(0)} ${saturation.toFixed(0)}% ${lightness.toFixed(0)}%)`;
}

export function promptForTemplate(template: string, label: string): string {
  return String(template || "{label}").replace("{label}", label);
}

export interface ClipEngine {
  dataset: ClipDataset;
  template: string;
  dim: number;
  promptForSample(sample: ClipSample): string;
  imageVector(sample: ClipSample): number[];
  textVector(sample: ClipSample): number[];
  textVectorForLabel(label: string, prompt?: string): number[];
  matrix(): ClipCell[][];
  ranking(imageSample: ClipSample, labels?: string[]): ClipRankItem[];
}

/** 构建一套向量引擎；切换模板时重建，保证文本向量与 prompt 噪声同步更新。 */
export function createClipEngine(dataset: ClipDataset, template: string): ClipEngine {
  const dim = Math.max(8, dataset.embeddingDim || 512);
  const promptTemplates = dataset.promptTemplates.length ? dataset.promptTemplates : DEFAULT_CLIP_DATASET.promptTemplates;
  const activeTemplate = template || promptTemplates[0];
  const baseCache = new Map<string, number[]>();
  const imageCache = new Map<string, number[]>();
  const textCache = new Map<string, number[]>();
  const sampleLabels = new Map(dataset.samples.map((sample, index) => [sample.label, index]));
  const sampleCount = dataset.samples.length || 1;

  function baseVector(label: string): number[] {
    const cached = baseCache.get(label);
    if (cached) return cached;
    const seed = hashString(`semantic:${label}`);
    const anchorPosition = sampleLabels.get(label);
    const vector = Array.from({ length: dim }, (_item, index) => {
      const anchor = anchorPosition !== undefined && index % sampleCount === anchorPosition ? 2.2 : 0;
      return anchor + randomUnit(seed, index) * 0.42 + Math.cos(index * 0.071 + seed) * 0.08;
    });
    const normalized = normalizeVector(vector);
    baseCache.set(label, normalized);
    return normalized;
  }

  function noiseVector(key: string, strength: number): number[] {
    const seed = hashString(key);
    return Array.from({ length: dim }, (_item, index) => randomUnit(seed, index) * strength);
  }

  function promptForSample(sample: ClipSample): string {
    if (activeTemplate === promptTemplates[0] && sample.text) return sample.text;
    return promptForTemplate(activeTemplate, sample.label);
  }

  function imageVector(sample: ClipSample): number[] {
    const key = `${sample.id}:${sample.scene}`;
    const cached = imageCache.get(key);
    if (cached) return cached;
    const vector = mixedVector(baseVector(sample.label), noiseVector(`image:${sample.id}:${sample.scene}`, 0.08));
    imageCache.set(key, vector);
    return vector;
  }

  function textVectorForLabel(label: string, prompt?: string): number[] {
    const text = prompt || promptForTemplate(activeTemplate, label);
    const key = `${label}::${text}`;
    const cached = textCache.get(key);
    if (cached) return cached;
    const templateNoise = activeTemplate === promptTemplates[0] ? 0.05 : 0.075;
    const vector = mixedVector(baseVector(label), noiseVector(`text:${text}`, templateNoise));
    textCache.set(key, vector);
    return vector;
  }

  function textVector(sample: ClipSample): number[] {
    const prompt = promptForSample(sample);
    const key = `${sample.id}::${prompt}`;
    const cached = textCache.get(key);
    if (cached) return cached;
    const templateNoise = activeTemplate === promptTemplates[0] ? 0.05 : 0.075;
    const vector = mixedVector(baseVector(sample.label), noiseVector(`text:${prompt}`, templateNoise));
    textCache.set(key, vector);
    return vector;
  }

  function matrix(): ClipCell[][] {
    return dataset.samples.map((imageSample) =>
      dataset.samples.map((textSample) => ({
        image: imageSample,
        text: textSample,
        score: cosineSimilarity(imageVector(imageSample), textVector(textSample)),
      })),
    );
  }

  function ranking(imageSample: ClipSample, labels?: string[]): ClipRankItem[] {
    const candidates = labels && labels.length
      ? labels.map((label) => ({ label, prompt: promptForTemplate(activeTemplate, label) }))
      : dataset.samples.map((sample) => ({ label: sample.label, prompt: promptForSample(sample) }));
    const image = imageVector(imageSample);
    return candidates
      .map((item) => ({
        label: item.label,
        prompt: item.prompt,
        score: cosineSimilarity(image, textVectorForLabel(item.label, item.prompt)),
        probability: 0,
      }))
      .sort((a, b) => b.score - a.score);
  }

  return {
    dataset,
    template: activeTemplate,
    dim,
    promptForSample,
    imageVector,
    textVector,
    textVectorForLabel,
    matrix,
    ranking,
  };
}

/** 温度 softmax：T 越小分布越尖锐，模拟 CLIP 的可学习温度系数。 */
export function applyTemperature(items: ClipRankItem[], temperature: number): ClipRankItem[] {
  const safeT = Math.max(0.01, temperature);
  const maxScore = items.reduce((max, item) => Math.max(max, item.score), -Infinity);
  const exps = items.map((item) => Math.exp((item.score - maxScore) / safeT));
  const total = exps.reduce((sum, value) => sum + value, 0) || 1;
  return items.map((item, index) => ({ ...item, probability: exps[index] / total }));
}

export async function loadClipDataset(): Promise<ClipDataset> {
  try {
    const response = await fetch(CLIP_PRESET_URL, { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = (await response.json()) as ClipDataset;
    if (!Array.isArray(payload.samples) || payload.samples.length === 0) {
      throw new Error("预设数据缺少 samples");
    }
    return {
      ...DEFAULT_CLIP_DATASET,
      ...payload,
      promptTemplates: payload.promptTemplates?.length ? payload.promptTemplates : DEFAULT_CLIP_DATASET.promptTemplates,
    };
  } catch {
    return DEFAULT_CLIP_DATASET;
  }
}

/** 尝试加载后端训练导出的真实图文 embeddings；不存在时静默返回 null。 */
export async function loadTrainedEmbeddings(): Promise<ClipEmbeddingBundle | null> {
  try {
    const response = await fetch(CLIP_TRAINED_URL, { cache: "no-store" });
    if (!response.ok) return null;
    const payload = (await response.json()) as ClipEmbeddingBundle;
    const dim = payload.meta?.dim ?? payload.images?.[0]?.vector?.length ?? 0;
    if (!Array.isArray(payload.images) || !Array.isArray(payload.texts) || dim <= 0) return null;
    if (payload.images.some((item) => !Array.isArray(item.vector) || item.vector.length !== dim)) return null;
    if (payload.texts.some((item) => !Array.isArray(item.vector) || item.vector.length !== dim)) return null;
    return { ...payload, meta: { ...payload.meta, dim } };
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------------------
// 场景缩略图：用 Canvas 程序化绘制，避免额外图片资源（与参考站一致）
// ---------------------------------------------------------------------------

const sceneCache = new Map<string, string>();

function drawRoundRect(ctx: CanvasRenderingContext2D, x: number, y: number, width: number, height: number, radius: number) {
  const safeRadius = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + safeRadius, y);
  ctx.lineTo(x + width - safeRadius, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + safeRadius);
  ctx.lineTo(x + width, y + height - safeRadius);
  ctx.quadraticCurveTo(x + width, y + height, x + width - safeRadius, y + height);
  ctx.lineTo(x + safeRadius, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - safeRadius);
  ctx.lineTo(x, y + safeRadius);
  ctx.quadraticCurveTo(x, y, x + safeRadius, y);
  ctx.closePath();
}

function drawSceneBackground(ctx: CanvasRenderingContext2D, top = "#dbeafe", bottom = "#dcfce7") {
  const gradient = ctx.createLinearGradient(0, 0, 0, 224);
  gradient.addColorStop(0, top);
  gradient.addColorStop(0.58, top);
  gradient.addColorStop(0.59, bottom);
  gradient.addColorStop(1, bottom);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 224, 224);
}

function drawScene(ctx: CanvasRenderingContext2D, scene: string) {
  drawSceneBackground(ctx);
  if (scene === "street") {
    drawSceneBackground(ctx, "#dbeafe", "#cbd5e1");
    ctx.fillStyle = "#94a3b8";
    ctx.fillRect(0, 126, 224, 98);
    ctx.fillStyle = "#475569";
    ctx.beginPath();
    ctx.moveTo(92, 126);
    ctx.lineTo(132, 126);
    ctx.lineTo(174, 224);
    ctx.lineTo(48, 224);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 4;
    ctx.setLineDash([14, 12]);
    ctx.beginPath();
    ctx.moveTo(112, 136);
    ctx.lineTo(112, 224);
    ctx.stroke();
    ctx.setLineDash([]);
    ["#bfdbfe", "#93c5fd", "#bae6fd"].forEach((color, index) => {
      ctx.fillStyle = color;
      ctx.fillRect(18 + index * 62, 58 - index * 10, 38, 70 + index * 6);
      ctx.fillStyle = "#ffffff";
      for (let y = 68 - index * 10; y < 120; y += 16) {
        ctx.fillRect(26 + index * 62, y, 8, 8);
        ctx.fillRect(40 + index * 62, y, 8, 8);
      }
    });
    ctx.fillStyle = "#2563eb";
    drawRoundRect(ctx, 132, 150, 46, 22, 8);
    ctx.fill();
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.arc(144, 174, 6, 0, Math.PI * 2);
    ctx.arc(166, 174, 6, 0, Math.PI * 2);
    ctx.fill();
  } else if (scene === "flower") {
    drawSceneBackground(ctx, "#dbeafe", "#bbf7d0");
    ctx.strokeStyle = "#16a34a";
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(112, 176);
    ctx.quadraticCurveTo(104, 136, 114, 105);
    ctx.stroke();
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.ellipse(92, 145, 20, 9, -0.4, 0, Math.PI * 2);
    ctx.ellipse(132, 151, 22, 9, 0.45, 0, Math.PI * 2);
    ctx.fill();
    ["#fb7185", "#f472b6", "#fb7185", "#f472b6", "#fb7185", "#f472b6"].forEach((color, index) => {
      const angle = (Math.PI * 2 * index) / 6;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.ellipse(112 + Math.cos(angle) * 27, 88 + Math.sin(angle) * 24, 18, 27, angle, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(112, 88, 18, 0, Math.PI * 2);
    ctx.fill();
  } else if (scene === "classroom") {
    drawSceneBackground(ctx, "#e0f2fe", "#e2e8f0");
    ctx.fillStyle = "#dbeafe";
    ctx.fillRect(0, 0, 224, 138);
    ctx.fillStyle = "#0f766e";
    drawRoundRect(ctx, 44, 44, 136, 62, 8);
    ctx.fill();
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 4;
    ctx.strokeRect(52, 52, 120, 46);
    ctx.fillStyle = "#c084fc";
    ctx.fillRect(0, 138, 224, 86);
    ctx.fillStyle = "#f59e0b";
    [34, 93, 152].forEach((x) => {
      drawRoundRect(ctx, x, 148, 40, 24, 6);
      ctx.fill();
      ctx.fillRect(x + 6, 172, 6, 28);
      ctx.fillRect(x + 28, 172, 6, 28);
    });
  } else if (scene === "food") {
    const table = ctx.createLinearGradient(0, 0, 224, 224);
    table.addColorStop(0, "#f8fafc");
    table.addColorStop(1, "#cbd5e1");
    ctx.fillStyle = table;
    ctx.fillRect(0, 0, 224, 224);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 2;
    for (let x = 0; x <= 224; x += 28) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 224);
      ctx.stroke();
    }
    for (let y = 0; y <= 224; y += 28) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(224, y);
      ctx.stroke();
    }
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(112, 112, 72, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 10;
    ctx.stroke();
    ([
      ["#ef4444", 86, 94, 20],
      ["#22c55e", 132, 91, 19],
      ["#f59e0b", 109, 132, 23],
      ["#fde68a", 139, 130, 16],
    ] as const).forEach(([color, x, y, radius]) => {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
    });
  } else {
    drawSceneBackground(ctx, "#dbeafe", "#86efac");
    ctx.fillStyle = "#65a30d";
    ctx.fillRect(0, 142, 224, 82);
    ctx.fillStyle = "#a16207";
    drawRoundRect(ctx, 70, 116, 86, 42, 20);
    ctx.fill();
    ctx.fillStyle = "#92400e";
    ctx.beginPath();
    ctx.arc(151, 105, 29, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#78350f";
    ctx.beginPath();
    ctx.moveTo(132, 84);
    ctx.lineTo(143, 62);
    ctx.lineTo(154, 86);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(162, 84);
    ctx.lineTo(178, 66);
    ctx.lineTo(176, 92);
    ctx.fill();
    ctx.strokeStyle = "#78350f";
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(72, 126);
    ctx.quadraticCurveTo(50, 112, 43, 88);
    ctx.stroke();
    ctx.fillStyle = "#111827";
    ctx.beginPath();
    ctx.arc(158, 101, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillRect(86, 154, 8, 30);
    ctx.fillRect(126, 154, 8, 30);
  }
}

export function sceneImageDataUrl(scene: string): string {
  const key = scene || "animal";
  const cached = sceneCache.get(key);
  if (cached) return cached;
  if (typeof document === "undefined") return "";
  const canvas = document.createElement("canvas");
  canvas.width = 224;
  canvas.height = 224;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";
  drawScene(ctx, key);
  const url = canvas.toDataURL("image/png");
  sceneCache.set(key, url);
  return url;
}
