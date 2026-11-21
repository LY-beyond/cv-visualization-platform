import { Fragment, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";

type FusionMode = "early" | "late" | "attention" | "alignment";
type TaskId = "retrieval" | "vqa" | "zeroshot" | "caption" | "grounding";
type ModalityId = "image" | "text" | "audio";
type DisplayMode = "vectors" | "matrix" | "output";

interface SamplePreset {
  id: string;
  label: string;
  sceneName: string;
  url: string;
  tags: string[];
  question: string;
  options: string[];
  answer: string;
  caption: string;
  regions: { label: string; x: number; y: number; w: number; h: number }[];
}

interface FusionInfo {
  id: FusionMode;
  label: string;
  short: string;
  principle: string;
  formula: string;
  scenario: string;
  tradeoff: string;
}

interface TaskInfo {
  id: TaskId;
  label: string;
  metric: string;
  hint: string;
}

interface LabStep {
  id: string;
  label: string;
  short: string;
  note: string;
  summary: string;
  compute: string;
  output: string;
  display: DisplayMode;
}

interface Token {
  id: string;
  modality: ModalityId;
  label: string;
  short: string;
  vec: number[];
}

interface ImageStats {
  r: number;
  g: number;
  b: number;
  contrast: number;
}

interface RankRow {
  label: string;
  score: number;
  probability: number;
}

const DIM = 8;

const SAMPLES: SamplePreset[] = [
  {
    id: "street",
    label: "城市街道",
    sceneName: "街道",
    url: "/models/segformer_samples/bangkok_traffic.jpg",
    tags: ["街道", "车辆", "行人", "建筑", "交通灯"],
    question: "图中主要出现哪些元素？",
    options: ["车辆与道路", "课桌与黑板", "餐盘与食物", "海岸与沙滩"],
    answer: "车辆与道路",
    caption: "一条繁忙的城市街道，车辆与行人在路口通行。",
    regions: [
      { label: "道路", x: 28, y: 60, w: 42, h: 28 },
      { label: "车辆", x: 58, y: 48, w: 24, h: 18 },
      { label: "建筑", x: 8, y: 14, w: 28, h: 38 },
    ],
  },
  {
    id: "classroom",
    label: "教室场景",
    sceneName: "教室",
    url: "/models/segformer_samples/classroom_students.jpg",
    tags: ["课桌", "学生", "黑板", "教室", "投影仪"],
    question: "这是哪类场景？",
    options: ["教室与课桌", "街道与车辆", "厨房与餐具", "森林与树木"],
    answer: "教室与课桌",
    caption: "一间正在上课的教室，学生坐在课桌前面向黑板。",
    regions: [
      { label: "课桌", x: 18, y: 56, w: 58, h: 24 },
      { label: "学生", x: 30, y: 34, w: 42, h: 26 },
      { label: "黑板", x: 12, y: 12, w: 58, h: 22 },
    ],
  },
  {
    id: "equipment",
    label: "教室器材",
    sceneName: "器材特写",
    url: "/models/segformer_samples/classroom_equipment.jpg",
    tags: ["设备", "桌面", "器材", "室内", "电源"],
    question: "画面中的主要物体是什么？",
    options: ["器材与桌面", "车辆与道路", "食物与餐盘", "人物与舞台"],
    answer: "器材与桌面",
    caption: "室内桌面上摆放着若干教学器材与设备。",
    regions: [
      { label: "器材", x: 26, y: 36, w: 48, h: 32 },
      { label: "桌面", x: 10, y: 66, w: 80, h: 20 },
      { label: "设备", x: 52, y: 26, w: 26, h: 24 },
    ],
  },
  {
    id: "crosswalk",
    label: "人行横道",
    sceneName: "路口",
    url: "/models/segformer_samples/crosswalk_people.jpg",
    tags: ["行人", "斑马线", "车辆", "路口", "信号灯"],
    question: "行人在哪里通过马路？",
    options: ["斑马线", "教室门口", "餐桌旁", "山顶"],
    answer: "斑马线",
    caption: "行人在路口的斑马线上通过马路，周围有车辆等待。",
    regions: [
      { label: "斑马线", x: 22, y: 58, w: 56, h: 26 },
      { label: "行人", x: 34, y: 34, w: 30, h: 34 },
      { label: "车辆", x: 4, y: 46, w: 24, h: 20 },
    ],
  },
];

const MODALITY_META: Record<ModalityId, { label: string; short: string; color: string; desc: string }> = {
  image: { label: "图像", short: "I", color: "#3385fb", desc: "场景图 → 视觉编码器" },
  text: { label: "文本", short: "T", color: "#8b5cf6", desc: "标签 / 问题 → 文本编码器" },
  audio: { label: "音频", short: "A", color: "#f59e0b", desc: "波形占位 → 音频编码器" },
};

const FUSION_MODES: FusionInfo[] = [
  {
    id: "early",
    label: "早期融合",
    short: "Concat",
    principle: "把各模态 token 或特征向量在输入层直接拼接，再送入同一个编码器联合建模。",
    formula: "H = Encoder([E_img ; E_text ; E_audio])",
    scenario: "模态采集同步、任务单一且训练数据充足，例如视频+字幕的联合编码。",
    tradeoff: "跨模态交互最充分，但要求维度与采样对齐，某一模态缺失时需要补位。",
  },
  {
    id: "late",
    label: "晚期融合",
    short: "加权投票",
    principle: "各模态先独立编码并输出各自的预测分数，最后按权重对 logits 加权投票。",
    formula: "p = Σ_m w_m · softmax(f_m(E_m))",
    scenario: "模态可分别升级或缺失，例如图像模型与语音模型各自成熟后做决策级组合。",
    tradeoff: "模块解耦、容错性好，但丢失细粒度跨模态交互，权重要靠验证集调。",
  },
  {
    id: "attention",
    label: "注意力融合",
    short: "Cross-Attention",
    principle: "以某一模态为 Query，对另一模态的 Key/Value 做缩放点积注意力，动态聚合相关 token。",
    formula: "H = softmax(QKᵀ / √d) · V",
    scenario: "需要细粒度对齐，例如 VQA 中问题词关注图像局部区域、图文指代消解。",
    tradeoff: "对齐精度高，但注意力矩阵随 token 数平方增长，计算与显存开销更大。",
  },
  {
    id: "alignment",
    label: "跨模态对齐",
    short: "Contrastive",
    principle: "用投影头把各模态映射到共享语义空间，通过对比学习拉近匹配样本、推远负样本。",
    formula: "L = −log exp(sim(i, t⁺)/τ) / Σ_k exp(sim(i, t_k)/τ)",
    scenario: "图文检索、零样本分类等以相似度为核心的任务，CLIP 是典型代表。",
    tradeoff: "检索与零样本能力强，但只对齐语义，生成类任务还需额外接解码器。",
  },
];

const TASKS: TaskInfo[] = [
  { id: "retrieval", label: "图文检索", metric: "Recall@K", hint: "用融合向量与候选描述计算相似度并排序。" },
  { id: "vqa", label: "视觉问答", metric: "Accuracy", hint: "在候选答案上做 softmax 选择最可能的回答。" },
  { id: "zeroshot", label: "零样本分类", metric: "Top-1 Acc", hint: "开放词表标签无需训练即可与融合向量匹配。" },
  { id: "caption", label: "图像描述", metric: "BLEU / CIDEr", hint: "依赖 Top 标签拼装描述模板，考察生成侧能力。" },
  { id: "grounding", label: "区域定位", metric: "Grounding IoU", hint: "把视觉 token 的注意力回投到图像区域。" },
];

const STEPS: LabStep[] = [
  {
    id: "encode",
    label: "单模态编码",
    short: "各模态独立编码",
    note: "图像、文本、音频分别进入各自的编码器，得到示意特征向量。",
    summary: "不同模态的采样方式与尺度不同，先独立编码比直接拼接更稳定。",
    compute: "E_m = Encoder_m(X_m)",
    output: "图像 / 文本 / 音频 token",
    display: "vectors",
  },
  {
    id: "align",
    label: "模态对齐",
    short: "统一语义空间",
    note: "通过投影头把各模态向量归一化到共享语义空间。",
    summary: "对齐让不同模态可以在同一度量下比较，是检索与零样本的前提。",
    compute: "Z_m = Normalize(Project(E_m))",
    output: "同一空间的单位向量",
    display: "vectors",
  },
  {
    id: "fuse",
    label: "融合策略",
    short: "Early / Late / Attn",
    note: "当前融合方式决定 token 之间如何交换信息，注意力矩阵随之变化。",
    summary: "四种融合方式没有绝对优劣，取决于输入结构、任务与延迟预算。",
    compute: "H = Fusion(Z_img, Z_text, Z_audio)",
    output: "跨模态注意力权重",
    display: "matrix",
  },
  {
    id: "joint",
    label: "联合表示",
    short: "融合向量",
    note: "按模态权重与注意力权重聚合 token，得到统一的联合表示。",
    summary: "联合表示是下游任务的唯一输入，权重变化会直接改变 Top-K 排序。",
    compute: "h = Σ_j α_j · z_j",
    output: "融合向量 h",
    display: "matrix",
  },
  {
    id: "task",
    label: "下游任务输出",
    short: "检索 / VQA / 定位",
    note: "联合表示送入任务头，按当前任务输出 Top-K、答案或区域。",
    summary: "同一融合状态可以接不同任务头，这是多模态统一接口的价值。",
    compute: "y = Head(h)",
    output: "Top-K / 答案 / 描述 / 区域",
    display: "output",
  },
];

const DISPLAY_LABEL: Record<DisplayMode, string> = {
  vectors: "特征向量",
  matrix: "融合矩阵",
  output: "任务输出",
};

const STEP_FOR_DISPLAY: Record<DisplayMode, number> = { vectors: 0, matrix: 2, output: 4 };

const ARCH_NODES = ["输入模态", "单模态编码", "模态对齐", "融合", "任务头"];

/** FNV-1a 哈希：把样本 id / 标签变成稳定的随机种子。 */
function hashString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function mulberry32(seed: number): () => number {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function unitVector(values: number[]): number[] {
  const norm = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0)) || 1;
  return values.map((value) => value / norm);
}

/**
 * 确定性的示意向量：种子来自样本 id 与标签，保证每次渲染结果一致。
 * 这不是任何真实编码器的输出，只用于展示向量维度与相似度计算。
 */
function pseudoVector(seed: string, bias: number[] = []): number[] {
  const random = mulberry32(hashString(seed));
  const raw = Array.from({ length: DIM }, (_, index) => {
    const base = random() * 2 - 1;
    const guide = bias[index] ?? 0;
    return base * 0.58 + guide * 0.62;
  });
  return unitVector(raw);
}

function dot(a: number[], b: number[]): number {
  return a.reduce((sum, value, index) => sum + value * (b[index] ?? 0), 0);
}

function cosine(a: number[], b: number[]): number {
  return dot(a, b);
}

function meanVector(vectors: number[][]): number[] {
  if (vectors.length === 0) return new Array<number>(DIM).fill(0);
  const sum = new Array<number>(DIM).fill(0);
  vectors.forEach((vector) => vector.forEach((value, index) => { sum[index] += value; }));
  return unitVector(sum.map((value) => value / vectors.length));
}

function blendVectors(a: number[], b: number[], ratio: number): number[] {
  return unitVector(a.map((value, index) => value * ratio + (b[index] ?? 0) * (1 - ratio)));
}

function softmax(values: number[]): number[] {
  if (values.length === 0) return [];
  const max = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - max));
  const sum = exps.reduce((acc, value) => acc + value, 0) || 1;
  return exps.map((value) => value / sum);
}

/** 行方向 softmax 的缩放点积注意力，温度越小分布越尖锐。 */
function buildAttention(tokens: Token[], temperature: number): number[][] {
  const scale = Math.sqrt(DIM);
  return tokens.map((row) =>
    softmax(tokens.map((col) => dot(row.vec, col.vec) / scale / Math.max(0.2, temperature))),
  );
}

function heatColor(weight: number): string {
  const clamped = Math.max(0, Math.min(1, weight));
  const hue = 205 - 165 * clamped;
  return `hsla(${hue.toFixed(0)}, 88%, 56%, ${(0.16 + 0.74 * clamped).toFixed(3)})`;
}

function scoreColor(probability: number): string {
  if (probability >= 0.4) return "#34d399";
  if (probability >= 0.2) return "#fbbf24";
  return "#fb7185";
}

function fallbackStats(seed: string): ImageStats {
  const random = mulberry32(hashString(seed));
  return {
    r: 60 + random() * 150,
    g: 60 + random() * 150,
    b: 60 + random() * 150,
    contrast: 0.18 + random() * 0.3,
  };
}

function parseLabels(value: string): string[] {
  return Array.from(
    new Set(
      value
        .split(/[\n,，、;；]+/)
        .map((item) => item.trim())
        .filter(Boolean)
        .slice(0, 8),
    ),
  );
}

function waveformBars(seed: string, count = 26): number[] {
  const random = mulberry32(hashString(seed));
  return Array.from({ length: count }, () => 0.16 + random() * 0.84);
}

function Panel({ eyebrow, title, extra, children }: { eyebrow: string; title: string; extra?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">{eyebrow}</span>
          <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">{title}</h4>
        </div>
        {extra}
      </div>
      {children}
    </section>
  );
}

export default function MultimodalFusionLab({ meta }: { meta: CaseMeta }) {
  const [sampleId, setSampleId] = useState(SAMPLES[0].id);
  const [labelText, setLabelText] = useState(SAMPLES[0].tags.join(", "));
  const [modalities, setModalities] = useState<ModalityId[]>(["image", "text", "audio"]);
  const [fusion, setFusion] = useState<FusionMode>("attention");
  const [weight, setWeight] = useState(0.6);
  const [temperature, setTemperature] = useState(1);
  const [task, setTask] = useState<TaskId>("retrieval");
  const [display, setDisplay] = useState<DisplayMode>("vectors");
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [stats, setStats] = useState<ImageStats>(() => fallbackStats(SAMPLES[0].id));

  const sample = SAMPLES.find((item) => item.id === sampleId) ?? SAMPLES[0];
  const hasImage = modalities.includes("image");
  const hasText = modalities.includes("text");
  const hasAudio = modalities.includes("audio");

  const labels = useMemo(() => {
    const parsed = parseLabels(labelText);
    return parsed.length > 0 ? parsed : sample.tags;
  }, [labelText, sample.tags]);

  // 读取示例图的平均颜色与对比度，作为“图像向量”的确定性偏置；失败时保留哈希兜底。
  useEffect(() => {
    let alive = true;
    setStats(fallbackStats(sample.id));
    const canvas = document.createElement("canvas");
    canvas.width = 32;
    canvas.height = 32;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.onload = () => {
      if (!alive || !image.naturalWidth || !image.naturalHeight) return;
      try {
        const scale = Math.max(32 / image.naturalWidth, 32 / image.naturalHeight);
        const width = image.naturalWidth * scale;
        const height = image.naturalHeight * scale;
        ctx.drawImage(image, (32 - width) / 2, (32 - height) / 2, width, height);
        const data = ctx.getImageData(0, 0, 32, 32).data;
        let r = 0;
        let g = 0;
        let b = 0;
        const lums: number[] = [];
        for (let index = 0; index < data.length; index += 4) {
          r += data[index];
          g += data[index + 1];
          b += data[index + 2];
          lums.push(0.299 * data[index] + 0.587 * data[index + 1] + 0.114 * data[index + 2]);
        }
        const count = Math.max(1, data.length / 4);
        const mean = lums.reduce((sum, value) => sum + value, 0) / count;
        const variance = lums.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count;
        if (!alive) return;
        setStats({
          r: r / count,
          g: g / count,
          b: b / count,
          contrast: Math.min(1, Math.sqrt(variance) / 128),
        });
      } catch {
        // 跨域取像素失败时继续使用 fallbackStats，不影响交互。
      }
    };
    image.src = sample.url;
    return () => {
      alive = false;
    };
  }, [sample.id, sample.url]);

  const imageBias = useMemo(
    () =>
      unitVector([
        stats.r / 255,
        stats.g / 255,
        stats.b / 255,
        stats.contrast,
        (stats.r - stats.b) / 255,
        0.18,
        0.12,
        0.08,
      ]),
    [stats],
  );

  const imageTokens = useMemo<Token[]>(() => {
    if (!hasImage) return [];
    return Array.from({ length: 4 }, (_, index) => ({
      id: `img-${index}`,
      modality: "image",
      label: `视觉块 ${index + 1}`,
      short: `I${index + 1}`,
      vec: pseudoVector(`${sample.id}-patch-${index}`, imageBias),
    }));
  }, [hasImage, sample.id, imageBias]);

  const textTokens = useMemo<Token[]>(() => {
    if (!hasText) return [];
    return labels.slice(0, 8).map((label, index) => {
      const bias = sample.tags.includes(label) ? imageBias : imageBias.map((value) => value * 0.25);
      return {
        id: `txt-${index}`,
        modality: "text",
        label,
        short: `T${index + 1}`,
        vec: pseudoVector(`${sample.id}-text-${label}-${index}`, bias),
      };
    });
  }, [hasText, labels, sample.id, sample.tags, imageBias]);

  const audioTokens = useMemo<Token[]>(() => {
    if (!hasAudio) return [];
    return Array.from({ length: 2 }, (_, index) => ({
      id: `aud-${index}`,
      modality: "audio",
      label: `音频段 ${index + 1}`,
      short: `A${index + 1}`,
      vec: pseudoVector(`${sample.id}-audio-${index}`, imageBias.map((value) => value * 0.4)),
    }));
  }, [hasAudio, sample.id, imageBias]);

  const activeTokens = useMemo(() => [...imageTokens, ...textTokens, ...audioTokens], [imageTokens, textTokens, audioTokens]);

  const imageMean = useMemo(() => meanVector(imageTokens.map((token) => token.vec)), [imageTokens]);
  const textMean = useMemo(() => meanVector(textTokens.map((token) => token.vec)), [textTokens]);
  const audioMean = useMemo(() => meanVector(audioTokens.map((token) => token.vec)), [audioTokens]);

  // 图像权重由滑块控制，剩余权重在文本与音频之间分配。
  const imageWeight = !hasImage ? 0 : hasText || hasAudio ? weight : 1;
  const restWeight = Math.max(0, 1 - imageWeight);
  const textWeight = hasText ? restWeight * (hasAudio ? 0.65 : 1) : 0;
  const audioWeight = hasAudio ? restWeight * (hasText ? 0.35 : 1) : 0;

  const attention = useMemo(() => buildAttention(activeTokens, temperature), [activeTokens, temperature]);

  const fusedVector = useMemo(() => {
    const parts = [
      { key: "image", vec: imageMean, weight: imageWeight },
      { key: "text", vec: textMean, weight: textWeight },
      { key: "audio", vec: audioMean, weight: audioWeight },
    ].filter((part) => part.weight > 0.001);
    if (parts.length === 0) return new Array<number>(DIM).fill(0);

    let imagePart = imageMean;
    if (fusion === "attention" && imageTokens.length > 0) {
      const queries = [...textTokens, ...audioTokens];
      if (queries.length > 0) {
        const raw = imageTokens.map((token) =>
          queries.reduce((sum, query) => sum + Math.exp(dot(query.vec, token.vec) / Math.sqrt(DIM) / temperature), 0),
        );
        const total = raw.reduce((sum, value) => sum + value, 0) || 1;
        const aggregated = new Array<number>(DIM).fill(0);
        imageTokens.forEach((token, index) => {
          token.vec.forEach((value, dim) => { aggregated[dim] += value * (raw[index] / total); });
        });
        imagePart = unitVector(aggregated);
      }
    }

    const combined = new Array<number>(DIM).fill(0);
    parts.forEach((part) => {
      const vector = part.key === "image" && fusion === "attention" ? imagePart : part.vec;
      vector.forEach((value, index) => { combined[index] += value * part.weight; });
    });
    return unitVector(combined);
  }, [imageMean, textMean, audioMean, imageWeight, textWeight, audioWeight, fusion, imageTokens, textTokens, audioTokens, temperature]);

  const semanticVector = useMemo(
    () => pseudoVector(`${sample.id}-semantic`, unitVector([stats.r / 255, stats.g / 255, stats.b / 255, stats.contrast])),
    [sample.id, stats],
  );

  const candidateVector = useCallback(
    (label: string) => blendVectors(semanticVector, pseudoVector(`${sample.id}-candidate-${label}`), 0.78),
    [semanticVector, sample.id],
  );

  const candidates = useMemo(() => {
    if (task === "vqa") return sample.options;
    if (task === "grounding") return sample.regions.map((region) => region.label);
    return labels;
  }, [task, sample, labels]);

  const priorFor = useCallback(
    (label: string) => {
      if (task === "vqa") return label === sample.answer ? 1 : 0.6;
      if (task === "grounding") {
        const index = sample.regions.findIndex((region) => region.label === label);
        return Math.max(0.4, 1 - Math.max(0, index) * 0.12);
      }
      return sample.tags.includes(label) ? 1 : 0.72;
    },
    [task, sample],
  );

  const scoreLabel = useCallback(
    (label: string) => {
      const target = candidateVector(label);
      if (fusion === "late") {
        const parts = [
          { weight: imageWeight, vec: imageMean },
          { weight: textWeight, vec: textMean },
          { weight: audioWeight, vec: audioMean },
        ].filter((part) => part.weight > 0.001);
        const total = parts.reduce((sum, part) => sum + part.weight, 0) || 1;
        return parts.reduce((sum, part) => sum + part.weight * cosine(part.vec, target), 0) / total;
      }
      return cosine(fusedVector, target);
    },
    [candidateVector, fusion, imageWeight, imageMean, textWeight, textMean, audioWeight, audioMean, fusedVector],
  );

  const ranked = useMemo<RankRow[]>(() => {
    const raw = candidates.map((label) => ({ label, score: scoreLabel(label) * priorFor(label) }));
    const probabilities = softmax(raw.map((item) => item.score / Math.max(0.5, temperature)));
    return raw
      .map((item, index) => ({ ...item, probability: probabilities[index] }))
      .sort((a, b) => b.probability - a.probability);
  }, [candidates, scoreLabel, priorFor, temperature]);

  const topItem = ranked[0];

  const captionText = useMemo(() => {
    const top = ranked.slice(0, 3).map((item) => item.label);
    return `画面主要包含${top.join("、")}；${sample.caption}`;
  }, [ranked, sample.caption]);

  const groundingRows = useMemo(
    () =>
      sample.regions
        .map((region) => {
          const row = ranked.find((item) => item.label === region.label);
          return { region, probability: row?.probability ?? 0, score: row?.score ?? 0 };
        })
        .sort((a, b) => b.probability - a.probability),
    [ranked, sample.regions],
  );

  const waveform = useMemo(() => waveformBars(sample.id), [sample.id]);
  const currentStep = STEPS[stepIndex];
  const fusionInfo = FUSION_MODES.find((item) => item.id === fusion) ?? FUSION_MODES[0];
  const taskInfo = TASKS.find((item) => item.id === task) ?? TASKS[0];
  const activeArch = [1, 2, 3, 3, 4][stepIndex] ?? 0;

  const goToStep = useCallback((index: number) => {
    const next = Math.max(0, Math.min(STEPS.length - 1, index));
    setStepIndex(next);
    setDisplay(STEPS[next].display);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (stepIndex >= STEPS.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => {
      setStepIndex(stepIndex + 1);
      setDisplay(STEPS[stepIndex + 1].display);
    }, Math.round(2000 / speed));
    return () => window.clearTimeout(timer);
  }, [playing, stepIndex, speed]);

  const handlePlay = () => {
    if (playing) {
      setPlaying(false);
      return;
    }
    if (stepIndex >= STEPS.length - 1) goToStep(0);
    setPlaying(true);
  };

  const handleDisplay = (mode: DisplayMode) => {
    setPlaying(false);
    setDisplay(mode);
    setStepIndex(STEP_FOR_DISPLAY[mode]);
  };

  const handleSampleChange = (id: string) => {
    const next = SAMPLES.find((item) => item.id === id);
    if (!next) return;
    setPlaying(false);
    setSampleId(next.id);
    setLabelText(next.tags.join(", "));
    setStepIndex(0);
    setDisplay("vectors");
  };

  const toggleModality = (id: ModalityId) => {
    setPlaying(false);
    setModalities((previous) => {
      if (!previous.includes(id)) return [...previous, id];
      return previous.length <= 1 ? previous : previous.filter((item) => item !== id);
    });
  };

  return (
    <CaseFrame meta={meta}>
      <div className="space-y-4">
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-amber-200 bg-amber-50/80 px-4 py-3 dark:border-amber-900/50 dark:bg-amber-900/15">
          <span className="rounded-full bg-amber-100 px-2.5 py-1 text-xs font-bold text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">教学示意</span>
          <p className="text-xs leading-relaxed text-amber-800 dark:text-amber-200/80">
            教学示意，非真实大模型推理：模态向量由样本颜色统计与固定种子生成，注意力矩阵与 Top-K 由前端真实计算。
          </p>
        </div>

        <div className="grid gap-4 xl:grid-cols-[260px_minmax(0,1fr)_300px]">
          {/* 左栏：输入与参数 */}
          <aside className="space-y-4">
            <Panel eyebrow="01 · 输入" title="模态与样本">
              <img
                src={sample.url}
                alt={`${sample.label}示例`}
                className={`h-32 w-full rounded-xl border border-slate-200 object-cover dark:border-slate-700 ${hasImage ? "" : "opacity-40"}`}
              />
              <label className="mt-3 block text-xs font-semibold text-slate-600 dark:text-slate-300">
                示例图像
                <select
                  value={sampleId}
                  onChange={(event) => handleSampleChange(event.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                >
                  {SAMPLES.map((item) => (
                    <option key={item.id} value={item.id}>{item.id} / {item.label}</option>
                  ))}
                </select>
              </label>
              <div className="mt-3">
                <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">模态开关</span>
                <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800">
                  {(Object.keys(MODALITY_META) as ModalityId[]).map((id) => {
                    const active = modalities.includes(id);
                    return (
                      <button
                        key={id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => toggleModality(id)}
                        className={`rounded-md px-1.5 py-1.5 text-[11px] font-semibold transition-colors ${active ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400"}`}
                      >
                        {MODALITY_META[id].label}
                      </button>
                    );
                  })}
                </div>
                <p className="mt-1.5 text-[10px] text-slate-400">至少保留一种模态；音频以波形占位示意。</p>
              </div>
              <label className="mt-3 block text-xs font-semibold text-slate-600 dark:text-slate-300">
                文本标签（逗号分隔，最多 8 个）
                <textarea
                  rows={3}
                  value={labelText}
                  onChange={(event) => setLabelText(event.target.value)}
                  className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                />
              </label>
              <div className="mt-2 flex flex-wrap gap-1">
                {sample.tags.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setLabelText(sample.tags.join(", "))}
                    className={`rounded-md border px-1.5 py-0.5 text-[10px] transition-colors ${labels.includes(tag) ? "border-violet-300 bg-violet-50 text-violet-700 dark:border-violet-800 dark:bg-violet-900/25 dark:text-violet-300" : "border-slate-200 text-slate-500 dark:border-slate-700 dark:text-slate-400"}`}
                  >
                    {tag}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => setLabelText(sample.tags.join(", "))}
                  className="rounded-md border border-slate-200 px-1.5 py-0.5 text-[10px] text-slate-500 hover:text-brand-600 dark:border-slate-700 dark:text-slate-400"
                >
                  恢复预置
                </button>
              </div>
              <p className="mt-2 text-[10px] leading-relaxed text-slate-400">当前文本 token：{labels.length} 个（{labels.join(" / ")}）</p>
            </Panel>

            <Panel eyebrow="02 · 参数" title="融合与任务">
              <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">融合方式</span>
              <div className="mt-1.5 grid grid-cols-2 gap-1">
                {FUSION_MODES.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    aria-pressed={fusion === item.id}
                    onClick={() => { setPlaying(false); setFusion(item.id); }}
                    className={`rounded-lg border px-2 py-1.5 text-left text-[11px] font-semibold transition-colors ${fusion === item.id ? "border-brand-300 bg-brand-50 text-brand-700 dark:border-brand-700 dark:bg-brand-900/25 dark:text-brand-300" : "border-slate-200 text-slate-500 hover:border-brand-200 dark:border-slate-700 dark:text-slate-400"}`}
                  >
                    <span className="block">{item.label}</span>
                    <span className="block text-[9px] font-normal opacity-70">{item.short}</span>
                  </button>
                ))}
              </div>
              <label className="mt-3 block text-xs font-semibold text-slate-600 dark:text-slate-300">
                图像权重 w <em className="ml-1 font-mono not-italic text-brand-600 dark:text-brand-300">{imageWeight.toFixed(2)}</em>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={weight}
                  disabled={!hasImage || (!hasText && !hasAudio)}
                  onChange={(event) => setWeight(Number(event.target.value))}
                  className="mt-1.5 w-full accent-brand-600 disabled:opacity-40"
                />
                <small className="mt-1 block text-[10px] font-normal text-slate-400">
                  文本 / 音频共享剩余权重 1 − w；仅当图像与其它模态同时开启时生效。
                </small>
              </label>
              <label className="mt-3 block text-xs font-semibold text-slate-600 dark:text-slate-300">
                温度 T <em className="ml-1 font-mono not-italic text-violet-600 dark:text-violet-300">{temperature.toFixed(1)}</em>
                <input
                  type="range"
                  min={0.5}
                  max={2}
                  step={0.1}
                  value={temperature}
                  onChange={(event) => setTemperature(Number(event.target.value))}
                  className="mt-1.5 w-full accent-violet-500"
                />
                <small className="mt-1 block text-[10px] font-normal text-slate-400">T 越小，softmax 越尖锐；T 越大，分布越平滑。</small>
              </label>
              <label className="mt-3 block text-xs font-semibold text-slate-600 dark:text-slate-300">
                下游任务
                <select
                  value={task}
                  onChange={(event) => { setPlaying(false); setTask(event.target.value as TaskId); }}
                  className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                >
                  {TASKS.map((item) => (
                    <option key={item.id} value={item.id}>{item.label} · {item.metric}</option>
                  ))}
                </select>
              </label>
            </Panel>

            <Panel
              eyebrow="03 · 回放"
              title="步骤控制"
              extra={<span className="rounded-md bg-violet-50 px-2 py-1 font-mono text-[10px] text-violet-600 dark:bg-violet-900/30 dark:text-violet-300">{stepIndex + 1}/{STEPS.length}</span>}
            >
              <div className="grid grid-cols-4 gap-1">
                <button type="button" onClick={() => { setPlaying(false); goToStep(stepIndex - 1); }} disabled={stepIndex === 0} className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300">上一步</button>
                <button type="button" onClick={handlePlay} className="rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-semibold text-white hover:bg-brand-500">{playing ? "暂停" : "播放"}</button>
                <button type="button" onClick={() => { setPlaying(false); goToStep(stepIndex + 1); }} disabled={stepIndex === STEPS.length - 1} className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300">下一步</button>
                <button type="button" onClick={() => { setPlaying(false); goToStep(0); }} className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300">重置</button>
              </div>
              <label className="mt-3 flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                速度
                <select
                  value={speed}
                  onChange={(event) => setSpeed(Number(event.target.value))}
                  className="ml-auto rounded-md border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                >
                  <option value={0.5}>0.5×</option>
                  <option value={1}>1×</option>
                  <option value={1.5}>1.5×</option>
                  <option value={2}>2×</option>
                </select>
              </label>
              <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
                <strong className="text-slate-800 dark:text-slate-100">{currentStep.label}：</strong>{currentStep.note}
              </p>
            </Panel>
          </aside>

          {/* 中栏：架构、主舞台与流程 */}
          <main className="min-w-0 space-y-4">
            <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">架构</span>
                  <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">多模态统一网络</h4>
                </div>
                <small className="text-[10px] text-slate-400">编码器 → 对齐 → 融合 → 任务头</small>
              </div>
              <div className="mt-3 grid grid-cols-5 gap-1.5">
                {ARCH_NODES.map((node, index) => (
                  <article
                    key={node}
                    className={`rounded-lg border px-1.5 py-2 text-center transition-colors ${index === activeArch ? "border-brand-300 bg-brand-50 dark:border-brand-700 dark:bg-brand-900/25" : index < activeArch ? "border-violet-200 bg-violet-50/60 dark:border-violet-900/50 dark:bg-violet-900/15" : "border-slate-200 dark:border-slate-700"}`}
                  >
                    <span className="block font-mono text-[9px] text-slate-400">0{index + 1}</span>
                    <strong className={`mt-0.5 block text-[10px] ${index === activeArch ? "text-brand-700 dark:text-brand-300" : "text-slate-600 dark:text-slate-300"}`}>{node}</strong>
                  </article>
                ))}
              </div>
            </section>

            <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3 dark:border-slate-800">
                <div>
                  <span className="text-[11px] font-semibold text-brand-600 dark:text-brand-300">交互演示</span>
                  <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">{currentStep.label} · {fusionInfo.label}</h4>
                </div>
                <div className="flex flex-wrap gap-1.5 text-[10px]">
                  <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-500 dark:bg-slate-800 dark:text-slate-300">{modalities.map((id) => MODALITY_META[id].short).join("+")}</span>
                  <span className="rounded-md bg-violet-50 px-2 py-1 text-violet-600 dark:bg-violet-900/25 dark:text-violet-300">{fusionInfo.label}</span>
                  <span className="rounded-md bg-amber-50 px-2 py-1 text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">{taskInfo.label}</span>
                </div>
              </div>

              <div className="border-b border-slate-100 px-4 py-2 dark:border-slate-800">
                <div className="grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800" role="group" aria-label="多模态显示模式">
                  {(Object.keys(DISPLAY_LABEL) as DisplayMode[]).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      aria-pressed={display === mode}
                      onClick={() => handleDisplay(mode)}
                      className={`rounded-md px-2 py-1.5 text-[11px] font-semibold transition-colors ${display === mode ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400"}`}
                    >
                      {DISPLAY_LABEL[mode]}
                    </button>
                  ))}
                </div>
              </div>

              <div className="p-4">
                {display === "vectors" && (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center gap-2 text-[10px] text-slate-400">
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 dark:bg-slate-800">8 维示意向量</span>
                      <span>柱高表示分量绝对值，颜色区分模态；用于观察维度与归一化，不代表真实编码器输出。</span>
                    </div>
                    {(["image", "text", "audio"] as ModalityId[]).map((id) => {
                      const metaInfo = MODALITY_META[id];
                      const tokens = id === "image" ? imageTokens : id === "text" ? textTokens : audioTokens;
                      if (!modalities.includes(id)) {
                        return (
                          <div key={id} className="rounded-xl border border-dashed border-slate-200 px-3 py-2 text-[11px] text-slate-400 dark:border-slate-700">
                            {metaInfo.label}模态已关闭，不参与融合。
                          </div>
                        );
                      }
                      return (
                        <div key={id} className="rounded-xl border border-slate-200 p-3 dark:border-slate-700">
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200">
                              <i className="h-2 w-2 rounded-full" style={{ backgroundColor: metaInfo.color }} />
                              {metaInfo.label} · {tokens.length} tokens
                            </span>
                            <span className="font-mono text-[10px] text-slate-400">{metaInfo.desc}</span>
                          </div>
                          {id === "audio" && (
                            <div className="mt-2 flex h-8 items-center gap-[2px]" aria-label="音频波形占位">
                              {waveform.map((height, index) => (
                                <i
                                  key={index}
                                  className="flex-1 rounded-full"
                                  style={{ height: `${Math.round(height * 100)}%`, backgroundColor: metaInfo.color, opacity: 0.25 + height * 0.6 }}
                                />
                              ))}
                            </div>
                          )}
                          <div className="mt-2 grid gap-2 sm:grid-cols-2">
                            {tokens.map((token) => (
                              <div key={token.id} className="rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800/60">
                                <div className="flex items-center justify-between">
                                  <strong className="truncate text-[11px] text-slate-700 dark:text-slate-200">{token.label}</strong>
                                  <span className="ml-2 shrink-0 font-mono text-[9px] text-slate-400">{token.short}</span>
                                </div>
                                <div className="mt-1 flex h-8 items-end gap-[2px]">
                                  {token.vec.map((value, index) => (
                                    <i
                                      key={index}
                                      className="flex-1 rounded-sm"
                                      style={{ height: `${8 + Math.abs(value) * 30}px`, backgroundColor: metaInfo.color, opacity: 0.3 + Math.abs(value) * 0.7 }}
                                      title={value.toFixed(3)}
                                    />
                                  ))}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                {display === "matrix" && (
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">Token × Token 注意力权重</span>
                      <span className="font-mono text-[10px] text-slate-400">{activeTokens.length} × {activeTokens.length} · T={temperature.toFixed(1)}</span>
                    </div>
                    <div className="mt-3 overflow-x-auto pb-1">
                      <div
                        className="inline-grid gap-[2px]"
                        style={{ gridTemplateColumns: `76px repeat(${Math.max(1, activeTokens.length)}, 24px)` }}
                      >
                        <span />
                        {activeTokens.map((token) => (
                          <span key={`head-${token.id}`} className="text-center font-mono text-[8px] text-slate-400" title={token.label}>{token.short}</span>
                        ))}
                        {attention.map((row, rowIndex) => (
                          <Fragment key={activeTokens[rowIndex].id}>
                            <span className="flex items-center gap-1 truncate pr-1 font-mono text-[9px] text-slate-500 dark:text-slate-400" title={activeTokens[rowIndex].label}>
                              <i className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ backgroundColor: MODALITY_META[activeTokens[rowIndex].modality].color }} />
                              {activeTokens[rowIndex].short} {activeTokens[rowIndex].label.slice(0, 4)}
                            </span>
                            {row.map((value, colIndex) => (
                              <div
                                key={`${activeTokens[rowIndex].id}-${activeTokens[colIndex].id}`}
                                className="flex h-6 w-6 items-center justify-center rounded-[3px] font-mono text-[7px] text-slate-900/80 dark:text-white/80"
                                style={{ backgroundColor: heatColor(value) }}
                                title={`${activeTokens[rowIndex].label} → ${activeTokens[colIndex].label}：${value.toFixed(4)}`}
                              >
                                {value >= 0.15 ? value.toFixed(2).slice(1) : ""}
                              </div>
                            ))}
                          </Fragment>
                        ))}
                      </div>
                    </div>
                    <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
                      每一行是 softmax 归一化后的注意力分布（行和为 1）。温度 T 越低，权重越集中；跨模态区域（如图像行 → 文本列）越亮，表示该视觉 token 与文字标签越相关。
                    </p>
                    <div className="mt-3 rounded-xl border border-brand-100 bg-brand-50/50 px-3 py-2 dark:border-brand-900/50 dark:bg-brand-900/15">
                      <span className="text-[10px] font-semibold text-brand-700 dark:text-brand-300">联合表示 h（{fusionInfo.short}）</span>
                      <div className="mt-1.5 flex h-10 items-center gap-[3px]">
                        {fusedVector.map((value, index) => (
                          <i
                            key={index}
                            className="flex-1 rounded-sm bg-gradient-to-t from-brand-500 to-violet-400"
                            style={{ height: `${10 + Math.abs(value) * 74}%`, opacity: 0.35 + Math.abs(value) * 0.65 }}
                            title={value.toFixed(3)}
                          />
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {display === "output" && (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">{taskInfo.label} · {taskInfo.metric}</span>
                      <span className="font-mono text-[10px] text-slate-400">{fusionInfo.label} · T={temperature.toFixed(1)} · w={imageWeight.toFixed(2)}</span>
                    </div>
                    {task === "grounding" ? (
                      <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,0.9fr)]">
                        <div className="relative aspect-[4/3] overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                          <img src={sample.url} alt={`${sample.label}区域定位`} className="h-full w-full object-cover" />
                          {groundingRows.map((item, index) => {
                            const color = scoreColor(item.probability);
                            return (
                              <div
                                key={item.region.label}
                                className="absolute rounded border-2 text-[9px] font-bold text-slate-950"
                                style={{
                                  left: `${item.region.x}%`,
                                  top: `${item.region.y}%`,
                                  width: `${item.region.w}%`,
                                  height: `${item.region.h}%`,
                                  borderColor: color,
                                  backgroundColor: `${color}22`,
                                  opacity: index === 0 ? 1 : 0.55,
                                }}
                              >
                                <span className="absolute left-0 top-0 rounded-br px-1 py-0.5" style={{ backgroundColor: color }}>
                                  {item.region.label} {(item.probability * 100).toFixed(0)}%
                                </span>
                              </div>
                            );
                          })}
                        </div>
                        <RankingList rows={groundingRows.map((item) => ({ label: item.region.label, score: item.score, probability: item.probability }))} />
                      </div>
                    ) : (
                      <div className="grid gap-3 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)]">
                        <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                          <img src={sample.url} alt={`${sample.label}任务输入`} className="h-40 w-full object-cover" />
                          <div className="space-y-1 bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
                            <span className="block text-[10px] font-semibold text-slate-400">任务输入</span>
                            <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                              {task === "vqa" ? sample.question : task === "caption" ? captionText : `候选标签 ${candidates.length} 个`}
                            </p>
                          </div>
                        </div>
                        <div className="min-w-0">
                          <RankingList rows={ranked.slice(0, task === "vqa" ? 4 : 5)} />
                          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">{taskInfo.hint}</p>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-2 gap-px border-t border-slate-100 bg-slate-100 dark:border-slate-800 dark:bg-slate-800 md:grid-cols-5" aria-label="多模态融合步骤流程">
                {STEPS.map((step, index) => (
                  <button
                    key={step.id}
                    type="button"
                    onClick={() => { setPlaying(false); goToStep(index); }}
                    className={`bg-white p-2.5 text-left transition-colors dark:bg-slate-900 ${index === stepIndex ? "bg-brand-50 dark:bg-brand-900/20" : "hover:bg-slate-50 dark:hover:bg-slate-800/70"}`}
                  >
                    <span className={`font-mono text-[9px] ${index <= stepIndex ? "text-brand-500" : "text-slate-400"}`}>{String(index + 1).padStart(2, "0")}</span>
                    <strong className={`mt-0.5 block text-[10px] ${index === stepIndex ? "text-brand-700 dark:text-brand-300" : "text-slate-600 dark:text-slate-300"}`}>{step.label}</strong>
                    <small className="mt-0.5 block text-[8px] text-slate-400">{step.short}</small>
                  </button>
                ))}
              </div>
            </section>
          </main>

          {/* 右栏：当前步骤、融合说明与任务输出 */}
          <aside className="space-y-4">
            <section className="rounded-2xl border border-brand-100 bg-gradient-to-br from-brand-50/80 to-violet-50/50 p-4 dark:border-brand-900/50 dark:from-brand-900/15 dark:to-slate-900">
              <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">当前步骤</span>
              <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">{currentStep.label}</h4>
              <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{currentStep.summary}</p>
              <div className="mt-3 space-y-1.5 text-[10px]">
                <div className="flex justify-between gap-2"><span className="text-slate-400">核心计算</span><strong className="text-right font-mono text-brand-700 dark:text-brand-300">{currentStep.compute}</strong></div>
                <div className="flex justify-between gap-2"><span className="text-slate-400">输出结构</span><strong className="text-right text-slate-600 dark:text-slate-300">{currentStep.output}</strong></div>
                <div className="flex justify-between gap-2"><span className="text-slate-400">当前模态</span><strong className="text-right text-slate-600 dark:text-slate-300">{modalities.map((id) => MODALITY_META[id].label).join(" / ")}</strong></div>
              </div>
            </section>

            <Panel
              eyebrow="融合方式"
              title={fusionInfo.label}
              extra={<span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-[10px] text-slate-500 dark:bg-slate-800 dark:text-slate-300">{fusionInfo.short}</span>}
            >
              <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-300">{fusionInfo.principle}</p>
              <code className="mt-2 block rounded-lg bg-slate-50 px-2.5 py-2 font-mono text-[10px] leading-relaxed text-brand-700 dark:bg-slate-950/60 dark:text-brand-300">{fusionInfo.formula}</code>
              <div className="mt-2 space-y-2 text-[10px] leading-relaxed">
                <div className="rounded-lg bg-emerald-50/70 px-2.5 py-1.5 dark:bg-emerald-900/15">
                  <span className="font-semibold text-emerald-700 dark:text-emerald-300">适用场景</span>
                  <p className="mt-0.5 text-slate-600 dark:text-slate-300">{fusionInfo.scenario}</p>
                </div>
                <div className="rounded-lg bg-rose-50/70 px-2.5 py-1.5 dark:bg-rose-900/15">
                  <span className="font-semibold text-rose-600 dark:text-rose-300">取舍</span>
                  <p className="mt-0.5 text-slate-600 dark:text-slate-300">{fusionInfo.tradeoff}</p>
                </div>
              </div>
              <p className="mt-2 text-[10px] leading-relaxed text-slate-400">
                四种方式并非优劣排序：早期融合交互最充分，晚期融合最易拆分部署，注意力融合对齐最细，跨模态对齐最适合检索。
              </p>
            </Panel>

            <Panel
              eyebrow="任务输出"
              title={taskInfo.label}
              extra={<span className="rounded-md bg-brand-50 px-2 py-1 font-mono text-[10px] text-brand-600 dark:bg-brand-900/25 dark:text-brand-300">{taskInfo.metric}</span>}
            >
              {task === "vqa" && (
                <p className="mb-2 rounded-lg bg-violet-50/70 px-2.5 py-1.5 text-[11px] font-semibold text-violet-700 dark:bg-violet-900/15 dark:text-violet-300">
                  Q：{sample.question}
                </p>
              )}
              {task === "caption" ? (
                <p className="rounded-lg bg-slate-50 px-2.5 py-2 text-xs leading-relaxed text-slate-700 dark:bg-slate-800/60 dark:text-slate-200">{captionText}</p>
              ) : (
                <RankingList rows={ranked.slice(0, 5)} compact />
              )}
              <p className="mt-2 text-[10px] leading-relaxed text-slate-400">
                Top-1：{topItem ? `${topItem.label}（${(topItem.probability * 100).toFixed(1)}%）` : "-"}；结果随融合方式、权重与温度实时变化。
              </p>
              {task === "vqa" && (
                <p className="mt-1.5 text-[10px] text-slate-400">候选答案共 {sample.options.length} 个，softmax 由前端在候选分数上计算。</p>
              )}
            </Panel>

            <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">与 CLIP / VLM 的关系</h4>
              <ul className="mt-2 list-disc space-y-1.5 pl-4 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                <li>CLIP 对齐实验室回答“图文如何映射到同一空间”，对应这里的跨模态对齐方式。</li>
                <li>VLM 实验室回答“图像 token 与问题 token 如何进入解码器”，对应注意力融合后的生成头。</li>
                <li>本案例补上中间一环：不同模态的 token 如何按策略融合成统一联合表示。</li>
              </ul>
            </section>
          </aside>
        </div>
      </div>
    </CaseFrame>
  );
}

function RankingList({ rows, compact = false }: { rows: RankRow[]; compact?: boolean }) {
  return (
    <ol className="space-y-1.5">
      {rows.map((row, index) => {
        const color = scoreColor(row.probability);
        return (
          <li
            key={`${row.label}-${index}`}
            className={`rounded-lg border px-2.5 py-1.5 ${index === 0 ? "border-brand-200 bg-brand-50/70 dark:border-brand-800 dark:bg-brand-900/15" : "border-slate-200 dark:border-slate-700"}`}
          >
            <div className="flex items-center gap-2">
              <span className="font-mono text-[9px] text-slate-400">Top-{index + 1}</span>
              <strong className={`truncate text-[11px] ${index === 0 ? "text-brand-700 dark:text-brand-300" : "text-slate-700 dark:text-slate-200"}`}>{row.label}</strong>
              <span className="ml-auto shrink-0 font-mono text-[10px] font-bold" style={{ color }}>{(row.probability * 100).toFixed(1)}%</span>
            </div>
            <div className="mt-1 flex items-center gap-2">
              <i className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                <b className="block h-full rounded-full" style={{ width: `${Math.max(2, row.probability * 100)}%`, backgroundColor: color }} />
              </i>
              {!compact && <span className="font-mono text-[9px] text-slate-400">sim {row.score.toFixed(3)}</span>}
            </div>
          </li>
        );
      })}
    </ol>
  );
}

