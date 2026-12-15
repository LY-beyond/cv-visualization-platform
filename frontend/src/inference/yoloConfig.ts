/**
 * YOLO11n COCO 检测实验室的共享配置与类型。
 * 模型来自参考站 yolo_detection.onnx（YOLO11n，AGPL-3.0，仅课程演示）。
 */

export const YOLO = {
  input: 640,
  numClasses: 80,
  outputShape: [1, 84, 8400] as const,
  confFloor: 0.05,
  maxCandidates: 400,
};

export const assetsRoot = `${import.meta.env.BASE_URL}models/yolo`;

export const COCO_CLASSES: string[] = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
  "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
  "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
  "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
  "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
  "toothbrush",
];

const PALETTE = [
  "#ef4444", "#2563eb", "#a855f7", "#f97316", "#06b6d4", "#eab308", "#14b8a6",
  "#22c55e", "#f59e0b", "#0ea5e9", "#8b5cf6", "#ec4899", "#84cc16", "#f43f5e",
];

export function colorForClass(classId: number): string {
  return PALETTE[classId % PALETTE.length];
}

export const SAMPLE_COLORS: Record<string, string> = {
  person: "#EF4444",
  car: "#2563EB",
  bus: "#A855F7",
  truck: "#F97316",
  motorcycle: "#06B6D4",
  "traffic light": "#EAB308",
  bicycle: "#14B8A6",
  chair: "#22C55E",
  desk: "#F59E0B",
  screen: "#0EA5E9",
  bag: "#8B5CF6",
  tv: "#0EA5E9",
  laptop: "#06B6D4",
  backpack: "#8B5CF6",
  bottle: "#F43F5E",
};

export const CLASS_CN: Record<string, string> = {
  person: "人", bicycle: "自行车", car: "汽车", motorcycle: "摩托车", airplane: "飞机",
  bus: "公交车", train: "火车", truck: "卡车", boat: "船", "traffic light": "红绿灯",
  "stop sign": "停止标志", bench: "长椅", bird: "鸟", cat: "猫", dog: "狗",
  backpack: "背包", umbrella: "雨伞", handbag: "手提包", suitcase: "行李箱",
  bottle: "瓶子", cup: "杯子", bowl: "碗", banana: "香蕉", apple: "苹果",
  chair: "椅子", couch: "沙发", "potted plant": "盆栽", bed: "床",
  "dining table": "餐桌", tv: "电视", laptop: "笔记本", mouse: "鼠标",
  keyboard: "键盘", "cell phone": "手机", book: "书", clock: "时钟", vase: "花瓶",
};

export function classCn(label: string): string {
  return CLASS_CN[label] ? `${CLASS_CN[label]} ${label}` : label;
}

export interface SampleBox {
  id: number;
  label: string;
  score: number;
  bbox: [number, number, number, number];
}

export interface YoloSample {
  id: string;
  name: string;
  image: string;
  width: number;
  height: number;
  confidence_threshold: number;
  nms_iou_threshold: number;
  boxes: SampleBox[];
}

export interface YoloBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  classId: number;
  label: string;
  color?: string;
}

export interface LetterboxInfo {
  size: number;
  scale: number;
  padX: number;
  padY: number;
}

export interface DecodeRow {
  cx: number;
  cy: number;
  w: number;
  h: number;
  score: number;
  classId: number;
}

export interface YoloResult {
  width: number;
  height: number;
  letterbox: LetterboxInfo;
  boxes: YoloBox[];
  candidates: YoloBox[];
  rawCount: number;
  aboveFloor: number;
  distribution: { classId: number; label: string; count: number }[];
  confidenceBuckets: number[];
  decodeRows: DecodeRow[];
  timings: { preprocess: number; inference: number; decode: number };
  loadMs: number;
}

export interface ModelLoadInfo {
  backend: "wasm";
  loadMs: number;
  file: string;
}

export interface RcnnProposal {
  id: string;
  class: string;
  score: number;
  bbox: [number, number, number, number];
  target: string | null;
  refined: [number, number, number, number];
  offset: { dx: number; dy: number; dw: number; dh: number };
}

export interface RcnnDemo {
  image: { sampleId: string; width: number; height: number };
  classes: Record<string, string>;
  groundTruth: { id: string; class: string; bbox: [number, number, number, number]; color: string }[];
  proposals: RcnnProposal[];
  rcnnSteps: { id: string; title: string; detail: string }[];
  roiPooling: {
    featureStride: number;
    roi: { id: string; bbox: [number, number, number, number]; featureBox: number[] };
    pooledSize: [number, number];
    bins: { id: string; range: string; max: number }[];
  };
  anchors: {
    id: string;
    bbox: [number, number, number, number];
    gt: string | null;
    iou: number;
    objectness: number;
    label: string;
    offset: { dx: number; dy: number; dw: number; dh: number };
  }[];
}

export async function loadYoloSamples(): Promise<YoloSample[]> {
  const response = await fetch(`${assetsRoot}/samples.json`);
  if (!response.ok) throw new Error("检测示例清单加载失败");
  // 清单 JSON 用 class 字段表示类别，这里统一归一化成 label，避免下游取到 undefined。
  const payload = (await response.json()) as {
    samples: (Omit<YoloSample, "image" | "boxes"> & {
      boxes: { id: number; class?: string; label?: string; score: number; bbox: [number, number, number, number] }[];
    })[];
  };
  return payload.samples.map((sample) => ({
    ...sample,
    image: `${assetsRoot}/${sample.id}.jpg`,
    boxes: sample.boxes.map((box) => ({
      id: box.id,
      label: box.label ?? box.class ?? "object",
      score: box.score,
      bbox: box.bbox,
    })),
  }));
}

export async function loadRcnnDemo(): Promise<RcnnDemo> {
  const response = await fetch(`${assetsRoot}/rcnn_demo.json`);
  if (!response.ok) throw new Error("R-CNN 演示数据加载失败");
  return (await response.json()) as RcnnDemo;
}

export function iouOf(a: YoloBox, b: YoloBox): number {
  const interW = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const interH = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const intersection = interW * interH;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection;
  return union > 0 ? intersection / union : 0;
}

export interface NmsBox extends YoloBox {
  suppressedBy: string | null;
  bestIou: number;
}

export interface NmsTrace {
  kept: NmsBox[];
  suppressed: NmsBox[];
}

/** 与检测头一致的按类别 NMS，同时记录每个被抑制框与保留框的 IoU，供动画与表格使用。 */
export function runNms(candidates: YoloBox[], iouThreshold: number): NmsTrace {
  const kept: NmsBox[] = [];
  const suppressed: NmsBox[] = [];
  const groups = new Map<number, YoloBox[]>();
  candidates.forEach((box) => {
    const group = groups.get(box.classId) ?? [];
    group.push(box);
    groups.set(box.classId, group);
  });
  groups.forEach((group) => {
    const sorted = [...group].sort((a, b) => b.score - a.score);
    const selected: YoloBox[] = [];
    sorted.forEach((box) => {
      let overlap = 0;
      let blocker: YoloBox | null = null;
      for (const other of selected) {
        const value = iouOf(other, box);
        if (value > overlap) {
          overlap = value;
          blocker = other;
        }
      }
      if (blocker !== null && overlap > iouThreshold) {
        suppressed.push({ ...box, suppressedBy: `${blocker.score.toFixed(2)}`, bestIou: overlap });
      } else {
        selected.push(box);
        kept.push({ ...box, suppressedBy: null, bestIou: overlap });
      }
    });
  });
  kept.sort((a, b) => b.score - a.score);
  suppressed.sort((a, b) => b.score - a.score);
  return { kept, suppressed };
}
