/**
 * MoveNet 姿态推理与动作分类（浏览器端）。
 *
 * - MoveNet 权重来自参考站单机资源，放在 public/models/movenet/ 下，本地加载；
 * - 推理默认在 Web Worker 中执行（poseWorker.ts），通过 ImageBitmap 传帧，避免
 *   阻塞主线程；Worker 不可用或超时会自动回退到主线程推理；
 * - 动作识别是教学级实现：把单帧姿态按动作模板展开成 8 帧序列，计算 14 维时序特征，
 *   再走一遍本地线性 softmax 分类器，用于展示“关键点 → 特征 → 动作”的链路。
 */

import type { Pose } from "@tensorflow-models/pose-detection";

interface MoveNetDetector {
  estimatePoses: (image: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement, config?: object) => Promise<Pose[]>;
}

export type PoseMode = "single" | "multi";

export interface PoseKeypoint {
  x: number;
  y: number;
  score: number;
  name: string;
}

export interface DetectedPose {
  keypoints: PoseKeypoint[];
  score?: number;
}

export interface PosePreset {
  id: string;
  label: string;
  description?: string;
  image: string;
  imageWidth: number;
  imageHeight: number;
  bbox?: number[];
  keypoints: { id: number; name: string; x: number; y: number; score: number }[];
}

export const KEYPOINT_NAMES = [
  "nose", "left_eye", "right_eye", "left_ear", "right_ear",
  "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
  "left_wrist", "right_wrist", "left_hip", "right_hip",
  "left_knee", "right_knee", "left_ankle", "right_ankle",
];

export const KEYPOINT_LABELS: Record<string, string> = {
  nose: "鼻子", left_eye: "左眼", right_eye: "右眼", left_ear: "左耳", right_ear: "右耳",
  left_shoulder: "左肩", right_shoulder: "右肩", left_elbow: "左肘", right_elbow: "右肘",
  left_wrist: "左腕", right_wrist: "右腕", left_hip: "左髋", right_hip: "右髋",
  left_knee: "左膝", right_knee: "右膝", left_ankle: "左踝", right_ankle: "右踝",
};

/** COCO 骨架连线（索引）。 */
export const SKELETON: [number, number][] = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

export const ACTION_LABELS: Record<string, string> = {
  waving: "挥手", jumping: "跳跃", running: "跑步",
  standing: "站立", walking: "行走", clapping: "鼓掌",
};

const MODEL_FILES: Record<PoseMode, string> = {
  single: "models/movenet/singlepose-thunder/model.json",
  multi: "models/movenet/multipose-lightning/model.json",
};

function assetPath(relative: string): string {
  const base = import.meta.env.BASE_URL || "/";
  return `${base.replace(/\/$/, "")}/${relative.replace(/^\//, "")}`;
}

const detectors: Partial<Record<PoseMode, Promise<MoveNetDetector>>> = {};

export async function loadDetector(mode: PoseMode): Promise<MoveNetDetector> {
  if (!detectors[mode]) {
    detectors[mode] = (async () => {
      const tf = await import("@tensorflow/tfjs");
      if (tf.getBackend() !== "webgl") {
        try {
          await tf.setBackend("webgl");
        } catch {
          await tf.setBackend("cpu");
        }
      }
      await tf.ready();
      const poseDetection = await import("@tensorflow-models/pose-detection");
      const common = {
        modelUrl: assetPath(MODEL_FILES[mode]),
        enableSmoothing: false,
      };
      return poseDetection.createDetector(
        poseDetection.SupportedModels.MoveNet,
        mode === "multi"
          ? {
              ...common,
              modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING,
              multiPoseMaxDimension: 256,
              enableTracking: false,
            }
          : {
              ...common,
              modelType: poseDetection.movenet.modelType.SINGLEPOSE_THUNDER,
            },
      );
    })();
    detectors[mode]?.catch(() => {
      delete detectors[mode];
    });
  }
  return detectors[mode] as Promise<MoveNetDetector>;
}

function normalizePose(pose: Pose): DetectedPose {
  const keypoints = pose.keypoints.map((point, index) => ({
    x: point.x,
    y: point.y,
    score: point.score ?? 0,
    name: point.name ?? KEYPOINT_NAMES[index] ?? `kp_${index}`,
  }));
  return { keypoints, score: pose.score };
}

export async function estimatePoses(
  mode: PoseMode,
  image: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  maxPoses = 6,
): Promise<DetectedPose[]> {
  if (canUseWorker()) {
    try {
      const poses = await estimateInWorker(mode, image, maxPoses);
      lastPoseRuntime = "worker";
      return poses;
    } catch {
      // Worker 兼容性或模型加载失败时退回主线程，保证课堂现场可用
      poseWorkerBroken = true;
    }
  }
  const detector = await loadDetector(mode);
  const poses = await detector.estimatePoses(image, {
    maxPoses: mode === "multi" ? Math.min(maxPoses, 6) : 1,
    flipHorizontal: false,
  });
  lastPoseRuntime = "main";
  return poses.map(normalizePose);
}

let lastPoseRuntime: "worker" | "main" = "main";

/** 最近一次推理实际执行的线程，用于在页面上如实标注 Worker / 主线程回退。 */
export function getPoseRuntime(): "worker" | "main" {
  return lastPoseRuntime;
}

interface WorkerResponse {
  id: number;
  poses?: Pose[];
  error?: string;
}

let poseWorker: Worker | null = null;
let poseWorkerBroken = false;
let workerRequestId = 0;
const workerPending = new Map<
  number,
  { resolve: (poses: Pose[]) => void; reject: (error: Error) => void; timer: number }
>();

function canUseWorker(): boolean {
  return (
    !poseWorkerBroken
    && typeof Worker !== "undefined"
    && typeof createImageBitmap === "function"
    && typeof OffscreenCanvas !== "undefined"
  );
}

function failPending(message: string): void {
  workerPending.forEach((pending) => {
    window.clearTimeout(pending.timer);
    pending.reject(new Error(message));
  });
  workerPending.clear();
}

function getPoseWorker(): Worker | null {
  if (!canUseWorker()) return null;
  if (poseWorker) return poseWorker;
  try {
    const worker = new Worker(new URL("./poseWorker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const { id, poses, error } = event.data;
      const pending = workerPending.get(id);
      if (!pending) return;
      workerPending.delete(id);
      window.clearTimeout(pending.timer);
      if (error) pending.reject(new Error(error));
      else pending.resolve(poses ?? []);
    };
    worker.onerror = () => {
      poseWorkerBroken = true;
      poseWorker = null;
      failPending("姿态 Worker 不可用");
    };
    poseWorker = worker;
    return worker;
  } catch {
    poseWorkerBroken = true;
    return null;
  }
}

async function estimateInWorker(
  mode: PoseMode,
  source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
  maxPoses: number,
): Promise<DetectedPose[]> {
  const worker = getPoseWorker();
  if (!worker) throw new Error("姿态 Worker 不可用");
  const bitmap = await createImageBitmap(source);
  const id = ++workerRequestId;
  const poses = await new Promise<Pose[]>((resolve, reject) => {
    const timer = window.setTimeout(() => {
      workerPending.delete(id);
      reject(new Error("姿态 Worker 超时"));
    }, 12000);
    workerPending.set(id, { resolve, reject, timer });
    worker.postMessage({ id, mode, bitmap, maxPoses }, [bitmap]);
  });
  return poses.map(normalizePose);
}

const warmups: Partial<Record<PoseMode, Promise<void>>> = {};

/** 预加载并空跑一次，提前完成权重下载与首帧着色器编译（Worker 内执行）。 */
export function warmupPose(mode: PoseMode): Promise<void> {
  if (!warmups[mode]) {
    warmups[mode] = (async () => {
      const canvas = document.createElement("canvas");
      canvas.width = 192;
      canvas.height = 192;
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#202020";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }
      await estimatePoses(mode, canvas, mode === "multi" ? 6 : 1);
    })();
    warmups[mode]?.catch(() => {
      delete warmups[mode];
    });
  }
  return warmups[mode] as Promise<void>;
}

export async function loadPosePresets(): Promise<PosePreset[]> {
  const response = await fetch(assetPath("models/pose/pose_presets.json"));
  if (!response.ok) throw new Error(`预设姿态加载失败：${response.status}`);
  const payload = (await response.json()) as { samples?: PosePreset[] };
  return (payload.samples ?? []).filter((sample) => sample.keypoints?.length === 17);
}

export function presetImageUrl(preset: PosePreset): string {
  if (preset.image.startsWith("http")) return preset.image;
  return assetPath(preset.image);
}

export function presetToPose(preset: PosePreset): DetectedPose {
  return {
    keypoints: preset.keypoints.map((point, index) => ({
      x: point.x,
      y: point.y,
      score: point.score,
      name: point.name || KEYPOINT_NAMES[index],
    })),
  };
}

export interface ActionSample {
  id: string;
  label: string;
  className: string;
  description?: string;
  motion: { type: string; bodyShift: number; armAmplitude: number; legAmplitude: number; sceneHue: number };
  probabilities: { label: string; score: number }[];
}

export async function loadActionSamples(): Promise<ActionSample[]> {
  const response = await fetch(assetPath("models/pose/action_samples.json"));
  if (!response.ok) return [];
  const payload = (await response.json()) as { samples?: ActionSample[] };
  return payload.samples ?? [];
}

interface ActionClassifierFile {
  classes: string[];
  featureNames: string[];
  normalization: { mean: number[]; scale: number[] };
  linearSoftmax: { weights: number[][]; bias: number[] };
}

export interface ActionPrediction {
  label: string;
  className: string;
  score: number;
  features: { name: string; value: number }[];
}

let classifierPromise: Promise<ActionClassifierFile> | null = null;

async function loadActionClassifier(): Promise<ActionClassifierFile> {
  if (!classifierPromise) {
    classifierPromise = fetch(assetPath("models/pose/pose_sequence_classifier.json"))
      .then((response) => {
        if (!response.ok) throw new Error(`动作分类器加载失败：${response.status}`);
        return response.json() as Promise<ActionClassifierFile>;
      })
      .catch((error) => {
        classifierPromise = null;
        throw error;
      });
  }
  return classifierPromise;
}

function softmax(values: number[]): number[] {
  const maximum = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - maximum));
  const total = exps.reduce((sum, value) => sum + value, 0) || 1;
  return exps.map((value) => value / total);
}

function range(values: number[]): number {
  if (!values.length) return 0;
  return Math.max(...values) - Math.min(...values);
}

/** 把关键点归一化到人体框内，y 轴向下。 */
function normalizeToBox(pose: DetectedPose): { points: PoseKeypoint[]; center: { x: number; y: number } } {
  const xs = pose.keypoints.map((point) => point.x);
  const ys = pose.keypoints.map((point) => point.y);
  const x0 = Math.min(...xs);
  const y0 = Math.min(...ys);
  const width = Math.max(1, Math.max(...xs) - x0);
  const height = Math.max(1, Math.max(...ys) - y0);
  const points = pose.keypoints.map((point) => ({
    ...point,
    x: (point.x - x0) / width,
    y: (point.y - y0) / height,
  }));
  return { points, center: { x: 0.5, y: 0.5 } };
}

const T = 8;

/** 按动作模板把单帧姿态展开成 8 帧序列，返回 14 维时序特征。 */
function sequenceFeatures(pose: DetectedPose, motion: ActionSample["motion"], featureNames: string[]): number[] {
  const { points } = normalizeToBox(pose);
  const frames = Array.from({ length: T }, (_, index) => {
    const phase = (index / T) * Math.PI * 2;
    const swing = Math.sin(phase);
    const lift = Math.max(0, Math.sin(phase * 2));
    const pointsFrame = points.map((point) => ({ ...point }));

    const offset = (index_: number, dx: number, dy: number) => {
      pointsFrame[index_].x += dx;
      pointsFrame[index_].y += dy;
    };
    // 躯干上下起伏
    pointsFrame.forEach((point) => {
      point.y += motion.bodyShift * Math.sin(phase * 2);
    });
    // 手腕摆动
    offset(9, motion.armAmplitude * 0.8 * (motion.type === "clapping" ? -lift : swing), motion.armAmplitude * swing);
    offset(10, motion.armAmplitude * 0.8 * (motion.type === "clapping" ? lift : -swing), -motion.armAmplitude * swing);
    // 脚踝随动作上下
    offset(15, 0, motion.legAmplitude * lift);
    offset(16, 0, -motion.legAmplitude * lift);
    return pointsFrame;
  });

  const values: Record<string, number> = {};
  const hipX: number[] = [];
  const hipY: number[] = [];
  const headY: number[] = [];
  const rightWristX: number[] = [];
  const rightWristY: number[] = [];
  const leftWristX: number[] = [];
  const leftWristY: number[] = [];
  const wristDistances: number[] = [];
  const wristSpeeds: number[] = [];
  const ankleSpeeds: number[] = [];
  const ankleSpreads: number[] = [];
  const centerSpeeds: number[] = [];
  let handsAbove = 0;

  frames.forEach((frame, index) => {
    const hips = [frame[11], frame[12]];
    const head = frame[0];
    const leftWrist = frame[9];
    const rightWrist = frame[10];
    const leftAnkle = frame[15];
    const rightAnkle = frame[16];
    const center = {
      x: hips.reduce((sum, point) => sum + point.x, 0) / 2,
      y: hips.reduce((sum, point) => sum + point.y, 0) / 2,
    };

    hipX.push(center.x);
    hipY.push(center.y);
    headY.push(head.y);
    rightWristX.push(rightWrist.x);
    rightWristY.push(rightWrist.y);
    leftWristX.push(leftWrist.x);
    leftWristY.push(leftWrist.y);
    wristDistances.push(Math.hypot(leftWrist.x - rightWrist.x, leftWrist.y - rightWrist.y));
    ankleSpreads.push(rightAnkle.x - leftAnkle.x);
    if (leftWrist.y < head.y && rightWrist.y < head.y) handsAbove += 1;

    if (index > 0) {
      const previous = frames[index - 1];
      wristSpeeds.push(
        Math.hypot(leftWrist.x - previous[9].x, leftWrist.y - previous[9].y)
        + Math.hypot(rightWrist.x - previous[10].x, rightWrist.y - previous[10].y),
      );
      ankleSpeeds.push(
        Math.hypot(leftAnkle.x - previous[15].x, leftAnkle.y - previous[15].y)
        + Math.hypot(rightAnkle.x - previous[16].x, rightAnkle.y - previous[16].y),
      );
      const previousCenter = {
        x: (previous[11].x + previous[12].x) / 2,
        y: (previous[11].y + previous[12].y) / 2,
      };
      centerSpeeds.push(Math.hypot(center.x - previousCenter.x, center.y - previousCenter.y));
    }
  });

  values.hip_x_range = range(hipX);
  values.hip_y_range = range(hipY);
  values.head_y_range = range(headY);
  values.right_wrist_x_range = range(rightWristX);
  values.right_wrist_y_range = range(rightWristY);
  values.left_wrist_x_range = range(leftWristX);
  values.left_wrist_y_range = range(leftWristY);
  values.wrist_distance_min = Math.min(...wristDistances);
  values.wrist_distance_mean = wristDistances.reduce((sum, value) => sum + value, 0) / wristDistances.length;
  values.wrist_speed_mean = wristSpeeds.length ? wristSpeeds.reduce((sum, value) => sum + value, 0) / wristSpeeds.length : 0;
  values.ankle_speed_mean = ankleSpeeds.length ? ankleSpeeds.reduce((sum, value) => sum + value, 0) / ankleSpeeds.length : 0;
  values.ankle_spread_range = range(ankleSpreads);
  values.center_speed_mean = centerSpeeds.length ? centerSpeeds.reduce((sum, value) => sum + value, 0) / centerSpeeds.length : 0;
  values.hands_above_head_ratio = handsAbove / frames.length;

  return featureNames.map((name) => (name in values ? values[name] : 0));
}

/** 真实前向：14 维特征 → 线性层 → softmax。 */
export async function classifyAction(pose: DetectedPose, motion: ActionSample["motion"]): Promise<ActionPrediction[]> {
  const classifier = await loadActionClassifier();
  const raw = sequenceFeatures(pose, motion, classifier.featureNames);
  const normalized = raw.map(
    (value, index) => (value - classifier.normalization.mean[index]) / (classifier.normalization.scale[index] || 1),
  );
  const logits = classifier.linearSoftmax.weights.map((row, classIndex) =>
    row.reduce((sum, weight, index) => sum + weight * normalized[index], classifier.linearSoftmax.bias[classIndex]),
  );
  const probabilities = softmax(logits);
  const features = classifier.featureNames.map((name, index) => ({
    name,
    value: Number(raw[index].toFixed(4)),
  }));
  return classifier.classes
    .map((className, index) => ({
      label: ACTION_LABELS[className] ?? className,
      className,
      score: Number(probabilities[index].toFixed(3)),
      features,
    }))
    .sort((a, b) => b.score - a.score);
}
