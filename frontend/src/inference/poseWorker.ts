/**
 * MoveNet 推理 Worker：把模型加载与前向都放在独立线程，主线程只负责传帧。
 *
 * 通过 OffscreenCanvas 绘制 ImageBitmap 后送入 detector；若浏览器 Worker 不支持
 * WebGL，会自动退到 CPU 后端，主线程侧失败时再回退到主线程推理。
 */

import * as tf from "@tensorflow/tfjs";
import * as poseDetection from "@tensorflow-models/pose-detection";

type PoseMode = "single" | "multi";

interface DetectRequest {
  id: number;
  mode: PoseMode;
  bitmap: ImageBitmap;
  maxPoses: number;
}

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<DetectRequest>) => void) | null;
  postMessage: (message: unknown) => void;
};

const MODEL_FILES: Record<PoseMode, string> = {
  single: "models/movenet/singlepose-thunder/model.json",
  multi: "models/movenet/multipose-lightning/model.json",
};

function assetPath(relative: string): string {
  const base = import.meta.env.BASE_URL || "/";
  return `${base.replace(/\/$/, "")}/${relative.replace(/^\//, "")}`;
}

const detectors: Partial<Record<PoseMode, Promise<poseDetection.PoseDetector>>> = {};

function detectorFor(mode: PoseMode): Promise<poseDetection.PoseDetector> {
  if (!detectors[mode]) {
    detectors[mode] = (async () => {
      if (tf.getBackend() !== "webgl") {
        await tf.setBackend("webgl");
      }
      await tf.ready();
      if (tf.getBackend() !== "webgl") {
        // Worker 内没有 WebGL 时 CPU 后端会慢到 10 秒级，直接让主线程接管
        throw new Error("Worker 环境不支持 WebGL");
      }
      const common = { modelUrl: assetPath(MODEL_FILES[mode]), enableSmoothing: false };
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
  return detectors[mode] as Promise<poseDetection.PoseDetector>;
}

scope.onmessage = async (event) => {
  const { id, mode, bitmap, maxPoses } = event.data;
  try {
    const detector = await detectorFor(mode);
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext("2d");
    context?.drawImage(bitmap, 0, 0);
    const poses = await detector.estimatePoses(canvas as unknown as HTMLCanvasElement, {
      maxPoses: mode === "multi" ? Math.min(maxPoses, 6) : 1,
      flipHorizontal: false,
    });
    scope.postMessage({ id, poses });
  } catch (error) {
    scope.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  } finally {
    bitmap.close();
  }
};
