/**
 * Lucas-Kanade 光流实验室：离线合成、真实双图与视频相邻帧。
 * 正向/反向固定网格 LK，全部媒体仅在浏览器本地处理。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import { useLabRuntime } from "../../experiments/LabRuntime";
import { createRunId } from "../../experiments/types";
import { useCamera } from "../../hooks/useCamera";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { getImageData, imageToGrayscale, loadImageFile } from "./shared/imageUtil";
import { LabPanel, ProbeCard, Segmented, SliderRow, Stat } from "./shared/labUi";
import { HEAT_ORANGE, heatColor } from "./shared/vizPalette";
import {
  bidirectionalLK,
  makeGrid,
  makePattern,
  syntheticGroundTruth,
  type FlowStatus,
  type FlowVec,
} from "./flow/flowAlgorithms";
import {
  buildEntityTimeline,
  residualDensity,
  resolveAt,
  resolveByGlobalIteration,
  totalIterations,
} from "./flow/flowTimeline";

const SYNTHETIC_W = 256;
const SYNTHETIC_H = 192;
const MAX_WORK_SIDE = 256;
const VIDEO_FRAME_INTERVAL = 1 / 30;

type SourceMode = "synthetic" | "pair" | "video" | "camera";
type ViewMode = "arrows" | "dense";
type TimelineMode = "levels" | "global";

interface FramePair {
  aCanvas: HTMLCanvasElement;
  bCanvas: HTMLCanvasElement;
  aGray: Float32Array;
  bGray: Float32Array;
  width: number;
  height: number;
  scaleLabel: string;
}

const STATUS_LABELS: Record<FlowStatus, string> = {
  converged: "已收敛",
  "max-iterations": "未收敛",
  "weak-texture": "弱纹理 / 孔径问题",
  "out-of-bounds": "目标越界 / 遮挡",
  inconsistent: "正反向不一致",
};

function canvasFromImageData(image: ImageData): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  canvas.getContext("2d")?.putImageData(image, 0, 0);
  return canvas;
}

function framePairFromData(aData: ImageData, bData: ImageData, scaleLabel: string): FramePair {
  const aGray = imageToGrayscale(aData);
  const bGray = imageToGrayscale(bData);
  return {
    aCanvas: canvasFromImageData(aData),
    bCanvas: canvasFromImageData(bData),
    aGray: aGray.data,
    bGray: bGray.data,
    width: aData.width,
    height: aData.height,
    scaleLabel,
  };
}

function fitWorkSize(width: number, height: number) {
  const scale = Math.min(1, MAX_WORK_SIDE / width, MAX_WORK_SIDE / height);
  return {
    width: Math.max(16, Math.round(width * scale)),
    height: Math.max(16, Math.round(height * scale)),
  };
}

function scaleText(width: number, height: number, originalWidth: number, originalHeight: number): string {
  const scale = Math.min(width / originalWidth, height / originalHeight);
  return `${(scale * 100).toFixed(scale < 0.1 ? 1 : 0)}%`;
}

function readVideoFrame(video: HTMLVideoElement, width: number, height: number): ImageData {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("无法创建视频采样画布");
  ctx.drawImage(video, 0, 0, width, height);
  return ctx.getImageData(0, 0, width, height);
}

function seekVideo(video: HTMLVideoElement, time: number): Promise<void> {
  if (video.readyState >= 2 && Math.abs(video.currentTime - time) < 0.0005) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onError);
    };
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error("视频定位失败，请尝试其他本地视频"));
    };
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error("视频定位超时，请重新选择视频"));
    }, 8000);
    video.addEventListener("seeked", onSeeked);
    video.addEventListener("error", onError);
    video.currentTime = time;
  });
}

function mean(values: number[]): number | null {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function metric(value: number | null, digits = 2): string {
  return value === null || !Number.isFinite(value) ? "—" : value.toFixed(digits);
}

export default function OpticalFlowLab({ meta }: { meta: CaseMeta }) {
  const viewRef = useRef<HTMLCanvasElement | null>(null);
  const secondViewRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoObjectUrlRef = useRef<string | null>(null);
  const runIdRef = useRef(0);

  const [mode, setMode] = useState<SourceMode>("synthetic");
  const [viewMode, setViewMode] = useState<ViewMode>("arrows");
  const [dx, setDx] = useState(6);
  const [dy, setDy] = useState(4);
  const [rot, setRot] = useState(3);
  const [gridStep, setGridStep] = useState(12);
  const [win, setWin] = useState(5);
  const [levels, setLevels] = useState(3);
  const [consistencyThreshold, setConsistencyThreshold] = useState(1.5);
  const [seed, setSeed] = useState(7);
  const [probeIndex, setProbeIndex] = useState<number | null>(null);
  const [timelineMode, setTimelineMode] = useState<TimelineMode>("levels");
  const [timelineLevelIndex, setTimelineLevelIndex] = useState(0);
  const [timelineSampleIndex, setTimelineSampleIndex] = useState(0);
  const [timelineGlobal, setTimelineGlobal] = useState(0);

  const [pairA, setPairA] = useState<HTMLImageElement | null>(null);
  const [pairB, setPairB] = useState<HTMLImageElement | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoDuration, setVideoDuration] = useState(0);
  const [videoTime, setVideoTime] = useState(0);
  const [videoReady, setVideoReady] = useState(false);
  const [videoFrames, setVideoFrames] = useState<FramePair | null>(null);
  const [cameraFrames, setCameraFrames] = useState<FramePair | null>(null);
  const camera = useCamera();
  const cameraLive = camera.status === "live";
  const previousCameraFrameRef = useRef<ImageData | null>(null);
  const [mediaBusy, setMediaBusy] = useState(false);
  const [mediaError, setMediaError] = useState<string | null>(null);

  const [flow, setFlow] = useState<FlowVec[]>([]);
  const [running, setRunning] = useState(false);
  const publishSnapshot = useLabRuntime();

  const syntheticFrames = useMemo(() => {
    const rgba = makePattern(SYNTHETIC_W, SYNTHETIC_H, seed);
    const pattern = document.createElement("canvas");
    pattern.width = SYNTHETIC_W;
    pattern.height = SYNTHETIC_H;
    const patternCtx = pattern.getContext("2d");
    if (!patternCtx) return null;
    patternCtx.putImageData(new ImageData(new Uint8ClampedArray(rgba), SYNTHETIC_W, SYNTHETIC_H), 0, 0);

    const bCanvas = document.createElement("canvas");
    bCanvas.width = SYNTHETIC_W;
    bCanvas.height = SYNTHETIC_H;
    const bCtx = bCanvas.getContext("2d");
    if (!bCtx) return null;
    bCtx.fillStyle = "#0f172a";
    bCtx.fillRect(0, 0, SYNTHETIC_W, SYNTHETIC_H);
    // q = c + (dx,dy) + R(p-c)，与 syntheticGroundTruth 完全一致。
    bCtx.translate(SYNTHETIC_W / 2 + dx, SYNTHETIC_H / 2 + dy);
    bCtx.rotate((rot * Math.PI) / 180);
    bCtx.translate(-SYNTHETIC_W / 2, -SYNTHETIC_H / 2);
    bCtx.drawImage(pattern, 0, 0);

    return framePairFromData(getImageData(pattern), getImageData(bCanvas), "100%");
  }, [dx, dy, rot, seed]);

  const pairFrames = useMemo(() => {
    if (!pairA || !pairB) return null;
    const { width, height } = fitWorkSize(pairA.naturalWidth, pairA.naturalHeight);
    const aData = getImageData(pairA, width, height);
    const bData = getImageData(pairB, width, height);
    const label = `A ${scaleText(width, height, pairA.naturalWidth, pairA.naturalHeight)} · B ${scaleText(width, height, pairB.naturalWidth, pairB.naturalHeight)}`;
    return framePairFromData(aData, bData, label);
  }, [pairA, pairB]);

  // 摄像头来源：每 260 ms 取相邻两帧，交给同一套金字塔 LK 求解「画面中的真实运动」
  useEffect(() => {
    if (mode !== "camera" || !cameraLive) return undefined;
    const timer = window.setInterval(() => {
      const video = camera.videoRef.current;
      if (!video || video.readyState < 2 || !video.videoWidth) return;
      const { width, height } = fitWorkSize(video.videoWidth, video.videoHeight);
      const current = readVideoFrame(video, width, height);
      const previous = previousCameraFrameRef.current;
      if (previous && previous.width === width && previous.height === height) {
        setCameraFrames(framePairFromData(previous, current, "摄像头相邻采样（260 ms）"));
      }
      previousCameraFrameRef.current = current;
    }, 260);
    return () => window.clearInterval(timer);
  }, [mode, cameraLive]);

  const frames = mode === "camera"
    ? cameraFrames
    : mode === "synthetic"
      ? syntheticFrames
      : mode === "pair"
        ? pairFrames
        : videoFrames;
  const workWidth = frames?.width ?? SYNTHETIC_W;
  const workHeight = frames?.height ?? SYNTHETIC_H;

  useEffect(() => {
    const ticket = ++runIdRef.current;
    const startedAt = Date.now();
    const runId = createRunId(meta.id);
    const inputSource = mode === "synthetic" ? "synthetic" : mode === "pair" ? "upload" : "video";
    const parameters = { mode, dx, dy, rot, gridStep, win, levels, consistencyThreshold, seed, workWidth, workHeight };
    const groundTruth = mode === "synthetic"
      ? { available: true, label: "合成平移 / 旋转场景提供逐点光流真值" }
      : { available: false, label: "真实双图或视频没有逐点光流真值，不计算 EPE" };
    setProbeIndex(null);
    if (!frames) {
      setFlow([]);
      setRunning(false);
      publishSnapshot({
        caseName: meta.name,
        runId,
        algorithm: "固定网格正反向金字塔 LK",
        algorithmVersion: "stage2-v1",
        executionSource: "frontend",
        inputSource,
        parameters,
        metrics: { validTracks: 0 },
        steps: [],
        status: "failed",
        groundTruth,
        seed,
        startedAt,
        finishedAt: Date.now(),
        message: "缺少有效输入帧，尚未执行光流。",
      });
      return;
    }
    setRunning(true);
    publishSnapshot({
      caseName: meta.name,
      runId,
      algorithm: "固定网格正反向金字塔 LK",
      algorithmVersion: "stage2-v1",
      executionSource: "frontend",
      inputSource,
      parameters,
      metrics: {},
      steps: [],
      status: "running",
      groundTruth,
      seed,
      startedAt,
    });
    const timer = window.setTimeout(() => {
      const points = makeGrid(frames.width, frames.height, gridStep);
      const next = bidirectionalLK(
        frames.aGray,
        frames.bGray,
        frames.width,
        frames.height,
        points,
        win,
        levels,
        consistencyThreshold,
      );
      if (ticket !== runIdRef.current) return;
      setFlow(next);
      setRunning(false);
      const validTracks = next.filter((item) => item.valid).length;
      const valid = next.filter((item) => item.valid);
      const residual = mean(valid.map((item) => item.residual));
      const fb = mean(next.flatMap((item) => item.fbError === null ? [] : [item.fbError]));
      let epe: number | null = null;
      if (mode === "synthetic") {
        const truth = syntheticGroundTruth(next, frames.width, frames.height, dx, dy, rot);
        epe = mean(next.flatMap((item, index) => item.valid
          ? [Math.hypot(item.u - truth[index].u, item.v - truth[index].v)]
          : []));
      }
      publishSnapshot({
        caseName: meta.name,
        runId,
        algorithm: "固定网格正反向金字塔 LK",
        algorithmVersion: "stage2-v1",
        executionSource: "frontend",
        inputSource,
        parameters,
        metrics: {
          validTracks,
          validTrackingRate: next.length ? validTracks / next.length : 0,
          meanPhotometricResidual: residual,
          meanForwardBackwardError: fb,
          occlusionRatio: next.length ? next.filter((item) => item.occluded).length / next.length : 0,
          meanMagnitude: mean(valid.map((item) => Math.hypot(item.u, item.v))),
          ...(mode === "synthetic" ? { epe } : {}),
        },
        steps: [
          { title: "固定网格采样", description: `${frames.width}×${frames.height} 工作尺寸，采样 ${next.length} 个网格点。` },
          { title: "正反向 LK", description: `有效跟踪 ${validTracks} 点；真实输入只报告可观测误差。` },
        ],
        status: "succeeded",
        groundTruth,
        seed,
        startedAt,
        finishedAt: Date.now(),
        message: `LK 运行完成，${validTracks}/${next.length} 个有效跟踪点。`,
      });
    }, 0);
    return () => window.clearTimeout(timer);
  }, [consistencyThreshold, dx, dy, frames, gridStep, levels, meta.id, meta.name, mode, publishSnapshot, rot, seed, win, workHeight, workWidth]);

  useEffect(() => () => {
    runIdRef.current += 1;
    if (videoObjectUrlRef.current) URL.revokeObjectURL(videoObjectUrlRef.current);
  }, []);

  useEffect(() => {
    const canvas = viewRef.current;
    if (!canvas || !frames) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const width = frames.width;
    const height = frames.height;
    const sx = canvas.width / width;
    const sy = canvas.height / height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(frames.aCanvas, 0, 0, canvas.width, canvas.height);

    const valid = flow.filter((item) => item.valid);
    const maxMag = Math.max(1, ...valid.map((item) => Math.hypot(item.u, item.v)));
    if (viewMode === "dense") {
      ctx.fillStyle = "rgba(15, 23, 42, 0.45)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 0.82;
      for (const item of valid) {
        const mag = Math.hypot(item.u, item.v);
        ctx.fillStyle = heatColor(mag / maxMag, HEAT_ORANGE);
        const left = Math.max(0, (item.x - gridStep / 2) * sx);
        const top = Math.max(0, (item.y - gridStep / 2) * sy);
        const right = Math.min(canvas.width, (item.x + gridStep / 2) * sx);
        const bottom = Math.min(canvas.height, (item.y + gridStep / 2) * sy);
        ctx.fillRect(left, top, right - left, bottom - top);
      }
      ctx.globalAlpha = 1;
    } else {
      for (const item of flow) {
        const x = item.x * sx;
        const y = item.y * sy;
        if (!item.valid) {
          ctx.strokeStyle = item.occluded ? "#f472b6" : "#94a3b8";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(x - 2.5, y - 2.5);
          ctx.lineTo(x + 2.5, y + 2.5);
          ctx.moveTo(x + 2.5, y - 2.5);
          ctx.lineTo(x - 2.5, y + 2.5);
          ctx.stroke();
          continue;
        }
        const mag = Math.hypot(item.u, item.v);
        const color = heatColor(mag / maxMag, HEAT_ORANGE);
        const ex = x + item.u * sx * 2.2;
        const ey = y + item.v * sy * 2.2;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        const angle = Math.atan2(item.v, item.u);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 5 * Math.cos(angle - 0.4), ey - 5 * Math.sin(angle - 0.4));
        ctx.lineTo(ex - 5 * Math.cos(angle + 0.4), ey - 5 * Math.sin(angle + 0.4));
        ctx.closePath();
        ctx.fill();
      }
    }

    const probe = probeIndex === null ? undefined : flow[probeIndex];
    if (probe) {
      ctx.strokeStyle = probe.valid ? "#22d3ee" : "#f472b6";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(probe.x * sx, probe.y * sy, 8, 0, Math.PI * 2);
      ctx.stroke();
    }
  }, [flow, frames, gridStep, probeIndex, viewMode]);

  useEffect(() => {
    const canvas = secondViewRef.current;
    if (!canvas || !frames) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(frames.bCanvas, 0, 0, canvas.width, canvas.height);
  }, [frames]);

  const stats = useMemo(() => {
    const valid = flow.filter((item) => item.valid);
    const residual = mean(valid.map((item) => item.residual));
    const fb = mean(flow.flatMap((item) => item.fbError === null ? [] : [item.fbError]));
    const validRate = flow.length ? valid.length / flow.length : null;
    const occlusionRate = flow.length ? flow.filter((item) => item.occluded).length / flow.length : null;
    const meanMagnitude = mean(valid.map((item) => Math.hypot(item.u, item.v)));
    let epe: number | null = null;
    if (mode === "synthetic" && frames) {
      const truth = syntheticGroundTruth(flow, frames.width, frames.height, dx, dy, rot);
      epe = mean(flow.flatMap((item, index) => item.valid
        ? [Math.hypot(item.u - truth[index].u, item.v - truth[index].v)]
        : []));
    }
    return { residual, fb, validRate, occlusionRate, meanMagnitude, epe };
  }, [dx, dy, flow, frames, mode, rot]);

  const probe = probeIndex === null ? undefined : flow[probeIndex];
  const probeTruth = probe && mode === "synthetic" && frames
    ? syntheticGroundTruth([probe], frames.width, frames.height, dx, dy, rot)[0]
    : null;

  // rerun「选中即查询」：选中实体变化时回到最粗层的初始时刻，时间光标重新解析
  useEffect(() => {
    setTimelineMode("levels");
    setTimelineLevelIndex(0);
    setTimelineSampleIndex(0);
    setTimelineGlobal(0);
  }, [probeIndex]);

  const entityTimeline = useMemo(
    () => (probe ? buildEntityTimeline(probeIndex ?? 0, probe.x, probe.y, probe.trajectory) : null),
    [probe, probeIndex],
  );
  const timelineLevels = entityTimeline?.levels ?? [];
  const timelineGlobalTotal = entityTimeline ? totalIterations(entityTimeline) : 0;
  const resolved = useMemo(() => {
    if (!entityTimeline) return null;
    if (timelineMode === "global") return resolveByGlobalIteration(entityTimeline, timelineGlobal);
    return resolveAt(entityTimeline, timelineLevelIndex, timelineSampleIndex);
  }, [entityTimeline, timelineGlobal, timelineLevelIndex, timelineMode, timelineSampleIndex]);
  const activeLevelIndex = resolved
    ? Math.max(0, timelineLevels.findIndex((item) => item.level === resolved.level))
    : timelineLevelIndex;
  const density = useMemo(
    () => (entityTimeline ? residualDensity(entityTimeline, activeLevelIndex) : []),
    [activeLevelIndex, entityTimeline],
  );
  const densityMax = Math.max(...density.map((item) => item.value), 1e-6);

  const invalidateMedia = () => {
    runIdRef.current += 1;
    setMediaBusy(false);
    setMediaError(null);
    setProbeIndex(null);
  };

  const changeMode = (next: SourceMode) => {
    invalidateMedia();
    if (next !== "camera") {
      camera.stop();
      setCameraFrames(null);
      previousCameraFrameRef.current = null;
    }
    setMode(next);
  };

  const uploadImage = async (which: "a" | "b", file: File) => {
    const runId = ++runIdRef.current;
    setMediaBusy(true);
    setMediaError(null);
    try {
      const image = await loadImageFile(file);
      if (runId !== runIdRef.current) return;
      if (which === "a") setPairA(image);
      else setPairB(image);
    } catch (error) {
      if (runId === runIdRef.current) setMediaError(error instanceof Error ? error.message : "图片加载失败");
    } finally {
      if (runId === runIdRef.current) setMediaBusy(false);
    }
  };

  const clearPair = () => {
    invalidateMedia();
    setPairA(null);
    setPairB(null);
  };

  const clearVideo = () => {
    invalidateMedia();
    videoRef.current?.pause();
    if (videoObjectUrlRef.current) URL.revokeObjectURL(videoObjectUrlRef.current);
    videoObjectUrlRef.current = null;
    setVideoUrl(null);
    setVideoFrames(null);
    setVideoReady(false);
    setVideoDuration(0);
    setVideoTime(0);
  };

  const selectVideo = (file: File) => {
    invalidateMedia();
    videoRef.current?.pause();
    if (videoObjectUrlRef.current) URL.revokeObjectURL(videoObjectUrlRef.current);
    const url = URL.createObjectURL(file);
    videoObjectUrlRef.current = url;
    setVideoUrl(url);
    setVideoFrames(null);
    setVideoReady(false);
    setVideoDuration(0);
    setVideoTime(0);
  };

  const sampleVideoPair = async () => {
    const video = videoRef.current;
    if (!video || !videoReady || !video.videoWidth || !video.videoHeight) {
      setMediaError("请先选择并加载本地视频");
      return;
    }
    if (videoDuration <= VIDEO_FRAME_INTERVAL) {
      setMediaError("视频过短，无法采样两个相邻时刻");
      return;
    }
    const runId = ++runIdRef.current;
    const start = Math.min(videoTime, Math.max(0, videoDuration - VIDEO_FRAME_INTERVAL));
    const end = start + VIDEO_FRAME_INTERVAL;
    const { width, height } = fitWorkSize(video.videoWidth, video.videoHeight);
    setMediaBusy(true);
    setMediaError(null);
    try {
      await seekVideo(video, start);
      if (runId !== runIdRef.current) return;
      const aData = readVideoFrame(video, width, height);
      await seekVideo(video, end);
      if (runId !== runIdRef.current) return;
      const bData = readVideoFrame(video, width, height);
      if (runId !== runIdRef.current) return;
      const scale = scaleText(width, height, video.videoWidth, video.videoHeight);
      setVideoFrames(framePairFromData(aData, bData, scale));
      setVideoTime(start);
    } catch (error) {
      if (runId === runIdRef.current) setMediaError(error instanceof Error ? error.message : "视频采样失败");
    } finally {
      if (runId === runIdRef.current) setMediaBusy(false);
    }
  };

  const onCanvasClick = (event: React.MouseEvent<HTMLCanvasElement>) => {
    if (!frames) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * frames.width;
    const y = ((event.clientY - rect.top) / rect.height) * frames.height;
    let best: number | null = null;
    let bestDistance = Math.max(18, gridStep) ** 2;
    flow.forEach((item, index) => {
      const distance = (item.x - x) ** 2 + (item.y - y) ** 2;
      if (distance < bestDistance) {
        bestDistance = distance;
        best = index;
      }
    });
    setProbeIndex(best);
  };

  const onCanvasKeyDown = (event: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (event.key === "Escape") {
      setProbeIndex(null);
      return;
    }
    if (!flow.length) return;
    const current = probeIndex ?? -1;
    let next: number | undefined;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") next = (current + 1 + flow.length) % flow.length;
    if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = (current - 1 + flow.length) % flow.length;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = flow.length - 1;
    if (event.key === "Enter" && current < 0) next = 0;
    if (next !== undefined) {
      event.preventDefault();
      setProbeIndex(next);
    }
  };

  return (
    <CaseFrame meta={meta}>
      <div className="grid items-start gap-4 xl:grid-cols-[300px_minmax(0,1fr)]">
        <div className="min-w-0 space-y-3">
          <LabPanel title="输入来源" hint="默认合成场景完全离线；图片与视频只在本机内存中处理，不上传、不持久化。">
            <Segmented<SourceMode>
              label="光流输入来源"
              value={mode}
              onChange={changeMode}
              options={[
                { value: "synthetic", label: "合成" },
                { value: "pair", label: "双图" },
                { value: "video", label: "视频" },
                { value: "camera", label: "摄像头" },
              ]}
            />
            {mode === "camera" && (
              <div className="mt-3 space-y-2 rounded-lg border border-slate-200 p-2 dark:border-slate-700">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => (cameraLive ? camera.stop() : void camera.start())}
                    aria-pressed={cameraLive}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                      cameraLive
                        ? "border-rose-300 text-rose-600 hover:border-rose-400 dark:border-rose-800 dark:text-rose-300"
                        : "border-slate-200 text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
                    }`}
                  >
                    {camera.status === "starting" ? "正在打开…" : cameraLive ? "关闭摄像头" : "打开摄像头"}
                  </button>
                  <span className="text-[10px] text-slate-400">
                    {cameraLive ? "每 260 ms 取相邻两帧做金字塔 LK，位移为画面中的真实运动" : "打开后以本机画面作为光流输入"}
                  </span>
                </div>
                {camera.message && <p className="text-[10px] text-rose-500 dark:text-rose-300">{camera.message}</p>}
                <p className="text-[10px] leading-relaxed text-slate-400">
                  画面只在浏览器内处理、不上传；框选画面中的点可查看该点逐层迭代的位移与残差。若场景静止，光流接近 0 属于正确结果，请让手或物体在镜头前移动。
                </p>
                <video ref={camera.videoRef} muted playsInline className="hidden" />
              </div>
            )}
            {mode === "pair" && (
              <div className="mt-3 space-y-2">
                <div className="grid grid-cols-2 gap-2">
                  {(["a", "b"] as const).map((which) => (
                    <label key={which} className="cursor-pointer rounded-lg border border-dashed border-slate-300 px-2 py-2 text-center text-[11px] text-slate-500 hover:border-brand-400 dark:border-slate-600 dark:text-slate-300">
                      {which === "a" ? "第一图 A" : "第二图 B"}
                      <span className="mt-0.5 block text-[9px] text-slate-400">{(which === "a" ? pairA : pairB) ? "已加载 · 点击更换" : "选择本地图片"}</span>
                      <input
                        type="file"
                        accept="image/*"
                        className="sr-only"
                        disabled={mediaBusy}
                        onChange={(event) => {
                          const file = event.target.files?.[0];
                          event.target.value = "";
                          if (file) void uploadImage(which, file);
                        }}
                      />
                    </label>
                  ))}
                </div>
                <p className="text-[10px] leading-relaxed text-slate-400">两图转换到相同工作坐标；第二图会按第一图的工作尺寸缩放。最长边不超过 {MAX_WORK_SIDE}px。</p>
                {(pairA || pairB) && <button type="button" onClick={clearPair} className="w-full rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">清空双图</button>}
                {!pairFrames && <p className="text-[11px] text-amber-600 dark:text-amber-300">请分别选择 A、B 两幅图像。</p>}
              </div>
            )}
            {mode === "video" && (
              <div className="mt-3 space-y-2.5">
                <label className="block cursor-pointer rounded-lg border border-dashed border-slate-300 px-2 py-2 text-center text-[11px] text-slate-500 hover:border-brand-400 dark:border-slate-600 dark:text-slate-300">
                  {videoUrl ? "更换本地视频" : "选择本地视频"}
                  <input
                    type="file"
                    accept="video/*"
                    className="sr-only"
                    disabled={mediaBusy}
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      event.target.value = "";
                      if (file) selectVideo(file);
                    }}
                  />
                </label>
                <video
                  ref={videoRef}
                  src={videoUrl ?? undefined}
                  className="hidden"
                  muted
                  playsInline
                  preload="auto"
                  onLoadedMetadata={(event) => {
                    setVideoDuration(event.currentTarget.duration);
                    setVideoReady(true);
                    setVideoTime(0);
                    setMediaError(null);
                  }}
                  onError={() => setMediaError("视频加载失败，请选择浏览器可解码的本地文件")}
                />
                {videoReady && videoDuration > VIDEO_FRAME_INTERVAL && (
                  <>
                    <SliderRow label="起始时间" value={videoTime} min={0} max={Math.max(0, videoDuration - VIDEO_FRAME_INTERVAL)} step={0.01} onChange={setVideoTime} suffix="s" />
                    <button type="button" disabled={mediaBusy} onClick={() => void sampleVideoPair()} className="w-full rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-medium text-white hover:bg-brand-700 disabled:cursor-wait disabled:opacity-60">
                      {mediaBusy ? "正在采样…" : "采样相邻帧"}
                    </button>
                    <p className="text-[10px] leading-relaxed text-slate-400">B 相对 A 定位 1/30s（30fps 的单帧间隔）；实际解码帧由浏览器定位。视频不会自动播放。</p>
                  </>
                )}
                {videoUrl && <button type="button" onClick={clearVideo} className="w-full rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">清空视频</button>}
                {videoUrl && !videoFrames && <p className="text-[11px] text-amber-600 dark:text-amber-300">加载后点击“采样相邻帧”生成图像对。</p>}
              </div>
            )}
            {(mediaBusy || mediaError) && (
              <p aria-live="polite" className={`mt-2 text-[11px] ${mediaError ? "text-rose-500" : "text-slate-400"}`}>
                {mediaError ?? "正在本地读取媒体…"}
              </p>
            )}
          </LabPanel>

          {mode === "synthetic" && (
            <LabPanel title="合成运动真值">
              <div className="space-y-2.5">
                <SliderRow label="水平平移 dx" value={dx} min={-20} max={20} onChange={setDx} suffix="px" />
                <SliderRow label="垂直平移 dy" value={dy} min={-20} max={20} onChange={setDy} suffix="px" />
                <SliderRow label="旋转" value={rot} min={-15} max={15} onChange={setRot} suffix="°" hint="旋转真值按每个采样点绕画面中心的位置分别计算。" />
                <button type="button" onClick={() => setSeed((value) => value + 1)} className="w-full rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">换一张图案</button>
              </div>
            </LabPanel>
          )}

          <LabPanel title="LK 参数">
            <div className="space-y-2.5">
              <SliderRow label="采样步长" value={gridStep} min={8} max={28} onChange={setGridStep} suffix="px" hint="同时控制箭头间距和固定网格色块分辨率。" />
              <SliderRow label="窗口半径" value={win} min={3} max={10} onChange={setWin} hint="每层最多迭代 15 次；未收敛、弱纹理和越界都会标记失败。" />
              <SliderRow label="金字塔层数" value={levels} min={1} max={4} onChange={setLevels} hint="粗层先估计大位移，再逐层放大并迭代细化。" />
              <SliderRow label="一致性阈值" value={consistencyThreshold} min={0.2} max={5} step={0.1} onChange={setConsistencyThreshold} suffix="px" hint="从正向目标点反向跟踪；超过该往返误差即标为正反向不一致。" />
            </div>
          </LabPanel>

          <LabPanel title={mode === "synthetic" ? "合成指标" : "真实输入指标"} hint={mode === "synthetic" ? "只有合成输入具有已知逐点真值，因此仅此模式计算 EPE。" : "真实输入没有真值；以下仅报告可观测的跟踪质量，不生成伪真值指标。"}>
            <div className="grid grid-cols-2 gap-2">
              {mode === "synthetic" ? (
                <>
                  <Stat label="平均 EPE (px)" value={metric(stats.epe)} />
                  <Stat label="平均 |flow| (px)" value={metric(stats.meanMagnitude)} />
                  <Stat label="有效跟踪率" value={stats.validRate === null ? "—" : `${(stats.validRate * 100).toFixed(1)}%`} />
                  <Stat label="平均光度残差" value={metric(stats.residual)} />
                </>
              ) : (
                <>
                  <Stat label="平均光度残差" value={metric(stats.residual)} />
                  <Stat label="正反向误差 (px)" value={metric(stats.fb)} />
                  <Stat label="有效跟踪率" value={stats.validRate === null ? "—" : `${(stats.validRate * 100).toFixed(1)}%`} />
                  <Stat label="遮挡比例" value={stats.occlusionRate === null ? "—" : `${(stats.occlusionRate * 100).toFixed(1)}%`} />
                </>
              )}
            </div>
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          <LabPanel
            title="光流视图"
            right={<span className="font-mono text-[10px] text-slate-400">{running ? "计算中…" : `${flow.length} 点`}</span>}
          >
            <div className="mb-3 flex flex-col gap-2 sm:flex-row sm:items-center">
              <div className="min-w-0 flex-1">
                <Segmented<ViewMode>
                  label="光流显示方式"
                  value={viewMode}
                  onChange={setViewMode}
                  options={[
                    { value: "arrows", label: "稀疏箭头" },
                    { value: "dense", label: "固定网格色块" },
                  ]}
                />
              </div>
              <span className="shrink-0 rounded bg-slate-100 px-2 py-1 text-center font-mono text-[10px] text-slate-500 dark:bg-slate-800 dark:text-slate-300">
                {frames ? `${frames.width}×${frames.height} · 缩放 ${frames.scaleLabel}` : `最长边 ≤ ${MAX_WORK_SIDE}px`}
              </span>
            </div>

            <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
              <canvas
                ref={viewRef}
                width={workWidth}
                height={workHeight}
                tabIndex={0}
                aria-label="第一帧光流视图；点击选点，方向键切换采样点，Escape 关闭探针"
                aria-keyshortcuts="ArrowLeft ArrowRight ArrowUp ArrowDown Home End Enter Escape"
                onClick={onCanvasClick}
                onKeyDown={onCanvasKeyDown}
                className="block w-full cursor-crosshair outline-none focus:ring-2 focus:ring-inset focus:ring-brand-400"
                style={{ aspectRatio: `${workWidth}/${workHeight}` }}
              />
              <div className="pointer-events-none absolute left-3 right-3 top-2 text-[10px] leading-relaxed text-white/90">
                {viewMode === "arrows"
                  ? "箭头 = 固定网格 LK；灰 × = 跟踪失败，粉 × = 遮挡/正反向不一致；点击或方向键查看轨迹"
                  : "固定网格 LK 的最近邻色块显示；每个色块来自一个网格点，并非逐像素求解"}
              </div>
              {!frames && <div className="absolute inset-0 grid place-items-center bg-slate-950/80 px-4 text-center text-xs text-slate-300">请在左侧提供完整输入</div>}
              {running && frames && <div aria-live="polite" className="absolute bottom-2 right-2 rounded bg-slate-950/75 px-2 py-1 text-[10px] text-white">正在计算正向与反向 LK…</div>}
              {probe && (
                <ProbeCard
                  title={`点 (${probe.x}, ${probe.y}) · ${STATUS_LABELS[probe.status]}`}
                  subtitle={`估计 (u,v) = (${probe.u.toFixed(2)}, ${probe.v.toFixed(2)})${probeTruth ? ` · 真值 (${probeTruth.u.toFixed(2)}, ${probeTruth.v.toFixed(2)})` : ""}`}
                  formula="\\begin{bmatrix} \\sum I_x^2 & \\sum I_x I_y \\\\ \\sum I_x I_y & \\sum I_y^2 \\end{bmatrix} \\begin{bmatrix} \\Delta u \\\\ \\Delta v \\end{bmatrix} = -\\begin{bmatrix} \\sum I_x I_t \\\\ \\sum I_y I_t \\end{bmatrix}"
                  fallback="ATA · Δ(u,v)ᵀ = −b"
                  onClose={() => setProbeIndex(null)}
                >
                  <div className="grid grid-cols-2 gap-1">
                    <Stat label="min 特征值" value={probe.minEigen.toFixed(3)} />
                    <Stat label="光度残差 RMS" value={probe.residual.toFixed(2)} />
                    <Stat label="正反向误差" value={probe.fbError === null ? "—" : `${probe.fbError.toFixed(2)} px`} />
                    <Stat label="总迭代数" value={probe.iterations} />
                  </div>
                  {probe.backward && (
                    <p className="mt-2 text-[10px] text-slate-400">
                      反向 ({probe.backward.u.toFixed(2)}, {probe.backward.v.toFixed(2)}) · {STATUS_LABELS[probe.backward.status]} · 残差 {probe.backward.residual.toFixed(2)}
                    </p>
                  )}
                  <div className="mt-2 space-y-1.5 rounded-lg border border-slate-200 p-2 dark:border-slate-700">
                    <div className="flex items-center justify-between gap-2">
                      <p className="font-semibold text-slate-600 dark:text-slate-300">双时间轴回放</p>
                      <span className="text-[9px] text-slate-400">同一轨迹 · 两条时间轴</span>
                    </div>
                    <Segmented<TimelineMode>
                      label="时间轴模式"
                      value={timelineMode}
                      onChange={setTimelineMode}
                      options={[
                        { value: "levels", label: "层 × 迭代" },
                        { value: "global", label: "累计迭代" },
                      ]}
                    />
                    {timelineMode === "levels" ? (
                      <>
                        {timelineLevels.length > 1 && (
                          <Segmented<string>
                            label="金字塔层时间轴"
                            value={String(timelineLevelIndex)}
                            onChange={(next) => {
                              const index = Number(next);
                              setTimelineLevelIndex(index);
                              setTimelineSampleIndex((previous) =>
                                Math.min(previous, Math.max(0, (timelineLevels[index]?.samples.length ?? 1) - 1)),
                              );
                            }}
                            options={timelineLevels.map((item, index) => ({
                              value: String(index),
                              label: `L${item.level}·1/${item.scale}`,
                            }))}
                          />
                        )}
                        {(timelineLevels[timelineLevelIndex]?.samples.length ?? 0) > 1 ? (
                          <SliderRow
                            label="层内迭代"
                            value={timelineSampleIndex}
                            min={0}
                            max={(timelineLevels[timelineLevelIndex]?.samples.length ?? 1) - 1}
                            onChange={setTimelineSampleIndex}
                          />
                        ) : (
                          <p className="text-[9px] text-slate-400">该层只有初始猜测（未进入有效迭代）。</p>
                        )}
                      </>
                    ) : (
                      <SliderRow
                        label="累计迭代"
                        value={Math.min(timelineGlobal, timelineGlobalTotal)}
                        min={0}
                        max={timelineGlobalTotal}
                        onChange={setTimelineGlobal}
                      />
                    )}
                    {resolved && (
                      <>
                        <div className="grid grid-cols-2 gap-1">
                          <Stat label="位移 u（原图 px）" value={resolved.uOriginal.toFixed(2)} />
                          <Stat label="位移 v（原图 px）" value={resolved.vOriginal.toFixed(2)} />
                          <Stat label="光度残差" value={resolved.residual === null ? "未评估" : resolved.residual.toFixed(2)} />
                          <Stat label="所在层" value={`L${resolved.level} · 1/${resolved.scale}`} />
                        </div>
                        <p className="text-[9px] leading-relaxed text-slate-400">
                          {resolved.iteration === 0
                            ? "该时刻是继承自粗层的初始猜测，尚未在本层评估。"
                            : `同一时刻可在两条时间轴互查：层内第 ${resolved.iteration} 次 ⇄ 累计第 ${resolved.globalIteration} 次。`}
                          {resolved.isLevelEnd ? " 该层到此结束。" : ""}
                        </p>
                        {density.length > 1 && (
                          <div>
                            <p className="mb-1 text-[9px] text-slate-400">残差密度 · 当前层逐迭代（点击跳转）</p>
                            <div className="flex h-8 items-end gap-0.5">
                              {density.map((item) => (
                                <button
                                  key={item.iteration}
                                  type="button"
                                  aria-label={`跳到层内第 ${item.iteration} 次迭代${item.estimated ? "（初始猜测）" : `，残差 ${item.value.toFixed(2)}`}`}
                                  onClick={() => {
                                    if (timelineMode === "levels") {
                                      setTimelineSampleIndex(item.iteration);
                                    } else {
                                      let before = 0;
                                      for (let i = 0; i < activeLevelIndex; i += 1) {
                                        before += Math.max(0, (timelineLevels[i]?.samples.length ?? 1) - 1);
                                      }
                                      setTimelineGlobal(before + item.iteration);
                                    }
                                  }}
                                  className="flex-1 rounded-sm transition-opacity hover:opacity-80"
                                  style={{
                                    height: item.estimated ? "14%" : `${Math.max(10, (item.value / densityMax) * 100)}%`,
                                    backgroundColor: item.estimated ? "#64748b" : heatColor(item.value / densityMax, HEAT_ORANGE),
                                  }}
                                />
                              ))}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </div>
                  <div className="mt-2 space-y-1.5">
                    <p className="font-semibold text-slate-600 dark:text-slate-300">逐层轨迹（位移已换算到原图）</p>
                    {probe.trajectory.map((trace) => (
                      <div key={trace.level} className="rounded bg-slate-50 p-1.5 dark:bg-slate-800">
                        <p className="font-mono text-[10px] text-slate-600 dark:text-slate-300">
                          L{trace.level} · 1/{trace.scale} · ({trace.u.toFixed(2)}, {trace.v.toFixed(2)}) · {trace.iterations} 次 · {STATUS_LABELS[trace.status]}
                        </p>
                        <p className="mt-0.5 break-words font-mono text-[9px] leading-relaxed text-slate-400">
                          迭代残差: {trace.residuals.length ? trace.residuals.map((value) => value.toFixed(1)).join(" → ") : "未进入有效迭代"}
                        </p>
                      </div>
                    ))}
                  </div>
                  <p className="mt-2 break-words text-[10px] text-slate-400">
                    AᵀA = [{probe.ata[0].toFixed(1)}, {probe.ata[1].toFixed(1)}; {probe.ata[2].toFixed(1)}, {probe.ata[3].toFixed(1)}]。弱纹理/孔径、目标越界、迭代不收敛和正反向不一致均不会被计为有效跟踪。
                  </p>
                </ProbeCard>
              )}
            </div>

            <div className="mt-3 grid items-start gap-3 sm:grid-cols-[160px_minmax(0,1fr)]">
              <div>
                <p className="mb-1 text-[10px] font-semibold text-slate-500 dark:text-slate-400">第二帧 B</p>
                <canvas ref={secondViewRef} width={workWidth} height={workHeight} className="w-full rounded-lg border border-slate-200 dark:border-slate-700" style={{ aspectRatio: `${workWidth}/${workHeight}` }} />
              </div>
              <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                光度残差是有效窗口内实际灰度差的 RMS；正反向误差是反向跟踪回到第一帧后的端点距离。遮挡比例仅统计目标越界或一致性失败点，不把所有未收敛点冒充遮挡。
              </p>
            </div>
          </LabPanel>

          <LabPanel title="原理与边界" hint="调整金字塔和窗口后，可在探针中比较各层位移及每次迭代残差。">
            <Formula latex="\\min_{\\Delta u,\\Delta v} \\sum_{(x,y)\\in W} \\big(I_x \\Delta u + I_y \\Delta v + I_t\\big)^2,\\quad I_t = I_2(x+u,y+v)-I_1(x,y)" fallback="窗口亮度恒常假设的迭代最小二乘" />
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              本页在固定网格上执行正向与反向金字塔 LK。色块视图只是这些网格结果的最近邻显示；箭头长度放大 2.2 倍，精确数值以探针为准。真实图像与视频没有逐点真值，因此不显示 EPE。
            </p>
          </LabPanel>
        </div>
      </div>
    </CaseFrame>
  );
}
