import { useCallback, useEffect, useRef, useState } from "react";

import type { CaseMeta } from "../../../api/types";
import CaseFrame from "../../CaseFrame";
import { useCamera } from "../../../hooks/useCamera";
import {
  BackpressureController,
  countLabels,
  jitterDetections,
  syntheticFrame,
  type StreamMetrics,
} from "./streamEngine";
import { motionBoxes } from "./motionBoxes";

const EMPTY_METRICS: StreamMetrics = {
  seenFrames: 0,
  processedFrames: 0,
  droppedFrames: 0,
  throttledByFlight: 0,
  throttledByInterval: 0,
  dropRate: 0,
  sourceFps: 0,
  processedFps: 0,
  latency: { count: 0, avg: 0, p95: 0, min: 0, max: 0 },
};

const SCENE_COLOR = "rgba(148, 163, 184, 0.35)";
const BOX_COLOR = "#22d3ee";

function drawScene(
  canvas: HTMLCanvasElement,
  scene: ReturnType<typeof syntheticFrame>,
  detections: ReturnType<typeof syntheticFrame>,
) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 640;
  const height = Math.round((width * 9) / 16);
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const gradient = ctx.createLinearGradient(0, 0, width, height);
  gradient.addColorStop(0, "#0f172a");
  gradient.addColorStop(1, "#1e293b");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.lineWidth = 1;
  const step = width / 16;
  for (let x = step; x < width; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = step; y < height; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // 合成场景物体（不含任何检测语义，仅作为画面参照）
  scene.forEach((box, index) => {
    ctx.fillStyle = SCENE_COLOR;
    ctx.fillRect(box.x * width, box.y * height, box.w * width, box.h * height);
    ctx.fillStyle = "rgba(226,232,240,0.55)";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(`场景对象 #${index + 1}`, box.x * width + 4, box.y * height - 4);
  });

  // 最近一次「检测响应」的框，来自更早的帧
  ctx.font = "11px ui-monospace, monospace";
  detections.forEach((box) => {
    const x = box.x * width;
    const y = box.y * height;
    const w = box.w * width;
    const h = box.h * height;
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = BOX_COLOR;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(x + 0.5, y + 0.5, w, h);
    ctx.setLineDash([]);
    const tag = `${box.label} ${box.score.toFixed(2)}`;
    const tagWidth = ctx.measureText(tag).width + 8;
    ctx.fillStyle = "rgba(8, 47, 73, 0.85)";
    ctx.fillRect(x, Math.max(0, y - 15), tagWidth, 15);
    ctx.fillStyle = "#a5f3fc";
    ctx.fillText(tag, x + 4, Math.max(10, y - 4));
  });
}

const CAM_W = 160;
const CAM_H = 90;
let cameraScratch: HTMLCanvasElement | null = null;

/** 视频按「等比铺满后居中裁剪」映射到目标尺寸，保证叠加框与画面严格对齐。 */
function coverSource(video: HTMLVideoElement, targetW: number, targetH: number) {
  const vw = video.videoWidth || 640;
  const vh = video.videoHeight || 480;
  const scale = Math.max(targetW / vw, targetH / vh);
  const sw = targetW / scale;
  const sh = targetH / scale;
  return { sx: (vw - sw) / 2, sy: (vh - sh) / 2, sw, sh };
}

/** 把摄像头当前画面画到画布，并叠加最近一次响应框。 */
function drawVideoFrame(canvas: HTMLCanvasElement, video: HTMLVideoElement, detections: ReturnType<typeof syntheticFrame>) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 640;
  const height = Math.round((width * 9) / 16);
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const { sx, sy, sw, sh } = coverSource(video, width, height);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, width, height);

  ctx.font = "11px ui-monospace, monospace";
  detections.forEach((box) => {
    const x = box.x * width;
    const y = box.y * height;
    const w = box.w * width;
    const h = box.h * height;
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = BOX_COLOR;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(x + 0.5, y + 0.5, w, h);
    ctx.setLineDash([]);
    const tag = `${box.label} ${box.score.toFixed(2)}`;
    const tagWidth = ctx.measureText(tag).width + 8;
    ctx.fillStyle = "rgba(8, 47, 73, 0.85)";
    ctx.fillRect(x, Math.max(0, y - 15), tagWidth, 15);
    ctx.fillStyle = "#a5f3fc";
    ctx.fillText(tag, x + 4, Math.max(10, y - 4));
  });
}

/** 取摄像头画面同尺寸缩略图，供帧差运动检测使用。 */
function grabCameraPixels(video: HTMLVideoElement): Uint8ClampedArray | null {
  if (!cameraScratch) {
    cameraScratch = document.createElement("canvas");
    cameraScratch.width = CAM_W;
    cameraScratch.height = CAM_H;
  }
  const ctx = cameraScratch.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  const { sx, sy, sw, sh } = coverSource(video, CAM_W, CAM_H);
  ctx.clearRect(0, 0, CAM_W, CAM_H);
  ctx.drawImage(video, sx, sy, sw, sh, 0, 0, CAM_W, CAM_H);
  return ctx.getImageData(0, 0, CAM_W, CAM_H).data;
}

export default function LiveDetectLab({ meta }: { meta: CaseMeta }) {
  const camera = useCamera();
  const cameraLive = camera.status === "live";
  const [running, setRunning] = useState(true);
  const [inferenceMs, setInferenceMs] = useState(160);
  const [minIntervalMs, setMinIntervalMs] = useState(80);
  const [sourceFps, setSourceFps] = useState(30);
  const [detections, setDetections] = useState<ReturnType<typeof syntheticFrame>>([]);
  const [metrics, setMetrics] = useState<StreamMetrics>(EMPTY_METRICS);
  const [latencySeries, setLatencySeries] = useState<number[]>([]);
  const [responseFrame, setResponseFrame] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameRef = useRef(0);
  const detectionRef = useRef<ReturnType<typeof syntheticFrame>>([]);
  const previousGrayRef = useRef<Uint8ClampedArray | null>(null);
  const latestBoxesRef = useRef<ReturnType<typeof syntheticFrame>>([]);

  const reset = useCallback(() => {
    frameRef.current = 0;
    detectionRef.current = [];
    setDetections([]);
    setMetrics(EMPTY_METRICS);
    setLatencySeries([]);
    setResponseFrame(0);
  }, []);

  useEffect(() => {
    if (!running) return;
    if (!cameraLive) {
      // 退出摄像头模式时清空参照帧，避免下次开启时用旧画面做差分
      previousGrayRef.current = null;
      latestBoxesRef.current = [];
    }
    const controller = new BackpressureController({ minIntervalMs, windowSize: 60 });
    const canvas = canvasRef.current;
    let raf = 0;
    let timer: number | null = null;
    let lastFrameAt = -Infinity;
    let lastPush = 0;
    let disposed = false;

    const publish = () => {
      setMetrics(controller.snapshot());
      setDetections(detectionRef.current);
    };

    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      const video = camera.videoRef.current;
      if (cameraLive && video && video.readyState >= 2) {
        drawVideoFrame(canvas!, video, detectionRef.current);
      } else {
        const scene = syntheticFrame(frameRef.current);
        if (canvas) drawScene(canvas, scene, detectionRef.current);
      }

      if (now - lastFrameAt < 1000 / sourceFps) return;
      lastFrameAt = now;
      frameRef.current += 1;
      controller.seeFrame(now);

      // 摄像头模式：每次采样做一次帧差，得到真实运动区域（不是模型推理）
      if (cameraLive && video && video.readyState >= 2) {
        const gray = grabCameraPixels(video);
        if (gray) {
          latestBoxesRef.current = motionBoxes(previousGrayRef.current, gray, CAM_W, CAM_H, {
            cellSize: 8,
            pixelThreshold: 24,
            cellRatio: 0.16,
            minCells: 2,
            maxBoxes: 6,
          }).map((box) => ({ ...box, label: "运动区域" }));
          previousGrayRef.current = gray;
        }
      }

      const decision = controller.tryDispatch(now);
      if (decision.action === "dispatch") {
        const latency = Math.round(inferenceMs * (0.85 + Math.random() * 0.3));
        const frame = frameRef.current;
        const cameraBoxes = cameraLive ? [...latestBoxesRef.current] : null;
        timer = window.setTimeout(() => {
          timer = null;
          if (disposed) return;
          const boxes = cameraBoxes ?? jitterDetections(syntheticFrame(frame), frame);
          detectionRef.current = boxes;
          controller.complete(performance.now(), latency);
          setResponseFrame(frame);
          setDetections(boxes);
          setLatencySeries((previous) => [...previous.slice(-59), latency]);
          setMetrics(controller.snapshot());
        }, latency);
        return;
      }

      controller.recordDrop(decision.reason);
      if (now - lastPush > 200) {
        lastPush = now;
        publish();
      }
    };

    raf = requestAnimationFrame(loop);
    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [running, inferenceMs, minIntervalMs, sourceFps, cameraLive]);

  const labels = countLabels(detections);
  const processedRatio = metrics.seenFrames > 0 ? metrics.processedFrames / metrics.seenFrames : 0;
  const sparkline = latencySeries.length > 1 ? latencySeries : [];
  const sparkMax = Math.max(1, ...sparkline);
  const sparkPoints = sparkline
    .map((value, index) => `${(index / Math.max(1, sparkline.length - 1)) * 100},${100 - (value / sparkMax) * 92}`)
    .join(" ");

  const tiles = [
    { label: "源帧率", value: `${metrics.sourceFps.toFixed(1)} fps` },
    { label: "处理帧率", value: `${metrics.processedFps.toFixed(1)} fps` },
    { label: "平均延迟", value: `${Math.round(metrics.latency.avg)} ms` },
    { label: "p95 延迟", value: `${Math.round(metrics.latency.p95)} ms` },
    { label: "丢弃帧", value: `${metrics.droppedFrames}` },
    { label: "丢弃率", value: `${(metrics.dropRate * 100).toFixed(0)}%` },
  ];

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px]">
        <section className="space-y-3">
          <div className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-950 dark:border-slate-700">
            <canvas ref={canvasRef} className="block aspect-video w-full" />
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
            <span
              className={`rounded-full px-2 py-0.5 ${
                cameraLive
                  ? "bg-rose-50 text-rose-700 dark:bg-rose-900/30 dark:text-rose-300"
                  : "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300"
              }`}
            >
              {cameraLive ? "摄像头 · 帧差运动区域（非模型推理）" : "合成场景 · 模拟时延"}
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
              虚线框 = 最近一次响应（第 {responseFrame} 帧）
            </span>
            <span className="rounded-full bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
              在途 {metrics.processedFrames + metrics.droppedFrames}/{metrics.seenFrames}
            </span>
            <button
              type="button"
              onClick={() => (cameraLive ? camera.stop() : void camera.start())}
              aria-pressed={cameraLive}
              className={`ml-auto rounded-lg border px-3 py-1 text-xs font-medium transition-colors ${
                cameraLive
                  ? "border-rose-300 text-rose-600 hover:border-rose-400 dark:border-rose-800 dark:text-rose-300"
                  : "border-slate-200 text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
              }`}
            >
              {camera.status === "starting" ? "正在打开…" : cameraLive ? "关闭摄像头" : "打开摄像头"}
            </button>
            <button
              type="button"
              onClick={() => setRunning((value) => !value)}
              className="rounded-lg border border-slate-200 px-3 py-1 text-xs font-medium text-slate-600 transition-colors hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
            >
              {running ? "暂停采集" : "继续采集"}
            </button>
            <button
              type="button"
              onClick={reset}
              className="rounded-lg border border-slate-200 px-3 py-1 text-xs text-slate-500 transition-colors hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
            >
              重置统计
            </button>
            {camera.message && (
              <p className="w-full text-[11px] text-rose-500 dark:text-rose-300">{camera.message}</p>
            )}
            <video ref={camera.videoRef} muted playsInline className="hidden" />
          </div>
          {cameraLive && (
            <p className="rounded-lg bg-rose-50/60 px-3 py-2 text-[11px] leading-relaxed text-rose-700 dark:bg-rose-900/20 dark:text-rose-300">
              摄像头模式下画面来自本机设备，检测框由「相邻帧差分 + 网格连通域」实时算出，因此只表示画面中发生变化的区域，不是目标检测模型的识别结果；背压与丢帧逻辑保持不变。画面不上传服务器。
            </p>
          )}

          <div className="grid gap-3 sm:grid-cols-2">
            <label className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900">
              <span className="flex items-center justify-between text-slate-600 dark:text-slate-300">
                单帧推理耗时 <b className="font-mono">{inferenceMs} ms</b>
              </span>
              <input
                type="range"
                min={40}
                max={600}
                step={10}
                value={inferenceMs}
                onChange={(event) => setInferenceMs(Number(event.target.value))}
                className="mt-2 w-full"
              />
              <span className="mt-1 block text-[11px] text-slate-400">模拟一次往返；超过 33 ms 就开始丢帧。</span>
            </label>
            <label className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900">
              <span className="flex items-center justify-between text-slate-600 dark:text-slate-300">
                服务端最小间隔 <b className="font-mono">{minIntervalMs} ms</b>
              </span>
              <input
                type="range"
                min={0}
                max={300}
                step={10}
                value={minIntervalMs}
                onChange={(event) => setMinIntervalMs(Number(event.target.value))}
                className="mt-2 w-full"
              />
              <span className="mt-1 block text-[11px] text-slate-400">返回后强制空闲，超时请求直接回 throttled，不排队。</span>
            </label>
            <label className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-900 sm:col-span-2">
              <span className="flex items-center justify-between text-slate-600 dark:text-slate-300">
                源帧率 <b className="font-mono">{sourceFps} fps</b>
              </span>
              <input
                type="range"
                min={10}
                max={60}
                step={1}
                value={sourceFps}
                onChange={(event) => setSourceFps(Number(event.target.value))}
                className="mt-2 w-full"
              />
            </label>
          </div>
        </section>

        <aside className="space-y-3">
          <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">滚动指标</p>
            <div className="mt-2 grid grid-cols-2 gap-2">
              {tiles.map((tile) => (
                <div key={tile.label} className="rounded-lg bg-slate-50 px-2.5 py-1.5 dark:bg-slate-800/60">
                  <p className="text-[11px] text-slate-400">{tile.label}</p>
                  <p className="font-mono text-sm font-semibold text-slate-700 dark:text-slate-200">{tile.value}</p>
                </div>
              ))}
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
              所有指标来自本地 60 帧滑动窗口与累计计数（延迟为模拟时延的真实计时），不是模型精度。
              丢弃原因：在途 {metrics.throttledByFlight} 次 · 最小间隔 {metrics.throttledByInterval} 次。
            </p>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">延迟曲线</p>
              <span className="text-[11px] text-slate-400">最近 {sparkline.length} 次</span>
            </div>
            {sparkline.length > 1 ? (
              <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="mt-2 h-20 w-full">
                <polyline points={sparkPoints} fill="none" stroke="#22d3ee" strokeWidth="1.6" />
              </svg>
            ) : (
              <p className="mt-2 text-xs text-slate-400">等待第一次响应…</p>
            )}
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>均 {Math.round(metrics.latency.avg)} ms</span>
              <span>峰值 {Math.round(metrics.latency.max)} ms</span>
            </div>
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">当前结果类别</p>
            <ul className="mt-2 space-y-1 text-xs text-slate-600 dark:text-slate-300">
              {labels.map((item) => (
                <li key={item.label} className="flex items-center gap-2">
                  <span className="w-20 truncate">{item.label}</span>
                  <span className="flex-1">
                    <span className="block h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <span className="block h-full rounded-full bg-brand-400" style={{ width: `${Math.max(8, (item.count / Math.max(1, labels[0]?.count ?? 1)) * 100)}%` }} />
                    </span>
                  </span>
                  <span className="font-mono text-[11px] text-slate-400">{item.count}</span>
                </li>
              ))}
              {labels.length === 0 && <li className="text-slate-400">尚无响应结果</li>}
            </ul>
          </section>

          <section className="rounded-2xl border border-amber-200 bg-amber-50/70 px-3 py-2 text-[11px] leading-relaxed text-amber-800 dark:border-amber-900/60 dark:bg-amber-900/20 dark:text-amber-200">
            处理进度 {Math.round(processedRatio * 100)}%：延迟越大，丢的旧帧越多，但队列长度始终为 0。
            三种策略对比：丢旧帧保实时、排队保完整（延迟累积）、拒绝保稳定（吞吐下降）。
          </section>
        </aside>
      </div>
    </CaseFrame>
  );
}
