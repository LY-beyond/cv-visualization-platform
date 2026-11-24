/**
 * 分割 3D 特征空间实验室：K-Means / 图割 / 分水岭，像素投到 RGB 立方体中。
 * 覆盖案例：kmeans_seg、graph_cut、watershed，用 meta.id 决定默认方法。
 */

import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";

import type { CaseMeta, CaseOutput } from "../../api/types";
import { api, ApiError } from "../../api/client";
import { useExperimentSnapshot } from "../../experiments/LabRuntime";
import { createRunId, type ExperimentSnapshotInput } from "../../experiments/types";
import CaseFrame from "../CaseFrame";
import CaseResult from "../CaseResult";
import { LabPanel, PlaybackBar, ProbeCard, Segmented, SliderRow, Stat, StepStrip } from "./shared/labUi";
import {
  drawSyntheticImage,
  imageToGrayscale,
  loadImageFile,
  sobelGradients,
} from "./shared/imageUtil";
import { clusterColor } from "./shared/vizPalette";
import {
  paintLabels,
  runGraphCut,
  runKMeans,
  runWatershed,
  type GraphCutResult,
  type KMeansResult,
  type WatershedResult,
} from "./seg/segAlgorithms";
import { createSegScene, type SegSceneHandle } from "./seg/segScene";
import { getSeedLists, mapPointerToGrid, seedsEqual, useSeedBrush, type GridPoint } from "./seg/useSeedBrush";

type SegMethod = "kmeans" | "graphcut" | "watershed";

const WORK_W = 96;
const WORK_H = 72;
const SRC_W = 360;
const SRC_H = 270;

const METHOD_DEFAULT: Record<string, SegMethod> = {
  kmeans_seg: "kmeans",
  graph_cut: "graphcut",
  watershed: "watershed",
};

export default function Segmentation3DLab({ meta }: { meta: CaseMeta }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<SegSceneHandle | null>(null);
  const sourceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const workCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const seedCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const segCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const activePointerRef = useRef<number | null>(null);

  const [method, setMethod] = useState<SegMethod>(() => METHOD_DEFAULT[meta.id] ?? "kmeans");
  const [k, setK] = useState(4);
  const [useXY, setUseXY] = useState(false);
  const [randomInit, setRandomInit] = useState(false);
  const [snapshotIndex, setSnapshotIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [lambda, setLambda] = useState(14);
  const [imageVersion, setImageVersion] = useState(0);
  const [probeCluster, setProbeCluster] = useState<number | null>(null);
  const [imageName, setImageName] = useState("合成示例");
  const [graphRun, setGraphRun] = useState<{ result: GraphCutResult; lambda: number; seeds: Uint8Array } | null>(null);
  const [graphError, setGraphError] = useState("");
  const [grabEngine, setGrabEngine] = useState<"browser" | "backend">("browser");
  const [backendGrab, setBackendGrab] = useState<CaseOutput | null>(null);
  const [backendGrabError, setBackendGrabError] = useState("");
  const [backendGrabRunning, setBackendGrabRunning] = useState(false);
  const backendRunId = useRef(0);

  const {
    seeds,
    counts: seedCounts,
    canUndo,
    mode: brushMode,
    setMode: setBrushMode,
    radius: brushRadius,
    setRadius: setBrushRadius,
    beginStroke,
    continueStroke,
    endStroke,
    cancelStroke,
    undo,
    clear,
    resetPreset,
  } = useSeedBrush(WORK_W, WORK_H);

  // 切换方法或图像时重建场景，避免无图割结果时残留旧点云。
  useEffect(() => {
    if (!mountRef.current) return;
    const scene = createSegScene(mountRef.current);
    scene.onPickCluster((c) => setProbeCluster(c));
    sceneRef.current = scene;
    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, [imageVersion, method]);

  // 初始化合成图
  const paintSource = useCallback(() => {
    const canvas = sourceCanvasRef.current;
    if (!canvas) return;
    drawSyntheticImage(canvas, "shapes");
    resetPreset();
    setGraphRun(null);
    setGraphError("");
    backendRunId.current += 1;
    setBackendGrab(null);
    setBackendGrabError("");
    setImageVersion((v) => v + 1);
  }, [resetPreset]);

  useEffect(() => {
    paintSource();
  }, [paintSource]);

  // 上传图片
  const onUpload = useCallback(
    async (file: File) => {
      try {
        const img = await loadImageFile(file);
        const canvas = sourceCanvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.fillStyle = "#eef2ff";
        ctx.fillRect(0, 0, SRC_W, SRC_H);
        const scale = Math.min(SRC_W / img.width, SRC_H / img.height);
        const dw = img.width * scale;
        const dh = img.height * scale;
        ctx.drawImage(img, (SRC_W - dw) / 2, (SRC_H - dh) / 2, dw, dh);
        resetPreset();
        setGraphRun(null);
        setGraphError("");
        backendRunId.current += 1;
        setBackendGrab(null);
        setBackendGrabError("");
        setImageName(file.name);
        setImageVersion((v) => v + 1);
      } catch {
        setImageName("图片加载失败");
      }
    },
    [resetPreset],
  );

  // 把 source 下采样到 work，得到 rgba
  const work = useMemo(() => {
    const source = sourceCanvasRef.current;
    if (!source || imageVersion === 0) return null;
    const workCanvas = document.createElement("canvas");
    workCanvas.width = WORK_W;
    workCanvas.height = WORK_H;
    const wctx = workCanvas.getContext("2d");
    if (!wctx) return null;
    wctx.drawImage(source, 0, 0, SRC_W, SRC_H, 0, 0, WORK_W, WORK_H);
    const rgba = wctx.getImageData(0, 0, WORK_W, WORK_H).data;
    return { rgba, width: WORK_W, height: WORK_H };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const kmeansResult: KMeansResult | null = useMemo(() => {
    if (!work || method !== "kmeans") return null;
    return runKMeans(work.rgba, work.width, work.height, k, useXY, 0.6, 30, randomInit);
  }, [work, method, k, useXY, randomInit]);

  const graphCutResult = graphRun?.result ?? null;
  const graphDirty = graphRun !== null && (graphRun.lambda !== lambda || !seedsEqual(graphRun.seeds, seeds));
  const foregroundPixels = useMemo(
    () => graphCutResult ? graphCutResult.labels.reduce((sum, label) => sum + label, 0) : 0,
    [graphCutResult],
  );
  const foregroundRatio = graphCutResult ? foregroundPixels / graphCutResult.labels.length : null;

  const runCurrentGraphCut = () => {
    if (!work) {
      setGraphError("图像尚未准备好，请稍后重试。");
      return;
    }
    const { objectSeeds, bgSeeds } = getSeedLists(seeds);
    if (objectSeeds.length === 0 || bgSeeds.length === 0) {
      setGraphError("无效种子：前景和背景都至少需要 1 个种子，请使用画笔补充或恢复默认预设。");
      return;
    }
    const result = runGraphCut(work.rgba, work.width, work.height, objectSeeds, bgSeeds, lambda);
    setGraphRun({ result, lambda, seeds: new Uint8Array(seeds) });
    setGraphError("");
  };

  const runBackendGrabCut = async () => {
    const source = sourceCanvasRef.current;
    if (!source || backendGrabRunning) return;
    const { objectSeeds, bgSeeds } = getSeedLists(seeds);
    if (objectSeeds.length === 0 || bgSeeds.length === 0) {
      setBackendGrabError("无效种子：前景和背景都至少需要 1 个种子，请补充画笔或恢复默认预设。");
      return;
    }
    const request = ++backendRunId.current;
    setBackendGrabRunning(true);
    setBackendGrabError("");
    try {
      const left = source.toDataURL("image/png").split(",")[1];
      const maskCanvas = document.createElement("canvas");
      maskCanvas.width = SRC_W;
      maskCanvas.height = SRC_H;
      const mctx = maskCanvas.getContext("2d");
      if (!mctx) throw new Error("无法创建种子掩码画布");
      const maskImage = mctx.createImageData(SRC_W, SRC_H);
      for (let y = 0; y < SRC_H; y += 1) {
        const sy = Math.min(WORK_H - 1, Math.floor((y * WORK_H) / SRC_H));
        for (let x = 0; x < SRC_W; x += 1) {
          const sx = Math.min(WORK_W - 1, Math.floor((x * WORK_W) / SRC_W));
          const value = seeds[sy * WORK_W + sx];
          const offset = (y * SRC_W + x) * 4;
          maskImage.data[offset] = value;
          maskImage.data[offset + 1] = value;
          maskImage.data[offset + 2] = value;
          maskImage.data[offset + 3] = 255;
        }
      }
      mctx.putImageData(maskImage, 0, 0);
      const mask = maskCanvas.toDataURL("image/png").split(",")[1];
      const output = await api.cases.execute("graph_cut", {
        params: { method: "grabcut", iterations: 5 },
        inputs: { left, mask },
      });
      if (backendRunId.current !== request) return;
      setBackendGrab(output);
    } catch (error) {
      if (backendRunId.current !== request) return;
      setBackendGrab(null);
      setBackendGrabError(error instanceof ApiError ? error.message : "后端 GrabCut 运行失败，请检查后端服务是否可用。");
    } finally {
      if (backendRunId.current === request) setBackendGrabRunning(false);
    }
  };

  const watershedResult: WatershedResult | null = useMemo(() => {
    if (!work || method !== "watershed") return null;
    const image = new ImageData(new Uint8ClampedArray(work.rgba), work.width, work.height);
    const gray = imageToGrayscale(image);
    const field = sobelGradients(gray.data, work.width, work.height);
    return runWatershed(field.mag, work.width, work.height);
  }, [work, method]);

  const totalSteps = kmeansResult ? kmeansResult.snapshots.length : 1;

  // 同步 3D 场景
  useEffect(() => {
    if (!work || !sceneRef.current) return;
    if (method === "kmeans" && kmeansResult) {
      sceneRef.current.showKMeans(work.rgba, work.width, work.height, kmeansResult, snapshotIndex);
    } else if (method === "graphcut" && graphCutResult) {
      sceneRef.current.showGraphCut(work.rgba, work.width, work.height, graphCutResult);
    } else if (method === "watershed" && watershedResult) {
      sceneRef.current.showWatershed(work.rgba, work.width, work.height, watershedResult);
    }
  }, [work, method, kmeansResult, graphCutResult, watershedResult, snapshotIndex]);

  // 画笔只更新种子预览，不在这里运行图割。
  useEffect(() => {
    const canvas = seedCanvasRef.current;
    const source = sourceCanvasRef.current;
    if (method !== "graphcut" || !canvas || !source) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    ctx.globalAlpha = 0.55;
    paintLabels(ctx, seeds, WORK_W, WORK_H, canvas.width, canvas.height, (label) => (
      label === 1 ? "#10b981" : label === 2 ? "#ef4444" : "transparent"
    ));
    ctx.globalAlpha = 1;
  }, [imageVersion, method, seeds]);

  // 绘制 2D 分割叠层
  useEffect(() => {
    const canvas = segCanvasRef.current;
    const source = sourceCanvasRef.current;
    if (!canvas || !source) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (method === "graphcut" && !graphCutResult) ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    if (method === "kmeans" && kmeansResult) {
      const snap = kmeansResult.snapshots[Math.min(snapshotIndex, kmeansResult.snapshots.length - 1)];
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 0.55;
      paintLabels(ctx, snap.labels, WORK_W, WORK_H, canvas.width, canvas.height, (l) => clusterColor(l));
      ctx.globalAlpha = 1;
    } else if (method === "graphcut" && graphCutResult) {
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 0.4;
      paintLabels(ctx, graphCutResult.labels, WORK_W, WORK_H, canvas.width, canvas.height, (l) => (l ? "#10b981" : "#64748b"));
      ctx.globalAlpha = 1;
      // 割线高亮
      const sx = canvas.width / WORK_W;
      const sy = canvas.height / WORK_H;
      ctx.fillStyle = "#ef4444";
      for (let i = 0; i < graphCutResult.boundary.length; i += 1) {
        if (!graphCutResult.boundary[i]) continue;
        ctx.fillRect((i % WORK_W) * sx, Math.floor(i / WORK_W) * sy, Math.ceil(sx), Math.ceil(sy));
      }
    } else if (method === "watershed" && watershedResult) {
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 0.3;
      paintLabels(ctx, watershedResult.labels, WORK_W, WORK_H, canvas.width, canvas.height, (l) => (l < 0 ? "transparent" : clusterColor(l)));
      ctx.globalAlpha = 1;
      const sx = canvas.width / WORK_W;
      const sy = canvas.height / WORK_H;
      ctx.fillStyle = "#0f172a";
      for (let i = 0; i < watershedResult.boundary.length; i += 1) {
        if (!watershedResult.boundary[i]) continue;
        ctx.fillRect((i % WORK_W) * sx, Math.floor(i / WORK_W) * sy, Math.ceil(sx), Math.ceil(sy));
      }
    }
  }, [method, kmeansResult, graphCutResult, watershedResult, snapshotIndex, imageVersion]);

  // K-Means 播放
  useEffect(() => {
    if (!playing || method !== "kmeans" || !kmeansResult) return;
    const timer = window.setInterval(() => {
      setSnapshotIndex((prev) => (prev + 1) % kmeansResult.snapshots.length);
    }, Math.max(280, 1000 / speed));
    return () => window.clearInterval(timer);
  }, [playing, method, speed, kmeansResult]);

  // 切换方法时重置
  const changeMethod = (next: SegMethod) => {
    cancelStroke();
    activePointerRef.current = null;
    setMethod(next);
    setPlaying(false);
    setSnapshotIndex(0);
    setProbeCluster(null);
  };

  const currentSnap = kmeansResult ? kmeansResult.snapshots[Math.min(snapshotIndex, kmeansResult.snapshots.length - 1)] : null;

  const steps = kmeansResult
    ? kmeansResult.snapshots.map((_, i) => ({ title: `第 ${i + 1} 轮` }))
    : [{ title: "结果" }];

  const experimentSnapshot = useMemo<ExperimentSnapshotInput | null>(() => {
    if (method === "kmeans" && !kmeansResult) return null;
    if (method === "watershed" && !watershedResult) return null;
    if (method === "graphcut" && grabEngine === "backend") {
      if (!backendGrab && !backendGrabError) return null;
    } else if (method === "graphcut" && (!graphCutResult || graphDirty) && !graphError) {
      return null;
    }
    const backendMode = method === "graphcut" && grabEngine === "backend" && Boolean(backendGrab);
    const startedAt = Date.now();
    const last = kmeansResult?.snapshots[kmeansResult.snapshots.length - 1];
    return {
      caseName: meta.name,
      runId: createRunId(meta.id),
      algorithm: method === "kmeans"
        ? "浏览器 K-Means 像素聚类"
        : method === "graphcut"
          ? (backendMode ? "后端 OpenCV GrabCut（GMM + 迭代最小割）" : "浏览器 Dinic 最小割")
          : "浏览器梯度分水岭",
      algorithmVersion: "stage2-v1",
      executionSource: backendMode ? "backend" : "frontend",
      inputSource: imageName === "合成示例" ? "synthetic" : "upload",
      parameters: { method, k, useXY, randomInit, lambda, imageName, workWidth: WORK_W, workHeight: WORK_H },
      metrics: {
        iterations: kmeansResult?.snapshots.length ?? null,
        clusters: method === "kmeans" ? k : null,
        meanDistance: last?.distance ?? null,
        centerMovement: last?.movement ?? null,
        foregroundRatio,
        foregroundSeeds: seedCounts.foreground,
        backgroundSeeds: seedCounts.background,
        graphDirty,
        ...(backendMode
          ? { backendForegroundRatio: backendGrab ? String(backendGrab.metrics?.["前景像素占比"] ?? "") : null }
          : {}),
      },
      steps: method === "kmeans"
        ? kmeansResult!.snapshots.map((item) => ({ title: `第 ${item.iter} 轮`, description: `中心移动 ${item.movement.toFixed(3)}，平均距离 ${item.distance.toFixed(3)}。` }))
        : method === "graphcut"
          ? [{ title: "显式最小割运行", description: graphError || `lambda=${graphRun?.lambda ?? lambda}，前景占比 ${foregroundRatio === null ? "—" : foregroundRatio.toFixed(3)}。` }]
          : [{ title: "分水岭", description: "基于当前灰度梯度执行分水岭区域划分。" }],
      status: graphError || backendGrabError ? "failed" : "succeeded",
      groundTruth: { available: false, label: "交互分割没有像素级真值，不计算分割准确率" },
      seed: method === "kmeans" && !randomInit ? 0 : undefined,
      startedAt,
      finishedAt: startedAt,
      message: graphError || backendGrabError || "浏览器分割计算完成。",
    };
  }, [backendGrab, backendGrabError, foregroundRatio, grabEngine, graphCutResult, graphDirty, graphError, graphRun?.lambda, imageName, k, kmeansResult, lambda, meta.id, meta.name, method, randomInit, seedCounts.background, seedCounts.foreground, useXY, watershedResult]);
  useExperimentSnapshot(experimentSnapshot);

  const gridPointFromPointer = (event: ReactPointerEvent<HTMLCanvasElement>): GridPoint | null => (
    mapPointerToGrid(event.clientX, event.clientY, event.currentTarget.getBoundingClientRect(), WORK_W, WORK_H)
  );

  const onSeedPointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (event.button !== 0 || activePointerRef.current !== null) return;
    const point = gridPointFromPointer(event);
    if (!point) return;
    event.preventDefault();
    activePointerRef.current = event.pointerId;
    event.currentTarget.setPointerCapture(event.pointerId);
    beginStroke(point);
  };

  const onSeedPointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (activePointerRef.current !== event.pointerId) return;
    event.preventDefault();
    const point = gridPointFromPointer(event);
    if (point) continueStroke(point);
  };

  const onSeedPointerUp = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (activePointerRef.current !== event.pointerId) return;
    event.preventDefault();
    const point = gridPointFromPointer(event);
    if (point) continueStroke(point);
    endStroke();
    activePointerRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const onSeedPointerCancel = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (activePointerRef.current !== event.pointerId) return;
    cancelStroke();
    activePointerRef.current = null;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const onSeedLostPointerCapture = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (activePointerRef.current !== event.pointerId) return;
    endStroke();
    activePointerRef.current = null;
  };

  return (
    <CaseFrame meta={meta}>
      <div className="grid min-w-0 gap-4 lg:grid-cols-[290px_minmax(0,1fr)]">
        <div className="min-w-0 space-y-3">
          <LabPanel title="方法">
            <Segmented<SegMethod>
              value={method}
              onChange={changeMethod}
              options={[
                { value: "kmeans", label: "K-Means" },
                { value: "graphcut", label: "图割" },
                { value: "watershed", label: "分水岭" },
              ]}
            />
          </LabPanel>

          {method === "kmeans" && (
            <LabPanel title="K-Means 参数">
              <div className="space-y-2.5">
                <SliderRow label="簇数 K" value={k} min={2} max={8} onChange={(v) => { setK(v); setSnapshotIndex(0); }} />
                <label className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                  <input type="checkbox" checked={useXY} onChange={(e) => { setUseXY(e.target.checked); setSnapshotIndex(0); }} className="h-3 w-3" />
                  加入 XY 空间项（空间近邻更易聚在一起）
                </label>
                <label className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                  <input type="checkbox" checked={randomInit} onChange={(e) => { setRandomInit(e.target.checked); setSnapshotIndex(0); }} className="h-3 w-3" />
                  随机初始化簇心
                </label>
              </div>
            </LabPanel>
          )}

          {method === "graphcut" && (
            <>
              <LabPanel title="图割种子与参数" hint="画笔只修改种子预览；点击“运行图割”后才会计算新结果。">
                <div className="space-y-2.5">
                  <Segmented
                    value={brushMode}
                    onChange={setBrushMode}
                    label="种子画笔"
                    options={[
                      { value: "foreground", label: "前景" },
                      { value: "background", label: "背景" },
                      { value: "erase", label: "擦除" },
                    ]}
                  />
                  <SliderRow label="画笔半径（工作像素）" value={brushRadius} min={1} max={12} onChange={setBrushRadius} />
                  <SliderRow label="平滑项 λ" value={lambda} min={2} max={40} onChange={setLambda} hint="λ 越大，分割边界越平滑、越倾向大块区域；调整后需重新运行" />
                  <div className="flex flex-wrap gap-1.5">
                    <button type="button" onClick={resetPreset} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                      默认预设
                    </button>
                    <button type="button" onClick={undo} disabled={!canUndo} aria-label="撤销上一步种子编辑" className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300">
                      撤销
                    </button>
                    <button type="button" onClick={clear} aria-label="清空全部种子" className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                      清空
                    </button>
                  </div>
                  <button type="button" onClick={runCurrentGraphCut} disabled={!work} className="w-full rounded-lg bg-brand-600 px-3 py-2 text-xs font-semibold text-white hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50">
                    运行图割
                  </button>
                  <Segmented<"browser" | "backend">
                    label="分割引擎"
                    value={grabEngine}
                    onChange={setGrabEngine}
                    options={[
                      { value: "browser", label: "浏览器最小割" },
                      { value: "backend", label: "后端 GrabCut" },
                    ]}
                  />
                  {grabEngine === "backend" && (
                    <div className="space-y-2">
                      <button type="button" onClick={() => void runBackendGrabCut()} disabled={backendGrabRunning} className="w-full rounded-lg border border-brand-300 px-3 py-2 text-xs font-semibold text-brand-700 hover:bg-brand-50 disabled:cursor-not-allowed disabled:opacity-50 dark:border-brand-700 dark:text-brand-300">
                        {backendGrabRunning ? "后端 GrabCut 运行中…" : "运行后端 GrabCut"}
                      </button>
                      {backendGrabError && <p role="alert" className="text-[11px] leading-relaxed text-rose-600 dark:text-rose-400">{backendGrabError}</p>}
                      <p className="text-[10px] leading-relaxed text-slate-400">仅点击运行时发送当前图像与画笔种子；后端走 cv2.grabCut 的 INIT_WITH_MASK，浏览器最小割保留为离线对照。</p>
                    </div>
                  )}
                  <div className="grid grid-cols-2 gap-2">
                    <Stat label="前景种子" value={seedCounts.foreground} />
                    <Stat label="背景种子" value={seedCounts.background} />
                    <Stat label="工作尺寸" value={`${WORK_W} × ${WORK_H}`} />
                    <Stat label="λ" value={lambda} />
                    <Stat label="前景比例" value={foregroundRatio === null ? "未运行" : `${(foregroundRatio * 100).toFixed(1)}%`} />
                  </div>
                  {graphError && <p role="alert" className="text-[11px] leading-relaxed text-rose-600 dark:text-rose-400">{graphError}</p>}
                  <p aria-live="polite" className={`text-[10px] leading-relaxed ${graphDirty ? "text-amber-600 dark:text-amber-400" : "text-slate-400"}`}>
                    {graphRun === null
                      ? "默认预设：中心前景、四角背景。也可直接在下方画布涂抹。"
                      : graphDirty
                        ? "种子或 λ 已修改，当前结果尚未更新，请点击“运行图割”。"
                        : "已按当前种子和 λ 完成图割。"}
                  </p>
                </div>
              </LabPanel>
              <LabPanel title="种子预览（2D）">
                <canvas
                  ref={seedCanvasRef}
                  width={SRC_W}
                  height={SRC_H}
                  aria-label="图割种子编辑画布。拖拽涂抹；也可使用上方按钮恢复预设、撤销或清空。"
                  className="block h-auto w-full max-w-full cursor-crosshair touch-none select-none rounded-lg border border-slate-200 dark:border-slate-700"
                  style={{ touchAction: "none" }}
                  onPointerDown={onSeedPointerDown}
                  onPointerMove={onSeedPointerMove}
                  onPointerUp={onSeedPointerUp}
                  onPointerCancel={onSeedPointerCancel}
                  onLostPointerCapture={onSeedLostPointerCapture}
                />
                <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[10px] text-slate-500 dark:text-slate-400">
                  <span className="flex items-center gap-1"><span aria-hidden="true" className="h-2 w-2 rounded-full bg-emerald-500" />前景种子</span>
                  <span className="flex items-center gap-1"><span aria-hidden="true" className="h-2 w-2 rounded-full bg-red-500" />背景种子</span>
                  <span>拖拽涂抹 · 触摸不会滚动页面</span>
                </div>
              </LabPanel>
            </>
          )}

          {method === "watershed" && (
            <LabPanel title="说明">
              <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                按梯度幅值浸没：局部极小形成汇水盆地，不同盆地相遇处为山脊（黑色边界）。盆地越多表示纹理越细碎。
              </p>
            </LabPanel>
          )}

          <LabPanel title="图像">
            <canvas ref={sourceCanvasRef} width={SRC_W} height={SRC_H} className="hidden" />
            <p className="mb-2 text-[10px] text-slate-400">{imageName}</p>
            <div className="flex gap-2">
              <label className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 hover:text-brand-700 dark:border-slate-700 dark:text-slate-300">
                上传图片
                <input type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) void onUpload(f); }} />
              </label>
              <button type="button" onClick={paintSource} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                重置示例
              </button>
            </div>
            <canvas ref={workCanvasRef} className="hidden" />
          </LabPanel>

          <LabPanel title="分割结果（2D）">
            <canvas ref={segCanvasRef} width={280} height={210} className="block h-auto w-full max-w-full rounded-lg border border-slate-200 dark:border-slate-700" />
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          {method === "kmeans" && (
            <PlaybackBar
              playing={playing}
              onToggle={() => setPlaying((p) => !p)}
              step={snapshotIndex + 1}
              total={totalSteps}
              speed={speed}
              onSpeed={setSpeed}
              onReset={() => { setSnapshotIndex(0); setPlaying(false); }}
              stepLabel="迭代"
            />
          )}

          <div
            className="relative overflow-hidden rounded-xl border border-slate-200 shadow-inner dark:border-slate-700"
            style={{ background: "linear-gradient(180deg,#e9f2ff 0%,#ffffff 52%,#eef2f9 100%)" }}
          >
            <div key={`${method}-${imageVersion}`} ref={mountRef} className="h-[340px] w-full sm:h-[420px] lg:h-[470px]" />
            <div className="pointer-events-none absolute left-3 top-2 text-[10px] text-slate-500">
              拖拽旋转 · 滚轮缩放 · 像素投在 RGB 立方体中 · 点击簇心查看详情
            </div>
            {probeCluster !== null && currentSnap && (
              <ProbeCard
                title={`簇 C${probeCluster + 1}`}
                subtitle={`迭代 ${currentSnap.iter} · 像素数 ${currentSnap.counts[probeCluster]}`}
                formula="\\mu_k \\leftarrow \\frac{1}{|C_k|}\\sum_{x\\in C_k} x"
                fallback="μ_k ← mean(C_k)"
                onClose={() => setProbeCluster(null)}
              >
                <p>中心移动量 movement = {currentSnap.movement.toFixed(3)}（{currentSnap.movement < 0.35 ? "已收敛" : "未收敛"}）</p>
                <p>簇内像素按该中心颜色着色，轨迹线展示中心逐轮移动路径。</p>
                <div className="mt-2 grid grid-cols-2 gap-1">
                  <Stat label="平均距离" value={currentSnap.distance.toFixed(1)} />
                  <Stat label="K" value={k} />
                </div>
              </ProbeCard>
            )}
            {method === "graphcut" && (
              <ProbeCard title="最小割 / 最大流" formula="\\min \\sum_{p\\in S} D_T(p)+\\sum_{p\\in T}D_S(p)+\\lambda\\sum_{(p,q)\\in cut}1" fallback="min-cut energy">
                绿色点 = S 侧（前景），灰色点 = T 侧（背景），红点 = 割线。λ 增大时边界更平滑。
              </ProbeCard>
            )}
            {method === "watershed" && watershedResult && (
              <ProbeCard title="分水岭浸没" formula="L(p) \\leftarrow \\min\\{ L(q): q \\in N(p), g(q)\\le g(p) \\}" fallback="basin labeling">
                检测到 <b>{watershedResult.numBasins}</b> 个汇水盆地；黑色点为山脊（不同盆地分界）。
              </ProbeCard>
            )}
          </div>

          {method === "kmeans" && steps.length > 1 && (
            <StepStrip steps={steps} active={snapshotIndex} onSelect={(i) => { setSnapshotIndex(i); setPlaying(false); }} />
          )}

          <LabPanel title={method === "kmeans" ? `当前迭代 ${currentSnap?.iter ?? 1}` : "当前结果"}>
            {method === "kmeans" && currentSnap ? (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                <Stat label="簇心移动" value={currentSnap.movement.toFixed(3)} />
                <Stat label="平均距离" value={currentSnap.distance.toFixed(1)} />
                <Stat label="最大簇像素" value={Math.max(...currentSnap.counts)} />
                <Stat label="收敛" value={currentSnap.movement < 0.35 ? "是" : "否"} />
              </div>
            ) : method === "graphcut" && graphCutResult ? (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                <Stat label="前景像素" value={foregroundPixels} />
                <Stat label="背景像素" value={graphCutResult.labels.length - foregroundPixels} />
                <Stat label="前景比例" value={`${((foregroundRatio ?? 0) * 100).toFixed(1)}%`} />
                <Stat label="本次 λ" value={graphRun?.lambda ?? lambda} />
              </div>
            ) : method === "graphcut" ? (
              <p className="text-[11px] text-slate-500 dark:text-slate-400">尚未运行图割；编辑种子后点击“运行图割”。</p>
            ) : method === "watershed" && watershedResult ? (
              <div className="grid grid-cols-2 gap-2">
                <Stat label="汇水盆地" value={watershedResult.numBasins} />
                <Stat label="山脊像素" value={watershedResult.boundary.reduce((a, b) => a + b, 0)} />
              </div>
            ) : null}
          </LabPanel>

          {method === "graphcut" && grabEngine === "backend" && (
            <LabPanel title="后端 GrabCut 结果" hint="来源：本机后端 cv2.grabCut，仅本次显式运行">
              {backendGrab ? (
                <CaseResult
                  output={backendGrab}
                  caseId="graph_cut"
                  caseName={meta.name}
                  params={{ method: "grabcut", iterations: 5 }}
                />
              ) : (
                <p className="text-[11px] leading-relaxed text-slate-400">
                  {backendGrabRunning ? "后端正在执行 GMM 迭代与最小割…" : "点击左侧“运行后端 GrabCut”获取结果；浏览器最小割结果仍保留在上方作为对照。"}
                </p>
              )}
            </LabPanel>
          )}
        </div>
      </div>
    </CaseFrame>
  );
}
