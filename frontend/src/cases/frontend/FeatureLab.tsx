/**
 * 特征匹配 / RANSAC 单应 / 图像拼接实时实验室。
 * 覆盖案例：feature_matching、ransac_filter、stitch_preview。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta, CaseOutput } from "../../api/types";
import { api, ApiError } from "../../api/client";
import { useExperimentSnapshot } from "../../experiments/LabRuntime";
import { createRunId, type ExperimentSnapshotInput } from "../../experiments/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import CaseResult from "../CaseResult";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { getImageData, imageToGrayscale, loadImageFile } from "./shared/imageUtil";
import {
  applyH,
  computePanoramaBounds,
  detectAndDescribe,
  matchFeatures,
  ransacHomography,
  stitchPanorama,
  type Match,
  type Matrix3,
} from "./feature/featureAlgorithms";

type FeatureMode = "match" | "ransac" | "stitch";
type InputMode = "synthetic" | "upload";
type UploadSlot = "a" | "b";

interface FeatureFrame {
  canvas: HTMLCanvasElement;
  rgba: Uint8ClampedArray;
  gray: Float32Array;
  width: number;
  height: number;
  source: string;
}

interface FramePair {
  a: FeatureFrame;
  b: FeatureFrame;
}

const IMG_W = 320;
const IMG_H = 240;
const MAX_UPLOAD_DIM = 640;

const METHOD_DEFAULT: Record<string, FeatureMode> = {
  feature_matching: "match",
  ransac_filter: "ransac",
  stitch_preview: "stitch",
};

function makeScene(seed = 5): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = 460;
  canvas.height = IMG_H;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  const grad = ctx.createLinearGradient(0, 0, 460, 0);
  grad.addColorStop(0, "#1e3a8a");
  grad.addColorStop(1, "#831843");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 460, IMG_H);
  let s = seed;
  const rnd = () => {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  const palette = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecdd3", "#a5f3fc", "#ddd6fe"];
  for (let i = 0; i < 14; i += 1) {
    ctx.fillStyle = palette[Math.floor(rnd() * palette.length)];
    const x = rnd() * 460;
    const y = rnd() * IMG_H;
    if (rnd() > 0.5) {
      ctx.beginPath();
      ctx.arc(x, y, 10 + rnd() * 22, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillRect(x, y, 20 + rnd() * 40, 20 + rnd() * 40);
    }
  }
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(20, IMG_H / 2);
  ctx.lineTo(440, IMG_H / 2);
  ctx.stroke();
  return canvas;
}

function frameFromCanvas(canvas: HTMLCanvasElement, source: string): FeatureFrame {
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("无法创建图像处理上下文。 ");
  const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return {
    canvas,
    rgba: image.data,
    gray: imageToGrayscale(image).data,
    width: canvas.width,
    height: canvas.height,
    source,
  };
}

function makeSyntheticFrames(seed: number, shift: number, rot: number): FramePair | null {
  try {
    const scene = makeScene(seed);
    const aCanvas = document.createElement("canvas");
    aCanvas.width = IMG_W;
    aCanvas.height = IMG_H;
    const aCtx = aCanvas.getContext("2d");
    if (!aCtx) return null;
    aCtx.drawImage(scene, 0, 0);

    const bCanvas = document.createElement("canvas");
    bCanvas.width = IMG_W;
    bCanvas.height = IMG_H;
    const bCtx = bCanvas.getContext("2d");
    if (!bCtx) return null;
    bCtx.fillStyle = "#0f172a";
    bCtx.fillRect(0, 0, IMG_W, IMG_H);
    bCtx.translate(IMG_W / 2, IMG_H / 2);
    bCtx.rotate((rot * Math.PI) / 180);
    bCtx.translate(-IMG_W / 2 - shift, -IMG_H / 2);
    bCtx.drawImage(scene, 0, 0);
    return {
      a: frameFromCanvas(aCanvas, `离线合成 A · ${IMG_W}×${IMG_H}`),
      b: frameFromCanvas(bCanvas, `离线合成 B · ${IMG_W}×${IMG_H}`),
    };
  } catch {
    return null;
  }
}

async function frameFromFile(file: File): Promise<FeatureFrame> {
  const image = await loadImageFile(file);
  const originalWidth = image.naturalWidth || image.width;
  const originalHeight = image.naturalHeight || image.height;
  if (!originalWidth || !originalHeight) throw new Error("图片尺寸无效。 ");
  const scale = Math.min(1, MAX_UPLOAD_DIM / Math.max(originalWidth, originalHeight));
  const width = Math.max(1, Math.round(originalWidth * scale));
  const height = Math.max(1, Math.round(originalHeight * scale));
  const data = getImageData(image, width, height);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("无法创建图像处理上下文。 ");
  ctx.putImageData(data, 0, 0);
  const resizeNote = scale < 1 ? `，计算尺寸 ${width}×${height}` : "";
  return {
    canvas,
    rgba: data.data,
    gray: imageToGrayscale(data).data,
    width,
    height,
    source: `本地 ${file.name} · 原图 ${originalWidth}×${originalHeight}${resizeNote}`,
  };
}

function formatMatrixValue(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  return abs >= 10000 || (abs > 0 && abs < 0.001) ? value.toExponential(2) : value.toFixed(4);
}

function MatrixView({ H }: { H: Matrix3 }) {
  return (
    <table className="w-full table-fixed border-collapse font-mono text-[10px] text-slate-600 dark:text-slate-300" aria-label="B 到 A 的 3×3 单应矩阵">
      <tbody>
        {H.map((row, rowIndex) => (
          <tr key={rowIndex}>
            {row.map((value, colIndex) => (
              <td key={colIndex} className="border border-slate-200 px-1 py-1 text-center dark:border-slate-700">{formatMatrixValue(value)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function FeatureLab({ meta }: { meta: CaseMeta }) {
  const matchRef = useRef<HTMLCanvasElement | null>(null);
  const stitchRef = useRef<HTMLCanvasElement | null>(null);
  const uploadRequests = useRef<Record<UploadSlot, number>>({ a: 0, b: 0 });

  const [mode, setMode] = useState<FeatureMode>(() => METHOD_DEFAULT[meta.id] ?? "match");
  const [inputMode, setInputMode] = useState<InputMode>("synthetic");
  const [shift, setShift] = useState(70);
  const [rot, setRot] = useState(0);
  const [ratio, setRatio] = useState(0.75);
  const [thresh, setThresh] = useState(3);
  const [seed, setSeed] = useState(5);
  const [ransacSeed, setRansacSeed] = useState(2026);
  const [uploadedA, setUploadedA] = useState<FeatureFrame | null>(null);
  const [uploadedB, setUploadedB] = useState<FeatureFrame | null>(null);
  const [uploading, setUploading] = useState<Record<UploadSlot, boolean>>({ a: false, b: false });
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadReset, setUploadReset] = useState(0);
  const [engine, setEngine] = useState<"browser" | "backend">("browser");
  const [backendMethod, setBackendMethod] = useState<"orb" | "sift">("orb");
  const [backendOutput, setBackendOutput] = useState<CaseOutput | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [backendRunning, setBackendRunning] = useState(false);
  const backendRequest = useRef(0);

  useEffect(() => () => {
    uploadRequests.current.a += 1;
    uploadRequests.current.b += 1;
    backendRequest.current += 1;
  }, []);

  const runBackend = async () => {
    if (!uploadedA || !uploadedB || backendRunning) return;
    const request = ++backendRequest.current;
    setBackendRunning(true);
    setBackendError(null);
    try {
      const left = uploadedA.canvas.toDataURL("image/png").split(",")[1];
      const right = uploadedB.canvas.toDataURL("image/png").split(",")[1];
      const output = await api.cases.execute(meta.id, {
        params: {
          method: backendMethod,
          ratio,
          max_matches: 80,
          threshold: thresh,
          iterations: 2000,
        },
        inputs: { left, right },
      });
      if (backendRequest.current !== request) return;
      setBackendOutput(output);
    } catch (error) {
      if (backendRequest.current !== request) return;
      setBackendOutput(null);
      setBackendError(error instanceof ApiError ? error.message : "后端运行失败，请检查后端服务是否可用。");
    } finally {
      if (backendRequest.current === request) setBackendRunning(false);
    }
  };

  const syntheticFrames = useMemo(() => makeSyntheticFrames(seed, shift, rot), [shift, rot, seed]);
  const frames: FramePair | null = inputMode === "synthetic"
    ? syntheticFrames
    : uploadedA && uploadedB
      ? { a: uploadedA, b: uploadedB }
      : null;

  const onUpload = async (slot: UploadSlot, file: File) => {
    const request = ++uploadRequests.current[slot];
    setUploading((current) => ({ ...current, [slot]: true }));
    setUploadError(null);
    try {
      const frame = await frameFromFile(file);
      if (uploadRequests.current[slot] !== request) return;
      if (slot === "a") setUploadedA(frame);
      else setUploadedB(frame);
    } catch (error) {
      if (uploadRequests.current[slot] !== request) return;
      const reason = error instanceof Error ? error.message : "图片解码失败。";
      setUploadError(`${slot.toUpperCase()} 图读取失败：${reason}请选择有效的本地图片文件。`);
    } finally {
      if (uploadRequests.current[slot] === request) {
        setUploading((current) => ({ ...current, [slot]: false }));
      }
    }
  };

  const clearUploads = () => {
    uploadRequests.current.a += 1;
    uploadRequests.current.b += 1;
    setUploadedA(null);
    setUploadedB(null);
    setUploading({ a: false, b: false });
    setUploadError(null);
    setBackendOutput(null);
    setBackendError(null);
    setUploadReset((value) => value + 1);
  };

  const swapUploads = () => {
    uploadRequests.current.a += 1;
    uploadRequests.current.b += 1;
    setUploadedA(uploadedB);
    setUploadedB(uploadedA);
    setUploading({ a: false, b: false });
    setUploadError(null);
    setBackendOutput(null);
    setBackendError(null);
    setUploadReset((value) => value + 1);
  };

  const keys = useMemo(() => {
    if (!frames) return { a: [], b: [] };
    return {
      a: detectAndDescribe(frames.a.gray, frames.a.width, frames.a.height, 220),
      b: detectAndDescribe(frames.b.gray, frames.b.width, frames.b.height, 220),
    };
  }, [frames]);
  const matches: Match[] = useMemo(() => matchFeatures(keys.a, keys.b, ratio), [keys, ratio]);
  const ransac = useMemo(
    () => (frames ? ransacHomography(keys.a, keys.b, matches, thresh, 600, ransacSeed) : null),
    [frames, keys, matches, thresh, ransacSeed],
  );
  const H = ransac?.H ?? null;
  const panoramaBounds = useMemo(
    () => (frames && H ? computePanoramaBounds(frames.a.width, frames.a.height, frames.b.width, frames.b.height, H) : null),
    [frames, H],
  );
  const stitch = useMemo(
    () => (mode === "stitch" && frames && H
      ? stitchPanorama(frames.a.rgba, frames.a.width, frames.a.height, frames.b.rgba, frames.b.width, frames.b.height, H)
      : null),
    [mode, frames, H],
  );

  // 绘制两图原始尺寸上的匹配线；不同宽高的图片不需要被强行拉伸到同一尺寸。
  useEffect(() => {
    const canvas = matchRef.current;
    if (!canvas || !frames) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const gap = 24;
    const width = frames.a.width + gap + frames.b.width;
    const height = Math.max(frames.a.height, frames.b.height);
    canvas.width = width;
    canvas.height = height;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, width, height);
    const bOffset = frames.a.width + gap;
    ctx.drawImage(frames.a.canvas, 0, 0);
    ctx.drawImage(frames.b.canvas, bOffset, 0);

    matches.forEach((match, index) => {
      const ka = keys.a[match.a];
      const kb = keys.b[match.b];
      if (!ka || !kb) return;
      const inlier = ransac?.inliers[index] ?? true;
      ctx.strokeStyle = mode === "ransac" ? (inlier ? "#22c55e" : "#ef4444") : "#22d3ee";
      ctx.globalAlpha = mode === "ransac" ? (inlier ? 0.9 : 0.5) : 0.7;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ka.x, ka.y);
      ctx.lineTo(bOffset + kb.x, kb.y);
      ctx.stroke();
    });
    ctx.globalAlpha = 1;

    const drawKeys = (list: typeof keys.a, offsetX: number) => {
      ctx.fillStyle = "#fbbf24";
      for (const key of list) {
        ctx.beginPath();
        ctx.arc(offsetX + key.x, key.y, 2, 0, Math.PI * 2);
        ctx.fill();
      }
    };
    drawKeys(keys.a, 0);
    drawKeys(keys.b, bOffset);
  }, [frames, keys, matches, ransac, mode]);

  useEffect(() => {
    const canvas = stitchRef.current;
    if (!canvas || !stitch) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = stitch.width;
    canvas.height = stitch.height;
    const image = ctx.createImageData(stitch.width, stitch.height);
    image.data.set(stitch.rgba);
    ctx.putImageData(image, 0, 0);
  }, [stitch]);

  const estimatedShift = H ? applyH(H, 0, 0)[0] : NaN;
  const inlierRate = ransac && ransac.total > 0 ? (ransac.inlierCount / ransac.total) * 100 : 0;
  const inlierErrors = ransac?.errors.filter((error, index) => ransac.inliers[index] && Number.isFinite(error)) ?? [];
  const meanInlierError = inlierErrors.length ? inlierErrors.reduce((sum, error) => sum + error, 0) / inlierErrors.length : NaN;
  const missingInput = inputMode === "upload" && !frames
    ? `请先选择${!uploadedA && !uploadedB ? " A、B 两张" : !uploadedA ? " A" : " B"}图片；支持不同尺寸。`
    : null;
  const stitchError = mode === "stitch" && frames && H && !stitch
    ? panoramaBounds
      ? "拼接失败：图像数据无效，或全景超过 400 万像素 / 8192 像素边长限制。"
      : "拼接失败：两图四角投影产生非有限边界，或单应不可逆。"
    : null;
  const failure = uploadError ?? missingInput ?? ransac?.failureReason ?? stitchError;

  const experimentSnapshot = useMemo<ExperimentSnapshotInput>(() => {
    const startedAt = Date.now();
    const succeeded = Boolean(frames) && !uploadError && !missingInput && (
      mode === "match" ? matches.length > 0 : mode === "ransac" ? Boolean(ransac?.H) : Boolean(stitch)
    );
    return {
      caseName: meta.name,
      runId: createRunId(meta.id),
      algorithm: engine === "backend" && backendOutput
        ? `后端 OpenCV ${backendMethod === "orb" ? "ORB" : "SIFT"} + BFMatcher + RANSAC`
        : "浏览器 Harris + 归一化描述符 + RANSAC 单应",
      algorithmVersion: "stage2-v1",
      executionSource: engine === "backend" && backendOutput ? "backend" : "frontend",
      inputSource: inputMode,
      parameters: {
        mode,
        inputMode,
        shift,
        rot,
        ratio,
        thresh,
        sceneSeed: seed,
        ransacSeed,
        inputA: frames?.a.source ?? "未提供",
        inputB: frames?.b.source ?? "未提供",
      },
      metrics: {
        matchCount: matches.length,
        inlierCount: ransac?.inlierCount ?? 0,
        inlierRatio: ransac && ransac.total > 0 ? ransac.inlierCount / ransac.total : 0,
        meanInlierReprojectionError: Number.isFinite(meanInlierError) ? meanInlierError : null,
        estimatedShift,
        panoramaWidth: stitch?.width ?? null,
        panoramaHeight: stitch?.height ?? null,
        ...(engine === "backend" && backendOutput
          ? {
              backendMethod: backendMethod === "orb" ? "ORB" : "SIFT",
              backendMatches: Number(backendOutput.metrics?.["候选匹配"] ?? 0),
            }
          : {}),
      },
      steps: [
        { title: "特征与匹配", description: `Harris 关键点经归一化描述符 Ratio 匹配，得到 ${matches.length} 对候选。` },
        { title: "RANSAC 单应", description: ransac?.H ? `保留 ${ransac.inlierCount} 个内点并重拟合单应。` : failure ?? "单应估计未完成。" },
        { title: "全景融合", description: stitch ? `全景尺寸 ${stitch.width}×${stitch.height}。` : "当前模式不生成全景图。" },
      ],
      status: succeeded ? "succeeded" : "failed",
      groundTruth: inputMode === "synthetic"
        ? { available: true, label: `合成场景已知平移 ${shift}px、旋转 ${rot}°` }
        : { available: false, label: "真实上传图像没有单应或拼接真值" },
      seed: ransacSeed,
      startedAt,
      finishedAt: startedAt,
      message: failure ?? "浏览器实时计算完成。",
    };
  }, [backendMethod, backendOutput, engine, estimatedShift, failure, frames, inputMode, matches.length, meanInlierError, meta.id, meta.name, missingInput, mode, ransac, ransacSeed, ratio, rot, seed, shift, stitch, thresh, uploadError]);
  useExperimentSnapshot(experimentSnapshot);

  return (
    <CaseFrame meta={meta}>
      <div className="grid min-w-0 gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="min-w-0 space-y-3">
          <LabPanel title="模式">
            <Segmented<FeatureMode>
              value={mode}
              onChange={setMode}
              options={[
                { value: "match", label: "特征匹配" },
                { value: "ransac", label: "RANSAC" },
                { value: "stitch", label: "拼接预览" },
              ]}
            />
          </LabPanel>

          <LabPanel title="输入来源">
            <div className="space-y-2.5">
              <Segmented<InputMode>
                label="图像输入来源"
                value={inputMode}
                onChange={setInputMode}
                options={[{ value: "synthetic", label: "合成场景" }, { value: "upload", label: "双图上传" }]}
              />
              {inputMode === "upload" && (
                <div className="space-y-2">
                  {(["a", "b"] as const).map((slot) => (
                    <label key={`${slot}-${uploadReset}`} className="block cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-center text-xs text-slate-600 focus-within:ring-2 focus-within:ring-brand-400 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                      {uploading[slot] ? `正在读取 ${slot.toUpperCase()} 图…` : `选择 ${slot.toUpperCase()} 图`}
                      <input
                        type="file"
                        accept="image/*"
                        className="sr-only"
                        disabled={uploading[slot]}
                        onChange={(event) => {
                          const file = event.currentTarget.files?.[0];
                          if (file) void onUpload(slot, file);
                          event.currentTarget.value = "";
                        }}
                      />
                    </label>
                  ))}
                  <div className="grid grid-cols-2 gap-2">
                    <button type="button" disabled={!uploadedA || !uploadedB} onClick={swapUploads} className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300">交换左右</button>
                    <button type="button" disabled={!uploadedA && !uploadedB} onClick={clearUploads} className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300">清空双图</button>
                  </div>
                  <p className="text-[10px] leading-relaxed text-slate-400">图片仅在当前浏览器内解码计算，不上传、不持久化；长边超过 {MAX_UPLOAD_DIM}px 时等比例缩小。选择后端引擎时，仅在点击运行时发送当前双图。</p>
                </div>
              )}
            </div>
          </LabPanel>

          {inputMode === "upload" && (
            <LabPanel title="计算引擎" hint="浏览器 Harris 与后端 OpenCV 的结果分别标注来源">
              <div className="space-y-2">
                <Segmented<"browser" | "backend">
                  label="特征匹配引擎"
                  value={engine}
                  onChange={setEngine}
                  options={[
                    { value: "browser", label: "浏览器 Harris" },
                    { value: "backend", label: "后端 ORB/SIFT" },
                  ]}
                />
                {engine === "backend" && (
                  <>
                    <Segmented<"orb" | "sift">
                      label="后端检测器"
                      value={backendMethod}
                      onChange={setBackendMethod}
                      options={[
                        { value: "orb", label: "ORB" },
                        { value: "sift", label: "SIFT" },
                      ]}
                    />
                    <button
                      type="button"
                      disabled={!uploadedA || !uploadedB || backendRunning}
                      onClick={() => void runBackend()}
                      className="w-full rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-medium text-white hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {backendRunning ? "后端运行中…" : "运行后端匹配"}
                    </button>
                    <p className="text-[10px] leading-relaxed text-slate-400">后端复用 OpenCV 检测器、BFMatcher、Lowe 比值与 RANSAC，结果只保存在当前内存中。</p>
                  </>
                )}
              </div>
            </LabPanel>
          )}

          {inputMode === "synthetic" && (
            <LabPanel title="合成场景">
              <div className="space-y-2.5">
                <SliderRow label="视图平移 shift" value={shift} min={20} max={140} onChange={setShift} hint="B 相对 A 右移；真值单应为水平平移" />
                <SliderRow label="B 旋转" value={rot} min={-12} max={12} onChange={setRot} suffix="°" hint="加入旋转以验证完整单应" />
                <button type="button" onClick={() => setSeed((value) => value + 1)} className="w-full rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">换场景</button>
              </div>
            </LabPanel>
          )}

          <LabPanel title="匹配与鲁棒估计">
            <div className="space-y-2.5">
              <SliderRow label="Lowe 比值阈值" value={ratio} min={0.5} max={0.95} step={0.05} onChange={setRatio} hint="越小匹配越严格" />
              {mode !== "match" && (
                <>
                  <SliderRow label="RANSAC 重投影阈值" value={thresh} min={1} max={10} onChange={setThresh} suffix="px" hint="内点判定的最大重投影误差" />
                  <label className="flex items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                    RANSAC 随机种子
                    <input
                      type="number"
                      min={0}
                      step={1}
                      value={ransacSeed}
                      onChange={(event) => setRansacSeed(Number(event.target.value))}
                      className="w-24 rounded-md border border-slate-200 bg-white px-2 py-1 font-mono text-slate-700 focus:border-brand-400 focus:outline-none focus:ring-1 focus:ring-brand-400 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                    />
                  </label>
                </>
              )}
            </div>
          </LabPanel>

          <LabPanel title="统计" hint="Harris 角点 + 8×8 零均值单位范数归一化描述子">
            <div className="mb-2 space-y-1 break-all text-[10px] leading-relaxed text-slate-400">
              <p>来源：{inputMode === "synthetic" ? "默认离线合成演示" : "本地双图"}</p>
              <p>A：{frames?.a.source ?? uploadedA?.source ?? "未选择"}</p>
              <p>B：{frames?.b.source ?? uploadedB?.source ?? "未选择"}</p>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <Stat label="A 关键点" value={keys.a.length} />
              <Stat label="B 关键点" value={keys.b.length} />
              <Stat label="匹配数" value={matches.length} />
              <Stat label="RANSAC 内点" value={ransac ? `${ransac.inlierCount}/${ransac.total}` : "-"} />
              <Stat label="内点率" value={ransac?.total ? `${inlierRate.toFixed(1)}%` : "-"} />
              <Stat label="内点平均误差" value={Number.isFinite(meanInlierError) ? `${meanInlierError.toFixed(2)}px` : "-"} />
              <Stat label="全景尺寸" value={panoramaBounds ? `${panoramaBounds.width}×${panoramaBounds.height}` : "-"} />
              {H && <Stat label="估计 H 平移" value={Number.isFinite(estimatedShift) ? `${estimatedShift.toFixed(1)}px` : "非有限"} />}
              {H && inputMode === "synthetic" && <Stat label="真值平移" value={`${shift}px`} />}
            </div>
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          {failure && (
            <p role="alert" className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] leading-relaxed text-amber-800 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200">{failure}</p>
          )}

          {mode !== "stitch" && frames && (
            <div className="max-w-full overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-700">
              <canvas ref={matchRef} className="block h-auto max-w-full" role="img" aria-label="A、B 两图之间的特征匹配连线">两图特征匹配连线图</canvas>
            </div>
          )}
          {mode === "ransac" && frames && (
            <p className="text-[11px] text-slate-500 dark:text-slate-400">绿线 = 最终单应内点，红线 = 外点。随机种子固定时，采样与结果可复现；最终 H 使用全部最佳内点重拟合。</p>
          )}
          {mode === "stitch" && frames && (
            <div className="max-w-full overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-700">
              {stitch ? (
                <canvas ref={stitchRef} className="block h-auto max-w-full" role="img" aria-label="使用有效掩膜融合的全景拼接结果">全景拼接结果</canvas>
              ) : (
                <div className="flex min-h-[240px] items-center justify-center p-4 text-center text-sm text-slate-400">
                  {H ? stitchError ?? "无法生成全景。" : ransac?.failureReason ?? "无法估计单应矩阵。"}
                </div>
              )}
            </div>
          )}

          <LabPanel title="单应 H（B → A）" hint="由重投影一致内点估计；坐标归一化后再执行多点 DLT。">
            {H ? <MatrixView H={H} /> : <p className="text-[11px] text-slate-400">暂无有效 H。{frames ? ransac?.failureReason : "请先提供两张输入图片。"}</p>}
          </LabPanel>

          <LabPanel title={`逐匹配重投影误差（${matches.length}）`} hint="误差为 ‖A 点 − H·B 点‖；描述子距离为归一化向量的平方欧氏距离。">
            {matches.length ? (
              <div className="max-h-48 max-w-full overflow-auto rounded-md border border-slate-100 dark:border-slate-800">
                <table className="w-full min-w-[390px] border-collapse text-left font-mono text-[10px] text-slate-500 dark:text-slate-300">
                  <thead className="bg-slate-50 text-slate-400 dark:bg-slate-800">
                    <tr><th className="px-2 py-1"># / A↔B</th><th className="px-2 py-1">描述子距离</th><th className="px-2 py-1">误差 px</th><th className="px-2 py-1">判定</th></tr>
                  </thead>
                  <tbody>
                    {matches.map((match, index) => {
                      const error = ransac?.errors[index] ?? Infinity;
                      const inlier = ransac?.inliers[index];
                      return (
                        <tr key={`${match.a}-${match.b}-${index}`} className="border-t border-slate-100 dark:border-slate-800">
                          <td className="px-2 py-1">{index + 1} / {match.a}↔{match.b}</td>
                          <td className="px-2 py-1">{match.dist.toFixed(3)}</td>
                          <td className="px-2 py-1">{Number.isFinite(error) ? error.toFixed(2) : "—"}</td>
                          <td className={`px-2 py-1 ${H ? inlier ? "text-emerald-600" : "text-rose-500" : ""}`}>{H ? inlier ? "内点" : "外点" : "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : <p className="text-[11px] text-slate-400">暂无比值匹配；可调整阈值或换用纹理更丰富的图片。</p>}
          </LabPanel>

          <LabPanel title="后端 OpenCV 结果" hint="来源：本机后端 ORB/SIFT，仅本次显式运行">
            {backendError && (
              <p role="alert" className="mb-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] leading-relaxed text-amber-800 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-200">{backendError}</p>
            )}
            {backendOutput ? (
              <CaseResult output={backendOutput} caseId={meta.id} caseName={meta.name} params={{ method: backendMethod, ratio }} />
            ) : (
              <p className="text-[11px] leading-relaxed text-slate-400">{backendRunning ? "后端正在计算…" : "点击左侧“运行后端匹配”获取 OpenCV 结果；上方浏览器结果作为离线对照。"}</p>
            )}
          </LabPanel>

          <LabPanel title="原理">
            {mode === "match" && (
              <>
                <Formula latex="d_1 / d_2 < \\tau \\Rightarrow \\text{接受匹配}" fallback="最近邻 / 次近邻 < τ 才接受" />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">Harris 提供可重复角点，归一化描述子降低亮度偏移影响；Lowe 比值检验剔除歧义最近邻。</p>
              </>
            )}
            {mode === "ransac" && (
              <>
                <Formula latex="H^* = \\arg\\max_H \\#\\{ (a,b) : \\|a - H b\\| < \\varepsilon \\}" fallback="随机采样 4 点求 H，取内点最多者" />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">可复现 RANSAC 随机抽 4 对非退化点，排除非有限重投影；最佳模型再用全部内点执行归一化多点 DLT。</p>
              </>
            )}
            {mode === "stitch" && (
              <>
                <Formula latex="I_{pano}=\\frac{w_A M_A I_A+w_B M_B I_B}{w_A M_A+w_B M_B}" fallback="按两图有效 mask 和羽化权重融合" />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">联合两图四角计算全景边界，以偏移承接负坐标；RGBA 与有效 mask 分别 warp，只在有效像素间进行非重叠保留和重叠羽化。</p>
              </>
            )}
          </LabPanel>
        </div>
      </div>
    </CaseFrame>
  );
}
