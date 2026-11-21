import { useCallback, useEffect, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import {
  ACTION_LABELS,
  KEYPOINT_LABELS,
  SKELETON,
  type ActionPrediction,
  type ActionSample,
  type DetectedPose,
  type PoseMode,
  type PosePreset,
  classifyAction,
  estimatePoses,
  getPoseRuntime,
  loadActionSamples,
  loadPosePresets,
  presetImageUrl,
  presetToPose,
  warmupPose,
} from "../../inference/movenet";

const STAGES = ["缩放输入", "热图预测", "偏移解码", "关键点", "骨架"];

const FEATURE_LABELS: Record<string, string> = {
  hip_x_range: "髋部横向位移",
  hip_y_range: "髋部纵向位移",
  head_y_range: "头部纵向位移",
  right_wrist_x_range: "右腕横向摆幅",
  right_wrist_y_range: "右腕纵向摆幅",
  left_wrist_x_range: "左腕横向摆幅",
  left_wrist_y_range: "左腕纵向摆幅",
  wrist_distance_min: "双腕最近距离",
  wrist_distance_mean: "双腕平均距离",
  wrist_speed_mean: "手腕平均速度",
  ankle_speed_mean: "脚踝平均速度",
  ankle_spread_range: "双脚开合幅度",
  center_speed_mean: "身体中心速度",
  hands_above_head_ratio: "双手过头比例",
};

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

function scoreColor(score: number): string {
  const hue = Math.round(Math.max(0, Math.min(1, score)) * 125);
  return `hsl(${hue}, 82%, 45%)`;
}

export default function PoseLab(_props: { meta: CaseMeta }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const busyRef = useRef(false);

  const [presets, setPresets] = useState<PosePreset[]>([]);
  const [presetId, setPresetId] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [mediaSize, setMediaSize] = useState({ width: 0, height: 0 });
  const [mode, setMode] = useState<PoseMode>("single");
  const [maxPoses, setMaxPoses] = useState(6);
  const [threshold, setThreshold] = useState(0.25);
  const [poses, setPoses] = useState<DetectedPose[]>([]);
  const [highlight, setHighlight] = useState<string | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ok" | "preset" | "error">("idle");
  const [message, setMessage] = useState("");
  const [latency, setLatency] = useState<number | null>(null);
  const [stage, setStage] = useState(-1);
  const [cameraOn, setCameraOn] = useState(false);
  const [actionSamples, setActionSamples] = useState<ActionSample[]>([]);
  const [motionId, setMotionId] = useState("waving");
  const [actions, setActions] = useState<ActionPrediction[]>([]);

  const preset = presets.find((item) => item.id === presetId) ?? null;
  const activeSample = actionSamples.find((item) => item.id === motionId) ?? actionSamples[0] ?? null;

  useEffect(() => {
    let cancelled = false;
    loadPosePresets()
      .then((list) => {
        if (cancelled) return;
        setPresets(list);
        if (list[0]) setPresetId(list[0].id);
      })
      .catch(() => {
        if (!cancelled) setMessage("预设姿态加载失败，可上传本地图片后运行推理。");
      });
    loadActionSamples()
      .then((list) => {
        if (cancelled) return;
        setActionSamples(list);
        if (list[0]) setMotionId(list[0].id);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  // 提前加载并空跑当前模式的模型，降低首次“运行推理”的等待
  useEffect(() => {
    void warmupPose(mode).catch(() => undefined);
  }, [mode]);

  useEffect(() => {
    if (!preset || cameraOn) return;
    setPoses([]);
    setActions([]);
    setStatus("idle");
    setSourceUrl(presetImageUrl(preset));
  }, [preset, cameraOn]);

  // 图片加载完成后记录原始尺寸，画布按原始宽高比绘制
  useEffect(() => {
    if (!sourceUrl || cameraOn) return;
    const image = new Image();
    image.onload = () => {
      imageRef.current = image;
      setMediaSize({ width: image.naturalWidth, height: image.naturalHeight });
    };
    image.src = sourceUrl;
  }, [sourceUrl, cameraOn]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const source: HTMLImageElement | HTMLVideoElement | null = cameraOn
      ? videoRef.current
      : imageRef.current;
    if (!source || !mediaSize.width || !mediaSize.height) return;

    const width = Math.min(960, mediaSize.width);
    const height = Math.round((width / mediaSize.width) * mediaSize.height);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(source, 0, 0, width, height);

    const scaleX = width / mediaSize.width;
    const scaleY = height / mediaSize.height;
    const opacity = (score: number) => (score >= threshold ? 1 : 0.18);

    poses.forEach((pose, poseIndex) => {
      const points = pose.keypoints.map((point) => ({
        ...point,
        px: point.x * scaleX,
        py: point.y * scaleY,
      }));

      SKELETON.forEach(([a, b]) => {
        const first = points[a];
        const second = points[b];
        if (!first || !second) return;
        const score = Math.min(first.score, second.score);
        if (score < threshold) return;
        ctx.beginPath();
        ctx.strokeStyle = scoreColor(score);
        ctx.globalAlpha = 0.55 + score * 0.45;
        ctx.lineWidth = 2 + score * 3;
        ctx.lineCap = "round";
        ctx.moveTo(first.px, first.py);
        ctx.lineTo(second.px, second.py);
        ctx.stroke();
      });
      ctx.globalAlpha = 1;

      points.forEach((point, pointIndex) => {
        const radius = 3 + point.score * 4;
        ctx.beginPath();
        ctx.fillStyle = scoreColor(point.score);
        ctx.globalAlpha = opacity(point.score);
        ctx.arc(point.px, point.py, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1;

        if (highlight === `${poseIndex}:${pointIndex}`) {
          ctx.beginPath();
          ctx.strokeStyle = "#2563eb";
          ctx.lineWidth = 3;
          ctx.arc(point.px, point.py, radius + 6, 0, Math.PI * 2);
          ctx.stroke();
        }
      });

      if (mode === "multi") {
        const nose = points[0];
        if (nose && nose.score >= threshold) {
          ctx.font = "600 12px ui-sans-serif, system-ui";
          ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
          const text = `P${poseIndex + 1}`;
          const textWidth = ctx.measureText(text).width + 10;
          ctx.fillRect(nose.px - 5, nose.py - 28, textWidth, 18);
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(text, nose.px, nose.py - 15);
        }
      }
    });

    ctx.font = "600 12px ui-sans-serif, system-ui";
    ctx.fillStyle = "rgba(15, 23, 42, 0.7)";
    ctx.fillRect(10, 10, 132, 22);
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(`${poses.length} 人 · ${status === "preset" ? "预设回放" : "MoveNet"}`, 18, 25);
  }, [cameraOn, highlight, mediaSize, mode, poses, status, threshold]);

  useEffect(() => {
    draw();
  }, [draw]);

  const runInference = useCallback(async () => {
    if (busyRef.current) return;
    const input = cameraOn ? videoRef.current : imageRef.current;
    if (!input) {
      setMessage("请先选择预设样例、上传图片或打开摄像头。");
      return;
    }
    busyRef.current = true;
    setMessage("");
    setActions([]);
    setStatus("loading");
    setStage(0);
    try {
      await sleep(60);
      setStage(1);
      await sleep(120);
      const started = performance.now();
      const result = await estimatePoses(mode, input, maxPoses);
      const elapsed = performance.now() - started;
      setStage(2);
      await sleep(50);
      setStage(3);
      await sleep(50);
      setStage(4);
      setPoses(result);
      setLatency(elapsed);
      setStatus("ok");
      setMessage(
        result.length
          ? `检测到 ${result.length} 人，单帧推理 ${elapsed.toFixed(0)} ms（${getPoseRuntime() === "worker" ? "Web Worker" : "主线程"}）。`
          : "未检测到人体，可换一张包含完整人体的图片或降低分数阈值。",
      );
      if (result[0] && activeSample) {
        try {
          setActions(await classifyAction(result[0], activeSample.motion));
        } catch {
          setActions([]);
        }
      }
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      if (preset && !cameraOn) {
        setPoses([presetToPose(preset)]);
        setStatus("preset");
        setLatency(null);
        setStage(4);
        setMessage(`模型加载失败，已切换到预设骨架：${detail}`);
      } else {
        setStatus("error");
        setMessage(`推理失败：${detail}`);
      }
    } finally {
      busyRef.current = false;
    }
  }, [activeSample, cameraOn, maxPoses, mode, preset]);

  const runAction = useCallback(async () => {
    const pose = poses[0] ?? (preset ? presetToPose(preset) : null);
    if (!pose || !activeSample) return;
    try {
      setActions(await classifyAction(pose, activeSample.motion));
    } catch (error) {
      setMessage(`动作分类失败：${error instanceof Error ? error.message : String(error)}`);
    }
  }, [activeSample, poses, preset]);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
  }, []);

  const runPresetReplay = useCallback(async () => {
    if (!preset || cameraOn) return;
    const pose = presetToPose(preset);
    setPoses([pose]);
    setStatus("preset");
    setStage(4);
    setLatency(null);
    setMessage("预设回放：使用内置关键点模板绘制骨架，不运行 MoveNet。");
    if (!activeSample) return;
    try {
      setActions(await classifyAction(pose, activeSample.motion));
    } catch {
      setActions([]);
    }
  }, [activeSample, cameraOn, preset]);

  const startCamera = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setMessage("当前浏览器不支持摄像头，请使用预设样例或上传图片。");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) return;
      video.srcObject = stream;
      await video.play();
      setMediaSize({ width: video.videoWidth || 640, height: video.videoHeight || 480 });
      setPoses([]);
      setStatus("idle");
      setCameraOn(true);
    } catch (error) {
      setMessage(`无法打开摄像头：${error instanceof Error ? error.message : String(error)}`);
    }
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  // 摄像头模式：每 220ms 跑一次推理，避免请求堆积
  useEffect(() => {
    if (!cameraOn) return;
    let stopped = false;
    let timer = 0;
    const tick = async () => {
      const video = videoRef.current;
      if (stopped || !video || video.readyState < 2) {
        timer = window.setTimeout(tick, 300);
        return;
      }
      try {
        const started = performance.now();
        const result = await estimatePoses(mode, video, maxPoses);
        if (!stopped) {
          setPoses(result);
          setLatency(performance.now() - started);
          setStatus("ok");
        }
      } catch {
        if (!stopped) setStatus("error");
      }
      timer = window.setTimeout(tick, 220);
    };
    timer = window.setTimeout(tick, 260);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [cameraOn, maxPoses, mode]);

  const onUpload = (file: File | undefined) => {
    if (!file) return;
    stopCamera();
    setPoses([]);
    setActions([]);
    setStatus("idle");
    setPresetId("");
    setSourceUrl(URL.createObjectURL(file));
  };

  const personCount = poses.length;
  const bestScore = poses[0]?.score ?? Math.max(0, ...poses.flatMap((pose) => pose.keypoints.map((point) => point.score)));

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-[260px_minmax(0,1fr)_320px]">
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">输入与模型</h4>
            <span
              className={`badge ${
                status === "ok"
                  ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300"
                  : status === "preset"
                    ? "bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300"
                    : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
              }`}
            >
              {status === "ok" ? "真实推理" : status === "preset" ? "预设回放" : status === "loading" ? "推理中" : status === "error" ? "异常" : "待运行"}
            </span>
          </div>

          <div className="mt-3 space-y-2">
            <label className="text-xs font-semibold text-slate-500 dark:text-slate-400">预设样例</label>
            <select
              value={presetId}
              disabled={cameraOn}
              onChange={(event) => {
                stopCamera();
                setPresetId(event.target.value);
              }}
              className="w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-sm dark:border-slate-700 dark:bg-slate-800"
            >
              <option value="">（上传图片）</option>
              {presets.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
            <label className="inline-flex w-full cursor-pointer items-center justify-center gap-2 rounded-lg border border-dashed border-brand-300 bg-brand-50/50 px-3 py-2 text-xs font-semibold text-brand-700 transition hover:border-brand-400 dark:border-brand-700 dark:bg-brand-900/20 dark:text-brand-300">
              上传图片
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(event) => onUpload(event.target.files?.[0])}
              />
            </label>
            <button
              type="button"
              onClick={() => (cameraOn ? stopCamera() : startCamera())}
              className={`w-full rounded-lg px-3 py-2 text-xs font-semibold transition ${
                cameraOn
                  ? "bg-rose-500 text-white hover:bg-rose-600"
                  : "border border-slate-200 bg-white text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
              }`}
            >
              {cameraOn ? "关闭摄像头" : "打开摄像头"}
            </button>
          </div>

          <div className="mt-4 space-y-3">
            <div>
              <label className="text-xs font-semibold text-slate-500 dark:text-slate-400">推理模式</label>
              <div className="mt-1 grid grid-cols-2 gap-2">
                {(["single", "multi"] as PoseMode[]).map((item) => (
                  <button
                    key={item}
                    type="button"
                    onClick={() => setMode(item)}
                    className={`rounded-lg px-2 py-2 text-xs font-semibold transition ${
                      mode === item
                        ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow"
                        : "border border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                    }`}
                  >
                    {item === "single" ? "单人 Thunder" : "多人 Lightning"}
                  </button>
                ))}
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                {mode === "single" ? "MoveNet SinglePose · Thunder（精度优先）" : "MoveNet MultiPose · Lightning（最多 6 人）"}
              </p>
            </div>

            {mode === "multi" && (
              <div>
                <label className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400">
                  最大人数 <span className="text-brand-600 dark:text-brand-300">{maxPoses}</span>
                </label>
                <input
                  type="range"
                  min={1}
                  max={6}
                  value={maxPoses}
                  onChange={(event) => setMaxPoses(Number(event.target.value))}
                  className="mt-1 w-full accent-brand-500"
                />
              </div>
            )}

            <div>
              <label className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400">
                关键点阈值 <span className="text-brand-600 dark:text-brand-300">{threshold.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min={0.05}
                max={0.8}
                step={0.05}
                value={threshold}
                onChange={(event) => setThreshold(Number(event.target.value))}
                className="mt-1 w-full accent-brand-500"
              />
              <p className="text-[11px] text-slate-400">低于阈值的点与骨骼会淡出。</p>
            </div>
          </div>

          <button
            type="button"
            onClick={runInference}
            disabled={status === "loading" || (!preset && !cameraOn && !sourceUrl)}
            className="mt-4 w-full rounded-lg bg-gradient-to-r from-brand-500 to-violet-500 px-3 py-2.5 text-sm font-bold text-white shadow-lg shadow-brand-500/20 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {status === "loading" ? "正在推理…" : "运行 MoveNet 推理"}
          </button>

          <button
            type="button"
            onClick={() => void runPresetReplay()}
            disabled={!preset || cameraOn || status === "loading"}
            className="mt-2 w-full rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-700 transition hover:bg-amber-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-amber-800 dark:bg-amber-900/20 dark:text-amber-300"
          >
            预设骨架回放（不运行模型）
          </button>

          {message && (
            <p className={`mt-3 rounded-lg px-2.5 py-2 text-[11px] leading-relaxed ${status === "error" ? "bg-rose-50 text-rose-600 dark:bg-rose-900/20 dark:text-rose-300" : "bg-slate-50 text-slate-500 dark:bg-slate-800/60 dark:text-slate-400"}`}>
              {message}
            </p>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">姿态画布</h4>
            <div className="flex items-center gap-3 text-[11px] text-slate-500 dark:text-slate-400">
              <span>人数 <b className="text-slate-800 dark:text-slate-100">{personCount}</b></span>
              <span>最高分 <b className="text-slate-800 dark:text-slate-100">{bestScore.toFixed(2)}</b></span>
              <span>延迟 <b className="text-slate-800 dark:text-slate-100">{latency === null ? "—" : `${latency.toFixed(0)} ms`}</b></span>
            </div>
          </div>

          <div className="relative mt-3 overflow-hidden rounded-xl bg-slate-950">
            <canvas ref={canvasRef} className="block w-full" style={{ maxHeight: 520 }} />
            <video ref={videoRef} className="hidden" playsInline muted />
            {!sourceUrl && !cameraOn && (
              <div className="flex aspect-video items-center justify-center p-6 text-center text-xs text-slate-400">
                选择预设样例、上传图片或打开摄像头后，点击“运行 MoveNet 推理”。
              </div>
            )}
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            {STAGES.map((label, index) => {
              const active = stage >= index;
              return (
                <div key={label} className="flex items-center gap-1.5">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                      active
                        ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow"
                        : "bg-slate-100 text-slate-400 dark:bg-slate-800 dark:text-slate-500"
                    }`}
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${active ? "bg-white" : "bg-slate-300 dark:bg-slate-600"}`} />
                    {label}
                  </span>
                  {index < STAGES.length - 1 && <span className="text-slate-300 dark:text-slate-600">→</span>}
                </div>
              );
            })}
            <span className="ml-auto text-[11px] text-slate-400">
              推理链：缩放 → 热图 → 偏移 → 关键点 → 骨架
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">关键点表</h4>
            <span className="text-[11px] text-slate-400">17 点 · 点击定位</span>
          </div>
          <div className="mt-2 max-h-[420px] space-y-3 overflow-y-auto pr-1">
            {poses.length === 0 && (
              <p className="py-6 text-center text-xs text-slate-400">运行推理后显示每个人的 17 个关键点。</p>
            )}
            {poses.map((pose, poseIndex) => (
              <div key={poseIndex}>
                <p className="sticky top-0 z-10 bg-white py-1 text-[11px] font-bold text-slate-500 dark:bg-slate-900 dark:text-slate-400">
                  行人 {poseIndex + 1}
                  {pose.score != null && <span className="ml-1 font-normal">整体 {pose.score.toFixed(2)}</span>}
                </p>
                <table className="w-full text-[11px]">
                  <thead>
                    <tr className="text-slate-400">
                      <th className="py-1 text-left font-medium">部位</th>
                      <th className="py-1 text-left font-medium">置信度</th>
                      <th className="py-1 text-right font-medium">坐标</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pose.keypoints.map((point, pointIndex) => {
                      const key = `${poseIndex}:${pointIndex}`;
                      const low = point.score < threshold;
                      return (
                        <tr
                          key={point.name + pointIndex}
                          onClick={() => setHighlight(highlight === key ? null : key)}
                          className={`cursor-pointer border-t border-slate-100 transition dark:border-slate-800 ${
                            highlight === key ? "bg-brand-50 dark:bg-brand-900/30" : "hover:bg-slate-50 dark:hover:bg-slate-800/60"
                          } ${low ? "opacity-40" : ""}`}
                        >
                          <td className="py-1.5 font-medium text-slate-700 dark:text-slate-200">
                            {KEYPOINT_LABELS[point.name] ?? point.name}
                          </td>
                          <td className="py-1.5">
                            <div className="flex items-center gap-1.5">
                              <div className="h-1.5 w-12 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-700">
                                <div className="h-full rounded-full" style={{ width: `${Math.min(100, point.score * 100)}%`, background: scoreColor(point.score) }} />
                              </div>
                              <span className="tabular-nums text-slate-500 dark:text-slate-400">{point.score.toFixed(2)}</span>
                            </div>
                          </td>
                          <td className="py-1.5 text-right tabular-nums text-slate-400">
                            {point.x.toFixed(0)}, {point.y.toFixed(0)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="flex items-center gap-2 text-sm font-bold text-slate-900 dark:text-white">
              动作识别（教学级）
              <span className="badge bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300">14 维特征 → softmax</span>
            </h4>
            <p className="mt-0.5 text-[11px] text-slate-400">
              用单帧姿态按动作模板展开为 8 帧序列，计算 14 维时序特征后走本地线性分类器；不是论文级动作识别。
            </p>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={motionId}
              onChange={(event) => setMotionId(event.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs dark:border-slate-700 dark:bg-slate-800"
            >
              {actionSamples.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={runAction}
              disabled={!activeSample}
              className="rounded-lg border border-brand-200 bg-brand-50 px-3 py-1.5 text-xs font-semibold text-brand-700 transition hover:bg-brand-100 disabled:opacity-40 dark:border-brand-800 dark:bg-brand-900/30 dark:text-brand-300"
            >
              估计动作
            </button>
          </div>
        </div>

        <div className="mt-4 grid gap-4 lg:grid-cols-[minmax(0,1fr)_280px]">
          <div className="space-y-2">
            {actions.length === 0 && (
              <p className="rounded-lg bg-slate-50 px-3 py-6 text-center text-xs text-slate-400 dark:bg-slate-800/50">
                运行推理后自动估计动作，也可手动点击“估计动作”。
              </p>
            )}
            {actions.map((item) => (
              <div key={item.className} className="flex items-center gap-2">
                <span className="w-14 text-xs font-semibold text-slate-600 dark:text-slate-300">{ACTION_LABELS[item.className] ?? item.label}</span>
                <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-brand-400 to-violet-500 transition-all duration-500"
                    style={{ width: `${Math.max(2, item.score * 100)}%` }}
                  />
                </div>
                <span className="w-10 text-right text-[11px] tabular-nums text-slate-500 dark:text-slate-400">{(item.score * 100).toFixed(0)}%</span>
              </div>
            ))}
            {activeSample?.description && (
              <p className="pt-1 text-[11px] leading-relaxed text-slate-400">动作模板：{activeSample.description}</p>
            )}
          </div>

          <div className="rounded-lg border border-slate-100 bg-slate-50/60 p-2.5 dark:border-slate-800 dark:bg-slate-800/40">
            <p className="text-[11px] font-bold text-slate-500 dark:text-slate-400">14 维时序特征</p>
            <div className="mt-1.5 grid grid-cols-2 gap-x-2 gap-y-1">
              {(actions[0]?.features ?? []).map((feature) => (
                <div key={feature.name} className="flex items-center justify-between text-[10px]">
                  <span className="truncate text-slate-400" title={feature.name}>{FEATURE_LABELS[feature.name] ?? feature.name}</span>
                  <span className="tabular-nums text-slate-600 dark:text-slate-300">{feature.value.toFixed(3)}</span>
                </div>
              ))}
              {actions.length === 0 && <p className="col-span-2 py-3 text-center text-[10px] text-slate-400">估计动作后显示</p>}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
