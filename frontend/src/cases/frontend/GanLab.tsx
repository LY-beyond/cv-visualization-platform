import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";

type Scene = "digit" | "face" | "flower" | "object";

const SCENES: { id: Scene; label: string; hue: number }[] = [
  { id: "digit", label: "手写数字", hue: 205 },
  { id: "face", label: "人脸", hue: 28 },
  { id: "flower", label: "花卉", hue: 320 },
  { id: "object", label: "物体", hue: 150 },
];

/** 预设回放曲线：来自一次 10 轮 CPU 训练记录（最小二乘 GAN 目标，每轮 50 个 batch）。 */
const HISTORY = [
  { epoch: 1, g: 1.02, d: 0.51, real: 0.60, fake: 0.52 },
  { epoch: 2, g: 0.56, d: 0.27, real: 0.63, fake: 0.57 },
  { epoch: 3, g: 0.63, d: 0.22, real: 0.64, fake: 0.56 },
  { epoch: 4, g: 0.39, d: 0.26, real: 0.62, fake: 0.60 },
  { epoch: 5, g: 0.40, d: 0.23, real: 0.63, fake: 0.59 },
  { epoch: 6, g: 0.44, d: 0.22, real: 0.64, fake: 0.59 },
  { epoch: 7, g: 0.42, d: 0.22, real: 0.64, fake: 0.59 },
  { epoch: 8, g: 0.47, d: 0.19, real: 0.64, fake: 0.58 },
  { epoch: 9, g: 0.41, d: 0.24, real: 0.63, fake: 0.60 },
  { epoch: 10, g: 0.37, d: 0.25, real: 0.63, fake: 0.60 },
];

const G_LAYERS = [
  { label: "z", shape: "64" },
  { label: "Linear", shape: "2×2×256" },
  { label: "TConv 4×4", shape: "4×4×128" },
  { label: "TConv 4×4", shape: "8×8×64" },
  { label: "TConv 4×4", shape: "16×16×32" },
  { label: "TConv 4×4", shape: "32×32×16" },
  { label: "Conv+Tanh", shape: "3×32×32" },
];

const D_LAYERS = [
  { label: "图像", shape: "3×32×32" },
  { label: "Conv 4×4", shape: "16×16×32" },
  { label: "Conv 4×4", shape: "8×8×64" },
  { label: "Conv 4×4", shape: "4×4×128" },
  { label: "Conv 4×4", shape: "2×2×256" },
  { label: "logit", shape: "1" },
];

const SEGMENTS: Record<string, [number, number][]> = {
  a: [[0.2, 0.1], [0.8, 0.1]],
  b: [[0.8, 0.1], [0.8, 0.5]],
  c: [[0.8, 0.5], [0.8, 0.9]],
  d: [[0.8, 0.9], [0.2, 0.9]],
  e: [[0.2, 0.9], [0.2, 0.5]],
  f: [[0.2, 0.5], [0.2, 0.1]],
  g: [[0.2, 0.5], [0.8, 0.5]],
};

const DIGIT_SEGMENTS: Record<number, string[]> = {
  0: ["a", "b", "c", "d", "e", "f"],
  1: ["b", "c"],
  2: ["a", "b", "g", "e", "d"],
  3: ["a", "b", "g", "c", "d"],
  4: ["f", "g", "b", "c"],
  5: ["a", "f", "g", "c", "d"],
  6: ["a", "f", "g", "e", "d", "c"],
  7: ["a", "b", "c"],
  8: ["a", "b", "c", "d", "e", "f", "g"],
  9: ["a", "b", "c", "d", "f", "g"],
};

function random(seed: number): () => number {
  let value = seed >>> 0;
  return () => {
    value += 0x6d2b79f5;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface TileOptions {
  scene: Scene;
  hue: number;
  epoch: number;
  latentX: number;
  latentY: number;
  index: number;
  collapsed: boolean;
}

function drawDigit(ctx: CanvasRenderingContext2D, size: number, color: string, digit: number, quality: number) {
  const margin = size * 0.24;
  const width = size - margin * 2;
  const height = size - margin * 2;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, width * 0.14 * (0.4 + quality * 0.6));
  ctx.lineCap = "round";
  (DIGIT_SEGMENTS[digit] ?? DIGIT_SEGMENTS[8]).forEach((segment) => {
    const [start, end] = SEGMENTS[segment];
    ctx.beginPath();
    ctx.moveTo(margin + start[0] * width, margin + start[1] * height);
    ctx.lineTo(margin + end[0] * width, margin + end[1] * height);
    ctx.stroke();
  });
}

function drawTile(ctx: CanvasRenderingContext2D, options: TileOptions, size: number) {
  const { scene, hue, epoch, latentX, latentY, index, collapsed } = options;
  const quality = Math.min(1, Math.max(0.08, (epoch - 1) / 9));
  const seed = collapsed ? 7 : 17 + index * 131 + Math.round((latentX + 1) * 33) + Math.round((latentY + 1) * 57);
  const noise = random(seed);

  ctx.save();
  ctx.fillStyle = "#0b1220";
  ctx.fillRect(0, 0, size, size);

  const glow = ctx.createRadialGradient(size / 2, size / 2, size * 0.05, size / 2, size / 2, size * 0.65);
  const tileHue = collapsed ? hue : (hue + latentX * 40 + index * 7 + 360) % 360;
  glow.addColorStop(0, `hsla(${tileHue}, 70%, ${32 + quality * 18}%, ${0.45 + quality * 0.35})`);
  glow.addColorStop(1, "rgba(11, 18, 32, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, size, size);

  const color = `hsl(${tileHue}, ${55 + quality * 30}%, ${45 + quality * 15}%)`;
  ctx.shadowColor = `hsla(${tileHue}, 80%, 60%, ${0.2 + quality * 0.5})`;
  ctx.shadowBlur = 4 + quality * 12;
  const offsetX = collapsed ? 0 : latentX * size * 0.12;
  const offsetY = collapsed ? 0 : latentY * size * 0.12;
  ctx.translate(offsetX, offsetY);

  if (scene === "digit") {
    const digit = collapsed ? 3 : (index * 7 + Math.round((latentY + 1) * 4)) % 10;
    drawDigit(ctx, size, color, digit, quality);
  } else if (scene === "face") {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.ellipse(size / 2, size * 0.52, size * 0.2, size * 0.26, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#0b1220";
    const eyeY = size * 0.46;
    ctx.beginPath();
    ctx.arc(size * 0.44, eyeY, Math.max(1, size * 0.025), 0, Math.PI * 2);
    ctx.arc(size * 0.56, eyeY, Math.max(1, size * 0.025), 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#0b1220";
    ctx.lineWidth = Math.max(1, size * 0.02);
    ctx.beginPath();
    ctx.arc(size / 2, size * 0.55, size * 0.08, 0.15 * Math.PI, 0.85 * Math.PI);
    ctx.stroke();
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, size * 0.08);
    ctx.beginPath();
    ctx.arc(size / 2, size * 0.36, size * 0.22, Math.PI * 1.05, Math.PI * 1.95);
    ctx.stroke();
  } else if (scene === "flower") {
    for (let petal = 0; petal < 6; petal += 1) {
      const angle = (petal / 6) * Math.PI * 2;
      ctx.fillStyle = `hsl(${(tileHue + petal * 12) % 360}, 78%, ${55 + quality * 10}%)`;
      ctx.beginPath();
      ctx.ellipse(
        size / 2 + Math.cos(angle) * size * 0.16,
        size / 2 + Math.sin(angle) * size * 0.16,
        size * 0.11,
        size * 0.07,
        angle,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.075, 0, Math.PI * 2);
    ctx.fill();
  } else {
    const kind = collapsed ? 1 : index % 4;
    ctx.fillStyle = color;
    if (kind === 0) {
      ctx.beginPath();
      ctx.moveTo(size * 0.2, size * 0.65);
      ctx.lineTo(size * 0.5, size * 0.3);
      ctx.lineTo(size * 0.8, size * 0.65);
      ctx.closePath();
      ctx.fill();
    } else if (kind === 1) {
      ctx.fillRect(size * 0.22, size * 0.52, size * 0.56, size * 0.18);
      ctx.beginPath();
      ctx.arc(size * 0.32, size * 0.72, size * 0.06, 0, Math.PI * 2);
      ctx.arc(size * 0.68, size * 0.72, size * 0.06, 0, Math.PI * 2);
      ctx.fill();
    } else if (kind === 2) {
      ctx.beginPath();
      ctx.arc(size * 0.5, size * 0.48, size * 0.18, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillRect(size * 0.42, size * 0.6, size * 0.16, size * 0.16);
    } else {
      ctx.beginPath();
      ctx.ellipse(size * 0.5, size * 0.55, size * 0.24, size * 0.1, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillRect(size * 0.46, size * 0.3, size * 0.08, size * 0.24);
    }
  }

  ctx.shadowBlur = 0;
  ctx.translate(-offsetX, -offsetY);

  // 训练早期叠加噪声块，模拟低质量生成
  const noiseLevel = 1 - quality;
  if (noiseLevel > 0.02) {
    const count = Math.round(noiseLevel * 34);
    for (let i = 0; i < count; i += 1) {
      const x = noise() * size;
      const y = noise() * size;
      const alpha = noise() * 0.28 * noiseLevel;
      ctx.fillStyle = `rgba(${Math.round(120 + noise() * 120)}, ${Math.round(120 + noise() * 120)}, ${Math.round(140 + noise() * 100)}, ${alpha})`;
      ctx.fillRect(x, y, size * (0.03 + noise() * 0.08), size * (0.03 + noise() * 0.08));
    }
  }
  ctx.restore();
}

export default function GanLab(_props: { meta: CaseMeta }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [scene, setScene] = useState<Scene>("digit");
  const [latentX, setLatentX] = useState(0.3);
  const [latentY, setLatentY] = useState(-0.2);
  const [epoch, setEpoch] = useState(10);
  const [collapsed, setCollapsed] = useState(false);
  const [replay, setReplay] = useState(false);
  const [layer, setLayer] = useState(-1);
  const [alternating, setAlternating] = useState(false);
  const [turn, setTurn] = useState<"G" | "D">("G");

  const sceneHue = SCENES.find((item) => item.id === scene)?.hue ?? 205;
  const current = HISTORY[Math.max(0, Math.min(HISTORY.length - 1, epoch - 1))];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const size = 360;
    const gap = 6;
    const cell = (size - gap * 5) / 4;
    canvas.width = size;
    canvas.height = size;
    ctx.clearRect(0, 0, size, size);
    for (let index = 0; index < 16; index += 1) {
      const row = Math.floor(index / 4);
      const column = index % 4;
      ctx.save();
      ctx.translate(gap + column * (cell + gap), gap + row * (cell + gap));
      ctx.beginPath();
      ctx.rect(0, 0, cell, cell);
      ctx.clip();
      drawTile(
        ctx,
        {
          scene,
          hue: sceneHue,
          epoch,
          latentX,
          latentY,
          index,
          collapsed,
        },
        cell,
      );
      ctx.restore();
    }
  }, [scene, sceneHue, epoch, latentX, latentY, collapsed]);

  useEffect(() => {
    if (!replay) return;
    const timer = window.setInterval(() => {
      setEpoch((value) => (value >= HISTORY.length ? 1 : value + 1));
    }, 650);
    return () => window.clearInterval(timer);
  }, [replay]);

  useEffect(() => {
    if (layer < 0) return;
    const timer = window.setTimeout(() => {
      setLayer((value) => (value >= G_LAYERS.length + D_LAYERS.length - 1 ? -1 : value + 1));
    }, 420);
    return () => window.clearTimeout(timer);
  }, [layer]);

  useEffect(() => {
    if (!alternating) return;
    const timer = window.setInterval(() => {
      setTurn((value) => (value === "G" ? "D" : "G"));
    }, 900);
    return () => window.clearInterval(timer);
  }, [alternating]);

  const chart = useMemo(() => {
    const width = 320;
    const height = 116;
    const maxLoss = 1.2;
    const points = (key: "g" | "d") =>
      HISTORY.map((item, index) => {
        const x = 18 + (index / (HISTORY.length - 1)) * (width - 32);
        const y = height - 14 - (item[key] / maxLoss) * (height - 28);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
    const currentPoint = HISTORY[Math.max(0, Math.min(HISTORY.length - 1, epoch - 1))];
    const cursorX = 18 + ((epoch - 1) / (HISTORY.length - 1)) * (width - 32);
    return {
      width,
      height,
      maxLoss,
      g: points("g"),
      d: points("d"),
      cursorX,
      cursorG: height - 14 - (currentPoint.g / maxLoss) * (height - 28),
      cursorD: height - 14 - (currentPoint.d / maxLoss) * (height - 28),
    };
  }, [epoch]);

  const diversity = collapsed ? 0.04 : Math.min(0.96, 0.28 + epoch * 0.06 + Math.abs(latentX) * 0.05);

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-[280px_minmax(0,1fr)_300px]">
        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <h4 className="text-sm font-bold text-slate-900 dark:text-white">潜变量与场景</h4>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
            拖动滑块改变二维潜变量 z，4×4 网格实时响应；场景切换可观察不同数据分布下的生成形态。
          </p>

          <div className="mt-3 grid grid-cols-2 gap-2">
            {SCENES.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setScene(item.id)}
                className={`rounded-lg px-2 py-2 text-xs font-semibold transition ${
                  scene === item.id
                    ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow"
                    : "border border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="mt-4 space-y-3">
            <div>
              <label className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400">
                潜变量 z₁ <span className="tabular-nums text-brand-600 dark:text-brand-300">{latentX.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={latentX}
                onChange={(event) => setLatentX(Number(event.target.value))}
                className="w-full accent-brand-500"
              />
            </div>
            <div>
              <label className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400">
                潜变量 z₂ <span className="tabular-nums text-brand-600 dark:text-brand-300">{latentY.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min={-1}
                max={1}
                step={0.05}
                value={latentY}
                onChange={(event) => setLatentY(Number(event.target.value))}
                className="w-full accent-brand-500"
              />
            </div>
            <div>
              <label className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400">
                训练轮次 <span className="tabular-nums text-brand-600 dark:text-brand-300">第 {epoch} 轮</span>
              </label>
              <input
                type="range"
                min={1}
                max={10}
                value={epoch}
                onChange={(event) => setEpoch(Number(event.target.value))}
                className="w-full accent-brand-500"
              />
            </div>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => setReplay((value) => !value)}
              className={`rounded-lg px-2 py-2 text-xs font-semibold transition ${
                replay ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300"
              }`}
            >
              {replay ? "停止逐轮回放" : "逐轮回放"}
            </button>
            <button
              type="button"
              onClick={() => setCollapsed((value) => !value)}
              className={`rounded-lg px-2 py-2 text-xs font-semibold transition ${
                collapsed ? "bg-amber-500 text-white" : "border border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300"
              }`}
            >
              {collapsed ? "恢复多样样本" : "模式坍塌示意"}
            </button>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">生成样本网格</h4>
            <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
              <span className="badge bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300">预设回放 / 教学示意</span>
              <span>第 {epoch} 轮</span>
            </div>
          </div>

          <div className="mt-3 flex justify-center overflow-hidden rounded-xl bg-slate-950 p-2">
            <canvas ref={canvasRef} className="block w-full max-w-[420px]" />
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {[
              { label: "loss_g", value: current.g.toFixed(2), tone: "text-violet-600 dark:text-violet-300" },
              { label: "loss_d", value: current.d.toFixed(2), tone: "text-brand-600 dark:text-brand-300" },
              { label: "D(real)", value: current.real.toFixed(2), tone: "text-emerald-600 dark:text-emerald-300" },
              { label: "D(fake)", value: current.fake.toFixed(2), tone: "text-amber-600 dark:text-amber-300" },
            ].map((item) => (
              <div key={item.label} className="rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
                <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-400">{item.label}</p>
                <p className={`text-lg font-bold tabular-nums ${item.tone}`}>{item.value}</p>
              </div>
            ))}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-[11px] dark:bg-slate-800/50">
            <span className="text-slate-500 dark:text-slate-400">
              样本多样性 <b className="text-slate-800 dark:text-slate-100">{(diversity * 100).toFixed(0)}%</b>
            </span>
            <span className={collapsed ? "font-semibold text-amber-600 dark:text-amber-300" : "text-slate-400"}>
              {collapsed ? "模式坍塌：16 个样本几乎相同，G 只覆盖了少数模式" : "网格由确定性生成器按潜变量绘制"}
            </span>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">G / D loss 回放</h4>
            <span className="text-[11px] text-slate-400">10 轮</span>
          </div>
          <svg viewBox={`0 0 ${chart.width} ${chart.height}`} className="mt-2 w-full">
            {[0, 1, 2, 3].map((tick) => {
              const y = chart.height - 14 - (tick / 3) * (chart.height - 28);
              return (
                <g key={tick}>
                  <line x1={18} x2={chart.width - 14} y1={y} y2={y} stroke="currentColor" className="text-slate-200 dark:text-slate-700" strokeWidth="0.6" />
                  <text x={2} y={y + 3} fontSize="7" fill="currentColor" className="text-slate-400">
                    {tick.toFixed(1)}
                  </text>
                </g>
              );
            })}
            <polyline points={chart.g} fill="none" stroke="#8b5cf6" strokeWidth="2" strokeLinejoin="round" />
            <polyline points={chart.d} fill="none" stroke="#3385fb" strokeWidth="2" strokeLinejoin="round" />
            <line x1={chart.cursorX} x2={chart.cursorX} y1={10} y2={chart.height - 14} stroke="currentColor" className="text-slate-300 dark:text-slate-600" strokeDasharray="3 3" strokeWidth="0.8" />
            <circle cx={chart.cursorX} cy={chart.cursorG} r="2.6" fill="#8b5cf6" />
            <circle cx={chart.cursorX} cy={chart.cursorD} r="2.6" fill="#3385fb" />
          </svg>
          <div className="mt-1 flex items-center gap-3 text-[10px] text-slate-500 dark:text-slate-400">
            <span className="inline-flex items-center gap-1"><span className="h-1.5 w-3 rounded bg-violet-500" /> loss_g</span>
            <span className="inline-flex items-center gap-1"><span className="h-1.5 w-3 rounded bg-brand-500" /> loss_d</span>
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
            G 与 D 此消彼长是正常博弈；理想平衡时 D(real) 与 D(fake) 都接近 0.5。
          </p>
          <p className="mt-2 rounded-lg bg-amber-50 px-2.5 py-2 text-[10px] leading-relaxed text-amber-700 dark:bg-amber-900/20 dark:text-amber-300">
            轮次回放使用一次 CPU 训练记录；本页网格由确定性教学生成器绘制，真实 DCGAN 权重请在上方训练面板生成。
          </p>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">生成器 / 判别器结构</h4>
            <p className="mt-0.5 text-[11px] text-slate-400">播放前向：层块依次点亮，从潜变量流向生成图像，再进入判别器输出真假。</p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setAlternating(false);
                setLayer(0);
              }}
              className="rounded-lg bg-gradient-to-r from-brand-500 to-violet-500 px-3 py-1.5 text-xs font-semibold text-white shadow"
            >
              播放前向
            </button>
            <button
              type="button"
              onClick={() => {
                setLayer(-1);
                setAlternating((value) => !value);
              }}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                alternating ? "bg-rose-500 text-white" : "border border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300"
              }`}
            >
              {alternating ? "停止交替训练" : "G/D 交替训练"}
            </button>
          </div>
        </div>

        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          {[
            { title: "生成器 G", layers: G_LAYERS, offset: 0, active: alternating ? turn === "G" : layer >= 0 && layer < G_LAYERS.length },
            { title: "判别器 D", layers: D_LAYERS, offset: G_LAYERS.length, active: alternating ? turn === "D" : layer >= G_LAYERS.length },
          ].map((block) => (
            <div
              key={block.title}
              className={`rounded-xl border p-3 transition ${
                block.active
                  ? block.offset === 0
                    ? "border-violet-300 bg-violet-50/60 shadow-inner dark:border-violet-700 dark:bg-violet-900/20"
                    : "border-brand-300 bg-brand-50/60 shadow-inner dark:border-brand-700 dark:bg-brand-900/20"
                  : "border-slate-200 bg-slate-50/50 dark:border-slate-800 dark:bg-slate-800/30"
              }`}
            >
              <p className={`text-xs font-bold ${block.offset === 0 ? "text-violet-700 dark:text-violet-300" : "text-brand-700 dark:text-brand-300"}`}>
                {block.title}
              </p>
              <div className="mt-2 space-y-1.5">
                {block.layers.map((item, index) => {
                  const active = alternating
                    ? block.active
                    : layer === block.offset + index;
                  return (
                    <div key={`${block.title}-${index}`} className="flex items-center gap-2">
                      <span className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-[10px] font-bold ${active ? "bg-white text-slate-700 shadow" : "bg-slate-200 text-slate-500 dark:bg-slate-700 dark:text-slate-400"}`}>
                        {index + 1}
                      </span>
                      <div
                        className={`flex flex-1 items-center justify-between rounded-lg border px-2.5 py-1.5 text-[11px] transition-all duration-300 ${
                          active
                            ? block.offset === 0
                              ? "border-violet-400 bg-white text-violet-700 shadow-md dark:border-violet-500 dark:bg-slate-900 dark:text-violet-300"
                              : "border-brand-400 bg-white text-brand-700 shadow-md dark:border-brand-500 dark:bg-slate-900 dark:text-brand-300"
                            : "border-transparent bg-white/70 text-slate-500 dark:bg-slate-900/50 dark:text-slate-400"
                        }`}
                      >
                        <span className="font-semibold">{item.label}</span>
                        <span className="tabular-nums text-slate-400">{item.shape}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="mt-2 text-[10px] text-slate-400">
                {block.offset === 0 ? "2×2 → 4×4 → 8×8 → 16×16 → 32×32，逐层放大" : "32×32 → 16×16 → 8×8 → 4×4 → 2×2，逐层下采样"}
              </p>
            </div>
          ))}
        </div>
        <p className="mt-3 text-center text-[11px] text-slate-400">
          前向动画结束后自动停止；点击“G/D 交替训练”可观察两个网络轮流更新。
        </p>
      </div>
    </div>
  );
}
