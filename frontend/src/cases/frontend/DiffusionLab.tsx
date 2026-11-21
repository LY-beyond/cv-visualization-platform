import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";

import type { CaseMeta } from "../../api/types";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";

type Scene = "cat" | "street" | "flower" | "digit" | "style";

interface DiffusionStep {
  t: number;
  noise: number;
  image: string;
  label: string;
}

interface GuidanceItem {
  scale: number;
  description: string;
}

interface DiffusionSample {
  id: string;
  title: string;
  scene: Scene;
  prompt: string;
  samplingSteps: number;
  steps: DiffusionStep[];
  guidance: GuidanceItem[];
}

interface DiffusionSampleFile {
  defaultSample: string;
  samples: DiffusionSample[];
}

interface NoiseSchedule {
  betas: Float64Array;
  alphaBars: Float64Array;
}

const SIZE = 256;
const TOTAL_STEP_OPTIONS = [100, 200, 1000];
const SPEEDS = [0.5, 1, 2];
const EXAMPLE_IMAGES = [
  { id: "street", label: "城市街景", url: "/models/segformer_samples/bangkok_traffic.jpg" },
  { id: "crosswalk", label: "人行横道", url: "/models/segformer_samples/crosswalk_people.jpg" },
  { id: "classroom", label: "课堂场景", url: "/models/segformer_samples/classroom_students.jpg" },
];

/** mulberry32：固定 seed 后，整段噪声序列可完全复现。 */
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

/** Box–Muller 变换生成 RGB 三通道标准正态噪声。 */
function createGaussianNoise(seed: number): Float32Array {
  const random = mulberry32(seed);
  const noise = new Float32Array(SIZE * SIZE * 3);
  for (let index = 0; index < noise.length; index += 2) {
    const u = Math.max(random(), Number.EPSILON);
    const v = random();
    const magnitude = Math.sqrt(-2 * Math.log(u));
    const angle = Math.PI * 2 * v;
    noise[index] = magnitude * Math.cos(angle);
    noise[index + 1] = magnitude * Math.sin(angle);
  }
  return noise;
}

/** DDPM 线性 β 调度，ᾱ_t 为 α_t = 1 − β_t 的累乘。 */
function createSchedule(totalSteps: number): NoiseSchedule {
  const betas = new Float64Array(totalSteps + 1);
  const alphaBars = new Float64Array(totalSteps + 1);
  alphaBars[0] = 1;
  let cumulative = 1;
  for (let step = 1; step <= totalSteps; step += 1) {
    const ratio = totalSteps === 1 ? 0 : (step - 1) / (totalSteps - 1);
    const beta = 1e-4 + (0.02 - 1e-4) * ratio;
    betas[step] = beta;
    cumulative *= 1 - beta;
    alphaBars[step] = cumulative;
  }
  return { betas, alphaBars };
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function clampByte(value: number): number {
  return Math.max(0, Math.min(255, Math.round(value)));
}

function formatMetric(value: number): string {
  if (!Number.isFinite(value)) return "∞";
  const absolute = Math.abs(value);
  if (absolute > 0 && (absolute < 0.001 || absolute >= 1000)) return value.toExponential(2);
  if (absolute >= 100) return value.toFixed(1);
  if (absolute >= 1) return value.toFixed(3);
  return value.toFixed(4);
}

function drawCat(ctx: CanvasRenderingContext2D, random: () => number): void {
  const background = ctx.createLinearGradient(0, 0, SIZE, SIZE);
  background.addColorStop(0, "#dbeafe");
  background.addColorStop(1, "#fdf2f8");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, SIZE, SIZE);

  const centerX = SIZE * (0.5 + (random() - 0.5) * 0.08);
  const coatHue = 22 + random() * 18;
  const coat = `hsl(${coatHue}, 72%, 61%)`;
  ctx.fillStyle = coat;
  ctx.beginPath();
  ctx.ellipse(centerX, SIZE * 0.79, SIZE * 0.25, SIZE * 0.25, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(centerX - SIZE * 0.2, SIZE * 0.36);
  ctx.lineTo(centerX - SIZE * 0.16, SIZE * 0.13);
  ctx.lineTo(centerX - SIZE * 0.04, SIZE * 0.28);
  ctx.moveTo(centerX + SIZE * 0.2, SIZE * 0.36);
  ctx.lineTo(centerX + SIZE * 0.16, SIZE * 0.13);
  ctx.lineTo(centerX + SIZE * 0.04, SIZE * 0.28);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(centerX, SIZE * 0.43, SIZE * 0.23, SIZE * 0.21, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#f9a8d4";
  ctx.beginPath();
  ctx.moveTo(centerX - SIZE * 0.15, SIZE * 0.29);
  ctx.lineTo(centerX - SIZE * 0.14, SIZE * 0.19);
  ctx.lineTo(centerX - SIZE * 0.08, SIZE * 0.29);
  ctx.moveTo(centerX + SIZE * 0.15, SIZE * 0.29);
  ctx.lineTo(centerX + SIZE * 0.14, SIZE * 0.19);
  ctx.lineTo(centerX + SIZE * 0.08, SIZE * 0.29);
  ctx.fill();

  ctx.fillStyle = "#164e63";
  for (const direction of [-1, 1]) {
    ctx.beginPath();
    ctx.ellipse(centerX + direction * SIZE * 0.085, SIZE * 0.41, SIZE * 0.026, SIZE * 0.04, 0, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = "#be5578";
  ctx.beginPath();
  ctx.moveTo(centerX - SIZE * 0.025, SIZE * 0.49);
  ctx.lineTo(centerX + SIZE * 0.025, SIZE * 0.49);
  ctx.lineTo(centerX, SIZE * 0.52);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 2;
  ctx.lineCap = "round";
  for (const direction of [-1, 1]) {
    for (let line = -1; line <= 1; line += 1) {
      ctx.beginPath();
      ctx.moveTo(centerX + direction * SIZE * 0.06, SIZE * (0.52 + line * 0.025));
      ctx.lineTo(centerX + direction * SIZE * 0.25, SIZE * (0.5 + line * 0.045));
      ctx.stroke();
    }
  }
}

function drawStreet(ctx: CanvasRenderingContext2D, random: () => number): void {
  const sky = ctx.createLinearGradient(0, 0, 0, SIZE);
  sky.addColorStop(0, "#7dd3fc");
  sky.addColorStop(0.65, "#e0f2fe");
  sky.addColorStop(1, "#94a3b8");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.fillStyle = "rgba(254, 240, 138, 0.9)";
  ctx.beginPath();
  ctx.arc(SIZE * 0.8, SIZE * 0.17, SIZE * 0.075, 0, Math.PI * 2);
  ctx.fill();

  let x = -SIZE * 0.04;
  let building = 0;
  while (x < SIZE) {
    const width = SIZE * (0.13 + random() * 0.09);
    const height = SIZE * (0.2 + random() * 0.25);
    ctx.fillStyle = building % 2 === 0 ? "#64748b" : "#94a3b8";
    ctx.fillRect(x, SIZE * 0.59 - height, width, height);
    ctx.fillStyle = "#fde68a";
    for (let wx = x + 9; wx < x + width - 5; wx += 15) {
      for (let wy = SIZE * 0.59 - height + 12; wy < SIZE * 0.53; wy += 19) {
        if (random() > 0.35) ctx.fillRect(wx, wy, 6, 8);
      }
    }
    x += width + 4;
    building += 1;
  }

  ctx.fillStyle = "#475569";
  ctx.beginPath();
  ctx.moveTo(0, SIZE * 0.58);
  ctx.lineTo(SIZE, SIZE * 0.58);
  ctx.lineTo(SIZE, SIZE);
  ctx.lineTo(0, SIZE);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "#fef3c7";
  ctx.lineWidth = 4;
  ctx.setLineDash([20, 15]);
  ctx.beginPath();
  ctx.moveTo(0, SIZE * 0.86);
  ctx.lineTo(SIZE, SIZE * 0.79);
  ctx.stroke();
  ctx.setLineDash([]);

  const carX = SIZE * (0.25 + random() * 0.12);
  const carY = SIZE * 0.66;
  ctx.fillStyle = "#2563eb";
  ctx.beginPath();
  ctx.moveTo(carX, carY + 30);
  ctx.lineTo(carX + 25, carY + 5);
  ctx.lineTo(carX + 88, carY);
  ctx.lineTo(carX + 122, carY + 28);
  ctx.lineTo(carX + 130, carY + 51);
  ctx.lineTo(carX - 8, carY + 51);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#bae6fd";
  ctx.fillRect(carX + 31, carY + 8, 25, 19);
  ctx.fillRect(carX + 61, carY + 6, 28, 21);
  ctx.fillStyle = "#172033";
  for (const wheelX of [carX + 23, carX + 103]) {
    ctx.beginPath();
    ctx.arc(wheelX, carY + 50, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.arc(wheelX, carY + 50, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#172033";
  }
}

function drawFlower(ctx: CanvasRenderingContext2D, random: () => number): void {
  const background = ctx.createRadialGradient(SIZE * 0.5, SIZE * 0.4, 10, SIZE * 0.5, SIZE * 0.5, SIZE * 0.7);
  background.addColorStop(0, "#fff7ed");
  background.addColorStop(1, "#bbf7d0");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, SIZE, SIZE);

  const centerX = SIZE * (0.5 + (random() - 0.5) * 0.12);
  const centerY = SIZE * 0.42;
  const hue = 300 + random() * 55;
  ctx.strokeStyle = "#38965d";
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(centerX, centerY + 20);
  ctx.quadraticCurveTo(centerX - 20, SIZE * 0.7, centerX + 4, SIZE * 0.94);
  ctx.stroke();
  ctx.fillStyle = "#4ade80";
  ctx.beginPath();
  ctx.ellipse(centerX - 28, SIZE * 0.72, 31, 13, -0.45, 0, Math.PI * 2);
  ctx.ellipse(centerX + 28, SIZE * 0.79, 31, 13, 0.45, 0, Math.PI * 2);
  ctx.fill();

  const petals = 9;
  for (let index = 0; index < petals; index += 1) {
    const angle = (index / petals) * Math.PI * 2;
    ctx.fillStyle = `hsla(${(hue + index * 5) % 360}, 76%, 68%, 0.92)`;
    ctx.beginPath();
    ctx.ellipse(
      centerX + Math.cos(angle) * SIZE * 0.16,
      centerY + Math.sin(angle) * SIZE * 0.16,
      SIZE * 0.14,
      SIZE * 0.065,
      angle,
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }
  ctx.fillStyle = "#facc15";
  ctx.beginPath();
  ctx.arc(centerX, centerY, SIZE * 0.095, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#a16207";
  for (let index = 0; index < 18; index += 1) {
    const angle = random() * Math.PI * 2;
    const radius = random() * SIZE * 0.07;
    ctx.beginPath();
    ctx.arc(centerX + Math.cos(angle) * radius, centerY + Math.sin(angle) * radius, 2, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawDigit(ctx: CanvasRenderingContext2D, random: () => number): void {
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (let position = 16; position < SIZE; position += 24) {
    ctx.beginPath();
    ctx.moveTo(position, 0);
    ctx.lineTo(position, SIZE);
    ctx.moveTo(0, position);
    ctx.lineTo(SIZE, position);
    ctx.stroke();
  }
  const digit = Math.floor(random() * 10);
  ctx.save();
  ctx.translate(SIZE / 2, SIZE / 2 + 8);
  ctx.rotate((random() - 0.5) * 0.16);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "700 176px 'Comic Sans MS', 'Segoe UI', cursive";
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#1e3a8a";
  ctx.fillStyle = "#2563eb";
  ctx.strokeText(String(digit), 0, 0);
  ctx.fillText(String(digit), 0, 0);
  ctx.restore();
}

function drawStyle(ctx: CanvasRenderingContext2D, random: () => number): void {
  ctx.fillStyle = "#fef3c7";
  ctx.fillRect(0, 0, SIZE, SIZE);
  const washes = ["#fb7185", "#60a5fa", "#34d399", "#f59e0b", "#a78bfa"];
  for (let index = 0; index < 32; index += 1) {
    ctx.globalAlpha = 0.08 + random() * 0.12;
    ctx.fillStyle = washes[index % washes.length];
    ctx.beginPath();
    ctx.ellipse(random() * SIZE, random() * SIZE, 20 + random() * 55, 8 + random() * 25, random() * Math.PI, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 0.82;
  ctx.fillStyle = "#f97316";
  ctx.beginPath();
  ctx.arc(SIZE * 0.72, SIZE * 0.25, SIZE * 0.1, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#6366f1";
  ctx.beginPath();
  ctx.moveTo(-10, SIZE * 0.75);
  ctx.lineTo(SIZE * 0.3, SIZE * 0.3);
  ctx.lineTo(SIZE * 0.52, SIZE * 0.69);
  ctx.lineTo(SIZE * 0.68, SIZE * 0.43);
  ctx.lineTo(SIZE + 10, SIZE * 0.78);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#0ea5e9";
  ctx.fillRect(0, SIZE * 0.75, SIZE, SIZE * 0.25);
  ctx.strokeStyle = "rgba(255,255,255,0.65)";
  ctx.lineWidth = 3;
  for (let line = 0; line < 6; line += 1) {
    const y = SIZE * (0.79 + line * 0.035);
    ctx.beginPath();
    ctx.moveTo(random() * 30, y);
    ctx.bezierCurveTo(SIZE * 0.3, y - 8, SIZE * 0.65, y + 8, SIZE - random() * 30, y);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function createSceneCanvas(scene: Scene, seed: number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext("2d");
  if (!ctx) return canvas;
  const sceneOffset = ["cat", "street", "flower", "digit", "style"].indexOf(scene) * 1009;
  const random = mulberry32(seed + sceneOffset);
  if (scene === "cat") drawCat(ctx, random);
  else if (scene === "street") drawStreet(ctx, random);
  else if (scene === "flower") drawFlower(ctx, random);
  else if (scene === "digit") drawDigit(ctx, random);
  else drawStyle(ctx, random);
  return canvas;
}

function ScheduleChart({ schedule, totalSteps, currentStep }: { schedule: NoiseSchedule; totalSteps: number; currentStep: number }) {
  const chart = useMemo(() => {
    const width = 560;
    const height = 190;
    const left = 38;
    const right = 42;
    const top = 14;
    const bottom = 28;
    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;
    const x = (step: number) => left + (step / totalSteps) * plotWidth;
    const alphaY = (value: number) => top + (1 - value) * plotHeight;
    const snrY = (step: number) => {
      const alphaBar = schedule.alphaBars[step];
      const snr = alphaBar / Math.max(1 - alphaBar, Number.EPSILON);
      const db = step === 0 ? 40 : Math.max(-40, Math.min(40, 10 * Math.log10(snr)));
      return top + ((40 - db) / 80) * plotHeight;
    };
    const alphaPoints = Array.from(schedule.alphaBars, (value, step) => `${x(step).toFixed(2)},${alphaY(value).toFixed(2)}`).join(" ");
    const snrPoints = Array.from(schedule.alphaBars, (_value, step) => `${x(step).toFixed(2)},${snrY(step).toFixed(2)}`).join(" ");
    return {
      width,
      height,
      left,
      right,
      top,
      bottom,
      plotWidth,
      plotHeight,
      x,
      alphaY,
      snrY,
      alphaPoints,
      snrPoints,
    };
  }, [schedule, totalSteps]);

  return (
    <div>
      <svg viewBox={`0 0 ${chart.width} ${chart.height}`} className="mt-2 w-full" role="img" aria-label="alpha 累乘与信噪比随扩散步变化曲线">
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const y = chart.top + tick * chart.plotHeight;
          return (
            <g key={tick}>
              <line x1={chart.left} x2={chart.width - chart.right} y1={y} y2={y} stroke="currentColor" className="text-slate-200 dark:text-slate-700" strokeWidth="0.7" />
              <text x={chart.left - 6} y={y + 3} textAnchor="end" fontSize="9" fill="currentColor" className="text-slate-400">
                {(1 - tick).toFixed(tick === 0 || tick === 1 ? 0 : 2)}
              </text>
              <text x={chart.width - chart.right + 6} y={y + 3} fontSize="9" fill="currentColor" className="text-slate-400">
                {Math.round(40 - tick * 80)}
              </text>
            </g>
          );
        })}
        <polyline points={chart.alphaPoints} fill="none" stroke="#3385fb" strokeWidth="2.2" strokeLinejoin="round" />
        <polyline points={chart.snrPoints} fill="none" stroke="#a855f7" strokeWidth="2.2" strokeLinejoin="round" />
        <line
          x1={chart.x(currentStep)}
          x2={chart.x(currentStep)}
          y1={chart.top}
          y2={chart.height - chart.bottom}
          stroke="currentColor"
          className="text-slate-400 dark:text-slate-500"
          strokeDasharray="3 3"
        />
        <circle cx={chart.x(currentStep)} cy={chart.alphaY(schedule.alphaBars[currentStep])} r="3.5" fill="#3385fb" stroke="white" strokeWidth="1.5" />
        <circle cx={chart.x(currentStep)} cy={chart.snrY(currentStep)} r="3.5" fill="#a855f7" stroke="white" strokeWidth="1.5" />
        {[0, totalSteps / 2, totalSteps].map((tick) => (
          <text key={tick} x={chart.x(tick)} y={chart.height - 8} textAnchor="middle" fontSize="9" fill="currentColor" className="text-slate-400">
            {tick}
          </text>
        ))}
      </svg>
      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] text-slate-500 dark:text-slate-400">
        <div className="flex gap-3">
          <span className="inline-flex items-center gap-1"><span className="h-1.5 w-3 rounded bg-brand-500" /> ᾱ_t（左轴）</span>
          <span className="inline-flex items-center gap-1"><span className="h-1.5 w-3 rounded bg-purple-500" /> SNR / dB（右轴）</span>
        </div>
        <span>横轴 t；SNR 显示范围 ±40 dB</span>
      </div>
    </div>
  );
}

function DiffusionWorkspace({ data }: { data: DiffusionSampleFile }) {
  const forwardCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const reverseCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [sceneId, setSceneId] = useState<Scene>(
    () => data.samples.find((item) => item.id === data.defaultSample)?.scene ?? data.samples[0].scene,
  );
  const [selectedExample, setSelectedExample] = useState(EXAMPLE_IMAGES[0].url);
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);
  const [uploadedName, setUploadedName] = useState("");
  const [sourceImage, setSourceImage] = useState<ImageData | null>(null);
  const [imageLoading, setImageLoading] = useState(true);
  const [imageError, setImageError] = useState<string | null>(null);
  const [seed, setSeed] = useState(42);
  const [totalSteps, setTotalSteps] = useState(100);
  const [currentStep, setCurrentStep] = useState(100);
  const [forwardPlaying, setForwardPlaying] = useState(false);
  const [forwardSpeed, setForwardSpeed] = useState(1);
  const [guidance, setGuidance] = useState(7.5);
  const [reverseIndex, setReverseIndex] = useState(0);

  const sample = data.samples.find((item) => item.scene === sceneId) ?? data.samples[0];
  const currentReverseStep = sample.steps[Math.min(reverseIndex, sample.steps.length - 1)] ?? sample.steps[0];
  const currentGuidance = sample.guidance.find((item) => item.scale === guidance) ?? sample.guidance[0];
  const imageSource = uploadedImage ?? selectedExample;
  const noise = useMemo(() => createGaussianNoise(seed), [seed]);
  const schedule = useMemo(() => createSchedule(totalSteps), [totalSteps]);
  const sceneCanvas = useMemo(() => createSceneCanvas(sample.scene, seed), [sample.scene, seed]);
  const alphaBar = schedule.alphaBars[currentStep];
  const snr = currentStep === 0 ? Number.POSITIVE_INFINITY : alphaBar / (1 - alphaBar);

  const replaySteps = useMemo<StepPlayerStep[]>(
    () => sample.steps.map((step, index) => ({
      title: `t = ${step.t} · ${step.label}`,
      description: `第 ${index + 1}/${sample.steps.length} 阶段，预设噪声占比 ${(step.noise * 100).toFixed(0)}%。由程序化场景图与固定 seed 噪声合成，不代表神经网络的中间预测。`,
    })),
    [sample],
  );

  const handleReplayStep = useCallback((_step: StepPlayerStep, index: number) => {
    setReverseIndex(index);
  }, []);

  useEffect(() => {
    let cancelled = false;
    setImageLoading(true);
    setImageError(null);
    const image = new Image();
    image.onload = () => {
      if (cancelled) return;
      const canvas = document.createElement("canvas");
      canvas.width = SIZE;
      canvas.height = SIZE;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) {
        setImageError("当前浏览器无法创建 Canvas");
        setImageLoading(false);
        return;
      }
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, SIZE, SIZE);
      const scale = Math.max(SIZE / image.naturalWidth, SIZE / image.naturalHeight);
      const width = image.naturalWidth * scale;
      const height = image.naturalHeight * scale;
      ctx.drawImage(image, (SIZE - width) / 2, (SIZE - height) / 2, width, height);
      setSourceImage(ctx.getImageData(0, 0, SIZE, SIZE));
      setImageLoading(false);
    };
    image.onerror = () => {
      if (cancelled) return;
      setSourceImage(null);
      setImageError("图像加载失败，请换用示例或其他图片");
      setImageLoading(false);
    };
    image.src = imageSource;
    return () => {
      cancelled = true;
    };
  }, [imageSource]);

  // 前向过程逐像素执行真实 DDPM 加噪公式；输入与显示分别归一化到 [-1,1] 和 [0,255]。
  useEffect(() => {
    const canvas = forwardCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !sourceImage) return;
    const output = ctx.createImageData(SIZE, SIZE);
    const signalScale = Math.sqrt(alphaBar);
    const noiseScale = Math.sqrt(1 - alphaBar);
    for (let pixel = 0; pixel < SIZE * SIZE; pixel += 1) {
      const target = pixel * 4;
      for (let channel = 0; channel < 3; channel += 1) {
        const x0 = sourceImage.data[target + channel] / 127.5 - 1;
        const xt = signalScale * x0 + noiseScale * noise[pixel * 3 + channel];
        output.data[target + channel] = clampByte((xt + 1) * 127.5);
      }
      output.data[target + 3] = 255;
    }
    ctx.putImageData(output, 0, 0);
  }, [alphaBar, noise, sourceImage]);

  // 反向仅做教学回放：逐步降低模糊与噪声权重，不调用也不伪装成 SD 推理。
  useEffect(() => {
    const canvas = reverseCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !currentReverseStep) return;
    const filtered = document.createElement("canvas");
    filtered.width = SIZE;
    filtered.height = SIZE;
    const filteredCtx = filtered.getContext("2d", { willReadFrequently: true });
    if (!filteredCtx) return;
    filteredCtx.filter = `blur(${(currentReverseStep.noise * 9).toFixed(2)}px)`;
    filteredCtx.drawImage(sceneCanvas, 0, 0);
    const clean = filteredCtx.getImageData(0, 0, SIZE, SIZE).data;
    const output = ctx.createImageData(SIZE, SIZE);
    const noiseWeight = currentReverseStep.noise;
    const signalWeight = 1 - noiseWeight;
    for (let pixel = 0; pixel < SIZE * SIZE; pixel += 1) {
      const target = pixel * 4;
      for (let channel = 0; channel < 3; channel += 1) {
        const noisePixel = clamp01(0.5 + noise[pixel * 3 + channel] * 0.22);
        const mixed = (clean[target + channel] / 255) * signalWeight + noisePixel * noiseWeight;
        output.data[target + channel] = clampByte(mixed * 255);
      }
      output.data[target + 3] = 255;
    }
    ctx.putImageData(output, 0, 0);
  }, [currentReverseStep, noise, sceneCanvas]);

  useEffect(() => {
    if (!forwardPlaying) return;
    if (currentStep >= totalSteps) {
      setForwardPlaying(false);
      return;
    }
    const stride = Math.max(1, Math.round(totalSteps / 200));
    const timer = window.setTimeout(() => {
      setCurrentStep((value) => Math.min(totalSteps, value + stride));
    }, 70 / forwardSpeed);
    return () => window.clearTimeout(timer);
  }, [currentStep, forwardPlaying, forwardSpeed, totalSteps]);

  const handleUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== "string") return;
      setUploadedImage(reader.result);
      setUploadedName(file.name);
    };
    reader.onerror = () => setImageError("读取上传图片失败，请重试");
    reader.readAsDataURL(file);
    event.target.value = "";
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-brand-100 bg-brand-50/60 px-3 py-2 text-[11px] dark:border-brand-900/50 dark:bg-brand-900/15">
        <p className="text-slate-600 dark:text-slate-300">
          <b className="text-brand-700 dark:text-brand-300">前向是真实逐像素计算</b>；反向用固定场景演示去噪阶段。两侧 t 刻度独立，请勿将回放理解为模型推理。
        </p>
        <span className="badge bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300">教学回放，非预训练 SD 推理</span>
      </div>

      <div className="grid gap-4 xl:grid-cols-[290px_minmax(0,1fr)]">
        <aside className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div>
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">Prompt 场景</h4>
            <div className="mt-2 grid grid-cols-2 gap-2">
              {data.samples.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setSceneId(item.scene);
                    setReverseIndex(0);
                  }}
                  className={`rounded-lg px-2 py-2 text-left text-xs font-semibold transition ${
                    sample.id === item.id
                      ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow"
                      : "border border-slate-200 text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-700"
                  }`}
                >
                  {item.title}
                </button>
              ))}
            </div>
            <p className="mt-2 rounded-lg bg-slate-50 px-2.5 py-2 font-mono text-[11px] text-brand-700 dark:bg-slate-800/60 dark:text-brand-300">
              “{sample.prompt}”
            </p>
          </div>

          <div>
            <div className="flex items-center justify-between gap-2">
              <h4 className="text-sm font-bold text-slate-900 dark:text-white">前向输入 x₀</h4>
              {uploadedImage && (
                <button type="button" onClick={() => setUploadedImage(null)} className="text-[10px] font-semibold text-brand-600 hover:underline dark:text-brand-300">
                  恢复示例
                </button>
              )}
            </div>
            <img src={imageSource} alt={uploadedName || "扩散模型示例输入"} className="mt-2 h-28 w-full rounded-lg border border-slate-200 object-cover dark:border-slate-700" />
            <div className="mt-2 grid grid-cols-[minmax(0,1fr)_auto] gap-2">
              <select
                value={selectedExample}
                onChange={(event) => {
                  setSelectedExample(event.target.value);
                  setUploadedImage(null);
                }}
                className="min-w-0 rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                aria-label="选择输入示例图"
              >
                {EXAMPLE_IMAGES.map((item) => <option key={item.id} value={item.url}>{item.label}</option>)}
              </select>
              <label className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-slate-600 transition hover:border-brand-300 dark:border-slate-700 dark:text-slate-300 dark:hover:border-brand-700">
                上传
                <input type="file" accept="image/*" onChange={handleUpload} className="hidden" />
              </label>
            </div>
            <p className="mt-1.5 text-[10px] leading-relaxed text-slate-400">图片仅在本机 Canvas 中处理，不会上传到服务器。</p>
            {imageError && <p className="mt-1.5 text-[10px] text-rose-500">{imageError}</p>}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <label className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              随机种子 seed
              <input
                type="number"
                min={0}
                max={999999}
                step={1}
                value={seed}
                onChange={(event) => setSeed(Math.max(0, Math.min(999999, Math.trunc(Number(event.target.value) || 0))))}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 font-mono text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              />
            </label>
            <label className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              总扩散步 T
              <select
                value={totalSteps}
                onChange={(event) => {
                  const next = Number(event.target.value);
                  setTotalSteps(next);
                  setCurrentStep((value) => Math.min(value, next));
                  setForwardPlaying(false);
                }}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              >
                {TOTAL_STEP_OPTIONS.map((item) => <option key={item} value={item}>{item}</option>)}
              </select>
            </label>
          </div>
          <button
            type="button"
            onClick={() => setSeed(Math.floor(Math.random() * 1000000))}
            className="-mt-2 w-full rounded-lg border border-slate-200 py-1.5 text-[11px] font-semibold text-slate-500 transition hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-400 dark:hover:border-brand-700 dark:hover:text-brand-300"
          >
            换一个 seed（当前序列固定可复现）
          </button>

          <div>
            <label className="flex items-center justify-between text-xs font-semibold text-slate-500 dark:text-slate-400">
              Guidance scale
              <select value={guidance} onChange={(event) => setGuidance(Number(event.target.value))} className="rounded-md border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
                {sample.guidance.map((item) => <option key={item.scale} value={item.scale}>{item.scale}</option>)}
              </select>
            </label>
            <p className="mt-2 rounded-lg bg-violet-50 px-2.5 py-2 text-[11px] leading-relaxed text-violet-700 dark:bg-violet-900/20 dark:text-violet-300">
              {currentGuidance?.description}
            </p>
            <p className="mt-1 text-[10px] leading-relaxed text-slate-400">说明文字来自样本 JSON；教学回放不执行 CFG，刻度不改变像素计算。</p>
          </div>
        </aside>

        <div className="min-w-0 space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">前向加噪 x_t</h4>
                <span className="badge bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300">真实数学计算</span>
              </div>
              <div className="relative mt-3 overflow-hidden rounded-xl bg-slate-950">
                <canvas ref={forwardCanvasRef} width={SIZE} height={SIZE} className="block h-auto w-full" role="img" aria-label={`第 ${currentStep} 步真实加噪结果`} />
                {imageLoading && <div className="absolute inset-0 flex items-center justify-center bg-slate-950/70 text-xs text-slate-300">正在读取输入图…</div>}
              </div>
              <p className="mt-2 rounded-lg bg-slate-50 px-2.5 py-2 text-center font-mono text-[11px] text-brand-700 dark:bg-slate-800/60 dark:text-brand-300">
                x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε
              </p>
              <div className="mt-2 grid grid-cols-2 gap-2 text-center">
                <div className="rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800/60">
                  <p className="text-[10px] text-slate-400">当前 t / T</p>
                  <p className="text-sm font-bold tabular-nums text-slate-800 dark:text-slate-100">{currentStep} / {totalSteps}</p>
                </div>
                <div className="rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800/60">
                  <p className="text-[10px] text-slate-400">噪声方差占比 1−ᾱ_t</p>
                  <p className="text-sm font-bold tabular-nums text-amber-600 dark:text-amber-300">{((1 - alphaBar) * 100).toFixed(2)}%</p>
                </div>
              </div>

              <div className="mt-3">
                <input
                  type="range"
                  min={0}
                  max={totalSteps}
                  step={1}
                  value={currentStep}
                  onChange={(event) => {
                    setForwardPlaying(false);
                    setCurrentStep(Number(event.target.value));
                  }}
                  className="w-full accent-brand-500"
                  aria-label="前向扩散步 t"
                />
                <div className="mt-2 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={currentStep >= totalSteps}
                    onClick={() => {
                      setForwardPlaying(false);
                      setCurrentStep((value) => Math.min(totalSteps, value + 1));
                    }}
                    className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-semibold text-slate-600 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
                  >
                    单步 +1
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      if (!forwardPlaying && currentStep >= totalSteps) setCurrentStep(0);
                      setForwardPlaying((value) => !value);
                    }}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${forwardPlaying ? "bg-rose-500 text-white" : "bg-gradient-to-r from-brand-500 to-violet-500 text-white"}`}
                  >
                    {forwardPlaying ? "暂停" : "播放加噪"}
                  </button>
                  <button type="button" onClick={() => { setForwardPlaying(false); setCurrentStep(0); }} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
                    重置
                  </button>
                  <div className="ml-auto flex rounded-lg border border-slate-200 p-0.5 dark:border-slate-700">
                    {SPEEDS.map((speed) => (
                      <button key={speed} type="button" onClick={() => setForwardSpeed(speed)} className={`rounded px-1.5 py-0.5 text-[10px] ${forwardSpeed === speed ? "bg-brand-500 text-white" : "text-slate-400"}`}>
                        {speed}×
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </section>

            <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-sm font-bold text-slate-900 dark:text-white">反向去噪回放</h4>
                <span className="badge bg-amber-100 text-amber-700 dark:bg-amber-900/40 dark:text-amber-300">程序化教学演示</span>
              </div>
              <div className="mt-3 overflow-hidden rounded-xl bg-slate-950">
                <canvas ref={reverseCanvasRef} width={SIZE} height={SIZE} className="block h-auto w-full" role="img" aria-label={`${currentReverseStep?.label ?? "去噪"}教学回放画面`} />
              </div>
              <div className="mt-3 flex items-end justify-between gap-3 rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
                <div>
                  <p className="text-[10px] text-slate-400">当前阶段 · t = {currentReverseStep?.t}</p>
                  <p className="mt-0.5 text-lg font-bold text-slate-800 dark:text-slate-100">{currentReverseStep?.label}</p>
                </div>
                <div className="text-right">
                  <p className="text-[10px] text-slate-400">样本噪声占比</p>
                  <p className="text-lg font-bold tabular-nums text-violet-600 dark:text-violet-300">{((currentReverseStep?.noise ?? 0) * 100).toFixed(0)}%</p>
                </div>
              </div>
              <div className="mt-2 grid grid-cols-5 gap-1">
                {sample.steps.map((step, index) => (
                  <div key={`${step.t}-${step.label}`} className={`rounded-md px-1 py-1.5 text-center text-[9px] leading-tight ${index === reverseIndex ? "bg-violet-100 font-semibold text-violet-700 dark:bg-violet-900/40 dark:text-violet-300" : "bg-slate-50 text-slate-400 dark:bg-slate-800/50"}`}>
                    {step.label}
                  </div>
                ))}
              </div>
              <p className="mt-2 text-[10px] leading-relaxed text-slate-400">目标画面由 Canvas 场景绘制，再与同 seed 噪声混合并逐阶段降低模糊；没有加载 Stable Diffusion 权重。</p>
              <p className="mt-2 text-[10px] text-slate-400">参考采样步数：{sample.samplingSteps}；此处按样本 JSON 的 5 个关键时刻回放。</p>
            </section>
          </div>

          <StepPlayer key={sample.id} steps={replaySteps} showImages={false} interval={1500} onStepChange={handleReplayStep} />
        </div>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h4 className="text-sm font-bold text-slate-900 dark:text-white">噪声调度：ᾱ_t 与 SNR</h4>
            <p className="mt-1 text-[11px] text-slate-400">β 从 1e-4 线性增至 0.02；SNR = ᾱ_t / (1 − ᾱ_t)，所有点均由当前 T 实时计算。</p>
          </div>
          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
              <p className="text-[10px] text-slate-400">β_t</p>
              <p className="text-xs font-bold tabular-nums text-slate-700 dark:text-slate-200">{currentStep === 0 ? "—" : schedule.betas[currentStep].toFixed(5)}</p>
            </div>
            <div className="rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
              <p className="text-[10px] text-slate-400">ᾱ_t</p>
              <p className="text-xs font-bold tabular-nums text-brand-600 dark:text-brand-300">{formatMetric(alphaBar)}</p>
            </div>
            <div className="rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
              <p className="text-[10px] text-slate-400">SNR</p>
              <p className="text-xs font-bold tabular-nums text-violet-600 dark:text-violet-300">{formatMetric(snr)}</p>
            </div>
          </div>
        </div>
        <ScheduleChart schedule={schedule} totalSteps={totalSteps} currentStep={currentStep} />
      </section>
    </div>
  );
}

export default function DiffusionLab(_props: { meta: CaseMeta }) {
  const [data, setData] = useState<DiffusionSampleFile | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/models/diffusion/diffusion_samples.json", { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json() as Promise<DiffusionSampleFile>;
      })
      .then((body) => {
        if (!body.samples.length) throw new Error("样本为空");
        setData(body);
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === "AbortError") return;
        setError("Diffusion 演示样本加载失败，请检查静态资源。 ");
      });
    return () => controller.abort();
  }, []);

  if (error) {
    return <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-600 dark:border-rose-900/50 dark:bg-rose-900/20 dark:text-rose-300">{error}</div>;
  }
  if (!data) {
    return <div className="rounded-xl border border-slate-200 bg-white p-6 text-center text-xs text-slate-400 dark:border-slate-800 dark:bg-slate-900">正在加载 Diffusion 场景与步骤…</div>;
  }
  return <DiffusionWorkspace data={data} />;
}
