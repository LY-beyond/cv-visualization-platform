import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
} from "react";

import type { CaseMeta } from "../../api/types";
import ParamPanel from "../../components/ParamPanel";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import CaseFrame from "../CaseFrame";
import { numberValue, useCaseValues } from "../params";

const PATCH_SIZE = 96;
const MIN_GRADIENT = 0.05;
const DEFAULT_PRIMARY: Point = { x: 66, y: 41 };
const DEFAULT_SECONDARY: Point = { x: 78, y: 47 };

const REPLAY_STEPS: StepPlayerStep[] = [
  {
    title: "亮度恒定假设",
    latex: "I(x,y,t)=I(x+u,y+v,t+1)",
    description:
      "同一物理点在相邻帧中亮度近似不变。第二帧由第一帧按 (dx, dy) 双线性采样位移并加入确定性噪声，不是预设结果图。",
  },
  {
    title: "泰勒展开得到约束方程",
    latex:
      "I+I_xu+I_yv+I_t\\approx I\\ \\Longrightarrow\\ I_xu+I_yv+I_t=0",
    description:
      "对小位移作一阶泰勒展开。中心差分计算空间梯度 Iₓ、Iᵧ，固定像素的帧差计算 Iₜ；每个观察点因此在 (u,v) 平面产生一条直线。",
  },
  {
    title: "法向流与孔径问题",
    latex:
      "\\mathbf f_n=-I_t\\frac{(I_x,I_y)}{I_x^2+I_y^2},\\qquad \\mathbf f=\\mathbf f_n+\\lambda(-I_y,I_x)",
    description:
      "一个方程无法唯一确定两个未知数。只能确定沿图像梯度方向的法向流；沿约束线（边缘切向）的分量不可见，空心点都是同一方程的可行解。",
  },
  {
    title: "邻域约束与最小二乘",
    latex:
      "\\min_{u,v}\\sum_{i\\in\\mathcal N}(I_{x,i}u+I_{y,i}v+I_{t,i})^2",
    description:
      "假设局部邻域共享运动，不同梯度方向提供独立方程。图中两个观察点的直线交点就是双点最小二乘解；LK 则把同样的法方程推广到窗口内全部像素。",
  },
];

interface Point {
  x: number;
  y: number;
}

interface Vector {
  x: number;
  y: number;
}

interface Observation extends Point {
  ix: number;
  iy: number;
  it: number;
}

interface SpatialGradients {
  x: Float32Array;
  y: Float32Array;
}

type ActivePoint = "primary" | "secondary";

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.max(minimum, Math.min(maximum, value));
}

function pixelIndex(x: number, y: number): number {
  return y * PATCH_SIZE + x;
}

/** 程序化生成含旋转边缘、圆形结构与多频纹理的灰度图像块。 */
function createSourcePatch(): Uint8ClampedArray {
  const pixels = new Uint8ClampedArray(PATCH_SIZE * PATCH_SIZE);
  const angle = -0.38;
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);

  for (let y = 0; y < PATCH_SIZE; y += 1) {
    for (let x = 0; x < PATCH_SIZE; x += 1) {
      const offsetX = x - 48;
      const offsetY = y - 48;
      const rotatedX = cosine * offsetX - sine * offsetY;
      const rotatedY = sine * offsetX + cosine * offsetY;
      let value =
        35 +
        10 * Math.sin(x * 0.17) +
        8 * Math.cos(y * 0.14) +
        5 * Math.sin((x - y) * 0.11);

      if (Math.abs(rotatedX) < 32 && Math.abs(rotatedY) < 29) {
        value =
          132 +
          28 * Math.sin(rotatedX * 0.24) +
          22 * Math.cos(rotatedY * 0.29) +
          14 * Math.sin((rotatedX + rotatedY) * 0.19);
      }

      const circleDistance = Math.hypot(x - 20, y - 23);
      if (circleDistance < 13) {
        value = 211 - circleDistance * 2.5 + 9 * Math.sin((x + y) * 0.4);
      }

      const darkDiskDistance = Math.hypot(x - 77, y - 75);
      if (darkDiskDistance < 11) {
        value = 62 + darkDiskDistance * 3 + 10 * Math.cos((x - y) * 0.35);
      }
      pixels[pixelIndex(x, y)] = value;
    }
  }
  return pixels;
}

function sampleBilinear(source: Uint8ClampedArray, x: number, y: number): number {
  const clampedX = clamp(x, 0, PATCH_SIZE - 1);
  const clampedY = clamp(y, 0, PATCH_SIZE - 1);
  const x0 = Math.floor(clampedX);
  const y0 = Math.floor(clampedY);
  const x1 = Math.min(x0 + 1, PATCH_SIZE - 1);
  const y1 = Math.min(y0 + 1, PATCH_SIZE - 1);
  const fx = clampedX - x0;
  const fy = clampedY - y0;
  const top = source[pixelIndex(x0, y0)] * (1 - fx) + source[pixelIndex(x1, y0)] * fx;
  const bottom = source[pixelIndex(x0, y1)] * (1 - fx) + source[pixelIndex(x1, y1)] * fx;
  return top * (1 - fy) + bottom * fy;
}

function stableNoise(x: number, y: number): number {
  const value = Math.sin(x * 12.9898 + y * 78.233 + 17.17) * 43758.5453;
  return (value - Math.floor(value)) * 2 - 1;
}

/** Iₜ 来自真实位移后的第二帧，而非用 -Iₓdx-Iᵧdy 反填。 */
function createDisplacedPatch(source: Uint8ClampedArray, dx: number, dy: number, noise: number): Uint8ClampedArray {
  const pixels = new Uint8ClampedArray(PATCH_SIZE * PATCH_SIZE);
  for (let y = 0; y < PATCH_SIZE; y += 1) {
    for (let x = 0; x < PATCH_SIZE; x += 1) {
      const displaced = sampleBilinear(source, x - dx, y - dy);
      pixels[pixelIndex(x, y)] = displaced + stableNoise(x, y) * noise * 32;
    }
  }
  return pixels;
}

function createSpatialGradients(source: Uint8ClampedArray): SpatialGradients {
  const xGradients = new Float32Array(PATCH_SIZE * PATCH_SIZE);
  const yGradients = new Float32Array(PATCH_SIZE * PATCH_SIZE);
  for (let y = 0; y < PATCH_SIZE; y += 1) {
    for (let x = 0; x < PATCH_SIZE; x += 1) {
      const left = pixelIndex(Math.max(0, x - 1), y);
      const right = pixelIndex(Math.min(PATCH_SIZE - 1, x + 1), y);
      const top = pixelIndex(x, Math.max(0, y - 1));
      const bottom = pixelIndex(x, Math.min(PATCH_SIZE - 1, y + 1));
      xGradients[pixelIndex(x, y)] = (source[right] - source[left]) / 2;
      yGradients[pixelIndex(x, y)] = (source[bottom] - source[top]) / 2;
    }
  }
  return { x: xGradients, y: yGradients };
}

function observePoint(
  point: Point,
  source: Uint8ClampedArray,
  displaced: Uint8ClampedArray,
  gradients: SpatialGradients,
): Observation {
  const index = pixelIndex(point.x, point.y);
  return {
    ...point,
    ix: gradients.x[index],
    iy: gradients.y[index],
    it: displaced[index] - source[index],
  };
}

function getNormalFlow(observation: Observation): Vector | null {
  const denominator = observation.ix ** 2 + observation.iy ** 2;
  if (denominator < MIN_GRADIENT ** 2) return null;
  return {
    x: (-observation.it * observation.ix) / denominator,
    y: (-observation.it * observation.iy) / denominator,
  };
}

function getConstraintSegment(observation: Observation): { start: Vector; end: Vector } | null {
  const normal = getNormalFlow(observation);
  const magnitude = Math.hypot(observation.ix, observation.iy);
  if (!normal || magnitude < MIN_GRADIENT) return null;
  const tangent = { x: -observation.iy / magnitude, y: observation.ix / magnitude };
  return {
    start: { x: normal.x - tangent.x * 80, y: normal.y - tangent.y * 80 },
    end: { x: normal.x + tangent.x * 80, y: normal.y + tangent.y * 80 },
  };
}

function solveTwoPoints(first: Observation, second: Observation): Vector | null {
  const determinant = first.ix * second.iy - first.iy * second.ix;
  const scale = Math.max(1, Math.hypot(first.ix, first.iy) * Math.hypot(second.ix, second.iy));
  if (Math.abs(determinant) < scale * 0.001) return null;
  const firstRight = -first.it;
  const secondRight = -second.it;
  return {
    x: (firstRight * second.iy - first.iy * secondRight) / determinant,
    y: (first.ix * secondRight - firstRight * second.ix) / determinant,
  };
}

function gradientArrow(observation: Observation, length: number): { start: Point; end: Point } | null {
  const magnitude = Math.hypot(observation.ix, observation.iy);
  if (magnitude < MIN_GRADIENT) return null;
  return {
    start: { x: observation.x, y: observation.y },
    end: {
      x: observation.x + (observation.ix / magnitude) * length,
      y: observation.y + (observation.iy / magnitude) * length,
    },
  };
}

function formatNumber(value: number, digits = 2): string {
  const normalized = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
  return normalized.toFixed(digits);
}

function equationText(observation: Observation): string {
  return `${formatNumber(observation.ix)}·u ${observation.iy >= 0 ? "+" : "−"} ${formatNumber(
    Math.abs(observation.iy),
  )}·v ${observation.it >= 0 ? "+" : "−"} ${formatNumber(Math.abs(observation.it))} = 0`;
}

function paintGrayscale(canvas: HTMLCanvasElement | null, pixels: Uint8ClampedArray): void {
  if (!canvas) return;
  const context = canvas.getContext("2d");
  if (!context) return;
  const image = context.createImageData(PATCH_SIZE, PATCH_SIZE);
  for (let index = 0; index < pixels.length; index += 1) {
    const offset = index * 4;
    image.data[offset] = pixels[index];
    image.data[offset + 1] = pixels[index];
    image.data[offset + 2] = pixels[index];
    image.data[offset + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

export default function FlowConstraintLab({ meta }: { meta: CaseMeta }) {
  const { values, setValue } = useCaseValues(meta.params);
  const dx = clamp(Math.round(numberValue(values, "dx", 6)), -12, 12);
  const dy = clamp(Math.round(numberValue(values, "dy", 3)), -10, 10);
  const noise = clamp(numberValue(values, "noise", 0.2), 0, 1);

  const firstCanvasRef = useRef<HTMLCanvasElement>(null);
  const secondCanvasRef = useRef<HTMLCanvasElement>(null);
  const [points, setPoints] = useState<{ primary: Point; secondary: Point }>({
    primary: DEFAULT_PRIMARY,
    secondary: DEFAULT_SECONDARY,
  });
  const [activePoint, setActivePoint] = useState<ActivePoint>("primary");
  const [activeStep, setActiveStep] = useState(0);

  const source = useMemo(createSourcePatch, []);
  const displaced = useMemo(() => createDisplacedPatch(source, dx, dy, noise), [source, dx, dy, noise]);
  const gradients = useMemo(() => createSpatialGradients(source), [source]);
  const primary = useMemo(
    () => observePoint(points.primary, source, displaced, gradients),
    [points.primary, source, displaced, gradients],
  );
  const secondary = useMemo(
    () => observePoint(points.secondary, source, displaced, gradients),
    [points.secondary, source, displaced, gradients],
  );

  useEffect(() => {
    paintGrayscale(firstCanvasRef.current, source);
    paintGrayscale(secondCanvasRef.current, displaced);
  }, [source, displaced]);

  const primaryNormal = getNormalFlow(primary);
  const primarySegment = getConstraintSegment(primary);
  const secondarySegment = getConstraintSegment(secondary);
  const primaryGradientArrow = gradientArrow(primary, 15);
  const secondaryGradientArrow = gradientArrow(secondary, 12);
  const leastSquares = solveTwoPoints(primary, secondary);
  const trueResidual = primary.ix * dx + primary.iy * dy + primary.it;
  const gradientProduct = Math.hypot(primary.ix, primary.iy) * Math.hypot(secondary.ix, secondary.iy);
  const independence =
    gradientProduct < MIN_GRADIENT ** 2
      ? 0
      : Math.abs(primary.ix * secondary.iy - primary.iy * secondary.ix) / gradientProduct;
  const constraintAngle = Math.asin(clamp(independence, 0, 1)) * (180 / Math.PI);

  const updateActivePoint = useCallback(
    (x: number, y: number) => {
      const next = {
        x: clamp(Math.round(x), 1, PATCH_SIZE - 2),
        y: clamp(Math.round(y), 1, PATCH_SIZE - 2),
      };
      setPoints((previous) =>
        activePoint === "primary" ? { ...previous, primary: next } : { ...previous, secondary: next },
      );
    },
    [activePoint],
  );

  const handlePatchClick = (event: MouseEvent<HTMLCanvasElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    updateActivePoint(
      ((event.clientX - bounds.left) / bounds.width) * PATCH_SIZE,
      ((event.clientY - bounds.top) / bounds.height) * PATCH_SIZE,
    );
  };

  const handlePatchKeyDown = (event: KeyboardEvent<HTMLCanvasElement>) => {
    const offsets: Record<string, Point> = {
      ArrowLeft: { x: -1, y: 0 },
      ArrowRight: { x: 1, y: 0 },
      ArrowUp: { x: 0, y: -1 },
      ArrowDown: { x: 0, y: 1 },
    };
    const offset = offsets[event.key];
    if (!offset) return;
    event.preventDefault();
    const current = points[activePoint];
    updateActivePoint(current.x + offset.x, current.y + offset.y);
  };

  const handleReplayStep = useCallback((_step: StepPlayerStep, index: number) => {
    setActiveStep(index);
  }, []);

  const mapU = (u: number) => 180 + u * 10;
  const mapV = (v: number) => 140 - v * 9;
  const showPrimaryConstraint = activeStep >= 1;
  const showAperture = activeStep >= 2;
  const showNeighborhood = activeStep >= 3;

  const apertureCandidates = showAperture && !showNeighborhood
    ? (Math.abs(primary.iy) >= MIN_GRADIENT
        ? [-8, 0, 8].map((u) => ({ x: u, y: (-primary.it - primary.ix * u) / primary.iy }))
        : Math.abs(primary.ix) >= MIN_GRADIENT
          ? [-6, 0, 6].map((v) => ({ x: -primary.it / primary.ix, y: v }))
          : []
      ).filter((point) => Math.abs(point.x) <= 14 && Math.abs(point.y) <= 12)
    : [];

  return (
    <CaseFrame meta={meta}>
      <ParamPanel specs={meta.params} values={values} onChange={setValue} />

      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-800/50">
        <span className="mr-1 text-xs font-medium text-slate-600 dark:text-slate-300">选点模式</span>
        {([
          ["primary", "P₁ 主观察点", primary],
          ["secondary", "P₂ 邻域点", secondary],
        ] as const).map(([key, label, point]) => (
          <button
            key={key}
            type="button"
            onClick={() => setActivePoint(key)}
            aria-pressed={activePoint === key}
            className={[
              "rounded-lg border px-3 py-1.5 font-mono text-xs transition-colors",
              activePoint === key
                ? key === "primary"
                  ? "border-cyan-500 bg-cyan-500 text-white"
                  : "border-violet-500 bg-violet-500 text-white"
                : "border-slate-200 bg-white text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300",
            ].join(" ")}
          >
            {label} ({point.x}, {point.y})
          </button>
        ))}
        <span className="text-[11px] text-slate-400">点击第一帧选点；聚焦画布后可用方向键微调</span>
      </div>

      <div className="grid items-start gap-4 xl:grid-cols-3">
        <section className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <div className="flex items-center justify-between gap-2">
            <h4 className="text-sm font-semibold text-slate-700 dark:text-slate-200">第一帧 · Frame t</h4>
            <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">96×96</span>
          </div>
          <div className="relative mt-3 overflow-hidden rounded-lg border border-slate-700 bg-slate-950">
            <canvas
              ref={firstCanvasRef}
              width={PATCH_SIZE}
              height={PATCH_SIZE}
              tabIndex={0}
              aria-label="第一帧图像块，点击设置当前观察点，方向键微调"
              onClick={handlePatchClick}
              onKeyDown={handlePatchKeyDown}
              className="block h-auto w-full cursor-crosshair outline-none focus:ring-2 focus:ring-inset focus:ring-brand-400"
            />
            <svg viewBox={`0 0 ${PATCH_SIZE} ${PATCH_SIZE}`} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true">
              <defs>
                <marker id="image-gradient-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto">
                  <path d="M0 0L8 4L0 8Z" fill="#fbbf24" />
                </marker>
                <marker id="image-secondary-gradient-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto">
                  <path d="M0 0L8 4L0 8Z" fill="#c4b5fd" />
                </marker>
              </defs>
              {activeStep >= 1 && primaryGradientArrow && (
                <g>
                  <line x1={primaryGradientArrow.start.x} y1={primaryGradientArrow.start.y} x2={primaryGradientArrow.end.x} y2={primaryGradientArrow.end.y} stroke="#fbbf24" strokeWidth="1.4" markerEnd="url(#image-gradient-arrow)" />
                  <text x={primaryGradientArrow.end.x + 2} y={primaryGradientArrow.end.y - 1} fill="#fde68a" fontSize="4" fontWeight="700">∇I₁</text>
                </g>
              )}
              {showNeighborhood && secondaryGradientArrow && (
                <g>
                  <line x1={secondaryGradientArrow.start.x} y1={secondaryGradientArrow.start.y} x2={secondaryGradientArrow.end.x} y2={secondaryGradientArrow.end.y} stroke="#c4b5fd" strokeWidth="1.2" markerEnd="url(#image-secondary-gradient-arrow)" />
                  <text x={secondaryGradientArrow.end.x + 2} y={secondaryGradientArrow.end.y - 1} fill="#ddd6fe" fontSize="4" fontWeight="700">∇I₂</text>
                </g>
              )}
              <circle cx={primary.x} cy={primary.y} r={activePoint === "primary" ? 3.2 : 2.4} fill="#06b6d4" stroke="#ecfeff" strokeWidth={activePoint === "primary" ? 1 : 0.5} />
              <text x={primary.x + 4} y={primary.y - 3} fill="#a5f3fc" fontSize="4.5" fontWeight="700">P₁</text>
              {showNeighborhood && (
                <g>
                  <circle cx={secondary.x} cy={secondary.y} r={activePoint === "secondary" ? 3.2 : 2.4} fill="#8b5cf6" stroke="#f5f3ff" strokeWidth={activePoint === "secondary" ? 1 : 0.5} />
                  <text x={secondary.x + 4} y={secondary.y - 3} fill="#ddd6fe" fontSize="4.5" fontWeight="700">P₂</text>
                </g>
              )}
            </svg>
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">黄色箭头为归一化梯度方向；数值使用原始中心差分幅度。</p>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <div className="flex items-center justify-between gap-2">
            <h4 className="text-sm font-semibold text-slate-700 dark:text-slate-200">第二帧 · Frame t+1</h4>
            <span className="rounded bg-emerald-50 px-2 py-0.5 font-mono text-[10px] text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-300">dx={dx}, dy={dy}</span>
          </div>
          <div className="relative mt-3 overflow-hidden rounded-lg border border-slate-700 bg-slate-950">
            <canvas ref={secondCanvasRef} width={PATCH_SIZE} height={PATCH_SIZE} aria-label="按位移和噪声真实生成的第二帧" className="block h-auto w-full" />
            <svg viewBox={`0 0 ${PATCH_SIZE} ${PATCH_SIZE}`} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true">
              <defs>
                <marker id="pair-truth-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto">
                  <path d="M0 0L8 4L0 8Z" fill="#34d399" />
                </marker>
              </defs>
              {showAperture && (
                <g>
                  <circle cx={primary.x} cy={primary.y} r="2.5" fill="none" stroke="#a7f3d0" strokeWidth="0.7" strokeDasharray="1.5 1.5" />
                  <line x1={primary.x} y1={primary.y} x2={primary.x + dx} y2={primary.y + dy} stroke="#34d399" strokeWidth="1.4" markerEnd="url(#pair-truth-arrow)" />
                </g>
              )}
              <circle cx={primary.x + dx} cy={primary.y + dy} r="2.5" fill="#10b981" stroke="#ecfdf5" strokeWidth="0.7" />
              <text x={primary.x + dx + 4} y={primary.y + dy - 3} fill="#a7f3d0" fontSize="4.5" fontWeight="700">P₁′</text>
              {showNeighborhood && (
                <g>
                  <circle cx={secondary.x + dx} cy={secondary.y + dy} r="2.5" fill="#8b5cf6" stroke="#f5f3ff" strokeWidth="0.7" />
                  <text x={secondary.x + dx + 4} y={secondary.y + dy - 3} fill="#ddd6fe" fontSize="4.5" fontWeight="700">P₂′</text>
                </g>
              )}
            </svg>
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">I₂(x,y)=I₁(x−dx,y−dy)+噪声；绿色箭头是真实位移。</p>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-sm font-semibold text-slate-700 dark:text-slate-200">速度空间 · (u,v)</h4>
            <div className="flex flex-wrap gap-2 text-[10px] text-slate-400">
              <span className="text-cyan-500">— P₁ 约束</span>
              {showNeighborhood && <span className="text-violet-400">— P₂ 约束</span>}
              {showAperture && <span className="text-amber-500">→ 法向流</span>}
              {showAperture && <span className="text-emerald-500">→ 真实位移</span>}
            </div>
          </div>
          <svg viewBox="0 0 360 280" role="img" aria-label="光流约束线、法向流、真实位移与双点最小二乘解" className="mt-1 w-full">
            <defs>
              <clipPath id="flow-constraint-plot-clip"><rect x="30" y="23" width="300" height="234" /></clipPath>
              <marker id="plot-normal-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#f59e0b" /></marker>
              <marker id="plot-truth-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#10b981" /></marker>
            </defs>
            <rect x="30" y="23" width="300" height="234" rx="8" fill="#0f172a" />
            {[-10, -5, 0, 5, 10].map((tick) => (
              <g key={`u-${tick}`}>
                <line x1={mapU(tick)} y1="23" x2={mapU(tick)} y2="257" stroke={tick === 0 ? "#64748b" : "#263449"} strokeWidth={tick === 0 ? 1.2 : 0.7} />
                <text x={mapU(tick)} y="271" textAnchor="middle" fill="#8291a7" fontSize="9">{tick}</text>
              </g>
            ))}
            {[-10, -5, 0, 5, 10].map((tick) => (
              <g key={`v-${tick}`}>
                <line x1="30" y1={mapV(tick)} x2="330" y2={mapV(tick)} stroke={tick === 0 ? "#64748b" : "#263449"} strokeWidth={tick === 0 ? 1.2 : 0.7} />
                <text x="23" y={mapV(tick) + 3} textAnchor="end" fill="#8291a7" fontSize="9">{tick}</text>
              </g>
            ))}
            <text x="322" y="134" fill="#cbd5e1" fontSize="11" fontWeight="700">u</text>
            <text x="187" y="36" fill="#cbd5e1" fontSize="11" fontWeight="700">v</text>
            <g clipPath="url(#flow-constraint-plot-clip)">
              {showPrimaryConstraint && primarySegment && (
                <line x1={mapU(primarySegment.start.x)} y1={mapV(primarySegment.start.y)} x2={mapU(primarySegment.end.x)} y2={mapV(primarySegment.end.y)} stroke="#22d3ee" strokeWidth="2.2" />
              )}
              {showNeighborhood && secondarySegment && (
                <line x1={mapU(secondarySegment.start.x)} y1={mapV(secondarySegment.start.y)} x2={mapU(secondarySegment.end.x)} y2={mapV(secondarySegment.end.y)} stroke="#a78bfa" strokeWidth="2.2" />
              )}
              {showAperture && primaryNormal && (
                <g>
                  <line x1={mapU(0)} y1={mapV(0)} x2={mapU(primaryNormal.x)} y2={mapV(primaryNormal.y)} stroke="#f59e0b" strokeWidth="2" markerEnd="url(#plot-normal-arrow)" />
                  <circle cx={mapU(primaryNormal.x)} cy={mapV(primaryNormal.y)} r="3.5" fill="#fbbf24" />
                </g>
              )}
              {showAperture && (
                <g>
                  <line x1={mapU(0)} y1={mapV(0)} x2={mapU(dx)} y2={mapV(dy)} stroke="#10b981" strokeWidth="2" markerEnd="url(#plot-truth-arrow)" />
                  <circle cx={mapU(dx)} cy={mapV(dy)} r="4" fill="#10b981" stroke="#d1fae5" strokeWidth="1" />
                  <text x={mapU(dx) + 7} y={mapV(dy) - 7} fill="#6ee7b7" fontSize="10" fontWeight="700">真实</text>
                </g>
              )}
              {apertureCandidates.map((point, index) => (
                <g key={`${point.x}-${point.y}`}>
                  <circle cx={mapU(point.x)} cy={mapV(point.y)} r="4" fill="#0f172a" stroke="#cbd5e1" strokeWidth="1.3" />
                  <text x={mapU(point.x) + 6} y={mapV(point.y) - 5} fill="#cbd5e1" fontSize="9">{String.fromCharCode(65 + index)}</text>
                </g>
              ))}
              {showNeighborhood && leastSquares && (
                <g>
                  <circle cx={mapU(leastSquares.x)} cy={mapV(leastSquares.y)} r="8" fill="none" stroke="#fb7185" strokeWidth="1" strokeDasharray="2 2" />
                  <circle cx={mapU(leastSquares.x)} cy={mapV(leastSquares.y)} r="4.5" fill="#fb7185" stroke="#ffe4e6" strokeWidth="1" />
                </g>
              )}
            </g>
            {!showPrimaryConstraint && <text x="180" y="82" textAnchor="middle" fill="#8291a7" fontSize="11">下一步：一阶展开生成约束线</text>}
            {showPrimaryConstraint && !primarySegment && <text x="180" y="82" textAnchor="middle" fill="#fda4af" fontSize="11">当前点梯度过弱，无法形成有效约束</text>}
            {showNeighborhood && leastSquares && Math.abs(leastSquares.x) <= 15 && Math.abs(leastSquares.y) <= 13 && (
              <text x={clamp(mapU(leastSquares.x) + 10, 45, 275)} y={clamp(mapV(leastSquares.y) - 10, 38, 245)} fill="#fda4af" fontSize="10" fontWeight="700">双点 LS 解</text>
            )}
          </svg>
          <p className="text-[11px] leading-relaxed text-slate-400">速度图采用数学坐标（+v 向上）。{showAperture && !showNeighborhood ? " A、B、C 等空心点均满足同一约束。" : ""}</p>
        </section>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {[
          ["观察点 P₁", `(${primary.x}, ${primary.y})`, "text-cyan-600 dark:text-cyan-300"],
          ["空间梯度 Iₓ", formatNumber(primary.ix), "text-slate-700 dark:text-slate-200"],
          ["空间梯度 Iᵧ", formatNumber(primary.iy), "text-slate-700 dark:text-slate-200"],
          ["时间梯度 Iₜ", formatNumber(primary.it), "text-slate-700 dark:text-slate-200"],
        ].map(([label, value, className]) => (
          <div key={label} className="rounded-xl border border-slate-200 bg-white px-3 py-2.5 dark:border-slate-700 dark:bg-slate-900">
            <p className="text-[11px] text-slate-400">{label}</p>
            <p className={`mt-1 font-mono text-sm font-semibold ${className}`}>{value}</p>
          </div>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-cyan-200 bg-cyan-50/60 p-4 dark:border-cyan-900/60 dark:bg-cyan-950/20">
          <p className="text-xs font-semibold text-cyan-700 dark:text-cyan-300">P₁ 当前约束</p>
          <p className="mt-2 overflow-x-auto font-mono text-sm text-slate-700 dark:text-slate-200">{equationText(primary)}</p>
          <div className="mt-3 grid gap-2 text-xs text-slate-500 dark:text-slate-400 sm:grid-cols-2">
            <p>法向流：<span className="font-mono text-amber-600 dark:text-amber-300">{primaryNormal ? `(${formatNumber(primaryNormal.x)}, ${formatNumber(primaryNormal.y)})` : "梯度不足"}</span></p>
            <p>真实位移残差：<span className="font-mono">{formatNumber(trueResidual)}</span></p>
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">理想小位移且无噪声时残差接近 0；大位移的一阶近似误差与噪声会使真实点略微偏离约束线。</p>
        </section>

        <section className="rounded-xl border border-violet-200 bg-violet-50/60 p-4 dark:border-violet-900/60 dark:bg-violet-950/20">
          <p className="text-xs font-semibold text-violet-700 dark:text-violet-300">孔径问题 → 邻域约束</p>
          {leastSquares ? (
            <p className="mt-2 font-mono text-sm text-slate-700 dark:text-slate-200">双点 LS：u={formatNumber(leastSquares.x)}, v={formatNumber(leastSquares.y)}</p>
          ) : (
            <p className="mt-2 text-sm text-rose-500 dark:text-rose-300">P₁、P₂ 梯度近似平行或为零，矩阵秩不足，仍不能唯一求解。</p>
          )}
          <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">两梯度夹角：<span className="font-mono">{formatNumber(constraintAngle, 1)}°</span>；越接近 90°，两个约束越独立。</p>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">单点只有 1 个方程、2 个未知数。第 4 步显示 P₂ 约束线；非平行线的交点即为双点最小二乘解，完整 LK 会继续累加邻域全部像素。</p>
        </section>
      </div>

      <StepPlayer steps={REPLAY_STEPS} showImages={false} interval={2200} onStepChange={handleReplayStep} />
    </CaseFrame>
  );
}
