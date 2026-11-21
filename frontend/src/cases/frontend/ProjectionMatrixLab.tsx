import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import ParamPanel from "../../components/ParamPanel";
import Formula from "../../viz/Formula";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import CaseFrame from "../CaseFrame";
import { numberValue, useCaseValues } from "../params";

interface Vec3 {
  x: number;
  y: number;
  z: number;
}

interface WorldPoint extends Vec3 {
  id: string;
}

interface ProjectedPoint {
  id: string;
  world: Vec3;
  camera: Vec3;
  normalized: { x: number; y: number };
  homogeneous: Vec3;
  u: number;
  v: number;
  inside: boolean;
}

const IMAGE_WIDTH = 640;
const IMAGE_HEIGHT = 420;
const CX = IMAGE_WIDTH / 2;
const CY = IMAGE_HEIGHT / 2;

const PROJECTION_STEPS: StepPlayerStep[] = [
  {
    title: "1. 世界到相机：准备齐次世界点",
    description: "世界坐标与相机摆放无关。给三维点补上齐次分量 1，才能在同一次矩阵乘法中同时完成旋转和平移。",
    latex: "\\mathbf X_w=[X_w,Y_w,Z_w,1]^{\\mathsf T}",
  },
  {
    title: "2. 旋转平移：外参 [R|t]",
    description: "R 描述相机朝向，t 描述世界原点在相机坐标系中的位置。本例 yaw 绕 Y 轴旋转，t=[0,0,tz]ᵀ，因此 tz 直接增加深度。",
    latex: "\\mathbf X_c=\\mathbf R\\mathbf X_w+\\mathbf t=\\begin{bmatrix}\\mathbf R&\\mathbf t\\end{bmatrix}\\mathbf X_w",
  },
  {
    title: "3. 内参投影：归一化并乘以 K",
    description: "Xc/Zc、Yc/Zc 是归一化坐标。fx、fy 分别以像素为单位缩放两个方向，主点 cx、cy 把原点移到图像中心；乘法结果仍是齐次量。",
    latex: "x_n=\\frac{X_c}{Z_c},\\;y_n=\\frac{Y_c}{Z_c},\\qquad \\tilde{\\mathbf p}=\\mathbf K\\mathbf X_c=\\begin{bmatrix}f_xX_c+c_xZ_c\\\\f_yY_c+c_yZ_c\\\\Z_c\\end{bmatrix}",
  },
  {
    title: "4. 齐次除法得到像素坐标",
    description: "用第三个分量 s=Zc 去除前两个分量，得到最终像素。此处同时验证了逐坐标投影链与完整矩阵 P=K[R|t] 的等价性。",
    latex: "u=\\frac{\\tilde p_1}{s}=f_x\\frac{X_c}{Z_c}+c_x,\\qquad v=\\frac{\\tilde p_2}{s}=f_y\\frac{Y_c}{Z_c}+c_y",
  },
];

const WORLD_POINTS: WorldPoint[] = [
  { id: "P1", x: -0.65, y: -0.65, z: -0.55 },
  { id: "P2", x: 0.65, y: -0.65, z: -0.55 },
  { id: "P3", x: 0.65, y: 0.65, z: -0.55 },
  { id: "P4", x: -0.65, y: 0.65, z: -0.55 },
  { id: "P5", x: -0.65, y: -0.65, z: 0.55 },
  { id: "P6", x: 0.65, y: -0.65, z: 0.55 },
  { id: "P7", x: 0.65, y: 0.65, z: 0.55 },
  { id: "P8", x: -0.65, y: 0.65, z: 0.55 },
];

const EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
const fmt = (value: number, digits = 2) => (Math.abs(value) < 0.0001 ? 0 : value).toFixed(digits);
const vectorText = (point: Vec3, digits = 3) => `[${fmt(point.x, digits)}, ${fmt(point.y, digits)}, ${fmt(point.z, digits)}]`;

function drawDot(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: string) {
  ctx.beginPath();
  ctx.fillStyle = color;
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function drawPixelPlane(canvas: HTMLCanvasElement, points: ProjectedPoint[], activeIndex: number, activeStep: number) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT);

  ctx.strokeStyle = "rgba(100,116,139,0.18)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= IMAGE_WIDTH; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, IMAGE_HEIGHT);
    ctx.stroke();
  }
  for (let y = 0; y <= IMAGE_HEIGHT; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(IMAGE_WIDTH, y);
    ctx.stroke();
  }

  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(0.5, 0.5, IMAGE_WIDTH - 1, IMAGE_HEIGHT - 1);
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(CX, 0);
  ctx.lineTo(CX, IMAGE_HEIGHT);
  ctx.moveTo(0, CY);
  ctx.lineTo(IMAGE_WIDTH, CY);
  ctx.stroke();
  ctx.setLineDash([]);

  EDGES.forEach(([a, b]) => {
    const first = points[a];
    const second = points[b];
    if (!first.inside || !second.inside) return;
    ctx.strokeStyle = "rgba(34,211,238,0.46)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(first.u, first.v);
    ctx.lineTo(second.u, second.v);
    ctx.stroke();
  });

  const active = points[activeIndex];
  const activeX = clamp(active.u, 12, IMAGE_WIDTH - 12);
  const activeY = clamp(active.v, 12, IMAGE_HEIGHT - 12);
  if (activeStep >= 2) {
    ctx.strokeStyle = "rgba(251,191,36,0.55)";
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(CX, CY);
    ctx.lineTo(activeX, activeY);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  points.forEach((point, index) => {
    const x = clamp(point.u, 10, IMAGE_WIDTH - 10);
    const y = clamp(point.v, 10, IMAGE_HEIGHT - 10);
    const selected = index === activeIndex;
    const color = !point.inside ? "#fb7185" : selected ? "#fbbf24" : point.world.z > 0 ? "#a78bfa" : "#22d3ee";
    if (selected) {
      ctx.strokeStyle = activeStep === 3 ? "#fbbf24" : "rgba(251,191,36,0.55)";
      ctx.lineWidth = activeStep === 3 ? 3 : 2;
      ctx.beginPath();
      ctx.arc(x, y, 12, 0, Math.PI * 2);
      ctx.stroke();
    }
    drawDot(ctx, x, y, selected ? 6 : 4, color);
    if (selected) {
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillStyle = color;
      const label = `${point.id} (${fmt(point.u, 1)}, ${fmt(point.v, 1)})${point.inside ? "" : " · 图外"}`;
      const labelX = x > IMAGE_WIDTH - 220 ? x - 205 : x + 13;
      ctx.fillText(label, labelX, y - 12);
    }
  });

  // 主点是 K 中的平移项，不随外参变化
  ctx.strokeStyle = activeStep === 2 ? "#e879f9" : "#c084fc";
  ctx.lineWidth = activeStep === 2 ? 3 : 2;
  ctx.beginPath();
  ctx.arc(CX, CY, activeStep === 2 ? 12 : 9, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(CX - 15, CY);
  ctx.lineTo(CX + 15, CY);
  ctx.moveTo(CX, CY - 15);
  ctx.lineTo(CX, CY + 15);
  ctx.stroke();
  ctx.fillStyle = "#e9d5ff";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(`主点 (${CX}, ${CY})`, CX + 15, CY + 25);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-sans-serif, system-ui";
  ctx.fillText("像素图像 640×420 · 原点位于左上角，v 向下", 16, 23);
  ctx.fillStyle = "#64748b";
  ctx.fillText("红色点表示超出图像边界，位置仅在绘制时夹到边缘", 16, IMAGE_HEIGHT - 15);
}

function projectPoint(world: WorldPoint, rotation: number[][], translation: Vec3, fx: number, fy: number): ProjectedPoint {
  const camera = {
    x: rotation[0][0] * world.x + rotation[0][1] * world.y + rotation[0][2] * world.z + translation.x,
    y: rotation[1][0] * world.x + rotation[1][1] * world.y + rotation[1][2] * world.z + translation.y,
    z: rotation[2][0] * world.x + rotation[2][1] * world.y + rotation[2][2] * world.z + translation.z,
  };
  const normalized = { x: camera.x / camera.z, y: camera.y / camera.z };
  const homogeneous = {
    x: fx * camera.x + CX * camera.z,
    y: fy * camera.y + CY * camera.z,
    z: camera.z,
  };
  const u = homogeneous.x / homogeneous.z;
  const v = homogeneous.y / homogeneous.z;
  return {
    id: world.id,
    world: { x: world.x, y: world.y, z: world.z },
    camera,
    normalized,
    homogeneous,
    u,
    v,
    inside: camera.z > 0 && u >= 0 && u <= IMAGE_WIDTH && v >= 0 && v <= IMAGE_HEIGHT,
  };
}

function MatrixCard({ title, subtitle, matrix, digits }: { title: string; subtitle: string; matrix: number[][]; digits: number }) {
  const text = matrix
    .map((row) => `[ ${row.map((value) => fmt(value, digits).padStart(9, " ")).join(" ")} ]`)
    .join("\n");
  return (
    <section className="min-w-0 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h4 className="font-mono text-sm font-semibold text-slate-800 dark:text-slate-100">{title}</h4>
        <span className="text-[11px] text-slate-400">{subtitle}</span>
      </div>
      <pre className="mt-2 overflow-x-auto rounded-lg bg-slate-950 px-3 py-2 font-mono text-[11px] leading-relaxed text-cyan-200">{text}</pre>
    </section>
  );
}

/** ch8：以真实矩阵乘法拆解世界点到像素点的 K[R|t] 投影链。 */
export default function ProjectionMatrixLab({ meta }: { meta: CaseMeta }) {
  const { values, setValue } = useCaseValues(meta.params);
  const yaw = clamp(numberValue(values, "yaw", 12), -45, 45);
  const fx = clamp(numberValue(values, "fx", 680), 360, 1100);
  const fy = clamp(numberValue(values, "fy", 650), 360, 1100);
  const tz = clamp(numberValue(values, "tz", 4), 2.2, 7);
  const [activeIndex, setActiveIndex] = useState(2);
  const [activeStep, setActiveStep] = useState(0);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const angle = (yaw * Math.PI) / 180;
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const rotation = useMemo(() => [
    [cosine, 0, sine],
    [0, 1, 0],
    [-sine, 0, cosine],
  ], [cosine, sine]);
  const translation = useMemo<Vec3>(() => ({ x: 0, y: 0, z: tz }), [tz]);
  const intrinsic = useMemo(() => [
    [fx, 0, CX],
    [0, fy, CY],
    [0, 0, 1],
  ], [fx, fy]);
  const translationMatrix = useMemo(() => [[0], [0], [tz]], [tz]);
  const extrinsic = useMemo(
    () => rotation.map((row, index) => [...row, translationMatrix[index][0]]),
    [rotation, translationMatrix],
  );
  const projectionMatrix = useMemo(
    () => intrinsic.map((row) => extrinsic[0].map((_value, column) => (
      row.reduce((sum, value, index) => sum + value * extrinsic[index][column], 0)
    ))),
    [intrinsic, extrinsic],
  );
  const projected = useMemo(
    () => WORLD_POINTS.map((point) => projectPoint(point, rotation, translation, fx, fy)),
    [rotation, translation, fx, fy],
  );
  const active = projected[activeIndex] ?? projected[0];
  const visibleCount = projected.filter((point) => point.inside).length;

  useEffect(() => {
    if (canvasRef.current) drawPixelPlane(canvasRef.current, projected, activeIndex, activeStep);
  }, [projected, activeIndex, activeStep]);

  const handleStep = useCallback((_step: StepPlayerStep, index: number) => setActiveStep(index), []);
  const stageCards = [
    {
      title: "世界坐标 Xw",
      value: `[${fmt(active.world.x)}, ${fmt(active.world.y)}, ${fmt(active.world.z)}, 1]ᵀ`,
      detail: "齐次世界点",
    },
    {
      title: "相机坐标 Xc = RXw + t",
      value: vectorText(active.camera),
      detail: `当前深度 Zc = ${fmt(active.camera.z)}`,
    },
    {
      title: "归一化与齐次像素量",
      value: `xn=${fmt(active.normalized.x, 4)}, yn=${fmt(active.normalized.y, 4)}`,
      detail: `p̃=${vectorText(active.homogeneous, 2)}ᵀ`,
    },
    {
      title: "齐次除法后的像素",
      value: `u=${fmt(active.u, 2)}, v=${fmt(active.v, 2)}`,
      detail: `s=Zc=${fmt(active.camera.z, 3)} · ${active.inside ? "图像内" : "超出图像"}`,
    },
  ];

  return (
    <CaseFrame meta={meta}>
      <ParamPanel specs={meta.params} values={values} onChange={setValue} />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <label className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
          观察立方体顶点
          <select
            value={activeIndex}
            onChange={(event) => setActiveIndex(Number(event.target.value))}
            className="input-base !w-auto !py-1.5 font-mono"
          >
            {WORLD_POINTS.map((point, index) => (
              <option key={point.id} value={index}>{point.id} · [{fmt(point.x)}, {fmt(point.y)}, {fmt(point.z)}]</option>
            ))}
          </select>
        </label>
        <div className="flex flex-wrap gap-2 font-mono text-[11px]">
          <span className="rounded-md bg-slate-100 px-2 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">yaw={yaw}°</span>
          <span className="rounded-md bg-slate-100 px-2 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">fx={fx}, fy={fy}</span>
          <span className="rounded-md bg-slate-100 px-2 py-1 text-slate-600 dark:bg-slate-800 dark:text-slate-300">cx={CX}, cy={CY}</span>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1.15fr)_minmax(340px,1fr)]">
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <h4 className="text-sm font-semibold text-slate-100">像平面上的立方体投影</h4>
              <p className="mt-0.5 text-[11px] text-slate-400">所有顶点与连线均由 K[R|t] 实时计算</p>
            </div>
            <span className="rounded-md bg-cyan-500/10 px-2 py-1 font-mono text-[11px] text-cyan-300">{visibleCount}/8 图内</span>
          </div>
          <canvas ref={canvasRef} width={IMAGE_WIDTH} height={IMAGE_HEIGHT} className="block h-auto w-full" aria-label="投影矩阵计算得到的像素坐标点" />
        </section>

        <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-1">
          {stageCards.map((stage, index) => (
            <section
              key={stage.title}
              className={`rounded-xl border p-3 transition-colors ${index === activeStep ? "border-brand-500 bg-brand-50 dark:border-brand-500 dark:bg-brand-900/25" : "border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900"}`}
            >
              <div className="flex items-center gap-2">
                <span className={`flex h-5 w-5 items-center justify-center rounded-md font-mono text-[10px] ${index === activeStep ? "bg-brand-600 text-white" : "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400"}`}>{index + 1}</span>
                <h4 className="text-xs font-semibold text-slate-700 dark:text-slate-200">{stage.title}</h4>
              </div>
              <p className="mt-2 overflow-x-auto whitespace-nowrap font-mono text-xs text-brand-700 dark:text-brand-300">{stage.value}</p>
              <p className="mt-1 overflow-x-auto whitespace-nowrap font-mono text-[11px] text-slate-400">{stage.detail}</p>
            </section>
          ))}
        </div>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900">
        <p className="text-xs font-semibold text-slate-500 dark:text-slate-400">完整投影方程与当前点像素代入</p>
        <Formula
          latex={"s\\begin{bmatrix}u\\\\v\\\\1\\end{bmatrix}=\\mathbf K\\begin{bmatrix}\\mathbf R&\\mathbf t\\end{bmatrix}\\mathbf X_w=\\mathbf P\\mathbf X_w"}
          fallback="s[u,v,1]ᵀ = K[R|t]Xw = PXw"
          className="mt-2 text-sm text-brand-700 dark:text-brand-300"
        />
        <Formula
          latex={`u=\\frac{${fx}\\times(${fmt(active.camera.x)})+${CX}\\times${fmt(active.camera.z)}}{${fmt(active.camera.z)}}=${fmt(active.u, 2)},\\qquad v=\\frac{${fy}\\times(${fmt(active.camera.y)})+${CY}\\times${fmt(active.camera.z)}}{${fmt(active.camera.z)}}=${fmt(active.v, 2)}`}
          fallback={`u=${fmt(active.u, 2)}, v=${fmt(active.v, 2)}`}
          className="mt-1 text-xs text-slate-600 dark:text-slate-300"
        />
      </section>

      <div className="grid gap-3 lg:grid-cols-2">
        <MatrixCard title="内参 K" subtitle="fx / fy 缩放，cx / cy 平移" matrix={intrinsic} digits={1} />
        <MatrixCard title="旋转 R = Ry(yaw)" subtitle="外参：改变相机朝向" matrix={rotation} digits={4} />
        <MatrixCard title="平移 t" subtitle="外参：[0, 0, tz]ᵀ" matrix={translationMatrix} digits={2} />
        <MatrixCard title="投影矩阵 P = K[R|t]" subtitle="3×4，由当前 K、R、t 实时相乘" matrix={projectionMatrix} digits={2} />
      </div>

      <div className="grid gap-3 md:grid-cols-2">
        <p className="rounded-xl border border-cyan-200 bg-cyan-50 p-3 text-xs leading-relaxed text-cyan-800 dark:border-cyan-800/60 dark:bg-cyan-900/20 dark:text-cyan-200">
          <strong className="font-semibold">外参 [R|t]：</strong>只负责坐标系变换。调 yaw 会同时改变 Xc 与 Zc；增大 tz 会让点变远，投影通常向主点收缩。
        </p>
        <p className="rounded-xl border border-violet-200 bg-violet-50 p-3 text-xs leading-relaxed text-violet-800 dark:border-violet-800/60 dark:bg-violet-900/20 dark:text-violet-200">
          <strong className="font-semibold">内参 K：</strong>只负责相机到像素网格的映射。fx、fy 控制横纵放大，主点固定为图像中心 ({CX}, {CY})，不参与外参变换。
        </p>
      </div>

      <StepPlayer steps={PROJECTION_STEPS} showImages={false} interval={2400} onStepChange={handleStep} />
    </CaseFrame>
  );
}
