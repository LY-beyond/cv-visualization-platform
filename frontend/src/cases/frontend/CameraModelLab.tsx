import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import ParamPanel from "../../components/ParamPanel";
import Formula from "../../viz/Formula";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import CaseFrame from "../CaseFrame";
import { numberValue, useCaseValues } from "../params";
import { projectCameraPoint, sensorHalfExtent } from "./geom/pose";

type ViewMode = "side" | "top";

interface ScenePoint {
  id: string;
  x: number;
  y: number;
  z: number;
  color: string;
}

interface ProjectedPoint extends ScenePoint {
  u: number;
  v: number;
  inside: boolean;
}

const CAMERA_STEPS: StepPlayerStep[] = [
  {
    title: "1. 小孔成像：从三维点到一条光线",
    description: "选定立方体上的一个三维点。理想针孔只允许沿直线进入光心的光线通过，因此一个空间点对应一条投影射线。",
    latex: "P=(X,Y,Z)",
  },
  {
    title: "2. 光心与像平面",
    description: "光心 O 是所有射线的共同交点；这里把像平面放在光心前方，得到正立的虚拟像，便于观察投影几何。",
    latex: "O=(0,0,0),\\qquad z=f",
  },
  {
    title: "3. 相似三角形得到投影公式",
    description: "空间三角形与像平面三角形相似，横向、纵向都使用同一个深度 Z 做透视缩放。图中的 Z 与 f 标注对应当前参数。",
    latex: "\\frac{u}{f}=\\frac{X}{Z},\\quad \\frac{v}{f}=\\frac{Y}{Z}\\;\\Rightarrow\\;u=\\frac{fX}{Z},\\;v=\\frac{fY}{Z}",
  },
  {
    title: "4. 焦距与视场角 FOV",
    description: "f 控制投影放大倍率；FOV 决定传感器截取的视锥范围。固定 FOV 时，传感器宽度随 f 改变，关系为 W=2f·tan(FOV/2)。",
    latex: "W=2f\\tan\\left(\\frac{\\mathrm{FOV}}{2}\\right),\\qquad m=\\frac{f}{Z}",
  },
  {
    title: "5. 深度对投影的影响",
    description: "保持 X、Y 与 f 不变，深度越大，f/Z 越小，投影点越靠近主点，像也越小。金色虚线给出一个不同深度的实时对照。",
    latex: "Z\\uparrow\\;\\Rightarrow\\;\\frac{f}{Z}\\downarrow,\\quad |u|,|v|\\downarrow",
  },
];

const VERTICES: Array<Omit<ScenePoint, "z"> & { zOffset: number }> = [
  { id: "P1", x: -0.65, y: -0.5, zOffset: 0, color: "#38bdf8" },
  { id: "P2", x: 0.65, y: -0.5, zOffset: 0, color: "#38bdf8" },
  { id: "P3", x: 0.65, y: 0.5, zOffset: 0, color: "#38bdf8" },
  { id: "P4", x: -0.65, y: 0.5, zOffset: 0, color: "#38bdf8" },
  { id: "P5", x: -0.65, y: -0.5, zOffset: 0.75, color: "#a78bfa" },
  { id: "P6", x: 0.65, y: -0.5, zOffset: 0.75, color: "#a78bfa" },
  { id: "P7", x: 0.65, y: 0.5, zOffset: 0.75, color: "#a78bfa" },
  { id: "P8", x: -0.65, y: 0.5, zOffset: 0.75, color: "#a78bfa" },
];

const EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));
const fmt = (value: number, digits = 2) => (Math.abs(value) < 0.0001 ? 0 : value).toFixed(digits);

function drawDot(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: string) {
  ctx.beginPath();
  ctx.fillStyle = color;
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function drawScene(
  canvas: HTMLCanvasElement,
  points: ScenePoint[],
  activeIndex: number,
  focal: number,
  depth: number,
  fov: number,
  view: ViewMode,
  step: number,
  alternateDepth: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const width = canvas.width;
  const height = canvas.height;
  const origin = { x: 70, y: 202 };
  const zScale = 55;
  const axisScale = 85;
  const focalWorld = focal / 200; // 仅用于几何示意布局，输出仍使用真实像素焦距 f
  const planeX = origin.x + focalWorld * zScale;
  const tanHalfFov = Math.tan((fov * Math.PI) / 360);
  const planeHalf = focalWorld * tanHalfFov * axisScale * (view === "side" ? 0.75 : 1);
  const axisValue = (point: ScenePoint) => (view === "side" ? point.y : point.x);
  const screenPoint = (point: ScenePoint) => ({
    x: origin.x + point.z * zScale,
    y: origin.y - axisValue(point) * axisScale,
  });

  const background = ctx.createLinearGradient(0, 0, width, height);
  background.addColorStop(0, "#0f172a");
  background.addColorStop(1, "#111827");
  ctx.fillStyle = background;
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(100,116,139,0.13)";
  ctx.lineWidth = 1;
  for (let x = 20; x < width; x += 40) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 22; y < height; y += 40) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  ctx.font = "11px ui-sans-serif, system-ui";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(view === "side" ? "侧视：Z–Y 平面" : "俯视：Z–X 平面", 18, 25);
  ctx.fillStyle = "#64748b";
  ctx.fillText("物体、射线和交点均由当前参数计算", 18, 43);

  // 光轴与深度刻度
  ctx.strokeStyle = "#475569";
  ctx.beginPath();
  ctx.moveTo(origin.x, origin.y);
  ctx.lineTo(width - 28, origin.y);
  ctx.stroke();
  ctx.fillStyle = "#64748b";
  for (let z = 0; z <= 8; z += 1) {
    const x = origin.x + z * zScale;
    ctx.beginPath();
    ctx.moveTo(x, origin.y - 4);
    ctx.lineTo(x, origin.y + 4);
    ctx.stroke();
    if (z > 0) ctx.fillText(`${z}`, x - 3, origin.y + 20);
  }
  ctx.fillText("Z / 单位长度", width - 105, origin.y + 20);

  // 视锥与像平面
  ctx.fillStyle = step === 3 ? "rgba(34,211,238,0.16)" : "rgba(34,211,238,0.07)";
  ctx.beginPath();
  ctx.moveTo(origin.x, origin.y);
  ctx.lineTo(planeX, origin.y - planeHalf);
  ctx.lineTo(planeX, origin.y + planeHalf);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = step === 3 ? "#22d3ee" : "rgba(34,211,238,0.55)";
  ctx.lineWidth = step === 3 ? 2 : 1;
  ctx.beginPath();
  ctx.moveTo(origin.x, origin.y);
  ctx.lineTo(planeX, origin.y - planeHalf);
  ctx.moveTo(origin.x, origin.y);
  ctx.lineTo(planeX, origin.y + planeHalf);
  ctx.stroke();
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = step === 1 ? 5 : 3;
  ctx.beginPath();
  ctx.moveTo(planeX, origin.y - planeHalf);
  ctx.lineTo(planeX, origin.y + planeHalf);
  ctx.stroke();
  ctx.fillStyle = "#7dd3fc";
  ctx.fillText("像平面 z=f", planeX + 8, origin.y - planeHalf - 8);

  // 立方体线框
  ctx.lineWidth = 1.5;
  EDGES.forEach(([a, b]) => {
    const first = screenPoint(points[a]);
    const second = screenPoint(points[b]);
    ctx.strokeStyle = "rgba(148,163,184,0.58)";
    ctx.beginPath();
    ctx.moveTo(first.x, first.y);
    ctx.lineTo(second.x, second.y);
    ctx.stroke();
  });

  // 投影射线与像平面交点，交点通过对线段做 f/Z 插值得到
  points.forEach((point, index) => {
    const target = screenPoint(point);
    const ratio = focalWorld / point.z;
    const projection = {
      x: origin.x + ratio * (target.x - origin.x),
      y: origin.y + ratio * (target.y - origin.y),
    };
    const active = index === activeIndex;
    ctx.strokeStyle = active ? "rgba(251,191,36,0.9)" : `rgba(56,189,248,${step >= 2 ? 0.28 : 0.10})`;
    ctx.lineWidth = active ? 2 : 1;
    ctx.beginPath();
    ctx.moveTo(origin.x, origin.y);
    ctx.lineTo(target.x, target.y);
    ctx.stroke();
    drawDot(ctx, target.x, target.y, active ? 6 : 4, active ? "#fbbf24" : point.color);
    if (step >= 1) drawDot(ctx, projection.x, projection.y, active ? 4.5 : 2.5, active ? "#fbbf24" : "#67e8f9");
    if (active) {
      ctx.fillStyle = "#fde68a";
      ctx.fillText(`${point.id} (${fmt(point.x)}, ${fmt(point.y)}, ${fmt(point.z)})`, target.x + 10, target.y - 10);
    }
  });

  const activePoint = points[activeIndex];
  const activeTarget = screenPoint(activePoint);
  const activeProjection = {
    x: planeX,
    y: origin.y + (focalWorld / activePoint.z) * (activeTarget.y - origin.y),
  };

  if (step === 2) {
    // 两个相似三角形：Z-X/Y 与 f-u/v
    ctx.fillStyle = "rgba(251,191,36,0.10)";
    ctx.beginPath();
    ctx.moveTo(origin.x, origin.y);
    ctx.lineTo(activeTarget.x, origin.y);
    ctx.lineTo(activeTarget.x, activeTarget.y);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(activeTarget.x, origin.y);
    ctx.lineTo(activeTarget.x, activeTarget.y);
    ctx.moveTo(planeX, origin.y);
    ctx.lineTo(planeX, activeProjection.y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#fbbf24";
    ctx.fillText(`Z=${fmt(activePoint.z, 1)}`, (origin.x + activeTarget.x) / 2, origin.y - 9);
    ctx.fillText("f", (origin.x + planeX) / 2 - 3, origin.y + 15);
  }

  if (step === 4) {
    const alternate = { ...activePoint, z: alternateDepth };
    const alternateTarget = screenPoint(alternate);
    const alternateProjection = {
      x: planeX,
      y: origin.y + (focalWorld / alternateDepth) * (alternateTarget.y - origin.y),
    };
    ctx.strokeStyle = "#fbbf24";
    ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(origin.x, origin.y);
    ctx.lineTo(alternateTarget.x, alternateTarget.y);
    ctx.stroke();
    ctx.setLineDash([]);
    drawDot(ctx, alternateTarget.x, alternateTarget.y, 5, "#fbbf24");
    drawDot(ctx, alternateProjection.x, alternateProjection.y, 4, "#fbbf24");
    ctx.fillStyle = "#fde68a";
    ctx.fillText(`对照 Z=${fmt(alternateDepth, 1)}`, alternateTarget.x + 8, alternateTarget.y + 17);
  }

  drawDot(ctx, origin.x, origin.y, step === 1 ? 9 : 7, "#c084fc");
  ctx.fillStyle = "#e9d5ff";
  ctx.font = "bold 13px ui-sans-serif, system-ui";
  ctx.fillText("光心 O", origin.x - 20, origin.y + 31);
  ctx.font = "11px ui-sans-serif, system-ui";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(`f=${focal} · Z=${fmt(depth, 1)} · FOV=${fov}°`, width - 218, 26);
}

function drawImagePlane(
  canvas: HTMLCanvasElement,
  points: ProjectedPoint[],
  activeIndex: number,
  focal: number,
  fov: number,
  step: number,
  alternateDepth: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const width = canvas.width;
  const height = canvas.height;
  const center = { x: width / 2, y: height / 2 + 8 };
  const scale = 1.25;
  const halfWidth = sensorHalfExtent(focal, fov);
  const halfHeight = halfWidth * 0.75;
  const screen = (u: number, v: number) => ({ x: center.x + u * scale, y: center.y - v * scale });

  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(100,116,139,0.20)";
  ctx.lineWidth = 1;
  for (let u = -240; u <= 240; u += 20) {
    const x = center.x + u * scale;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let v = -120; v <= 120; v += 20) {
    const y = center.y - v * scale;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  ctx.strokeStyle = "#475569";
  ctx.beginPath();
  ctx.moveTo(0, center.y);
  ctx.lineTo(width, center.y);
  ctx.moveTo(center.x, 0);
  ctx.lineTo(center.x, height);
  ctx.stroke();

  // 传感器边界由 f 与 FOV 实时推导，框外点以红色标出
  ctx.strokeStyle = step === 3 ? "#22d3ee" : "#64748b";
  ctx.lineWidth = step === 3 ? 3 : 2;
  ctx.setLineDash([7, 5]);
  ctx.strokeRect(
    center.x - halfWidth * scale,
    center.y - halfHeight * scale,
    halfWidth * 2 * scale,
    halfHeight * 2 * scale,
  );
  ctx.setLineDash([]);

  EDGES.forEach(([a, b]) => {
    const first = points[a];
    const second = points[b];
    if (!first.inside || !second.inside) return;
    const p = screen(first.u, first.v);
    const q = screen(second.u, second.v);
    ctx.strokeStyle = "rgba(56,189,248,0.48)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(q.x, q.y);
    ctx.stroke();
  });

  points.forEach((point, index) => {
    const raw = screen(point.u, point.v);
    const position = { x: clamp(raw.x, 10, width - 10), y: clamp(raw.y, 10, height - 10) };
    const active = index === activeIndex;
    const color = !point.inside ? "#fb7185" : active ? "#fbbf24" : point.color;
    if (active) {
      ctx.strokeStyle = "rgba(251,191,36,0.55)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(position.x, position.y, 11, 0, Math.PI * 2);
      ctx.stroke();
    }
    drawDot(ctx, position.x, position.y, active ? 6 : 4, color);
    if (active) {
      ctx.fillStyle = color;
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(`${point.id} (${fmt(point.u, 1)}, ${fmt(point.v, 1)})${point.inside ? "" : " · 框外"}`, position.x + 12, position.y - 10);
    }
  });

  const active = points[activeIndex];
  if (step === 4) {
    const alternate = screen((focal * active.x) / alternateDepth, (focal * active.y) / alternateDepth);
    ctx.strokeStyle = "#fbbf24";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(center.x, center.y);
    ctx.lineTo(alternate.x, alternate.y);
    ctx.stroke();
    ctx.setLineDash([]);
    drawDot(ctx, alternate.x, alternate.y, 5, "#fbbf24");
    ctx.fillStyle = "#fde68a";
    ctx.fillText(`Z=${fmt(alternateDepth, 1)} 对照`, alternate.x + 9, alternate.y + 17);
  }

  drawDot(ctx, center.x, center.y, 4, "#c084fc");
  ctx.fillStyle = "#d8b4fe";
  ctx.font = "11px ui-sans-serif, system-ui";
  ctx.fillText("主点 (0,0)", center.x + 9, center.y + 17);
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("虚线框 = 当前传感器范围 · 坐标单位 px", 16, 23);
  ctx.fillStyle = "#64748b";
  ctx.fillText("u →", width - 48, center.y - 9);
  ctx.fillText("v ↑", center.x + 9, 23);
}

/** ch8：针孔相机模型，实时展示三维点经光心到像平面的投影。 */
export default function CameraModelLab({ meta }: { meta: CaseMeta }) {
  const { values, setValue } = useCaseValues(meta.params);
  const focal = clamp(numberValue(values, "focal", numberValue(values, "f", 120)), 60, 210);
  const depth = clamp(numberValue(values, "depth", numberValue(values, "z", 4)), 2.2, 7.5);
  const fov = clamp(numberValue(values, "fov", 48), 28, 76);
  const [view, setView] = useState<ViewMode>("side");
  const [activeIndex, setActiveIndex] = useState(2);
  const [activeStep, setActiveStep] = useState(0);
  const sceneRef = useRef<HTMLCanvasElement>(null);
  const planeRef = useRef<HTMLCanvasElement>(null);

  const points = useMemo<ScenePoint[]>(
    () => VERTICES.map(({ zOffset, ...point }) => ({ ...point, z: depth + zOffset })),
    [depth],
  );
  const sensorHalfWidth = sensorHalfExtent(focal, fov);
  const sensorHalfHeight = sensorHalfWidth * 0.75;
  const projected = useMemo<ProjectedPoint[]>(
    () => points.map((point) => {
      const { u, v } = projectCameraPoint(
        { fx: focal, fy: focal, cx: 0, cy: 0, width: 0, height: 0 },
        [point.x, point.y, point.z],
      );
      return {
        ...point,
        u,
        v,
        inside: Math.abs(u) <= sensorHalfWidth && Math.abs(v) <= sensorHalfHeight,
      };
    }),
    [points, focal, sensorHalfWidth, sensorHalfHeight],
  );
  const active = projected[activeIndex] ?? projected[0];
  const alternateDepth = depth <= 6.5 ? depth + 1 : depth - 1;
  const alternateU = (focal * active.x) / alternateDepth;
  const alternateV = (focal * active.y) / alternateDepth;
  const magnification = focal / active.z;
  const imageWidth = (focal * 1.3) / depth;
  const imageHeight = focal / depth;

  useEffect(() => {
    if (sceneRef.current) {
      drawScene(sceneRef.current, points, activeIndex, focal, depth, fov, view, activeStep, alternateDepth);
    }
  }, [points, activeIndex, focal, depth, fov, view, activeStep, alternateDepth]);

  useEffect(() => {
    if (planeRef.current) {
      drawImagePlane(planeRef.current, projected, activeIndex, focal, fov, activeStep, alternateDepth);
    }
  }, [projected, activeIndex, focal, fov, activeStep, alternateDepth]);

  const handleStep = useCallback((_step: StepPlayerStep, index: number) => setActiveStep(index), []);
  const visibleCount = projected.filter((point) => point.inside).length;

  return (
    <CaseFrame meta={meta}>
      <ParamPanel specs={meta.params} values={values} onChange={setValue} />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex rounded-lg border border-slate-200 p-1 dark:border-slate-700">
          {([
            ["side", "侧视 · Z–Y"],
            ["top", "俯视 · Z–X"],
          ] as Array<[ViewMode, string]>).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              onClick={() => setView(mode)}
              className={`rounded-md px-3 py-1.5 text-xs transition-colors ${view === mode ? "bg-brand-600 text-white" : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300"}`}
            >
              {label}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
          观察点
          <select
            value={activeIndex}
            onChange={(event) => setActiveIndex(Number(event.target.value))}
            className="input-base !w-auto !py-1.5 font-mono"
          >
            {points.map((point, index) => <option key={point.id} value={index}>{point.id} · Z={fmt(point.z, 2)}</option>)}
          </select>
        </label>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <h4 className="text-sm font-semibold text-slate-100">三维场景与投影射线</h4>
              <p className="mt-0.5 text-[11px] text-slate-400">光心 → 像平面 → 已知深度物体</p>
            </div>
            <span className="rounded-md bg-cyan-500/10 px-2 py-1 font-mono text-[11px] text-cyan-300">f={focal} · FOV={fov}°</span>
          </div>
          <canvas ref={sceneRef} width={680} height={390} className="block h-auto w-full" aria-label="针孔相机三维投影示意图" />
        </section>

        <section className="overflow-hidden rounded-xl border border-slate-200 bg-slate-950 dark:border-slate-700">
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <h4 className="text-sm font-semibold text-slate-100">像平面投影点</h4>
              <p className="mt-0.5 text-[11px] text-slate-400">u 向右、v 向上；数值不做取整</p>
            </div>
            <span className="rounded-md bg-violet-500/10 px-2 py-1 font-mono text-[11px] text-violet-300">{visibleCount}/{projected.length} 在视场内</span>
          </div>
          <canvas ref={planeRef} width={640} height={360} className="block h-auto w-full" aria-label="像平面上的实时投影点" />
        </section>
      </div>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.25fr)_minmax(280px,1fr)]">
        <section className="rounded-xl border border-slate-200 bg-white p-4 dark:border-slate-700 dark:bg-slate-900">
          <p className="text-xs font-semibold text-slate-500 dark:text-slate-400">当前点 {active.id} 的实时代入</p>
          <Formula
            latex={`u=\\frac{fX}{Z}=\\frac{${focal}\\times(${fmt(active.x)})}{${fmt(active.z)}}=${fmt(active.u)}\\ \\mathrm{px},\\qquad v=\\frac{fY}{Z}=${fmt(active.v)}\\ \\mathrm{px}`}
            fallback={`u = f·X/Z = ${fmt(active.u)} px；v = f·Y/Z = ${fmt(active.v)} px`}
            className="mt-2 text-sm text-brand-700 dark:text-brand-300"
          />
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {[
              ["归一化 X/Z", fmt(active.x / active.z, 4)],
              ["归一化 Y/Z", fmt(active.y / active.z, 4)],
              ["放大率 f/Z", `${fmt(magnification)} px/单位`],
              ["参考面像尺寸", `${fmt(imageWidth, 1)}×${fmt(imageHeight, 1)} px`],
            ].map(([label, value]) => (
              <div key={label} className="rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/70">
                <p className="text-[11px] text-slate-400">{label}</p>
                <p className="mt-1 font-mono text-xs font-semibold text-slate-700 dark:text-slate-200">{value}</p>
              </div>
            ))}
          </div>
        </section>
        <section className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs leading-relaxed text-amber-800 dark:border-amber-800/60 dark:bg-amber-900/20 dark:text-amber-200">
          <p className="font-semibold">深度对照（仅改变 Z）</p>
          <p className="mt-2 font-mono">Z={fmt(active.z, 1)} → ({fmt(active.u, 1)}, {fmt(active.v, 1)})</p>
          <p className="mt-1 font-mono">Z={fmt(alternateDepth, 1)} → ({fmt(alternateU, 1)}, {fmt(alternateV, 1)})</p>
          <p className="mt-2">传感器宽 {fmt(sensorHalfWidth * 2, 1)} px、高 {fmt(sensorHalfHeight * 2, 1)} px；FOV 变化会改变可见范围，不直接改变投影公式。</p>
        </section>
      </div>

      <StepPlayer steps={CAMERA_STEPS} showImages={false} interval={2200} onStepChange={handleStep} />
    </CaseFrame>
  );
}
