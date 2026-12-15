import { useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import {
  depthErrorCurve,
  lidarSpacing,
  structuredLightDepth,
  structuredLightError,
  tofError,
  tofUnambiguousRange,
  type DepthMethod,
  type LidarParams,
  type StructuredParams,
  type TofParams,
} from "./geom/depthSensor";

const METHODS = [
  { value: "structured" as const, label: "结构光" },
  { value: "tof" as const, label: "ToF" },
  { value: "lidar" as const, label: "激光雷达" },
];

/** 结构光三角测量示意：投射器与相机相距 B，同名图案点在两边的位置差即视差。 */
function StructuredSchematic({ baseline, disparity }: { baseline: number; disparity: number }) {
  const projectorX = 40;
  const cameraX = 200;
  const spread = Math.min(56, 10 + disparity);
  return (
    <svg viewBox="0 0 240 170" className="h-44 w-full rounded-lg bg-slate-50 dark:bg-slate-950" role="img" aria-label="结构光三角测量示意">
      <line x1="24" y1="126" x2="216" y2="126" stroke="currentColor" className="text-slate-300 dark:text-slate-600" strokeWidth="1" />
      <rect x={projectorX - 6} y={120} width="12" height="12" rx="2" fill="#6366f1" />
      <rect x={cameraX - 7} y={119} width="14" height="14" rx="3" fill="#0ea5e9" />
      <text x={projectorX - 18} y="146" fontSize="9" fill="currentColor" className="text-slate-400">投射器</text>
      <text x={cameraX - 16} y="146" fontSize="9" fill="currentColor" className="text-slate-400">相机</text>
      <text x={(projectorX + cameraX) / 2 - 12} y="118" fontSize="9" fill="currentColor" className="text-slate-400">
        B = {baseline.toFixed(2)} m
      </text>
      <circle cx="120" cy="34" r="4" fill="#f97316" />
      <text x="130" y="32" fontSize="9" fill="currentColor" className="text-slate-400">被测点</text>
      <line x1={projectorX} y1="126" x2="120" y2="34" stroke="#6366f1" strokeWidth="1.3" strokeDasharray="4 3" />
      <line x1={cameraX} y1="126" x2="120" y2="34" stroke="#0ea5e9" strokeWidth="1.3" strokeDasharray="4 3" />
      <line x1="120" y1="34" x2="120" y2="126" stroke="#f97316" strokeWidth="1" strokeDasharray="2 3" />
      <line x1={cameraX - spread} y1="112" x2={cameraX} y2="112" stroke="#0ea5e9" strokeWidth="2" />
      <text x={cameraX - spread} y="108" fontSize="9" fill="currentColor" className="text-sky-500">
        d = {disparity.toFixed(0)} px
      </text>
    </svg>
  );
}

/** ToF 相位示意：发射波与接收波之间的相位差决定距离。 */
function TofSchematic({ phaseDeg }: { phaseDeg: number }) {
  const toPath = (shift: number) => {
    const points: string[] = [];
    for (let x = 0; x <= 220; x += 4) {
      const y = 62 - 26 * Math.sin(((x - shift) / 220) * Math.PI * 3);
      points.push(`${x === 0 ? "M" : "L"}${24 + x},${y}`);
    }
    return points.join(" ");
  };
  return (
    <svg viewBox="0 0 260 150" className="h-44 w-full rounded-lg bg-slate-50 dark:bg-slate-950" role="img" aria-label="ToF 相位差示意">
      <path d={toPath(0)} fill="none" stroke="#6366f1" strokeWidth="1.6" />
      <path d={toPath((phaseDeg / 360) * (220 / 3))} fill="none" stroke="#f97316" strokeWidth="1.6" />
      <text x="24" y="24" fontSize="9" fill="currentColor" className="text-slate-400">紫：发射调制光</text>
      <text x="24" y="38" fontSize="9" fill="currentColor" className="text-slate-400">橙：接收反射光</text>
      <text x="24" y="132" fontSize="9" fill="currentColor" className="text-orange-500">
        相位差 φ = {phaseDeg.toFixed(0)}° → Z = c·φ / (4π·f_m)
      </text>
    </svg>
  );
}

/** 激光雷达扫描示意：固定角分辨率下，远处点间距更大。 */
function LidarSchematic({ spacing, distance }: { spacing: number; distance: number }) {
  const rays = Array.from({ length: 7 }, (_, index) => index - 3);
  return (
    <svg viewBox="0 0 240 170" className="h-44 w-full rounded-lg bg-slate-50 dark:bg-slate-950" role="img" aria-label="激光雷达扫描示意">
      <circle cx="120" cy="140" r="6" fill="#10b981" />
      {rays.map((offset) => {
        const x = 120 + offset * 26;
        const y = 140 - Math.min(112, 12 + distance * 5);
        return <line key={offset} x1="120" y1="140" x2={x} y2={y} stroke="#10b981" strokeWidth="1" opacity="0.7" />;
      })}
      <circle cx="120" cy={140 - Math.min(112, 12 + distance * 5)} r="3" fill="#0ea5e9" />
      <text x="14" y="24" fontSize="9" fill="currentColor" className="text-slate-400">
        Z = {distance.toFixed(1)} m，点间距 Δ = {spacing.toFixed(3)} m
      </text>
      <text x="14" y="38" fontSize="9" fill="currentColor" className="text-slate-400">Δ = 2·Z·tan(θ/2)</text>
    </svg>
  );
}

/** 误差—距离曲线：三种方式在同一坐标系下的精度衰减。 */
function ErrorCurve({ points, maxDistance }: { points: { distance: number; error: number }[]; maxDistance: number }) {
  const maxError = Math.max(...points.map((point) => point.error), 1e-6);
  const path = points
    .map((point, index) => {
      const x = 28 + (point.distance / maxDistance) * 190;
      const y = 116 - (point.error / maxError) * 92;
      return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <svg viewBox="0 0 230 130" className="h-40 w-full rounded-lg bg-slate-50 dark:bg-slate-950" role="img" aria-label="深度误差随距离变化曲线">
      <line x1="28" y1="116" x2="220" y2="116" stroke="currentColor" className="text-slate-300 dark:text-slate-600" strokeWidth="1" />
      <line x1="28" y1="24" x2="28" y2="116" stroke="currentColor" className="text-slate-300 dark:text-slate-600" strokeWidth="1" />
      <path d={path} fill="none" stroke="#6366f1" strokeWidth="1.8" />
      <text x="30" y="18" fontSize="9" fill="currentColor" className="text-slate-400">{maxError.toFixed(3)} m</text>
      <text x="176" y="128" fontSize="9" fill="currentColor" className="text-slate-400">{maxDistance} m</text>
      <text x="6" y="70" fontSize="9" fill="currentColor" className="text-slate-400" transform="rotate(-90 6 70)">误差</text>
    </svg>
  );
}

export function DepthSensorLab({ meta }: { meta: CaseMeta }) {
  const [method, setMethod] = useState<DepthMethod>("structured");
  const [baseline, setBaseline] = useState(0.12);
  const [focal, setFocal] = useState(600);
  const [disparity, setDisparity] = useState(12);
  const [disparityError, setDisparityError] = useState(0.1);
  const [modulationMHz, setModulationMHz] = useState(30);
  const [phaseErrorDeg, setPhaseErrorDeg] = useState(1);
  const [angularResolutionDeg, setAngularResolutionDeg] = useState(0.2);
  const [distance, setDistance] = useState(5);

  const structuredParams: StructuredParams = { baseline, focal, disparity, disparityError };
  const tofParams: TofParams = { modulationMHz, phaseErrorDeg };
  const lidarParams: LidarParams = { angularResolutionDeg };

  const structuredDepth = structuredLightDepth(structuredParams);
  const tofRange = tofUnambiguousRange(tofParams);
  const tofPhase = (360 * distance) / tofRange;
  const tofWrapped = distance > tofRange;
  const lidarGap = lidarSpacing(distance, lidarParams);

  const curve = useMemo(
    () => depthErrorCurve(method, { structured: structuredParams, tof: tofParams, lidar: lidarParams }),
    [method, baseline, focal, disparity, disparityError, modulationMHz, phaseErrorDeg, angularResolutionDeg],
  );

  const currentError =
    method === "structured"
      ? structuredLightError(structuredDepth, structuredParams)
      : method === "tof"
        ? tofError(tofParams)
        : lidarSpacing(distance, lidarParams);

  return (
    <CaseFrame meta={meta}>
      <LabPanel
        title="深度获取方式实验室"
        hint="三条路线用不同物理量换深度：结构光/双目看视差、ToF 看相位、激光雷达看扫描角。下方曲线按解析公式实时计算，单位均为米。"
        right={<Segmented options={METHODS} value={method} onChange={setMethod} label="深度获取方式" />}
      >
        <div className="grid gap-2 sm:grid-cols-2">
          {method !== "structured" && (
            <SliderRow label="目标距离 Z（m）" value={distance} min={0.5} max={20} step={0.5} onChange={setDistance} />
          )}
          {method === "structured" && (
            <>
              <SliderRow label="基线 B（m）" value={baseline} min={0.02} max={0.6} step={0.02} onChange={setBaseline} />
              <SliderRow label="焦距 f（px）" value={focal} min={300} max={1200} step={20} onChange={setFocal} />
              <SliderRow label="视差 d（px）" value={disparity} min={2} max={80} step={1} onChange={setDisparity} />
              <SliderRow label="视差量化误差 Δd（px）" value={disparityError} min={0.05} max={0.5} step={0.05} onChange={setDisparityError} />
            </>
          )}
          {method === "tof" && (
            <>
              <SliderRow label="调制频率 f_m（MHz）" value={modulationMHz} min={5} max={100} step={1} onChange={setModulationMHz} />
              <SliderRow label="相位误差 Δφ（°）" value={phaseErrorDeg} min={0.2} max={5} step={0.2} onChange={setPhaseErrorDeg} />
            </>
          )}
          {method === "lidar" && (
            <SliderRow label="角分辨率 θ（°）" value={angularResolutionDeg} min={0.05} max={1} step={0.05} onChange={setAngularResolutionDeg} />
          )}
        </div>
      </LabPanel>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">原理示意</p>
          {method === "structured" && <StructuredSchematic baseline={baseline} disparity={disparity} />}
          {method === "tof" && <TofSchematic phaseDeg={tofPhase % 360} />}
          {method === "lidar" && <LidarSchematic spacing={lidarGap} distance={Math.min(distance, 20)} />}
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-600 dark:text-slate-300">深度误差随距离变化</p>
          <ErrorCurve points={curve} maxDistance={20} />
        </div>
      </div>

      <div className="grid gap-2 sm:grid-cols-3">
        {method === "structured" && (
          <>
            <Stat label="视差对应深度" value={`${structuredDepth.toFixed(2)} m`} />
            <Stat label="该深度误差" value={`${currentError.toFixed(3)} m`} />
            <Stat label="相对误差" value={`${((currentError / structuredDepth) * 100).toFixed(1)}%`} />
          </>
        )}
        {method === "tof" && (
          <>
            <Stat label="当前距离对应相位" value={`${tofPhase.toFixed(0)}°${tofWrapped ? "（已卷绕）" : ""}`} />
            <Stat label="深度误差（与距离无关）" value={`${currentError.toFixed(3)} m`} />
            <Stat label="最大无模糊距离" value={`${tofRange.toFixed(2)} m`} />
          </>
        )}
        {method === "lidar" && (
          <>
            <Stat label="Z 处点间距" value={`${lidarGap.toFixed(3)} m`} />
            <Stat label="角度分辨率" value={`${angularResolutionDeg.toFixed(2)}°`} />
            <Stat label="10 m 处点间距" value={`${lidarSpacing(10, lidarParams).toFixed(3)} m`} />
          </>
        )}
      </div>

      <p className="rounded-lg bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        {method === "structured" &&
          "结构光把已知图案投射到物体上，用「投射器—相机」之间的三角关系换算深度：B 与 f 越大、Δd 越小，精度越高；误差随 Z² 增长，所以远距离迅速失效，室外强光还会冲淡图案。"}
        {method === "tof" &&
          "ToF 测的是调制光的相位差，误差只取决于相位精度与调制频率，与距离无关；但调制频率决定无模糊距离，超过后相位卷绕会产生混叠。帧率高、适合近距离实时场景，多径反射是主要干扰。"}
        {method === "lidar" &&
          "激光雷达按固定角分辨率逐点扫描，测距本身精度高、量程远，但点云在远处变稀疏（间距随 Z 线性增大），因此检测远处小目标需要更高线束，成本也随之上升。"}
      </p>
    </CaseFrame>
  );
}
