/**
 * 对极几何 / 三角化联动实验室：合成双目立体，左图点 → 右图极线，3D 反投影射线交会。
 * 覆盖案例：epipolar_geometry、triangulation。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "../../api/client";
import type { CaseMeta, CaseOutput } from "../../api/types";
import CaseResult from "../CaseResult";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import {
  buildStereo,
  epipolarLineEndpoints,
  pixelRay,
  reprojectionError,
  triangulateClosest,
  IMG_H,
  IMG_W,
  type Vec3,
} from "./geom/geomAlgorithms";
import { createGeomScene, type GeomSceneHandle } from "./geom/geomScene";

type GeomMode = "epipolar" | "triangulation";
type GeomSource = "synthetic" | "real";

const METHOD_DEFAULT: Record<string, GeomMode> = {
  epipolar_geometry: "epipolar",
  triangulation: "triangulation",
};

interface CloudVersion {
  id: number;
  label: string;
  output: CaseOutput;
  points: Vec3[];
}

const readAsDataUrl = (file: File) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });

const downloadText = (name: string, content: string, type: string) => {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
};

export default function GeometryLab({ meta }: { meta: CaseMeta }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<GeomSceneHandle | null>(null);
  const leftRef = useRef<HTMLCanvasElement | null>(null);
  const rightRef = useRef<HTMLCanvasElement | null>(null);
  const runIdRef = useRef(0);

  const [mode, setMode] = useState<GeomMode>(() => METHOD_DEFAULT[meta.id] ?? "epipolar");
  const [source, setSource] = useState<GeomSource>("synthetic");
  const [baseline, setBaseline] = useState(1.2);
  const [jitter, setJitter] = useState(0);
  const [selected, setSelected] = useState(0);
  const [seed, setSeed] = useState(0);

  const [leftImage, setLeftImage] = useState<string | null>(null);
  const [rightImage, setRightImage] = useState<string | null>(null);
  const [leftName, setLeftName] = useState("未选择");
  const [rightName, setRightName] = useState("未选择");
  const [method, setMethod] = useState<"orb" | "sift">("orb");
  const [focal, setFocal] = useState(264);
  const [running, setRunning] = useState(false);
  const [realError, setRealError] = useState<string | null>(null);
  const [versions, setVersions] = useState<CloudVersion[]>([]);
  const [activeVersion, setActiveVersion] = useState(0);

  const rig = useMemo(() => buildStereo(baseline, jitter), [baseline, jitter, seed]);
  const safeSelected = Math.min(selected, rig.points3D.length - 1);
  const current = versions[activeVersion] ?? null;

  // 选中点的几何量
  const analysis = useMemo(() => {
    const idx = safeSelected;
    const leftPx: Vec3 = rig.leftProj[idx];
    const rightPx: Vec3 = rig.rightProj[idx];
    const line = epipolarLineEndpoints(rig.F, leftPx);
    const rayL = pixelRay(leftPx, rig.cameraLeft);
    const rayR = pixelRay(rightPx, rig.cameraRight);
    const tri = triangulateClosest(rayL, rayR);
    const err = reprojectionError(tri.point, rig, idx);
    const depth = rig.points3D[idx][2];
    return { leftPx, rightPx, line, tri, err, depth };
  }, [rig, safeSelected]);

  // 3D 场景
  useEffect(() => {
    if (!mountRef.current) return;
    const scene = createGeomScene(mountRef.current);
    sceneRef.current = scene;
    return () => scene.dispose();
  }, []);
  useEffect(() => {
    if (source === "real") {
      sceneRef.current?.updateCloud(current?.points ?? []);
      return;
    }
    sceneRef.current?.update(rig, safeSelected, analysis.tri.point, mode, jitter);
  }, [rig, safeSelected, analysis, mode, jitter, source, current]);

  const runReal = async () => {
    if (!leftImage || !rightImage) {
      setRealError("请同时上传左右视图");
      return;
    }
    const runId = runIdRef.current + 1;
    runIdRef.current = runId;
    setRunning(true);
    setRealError(null);
    try {
      const output = await api.cases.execute("triangulation", {
        params: { method, ratio: 0.75, focal },
        inputs: { left: leftImage, right: rightImage },
      });
      if (runIdRef.current !== runId) return;
      const overlay = output.overlay as { points?: unknown } | null;
      const points = Array.isArray(overlay?.points) ? overlay.points as Vec3[] : [];
      if (points.length === 0) throw new Error("后端未返回稀疏点云");
      const id = versions.length + 1;
      const version: CloudVersion = {
        id,
        label: `v${id} · ${method.toUpperCase()} · ${points.length} 点`,
        output,
        points,
      };
      setVersions((list) => [...list, version]);
      setActiveVersion(versions.length);
    } catch (error) {
      if (runIdRef.current === runId) {
        setRealError(error instanceof Error ? error.message : "真实图像重建失败");
      }
    } finally {
      if (runIdRef.current === runId) setRunning(false);
    }
  };

  const exportCsv = () => {
    if (!current) return;
    const rows = ["x,y,z", ...current.points.map((p) => `${p[0]},${p[1]},${p[2]}`)];
    downloadText(`points-${current.id}.csv`, rows.join("\n"), "text/csv;charset=utf-8");
  };

  const exportPly = () => {
    if (!current) return;
    const header = [
      "ply", "format ascii 1.0",
      `comment uncalibrated sparse reconstruction version ${current.id}`,
      `element vertex ${current.points.length}`,
      "property float x", "property float y", "property float z",
      "end_header",
    ];
    const body = current.points.map((p) => `${p[0]} ${p[1]} ${p[2]}`);
    downloadText(`points-${current.id}.ply`, [...header, ...body].join("\n"), "application/octet-stream");
  };

  // 绘制左右图像
  useEffect(() => {
    const draw = (canvas: HTMLCanvasElement | null, proj: Vec3[], drawEpipolar: boolean) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, IMG_W, IMG_H);
      ctx.strokeStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.moveTo(IMG_W / 2, 0);
      ctx.lineTo(IMG_W / 2, IMG_H);
      ctx.moveTo(0, IMG_H / 2);
      ctx.lineTo(IMG_W, IMG_H / 2);
      ctx.stroke();
      if (drawEpipolar && analysis.line) {
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(analysis.line[0][0], analysis.line[0][1]);
        ctx.lineTo(analysis.line[1][0], analysis.line[1][1]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      proj.forEach((p, i) => {
        if (!isFinite(p[0])) return;
        const sel = i === safeSelected;
        ctx.fillStyle = sel ? "#ef4444" : "#3b82f6";
        ctx.beginPath();
        ctx.arc(p[0], p[1], sel ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fill();
        if (sel) {
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.fillStyle = "#0f172a";
          ctx.font = "bold 11px sans-serif";
          ctx.fillText(`#${i + 1}`, p[0] + 9, p[1] - 8);
        }
      });
    };
    draw(leftRef.current, rig.leftProj, false);
    draw(rightRef.current, rig.rightProj, true);
  }, [rig, safeSelected, analysis, mode, source]);

  const onLeftClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * IMG_W;
    const y = ((e.clientY - rect.top) / rect.height) * IMG_H;
    let best = 0;
    let bestD = 20 * 20;
    rig.leftProj.forEach((p, i) => {
      if (!isFinite(p[0])) return;
      const d = (p[0] - x) ** 2 + (p[1] - y) ** 2;
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    setSelected(best);
  };

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[260px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title="模式">
            <div className="space-y-2">
              <Segmented<GeomMode>
                value={mode}
                onChange={setMode}
                options={[
                  { value: "epipolar", label: "对极几何" },
                  { value: "triangulation", label: "三角化" },
                ]}
              />
              <Segmented<GeomSource>
                label="重建来源"
                value={source}
                onChange={setSource}
                options={[
                  { value: "synthetic", label: "合成双目" },
                  { value: "real", label: "真实图像" },
                ]}
              />
            </div>
          </LabPanel>
          {source === "real" ? (
            <>
              <LabPanel title="真实图像重建" hint="ORB/SIFT → F/E → 位姿 → 手性 → 三角化；未标定，仅相对尺度">
                <div className="space-y-2">
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      { label: "左图", name: leftName, set: (file: File) => readAsDataUrl(file).then((url) => { setLeftImage(url); setLeftName(file.name); }) },
                      { label: "右图", name: rightName, set: (file: File) => readAsDataUrl(file).then((url) => { setRightImage(url); setRightName(file.name); }) },
                    ].map((item) => (
                      <label key={item.label} className="cursor-pointer rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                        {item.label}：{item.name}
                        <input
                          type="file"
                          accept="image/*"
                          className="hidden"
                          onChange={(event) => {
                            const file = event.target.files?.[0];
                            if (file) void item.set(file);
                            event.currentTarget.value = "";
                          }}
                        />
                      </label>
                    ))}
                  </div>
                  <Segmented<"orb" | "sift">
                    label="特征方法"
                    value={method}
                    onChange={setMethod}
                    options={[
                      { value: "orb", label: "ORB" },
                      { value: "sift", label: "SIFT" },
                    ]}
                  />
                  <SliderRow label="内参假设焦距" value={focal} min={150} max={600} step={6} onChange={setFocal} hint="单张图无法恢复内参，仅作为显式假设" />
                  <button
                    type="button"
                    disabled={running || !leftImage || !rightImage}
                    onClick={() => void runReal()}
                    className="w-full rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {running ? "重建中…" : "运行真实图像重建"}
                  </button>
                  {realError && <p role="alert" className="text-[11px] text-rose-600">{realError}</p>}
                  <p className="text-[10px] leading-relaxed text-slate-400">未标定重建不含真值误差，点云只有相对尺度；请使用同一场景、有重叠的左右视图。</p>
                </div>
              </LabPanel>
              <LabPanel title="点云版本">
                {versions.length === 0 ? (
                  <p className="text-[11px] text-slate-400">运行后生成 v1、v2… 版本，可切换并导出。</p>
                ) : (
                  <div className="space-y-2">
                    <select
                      aria-label="点云版本"
                      value={activeVersion}
                      onChange={(event) => setActiveVersion(Number(event.target.value))}
                      className="w-full rounded-lg border border-slate-200 bg-white px-2 py-1 text-[11px] dark:border-slate-700 dark:bg-slate-900"
                    >
                      {versions.map((version, index) => (
                        <option key={version.id} value={index}>{version.label}</option>
                      ))}
                    </select>
                    <div className="grid grid-cols-2 gap-2">
                      <button type="button" onClick={exportCsv} disabled={!current} className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-600 disabled:opacity-50 dark:border-slate-700 dark:text-slate-300">导出 CSV</button>
                      <button type="button" onClick={exportPly} disabled={!current} className="rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-600 disabled:opacity-50 dark:border-slate-700 dark:text-slate-300">导出 PLY</button>
                    </div>
                    {current && (
                      <div className="grid grid-cols-2 gap-2">
                        <Stat label="版本" value={`v${current.id}`} />
                        <Stat label="点数" value={current.points.length} />
                        <Stat label="平均重投影" value={String(current.output.metrics["平均重投影误差"] ?? "—")} />
                        <Stat label="真值误差" value="—" />
                      </div>
                    )}
                  </div>
                )}
              </LabPanel>
            </>
          ) : (
            <>
              <LabPanel title="立体配置">
                <div className="space-y-2.5">
                  <SliderRow label="基线 B" value={baseline} min={0.2} max={2.6} step={0.1} onChange={setBaseline} hint="两相机间距；越大交会角越大" />
                  <SliderRow label="右图噪声 σ" value={jitter} min={0} max={3} step={0.5} onChange={setJitter} hint="给右图匹配点加像素噪声" />
                  <button type="button" onClick={() => setSeed((s) => s + 1)} className="w-full rounded-lg border border-slate-200 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                    重新生成噪声
                  </button>
                </div>
              </LabPanel>
              <LabPanel title="选中点 #">
                <div className="grid grid-cols-2 gap-2">
                  <Stat label="真实深度 Z" value={analysis.depth.toFixed(2)} />
                  <Stat label="基线 B" value={baseline.toFixed(2)} />
                  <Stat label="三角化深度" value={analysis.tri.point[2].toFixed(2)} />
                  <Stat label="射线间距" value={analysis.tri.gap.toFixed(3)} />
                  <Stat label="左重投影误差" value={`${analysis.err.left.toFixed(2)}px`} />
                  <Stat label="右重投影误差" value={`${analysis.err.right.toFixed(2)}px`} />
                </div>
              </LabPanel>
            </>
          )}
        </div>

        <div className="min-w-0 space-y-3">
          {source === "synthetic" ? (
            <div className="grid grid-cols-2 gap-2">
              <div>
                <p className="mb-1 text-center text-[11px] font-semibold text-blue-600 dark:text-blue-300">左视图（点击选点）</p>
                <canvas ref={leftRef} width={IMG_W} height={IMG_H} onClick={onLeftClick} className="w-full cursor-crosshair rounded-lg border border-slate-200 dark:border-slate-700" style={{ aspectRatio: `${IMG_W}/${IMG_H}` }} />
              </div>
              <div>
                <p className="mb-1 text-center text-[11px] font-semibold text-orange-600 dark:text-orange-300">右视图（红色虚线为极线）</p>
                <canvas ref={rightRef} width={IMG_W} height={IMG_H} className="w-full rounded-lg border border-slate-200 dark:border-slate-700" style={{ aspectRatio: `${IMG_W}/${IMG_H}` }} />
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              {[
                { label: "左图", src: leftImage },
                { label: "右图", src: rightImage },
              ].map((item) => (
                <div key={item.label} className="overflow-hidden rounded-lg border border-slate-200 dark:border-slate-700">
                  {item.src ? (
                    <img src={item.src} alt={`${item.label}输入`} className="h-40 w-full object-cover" />
                  ) : (
                    <div className="flex h-40 items-center justify-center text-[11px] text-slate-400">{item.label}未选择</div>
                  )}
                </div>
              ))}
            </div>
          )}

          <div
            className="relative overflow-hidden rounded-xl border border-slate-200"
            style={{ background: "linear-gradient(180deg,#e9f2ff 0%,#ffffff 52%,#eef2f9 100%)" }}
          >
            <div ref={mountRef} className="h-[320px] w-full sm:h-[380px]" />
            <div className="pointer-events-none absolute left-3 top-2 text-[10px] text-slate-500">
              {source === "synthetic"
                ? "3D：蓝色/橙色视锥 = 左/右相机；红线 = 反投影射线；绿球 = 三角化结果"
                : "3D：真实重建点云已居中缩放；相对尺度，未标定"}
            </div>
          </div>

          {source === "real" && current && (
            <CaseResult output={current.output} caseId="triangulation" caseName={meta.name} />
          )}

          <LabPanel title="原理">
            {mode === "epipolar" ? (
              <>
                <Formula latex="x'^\\top F x = 0,\\quad l' = F x" fallback="x'ᵀFx = 0，极线 l' = Fx" />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">左图一点 x 决定了右图的一条极线，匹配点必须在该线上（无噪声时）。加噪声后右图点会偏离极线，偏差反映匹配误差。</p>
              </>
            ) : (
              <>
                <Formula latex="\\hat{X} = \\arg\\min \\|x-PX\\|^2 + \\|x'-P'X\\|^2" fallback="最小化重投影误差求 X" />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">两条反投影射线在无噪声时交会于真实 3D 点；有噪声时不再相交，取最近点中点作为三角化结果。基线越大、交会角越大，深度越稳定。</p>
                <p className="mt-1 text-[10px] leading-relaxed text-slate-400">真实图像模式下，焦距是显式假设，点云只有相对尺度，重投影误差不代表重建精度。</p>
              </>
            )}
          </LabPanel>
        </div>
      </div>
    </CaseFrame>
  );
}
