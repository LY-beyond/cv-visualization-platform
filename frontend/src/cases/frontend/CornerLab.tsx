/**
 * 角点检测实时实验室：Harris / FAST / SIFT（简化），浏览器内 Canvas 计算。
 * 覆盖案例：harris_corners、fast_corners、sift_demo，用 meta.id 决定默认算法。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { LabPanel, ProbeCard, Segmented, SliderRow, Stat } from "./shared/labUi";
import {
  drawSyntheticImage,
  imageToGrayscale,
  loadImageFile,
} from "./shared/imageUtil";
import {
  fastCorners,
  harrisResponse,
  nonMaxCorners,
  responseMax,
  siftKeypoints,
  type SiftKey,
} from "./corner/cornerAlgorithms";

type CornerMethod = "harris" | "fast" | "sift";
type HarrisView = "image" | "gradient" | "response" | "corners";

const SRC_W = 320;
const SRC_H = 240;
const WORK_W = 240;
const WORK_H = 180;

const METHOD_DEFAULT: Record<string, CornerMethod> = {
  harris_corners: "harris",
  fast_corners: "fast",
  sift_demo: "sift",
};

export default function CornerLab({ meta }: { meta: CaseMeta }) {
  const sourceRef = useRef<HTMLCanvasElement | null>(null);
  const workRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef<HTMLCanvasElement | null>(null);
  const probeRef = useRef<HTMLCanvasElement | null>(null);

  const [method, setMethod] = useState<CornerMethod>(() => METHOD_DEFAULT[meta.id] ?? "harris");
  const [sigma, setSigma] = useState(1.4);
  const [k, setK] = useState(0.04);
  const [thresh, setThresh] = useState(0.08);
  const [radius, setRadius] = useState(2);
  const [fastN, setFastN] = useState(9);
  const [fastT, setFastT] = useState(20);
  const [harrisView, setHarrisView] = useState<HarrisView>("corners");
  const [imageVersion, setImageVersion] = useState(0);
  const [imageName, setImageName] = useState("合成示例");
  const [probeKey, setProbeKey] = useState<SiftKey | null>(null);

  const paintSource = () => {
    const c = sourceRef.current;
    if (!c) return;
    drawSyntheticImage(c, "shapes");
    setImageVersion((v) => v + 1);
  };

  useEffect(() => {
    paintSource();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onUpload = async (file: File) => {
    try {
      const img = await loadImageFile(file);
      const c = sourceRef.current;
      if (!c) return;
      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.fillStyle = "#eef2ff";
      ctx.fillRect(0, 0, SRC_W, SRC_H);
      const scale = Math.min(SRC_W / img.width, SRC_H / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.drawImage(img, (SRC_W - dw) / 2, (SRC_H - dh) / 2, dw, dh);
      setImageName(file.name);
      setImageVersion((v) => v + 1);
    } catch {
      setImageName("图片加载失败");
    }
  };

  const gray = useMemo(() => {
    const source = sourceRef.current;
    if (!source || imageVersion === 0) return null;
    const work = document.createElement("canvas");
    work.width = WORK_W;
    work.height = WORK_H;
    const wctx = work.getContext("2d");
    if (!wctx) return null;
    wctx.drawImage(source, 0, 0, SRC_W, SRC_H, 0, 0, WORK_W, WORK_H);
    const rgba = wctx.getImageData(0, 0, WORK_W, WORK_H);
    return imageToGrayscale(rgba);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const harris = useMemo(() => {
    if (!gray) return null;
    const { R, field } = harrisResponse(gray.data, gray.width, gray.height, sigma, k);
    const max = responseMax(R);
    const corners = nonMaxCorners(R, gray.width, gray.height, max * thresh, radius);
    return { R, field, max, corners };
  }, [gray, sigma, k, thresh, radius]);

  const fast = useMemo(() => {
    if (!gray) return null;
    const corners = fastCorners(gray.data, gray.width, gray.height, fastT, fastN, 3);
    return { corners };
  }, [gray, fastT, fastN]);

  const sift = useMemo(() => {
    if (!gray || method !== "sift") return null;
    return { keys: siftKeypoints(gray.data, gray.width, gray.height, sigma, 50) };
  }, [gray, sigma, method]);

  // 绘制主视图
  useEffect(() => {
    const canvas = viewRef.current;
    const source = sourceRef.current;
    if (!canvas || !source || !gray) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const sx = canvas.width / WORK_W;
    const sy = canvas.height / WORK_H;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (method === "harris" && harris) {
      if (harrisView === "gradient") {
        const img = ctx.createImageData(WORK_W, WORK_H);
        for (let i = 0; i < WORK_W * WORK_H; i += 1) {
          const v = Math.min(255, harris.field.mag[i]);
          img.data[i * 4] = v;
          img.data[i * 4 + 1] = v;
          img.data[i * 4 + 2] = v;
          img.data[i * 4 + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
      } else if (harrisView === "response") {
        const img = ctx.createImageData(WORK_W, WORK_H);
        for (let i = 0; i < WORK_W * WORK_H; i += 1) {
          const v = Math.max(0, harris.R[i]) / harris.max;
          const c = Math.min(255, v * 255 * 3);
          img.data[i * 4] = 255;
          img.data[i * 4 + 1] = 255 - c;
          img.data[i * 4 + 2] = 255 - c;
          img.data[i * 4 + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
      } else {
        ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      }
      // 角点
      if (harrisView === "corners" || harrisView === "image") {
        ctx.fillStyle = "#ef4444";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        for (const c of harris.corners) {
          ctx.beginPath();
          ctx.arc(c.x * sx, c.y * sy, 3.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    } else if (method === "fast" && fast) {
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#10b981";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1;
      for (const c of fast.corners) {
        ctx.beginPath();
        ctx.arc(c.x * sx, c.y * sy, 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else if (method === "sift" && sift) {
      ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
      for (const key of sift.keys) {
        const len = 8 + key.mag * 0.6;
        const x = key.x * sx;
        const y = key.y * sy;
        const ex = x + Math.cos(key.angle) * len;
        const ey = y + Math.sin(key.angle) * len;
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.fillStyle = "#a855f7";
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    // 忽略 scale 残留：每次重绘前已 clear
  }, [method, harris, fast, sift, harrisView, gray]);

  // 点击选择 SIFT 关键点
  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (method !== "sift" || !sift || !viewRef.current) return;
    const rect = viewRef.current.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * WORK_W;
    const y = ((e.clientY - rect.top) / rect.height) * WORK_H;
    let best: SiftKey | null = null;
    let bestD = 36;
    for (const key of sift.keys) {
      const d = (key.x - x) ** 2 + (key.y - y) ** 2;
      if (d < bestD) {
        bestD = d;
        best = key;
      }
    }
    setProbeKey(best);
  };

  const cornersCount = method === "harris" ? harris?.corners.length ?? 0 : method === "fast" ? fast?.corners.length ?? 0 : sift?.keys.length ?? 0;

  const changeMethod = (next: CornerMethod) => {
    setMethod(next);
    setProbeKey(null);
    setHarrisView("corners");
  };

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title="算法">
            <Segmented<CornerMethod>
              value={method}
              onChange={changeMethod}
              options={[
                { value: "harris", label: "Harris" },
                { value: "fast", label: "FAST" },
                { value: "sift", label: "SIFT" },
              ]}
            />
          </LabPanel>

          {method === "harris" && (
            <LabPanel title="Harris 参数">
              <div className="space-y-2.5">
                <SliderRow label="高斯 σ" value={sigma} min={0.5} max={3} step={0.1} onChange={setSigma} />
                <SliderRow label="k（经验常数）" value={k} min={0.02} max={0.06} step={0.005} onChange={setK} />
                <SliderRow label="响应阈值比例" value={thresh} min={0.01} max={0.3} step={0.01} onChange={setThresh} />
                <SliderRow label="NMS 半径" value={radius} min={1} max={5} onChange={setRadius} />
                <Segmented<HarrisView>
                  value={harrisView}
                  onChange={setHarrisView}
                  options={[
                    { value: "image", label: "原图" },
                    { value: "gradient", label: "梯度" },
                    { value: "response", label: "响应 R" },
                    { value: "corners", label: "角点" },
                  ]}
                />
              </div>
            </LabPanel>
          )}
          {method === "fast" && (
            <LabPanel title="FAST 参数">
              <div className="space-y-2.5">
                <SliderRow label="连续点数 N" value={fastN} min={9} max={12} onChange={setFastN} hint="圆周上至少 N 个连续点比中心亮/暗" />
                <SliderRow label="亮度阈值" value={fastT} min={5} max={60} onChange={setFastT} />
              </div>
            </LabPanel>
          )}
          {method === "sift" && (
            <LabPanel title="SIFT（简化示意）" hint="关键点取 Harris 极值，主方向由梯度方向直方图峰值决定，描述子为 4×4×8=128 维。">
              <div className="space-y-2.5">
                <SliderRow label="高斯 σ" value={sigma} min={0.5} max={3} step={0.1} onChange={setSigma} />
              </div>
            </LabPanel>
          )}

          <LabPanel title="图像">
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
          </LabPanel>

          <LabPanel title="统计">
            <div className="grid grid-cols-2 gap-2">
              <Stat label="检测点数" value={cornersCount} />
              <Stat label="分辨率" value={`${WORK_W}×${WORK_H}`} />
            </div>
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          <div className="relative overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
            <canvas
              ref={viewRef}
              width={WORK_W}
              height={WORK_H}
              onClick={onClick}
              className="w-full cursor-crosshair"
              style={{ aspectRatio: `${WORK_W}/${WORK_H}` }}
            />
            {method === "sift" && (
              <div className="absolute left-3 top-2 text-[10px] text-slate-500">
                点击任一关键点查看其 128 维描述子；箭头方向为主方向、长度为响应强度
              </div>
            )}
            {method === "sift" && probeKey && (
              <ProbeCard
                title={`关键点 (${probeKey.x}, ${probeKey.y})`}
                subtitle={`主方向 ${((probeKey.angle * 180) / Math.PI).toFixed(0)}° · 强度 ${probeKey.mag.toFixed(1)}`}
                formula="\\theta = \\arg\\max_b H_b,\\quad d \\in \\mathbb{R}^{128}"
                fallback="主方向 + 128维描述子"
                onClose={() => setProbeKey(null)}
              >
                <div className="mt-2 grid grid-cols-16 gap-px" style={{ gridTemplateColumns: "repeat(16,minmax(0,1fr))" }}>
                  {probeKey.descriptor.map((v, i) => (
                    <div
                      key={i}
                      title={`d[${i}] = ${v.toFixed(3)}`}
                      style={{ backgroundColor: `rgb(${Math.round(255 * (1 - v))},${Math.round(255 * (1 - v))},255)`, height: 10 }}
                    />
                  ))}
                </div>
                <p className="mt-1 text-[10px] text-slate-400">16×8 网格：每行一个 4×4 子区域、每列一个方向 bin；越亮表示该方向梯度越多。</p>
              </ProbeCard>
            )}
          </div>

          <LabPanel title="原理" hint={method === "harris" ? "滑动不同视图查看中间量" : undefined}>
            {method === "harris" && (
              <>
                <Formula latex="M = \\sum_{(x,y)\\in W} w(x,y) \\begin{bmatrix} I_x^2 & I_x I_y \\\\ I_x I_y & I_y^2 \\end{bmatrix},\\quad R = \\det(M) - k\\cdot \\mathrm{tr}(M)^2" fallback="R = det(M) − k·tr(M)²" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">当窗口向任意方向小移动都引起大灰度变化时，M 的两个特征值都大 → R 为正大值，判定为角点。</p>
              </>
            )}
            {method === "fast" && (
              <>
                <Formula latex="\\exists\\ N \\text{ 个连续 } p \\implies |I(p) - I(c)| > t" fallback="连续 N 点超阈值" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">FAST 只比较中心与半径 3 圆周上 16 个点，速度极快；N 越大检测越严格、点数越少。</p>
              </>
            )}
            {method === "sift" && (
              <>
                <Formula latex="\\theta = \\arg\\max_b H_b,\\quad d_{u,v,b} = \\sum_{\\nabla I \\in cell} \\|\\nabla I\\| \\cdot \\delta(\\angle\\nabla I - \\theta - b)" fallback="主方向 + 梯度方向直方图描述子" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">简化版省略了尺度空间构建与精确定位，但保留了「关键点 → 主方向 → 描述子」的核心管线，描述子已做方向归一。</p>
              </>
            )}
          </LabPanel>
        </div>
      </div>
      {/* 隐藏的源画布：paintSource / onUpload 都往这里画，缺失会导致主视图恒为空白 */}
      <canvas ref={sourceRef} width={SRC_W} height={SRC_H} className="hidden" />
      <canvas ref={workRef} className="hidden" />
      <canvas ref={probeRef} className="hidden" />
    </CaseFrame>
  );
}
