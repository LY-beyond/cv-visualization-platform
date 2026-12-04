/**
 * 边缘检测实时实验室：Canny 五步流水线 + 四算子对比。
 * 覆盖案例：canny_steps、lab4-canny-steps、lab2-edge-operators。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat, StepStrip } from "./shared/labUi";
import { drawSyntheticImage, imageToGrayscale, loadImageFile } from "./shared/imageUtil";
import { canny, computeOperators } from "./edge/edgeAlgorithms";

type EdgeMethod = "canny" | "operators";

const SRC_W = 320;
const SRC_H = 240;
const WORK_W = 240;
const WORK_H = 180;

const METHOD_DEFAULT: Record<string, EdgeMethod> = {
  canny_steps: "canny",
  "lab4-canny-steps": "canny",
  "lab2-edge-operators": "operators",
};

const CANNY_STEPS = [
  { title: "原图" },
  { title: "高斯平滑" },
  { title: "梯度幅值" },
  { title: "非极大值抑制" },
  { title: "双阈值" },
  { title: "滞后连接" },
];

export default function EdgeLab({ meta }: { meta: CaseMeta }) {
  const sourceRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef<HTMLCanvasElement | null>(null);
  const opRefs = {
    roberts: useRef<HTMLCanvasElement | null>(null),
    prewitt: useRef<HTMLCanvasElement | null>(null),
    sobel: useRef<HTMLCanvasElement | null>(null),
    laplacian: useRef<HTMLCanvasElement | null>(null),
  };

  const [method, setMethod] = useState<EdgeMethod>(() => METHOD_DEFAULT[meta.id] ?? "canny");
  const [sigma, setSigma] = useState(1.2);
  const [lowRatio, setLowRatio] = useState(0.35);
  const [highRatio, setHighRatio] = useState(0.7);
  const [step, setStep] = useState(5);
  const [imageVersion, setImageVersion] = useState(0);
  const [imageName, setImageName] = useState("合成示例");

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
      ctx.drawImage(img, (SRC_W - img.width * scale) / 2, (SRC_H - img.height * scale) / 2, img.width * scale, img.height * scale);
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
    return imageToGrayscale(wctx.getImageData(0, 0, WORK_W, WORK_H));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const cannyResult = useMemo(() => (gray && method === "canny" ? canny(gray.data, gray.width, gray.height, sigma, lowRatio, highRatio) : null), [gray, method, sigma, lowRatio, highRatio]);
  const operators = useMemo(() => (gray && method === "operators" ? computeOperators(gray.data, gray.width, gray.height) : null), [gray, method]);

  // 主视图（Canny）
  useEffect(() => {
    const canvas = viewRef.current;
    const source = sourceRef.current;
    if (!canvas || !source || !gray) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (method !== "canny" || !cannyResult) return;
    const putGray = (arr: Float32Array, max: number, invert = false) => {
      const img = ctx.createImageData(WORK_W, WORK_H);
      for (let i = 0; i < WORK_W * WORK_H; i += 1) {
        const v = Math.min(255, (arr[i] / max) * 255);
        const g = invert ? 255 - v : v;
        img.data[i * 4] = g;
        img.data[i * 4 + 1] = g;
        img.data[i * 4 + 2] = g;
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    };
    if (step === 0) ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    else if (step === 1) putGray(cannyResult.smooth, 255);
    else if (step === 2) putGray(cannyResult.mag, cannyResult.maxMag);
    else if (step === 3) putGray(cannyResult.nms, cannyResult.maxMag);
    else if (step === 4) {
      const img = ctx.createImageData(WORK_W, WORK_H);
      for (let i = 0; i < WORK_W * WORK_H; i += 1) {
        const t = cannyResult.thresholded[i];
        const c = t === 2 ? [239, 68, 68] : t === 1 ? [251, 191, 36] : [15, 23, 42];
        img.data[i * 4] = c[0];
        img.data[i * 4 + 1] = c[1];
        img.data[i * 4 + 2] = c[2];
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    } else {
      const img = ctx.createImageData(WORK_W, WORK_H);
      for (let i = 0; i < WORK_W * WORK_H; i += 1) {
        const v = cannyResult.final[i] ? 255 : 15;
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v;
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }
  }, [method, cannyResult, step, gray]);

  // 算子对比视图
  useEffect(() => {
    if (method !== "operators" || !operators) return;
    const draw = (ref: React.RefObject<HTMLCanvasElement | null>, arr: Float32Array, label: string) => {
      const canvas = ref.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const img = ctx.createImageData(operators.width, operators.height);
      for (let i = 0; i < operators.width * operators.height; i += 1) {
        const v = Math.min(255, (arr[i] / operators.max) * 255);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v;
        img.data[i * 4 + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.font = "bold 12px sans-serif";
      ctx.fillText(label, 6, 16);
    };
    draw(opRefs.roberts, operators.roberts, "Roberts");
    draw(opRefs.prewitt, operators.prewitt, "Prewitt");
    draw(opRefs.sobel, operators.sobel, "Sobel");
    draw(opRefs.laplacian, operators.laplacian, "Laplacian");
  }, [method, operators]);

  const edgeCount = cannyResult ? cannyResult.final.reduce((a, b) => a + b, 0) : 0;

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title="模式">
            <Segmented<EdgeMethod>
              value={method}
              onChange={(m) => { setMethod(m); setStep(5); }}
              options={[
                { value: "canny", label: "Canny 五步" },
                { value: "operators", label: "四算子对比" },
              ]}
            />
          </LabPanel>
          {method === "canny" && (
            <LabPanel title="Canny 参数">
              <div className="space-y-2.5">
                <SliderRow label="高斯 σ" value={sigma} min={0.5} max={3} step={0.1} onChange={setSigma} hint="越大平滑越强，细节越少" />
                <SliderRow label="高阈值（最大幅值比例）" value={highRatio} min={0.2} max={1} step={0.05} onChange={setHighRatio} hint="高于此值为强边缘（红色）" />
                <SliderRow label="低阈值（相对高阈值）" value={lowRatio} min={0.1} max={0.8} step={0.05} onChange={setLowRatio} hint="高于此值但低于高阈值为弱边缘（黄色），仅当连通到强边缘时保留" />
              </div>
            </LabPanel>
          )}
          {method === "operators" && (
            <LabPanel title="四算子">
              <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                Roberts（2×2，对角差）、Prewitt（3×3 平均差）、Sobel（Prewitt 的中心加权版）、Laplacian（二阶导，对噪声敏感）。
              </p>
            </LabPanel>
          )}
          <LabPanel title="图像">
            <p className="mb-2 text-[10px] text-slate-400">{imageName}</p>
            <div className="flex gap-2">
              <label className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 hover:text-brand-700 dark:border-slate-700 dark:text-slate-300">
                上传图片
                <input type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) void onUpload(f); }} />
              </label>
              <button type="button" onClick={paintSource} className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">重置示例</button>
            </div>
          </LabPanel>
          {method === "canny" && (
            <LabPanel title="统计">
              <div className="grid grid-cols-2 gap-2">
                <Stat label="最终边缘像素" value={edgeCount} />
                <Stat label="最大梯度" value={cannyResult?.maxMag.toFixed(1) ?? "-"} />
              </div>
            </LabPanel>
          )}
        </div>

        <div className="min-w-0 space-y-3">
          {method === "canny" ? (
            <>
              <div className="overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                <canvas ref={viewRef} width={WORK_W} height={WORK_H} className="w-full" style={{ aspectRatio: `${WORK_W}/${WORK_H}` }} />
              </div>
              <StepStrip steps={CANNY_STEPS} active={step} onSelect={setStep} />
              <LabPanel title={`第 ${step + 1} 步：${CANNY_STEPS[step].title}`}>
                {step === 0 && <p className="text-[11px] text-slate-500 dark:text-slate-400">输入灰度图像。</p>}
                {step === 1 && <Formula latex="I_s = I * G_\\sigma" fallback="高斯平滑去噪" />}
                {step === 2 && <Formula latex="M = \\sqrt{I_x^2 + I_y^2},\\ \\theta = \\arctan(I_y/I_x)" fallback="Sobel 梯度幅值与方向" />}
                {step === 3 && <Formula latex="N(x,y) = M(x,y) \\text{ 若沿 } \\theta \\text{ 为局部最大，否则 } 0" fallback="沿梯度方向非极大值抑制，边缘变细" />}
                {step === 4 && <p className="text-[11px] text-slate-500 dark:text-slate-400"><span className="text-rose-500 font-semibold">红</span> = 强边缘（≥高阈值），<span className="text-amber-500 font-semibold">黄</span> = 弱边缘，黑 = 非边缘。</p>}
                {step === 5 && <Formula latex="\\text{弱边缘保留} \\iff \\text{8 邻域存在强边缘（连通）}" fallback="滞后连接：只保留与强边缘连通的弱边缘" />}
              </LabPanel>
            </>
          ) : (
            <div className="grid grid-cols-2 gap-2">
              {(["roberts", "prewitt", "sobel", "laplacian"] as const).map((name) => (
                <div key={name} className="overflow-hidden rounded-lg border border-slate-200 dark:border-slate-700">
                  <canvas ref={opRefs[name]} width={WORK_W} height={WORK_H} className="w-full" style={{ aspectRatio: `${WORK_W}/${WORK_H}` }} />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
      {/* 隐藏的源画布：合成图与上传图都画在这里，缺失会导致所有视图空白 */}
      <canvas ref={sourceRef} width={SRC_W} height={SRC_H} className="hidden" />
    </CaseFrame>
  );
}
