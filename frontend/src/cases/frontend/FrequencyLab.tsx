/**
 * 频域分析实验室：DFT 幅度谱、DCT 低频压缩与 Haar 小波子带。
 * 覆盖案例 frequency_lab；全部在浏览器内用 TypedArray 计算。
 * 显示谱使用 log(1+|F|) 归一化，频带统计使用原始功率 r² + i²。
 */

import { useEffect, useMemo, useRef, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import { drawSyntheticImage, imageToGrayscale, loadImageFile } from "./shared/imageUtil";
import {
  bandEnergies,
  dct2d,
  dwt2d,
  dwtBandStats,
  fft2d,
  idct2d,
  idwt2d,
  idealLowPass,
  keepLowFrequency,
  logSpectrum,
  normalizeToBytes,
  powerSpectrum,
  spectrumColor,
} from "./frequency/frequencyAlgorithms";

type FrequencyMode = "dft" | "dct" | "dwt";
type SourceKind = "shapes" | "gradient" | "checker" | "stripes";

const FFT_SIZE = 128;
const DCT_SIZE = 64;

const SOURCE_OPTIONS: Array<{ value: SourceKind; label: string }> = [
  { value: "shapes", label: "彩色形状" },
  { value: "gradient", label: "平滑渐变" },
  { value: "checker", label: "棋盘格" },
  { value: "stripes", label: "正弦条纹" },
];

function paintStripes(canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const image = ctx.createImageData(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const value = 128 + 92 * Math.sin((x / w) * Math.PI * 2 * 6) + 26 * Math.cos((y / h) * Math.PI * 2 * 2);
      const index = (y * w + x) * 4;
      image.data[index] = value;
      image.data[index + 1] = value;
      image.data[index + 2] = value;
      image.data[index + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}

function drawSource(canvas: HTMLCanvasElement, kind: SourceKind): void {
  if (kind === "stripes") {
    paintStripes(canvas);
    return;
  }
  drawSyntheticImage(canvas, kind);
}

function paintBytes(
  canvas: HTMLCanvasElement,
  data: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
  colorize?: (value: number) => [number, number, number],
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.width = width;
  canvas.height = height;
  const image = ctx.createImageData(width, height);
  for (let i = 0; i < data.length; i += 1) {
    const value = data[i];
    const [r, g, b] = colorize ? colorize(value / 255) : [value, value, value];
    image.data[i * 4] = r;
    image.data[i * 4 + 1] = g;
    image.data[i * 4 + 2] = b;
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

function drawDwtMontage(canvas: HTMLCanvasElement, bands: ReturnType<typeof dwt2d>): void {
  const cellW = bands.width;
  const cellH = bands.height;
  const size = Math.max(cellW * 2, cellH * 2);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  canvas.width = size;
  canvas.height = size;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, size, size);

  const entries: Array<[Float32Array, number, number, string]> = [
    [bands.ll, 0, 0, "LL 低频"],
    [bands.lh, cellW, 0, "LH 水平细节"],
    [bands.hl, 0, cellH, "HL 垂直细节"],
    [bands.hh, cellW, cellH, "HH 对角细节"],
  ];
  entries.forEach(([data, offsetX, offsetY, label]) => {
    const bytes = normalizeToBytes(data);
    const image = ctx.createImageData(cellW, cellH);
    for (let i = 0; i < bytes.length; i += 1) {
      image.data[i * 4] = bytes[i];
      image.data[i * 4 + 1] = bytes[i];
      image.data[i * 4 + 2] = bytes[i];
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, offsetX, offsetY);
    ctx.strokeStyle = "rgba(148,163,184,0.55)";
    ctx.lineWidth = 1;
    ctx.strokeRect(offsetX + 0.5, offsetY + 0.5, cellW - 1, cellH - 1);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText(label, offsetX + 5, offsetY + 14);
  });
}

function meanAbsError(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length || a.length === 0) return Number.NaN;
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += Math.abs(a[i] - b[i]);
  return sum / a.length;
}

function maxAbsError(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length || a.length === 0) return Number.NaN;
  let max = 0;
  for (let i = 0; i < a.length; i += 1) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function FrequencyLab({ meta }: { meta: CaseMeta }) {
  const sourceRef = useRef<HTMLCanvasElement | null>(null);
  const originalRef = useRef<HTMLCanvasElement | null>(null);
  const spectrumRef = useRef<HTMLCanvasElement | null>(null);
  const resultRef = useRef<HTMLCanvasElement | null>(null);

  const [mode, setMode] = useState<FrequencyMode>("dft");
  const [sourceKind, setSourceKind] = useState<SourceKind>("shapes");
  const [imageName, setImageName] = useState("合成示例");
  const [imageVersion, setImageVersion] = useState(0);
  const [gain, setGain] = useState(3);
  const [cutoff, setCutoff] = useState(0.25);
  const [keepRatio, setKeepRatio] = useState(0.25);

  const paintSource = (kind: SourceKind) => {
    const canvas = sourceRef.current;
    if (!canvas) return;
    drawSource(canvas, kind);
    setImageName(kind === "stripes" ? "合成正弦条纹" : `合成示例 · ${SOURCE_OPTIONS.find((item) => item.value === kind)?.label ?? ""}`);
    setImageVersion((value) => value + 1);
  };

  useEffect(() => {
    paintSource("shapes");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onUpload = async (file: File) => {
    try {
      const image = await loadImageFile(file);
      const canvas = sourceRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const side = canvas.width;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, side, side);
      const crop = Math.min(image.width, image.height);
      ctx.drawImage(
        image,
        (image.width - crop) / 2,
        (image.height - crop) / 2,
        crop,
        crop,
        0,
        0,
        side,
        side,
      );
      setImageName(file.name);
      setImageVersion((value) => value + 1);
    } catch {
      setImageName("图片加载失败");
    }
  };

  const gray = useMemo(() => {
    const source = sourceRef.current;
    if (!source || imageVersion === 0) return null;
    const work = document.createElement("canvas");
    work.width = FFT_SIZE;
    work.height = FFT_SIZE;
    const ctx = work.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(source, 0, 0, FFT_SIZE, FFT_SIZE);
    return imageToGrayscale(ctx.getImageData(0, 0, FFT_SIZE, FFT_SIZE));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const fft = useMemo(() => (gray ? fft2d(gray.data, FFT_SIZE, FFT_SIZE) : null), [gray]);
  const power = useMemo(() => (fft ? powerSpectrum(fft) : null), [fft]);
  const displaySpectrum = useMemo(() => (power ? logSpectrum(power, gain) : null), [power, gain]);
  const bands = useMemo(
    () => (power ? bandEnergies(power, FFT_SIZE, FFT_SIZE) : null),
    [power],
  );
  const lowPassed = useMemo(
    () => (fft ? idealLowPass(fft, cutoff) : null),
    [fft, cutoff],
  );
  const lowPassError = useMemo(
    () => (gray && lowPassed ? meanAbsError(gray.data, lowPassed) : Number.NaN),
    [gray, lowPassed],
  );

  const dctSource = useMemo(() => {
    const source = sourceRef.current;
    if (!source || imageVersion === 0) return null;
    const work = document.createElement("canvas");
    work.width = DCT_SIZE;
    work.height = DCT_SIZE;
    const ctx = work.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(source, 0, 0, DCT_SIZE, DCT_SIZE);
    return imageToGrayscale(ctx.getImageData(0, 0, DCT_SIZE, DCT_SIZE));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageVersion]);

  const dctCoeff = useMemo(
    () => (dctSource ? dct2d(dctSource.data, DCT_SIZE, DCT_SIZE) : null),
    [dctSource],
  );
  const dctKept = useMemo(
    () => (dctCoeff ? keepLowFrequency(dctCoeff, DCT_SIZE, DCT_SIZE, keepRatio) : null),
    [dctCoeff, keepRatio],
  );
  const dctRecon = useMemo(
    () => (dctKept ? idct2d(dctKept, DCT_SIZE, DCT_SIZE) : null),
    [dctKept],
  );
  const dctError = useMemo(
    () => (dctSource && dctRecon ? meanAbsError(dctSource.data, dctRecon) : Number.NaN),
    [dctSource, dctRecon],
  );
  const dctKeepRatio = Math.round(DCT_SIZE * keepRatio) ** 2 / (DCT_SIZE * DCT_SIZE);

  const dwt = useMemo(() => (gray ? dwt2d(gray.data, FFT_SIZE, FFT_SIZE) : null), [gray]);
  const dwtStats = useMemo(() => (dwt ? dwtBandStats(dwt) : []), [dwt]);
  const dwtRecon = useMemo(() => (dwt ? idwt2d(dwt) : null), [dwt]);
  const dwtMaxError = useMemo(
    () => (gray && dwtRecon ? maxAbsError(gray.data, dwtRecon.data) : Number.NaN),
    [gray, dwtRecon],
  );

  // 原图
  useEffect(() => {
    const source = sourceRef.current;
    const target = originalRef.current;
    if (!source || !target || !gray) return;
    const ctx = target.getContext("2d");
    if (!ctx) return;
    target.width = FFT_SIZE;
    target.height = FFT_SIZE;
    ctx.drawImage(source, 0, 0, FFT_SIZE, FFT_SIZE);
  }, [gray, imageVersion]);

  // 频谱 / DCT 系数
  useEffect(() => {
    const canvas = spectrumRef.current;
    if (!canvas) return;
    if (mode === "dft" && displaySpectrum) {
      const bytes = normalizeToBytes(displaySpectrum);
      paintBytes(canvas, bytes, FFT_SIZE, FFT_SIZE, (value) => spectrumColor(value));
      return;
    }
    if (mode === "dct" && dctCoeff) {
      const magnitude = new Float32Array(dctCoeff.length);
      for (let i = 0; i < dctCoeff.length; i += 1) magnitude[i] = Math.log1p(Math.abs(dctCoeff[i]));
      const bytes = normalizeToBytes(magnitude);
      paintBytes(canvas, bytes, DCT_SIZE, DCT_SIZE, (value) => spectrumColor(value));
      return;
    }
    if (mode === "dwt" && dwt) {
      drawDwtMontage(canvas, dwt);
    }
  }, [mode, displaySpectrum, dctCoeff, dwt]);

  // 重建结果
  useEffect(() => {
    const canvas = resultRef.current;
    if (!canvas) return;
    if (mode === "dft" && lowPassed) {
      paintBytes(canvas, normalizeToBytes(lowPassed), FFT_SIZE, FFT_SIZE);
      return;
    }
    if (mode === "dct" && dctRecon) {
      paintBytes(canvas, normalizeToBytes(dctRecon), DCT_SIZE, DCT_SIZE);
      return;
    }
    if (mode === "dwt" && dwt) {
      drawDwtMontage(canvas, dwt);
    }
  }, [mode, lowPassed, dctRecon, dwt]);

  const resultTitle = mode === "dft" ? "理想低通重建" : mode === "dct" ? "保留低频后重建" : "2×2 子带布局";
  const spectrumTitle = mode === "dft" ? "log(1+|F|) 幅度谱" : mode === "dct" ? "DCT 系数（对数显示）" : "LL / LH / HL / HH";

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title="频域方法">
            <div className="space-y-2.5">
              <Segmented<FrequencyMode>
                label="变换类型"
                value={mode}
                onChange={setMode}
                options={[
                  { value: "dft", label: "DFT" },
                  { value: "dct", label: "DCT" },
                  { value: "dwt", label: "DWT" },
                ]}
              />
              {mode === "dft" && (
                <>
                  <SliderRow label="谱图增益" value={gain} min={1} max={8} step={1} onChange={setGain} hint="仅影响显示的 log 压缩强度" />
                  <SliderRow label="低通截止半径" value={cutoff} min={0.05} max={1} step={0.05} onChange={setCutoff} hint="1 表示保留全部频率" />
                </>
              )}
              {mode === "dct" && (
                <SliderRow label="保留低频比例" value={keepRatio} min={0.1} max={1} step={0.05} onChange={setKeepRatio} hint="按边长比例保留左上角系数块" />
              )}
              {mode === "dwt" && (
                <p className="rounded-lg bg-slate-50 px-2 py-2 text-[10px] leading-relaxed text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                  单层 Haar 分解把图像拆成 LL 近似与 LH/HL/HH 三个方向细节，子带尺寸为原图一半。
                </p>
              )}
            </div>
          </LabPanel>

          <LabPanel title="测试图">
            <p className="mb-2 text-[10px] text-slate-400">{imageName}</p>
            <Segmented<SourceKind>
              label="合成图类型"
              value={sourceKind}
              onChange={(value) => {
                setSourceKind(value);
                paintSource(value);
              }}
              options={SOURCE_OPTIONS}
            />
            <div className="mt-2 flex gap-2">
              <label className="cursor-pointer rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 hover:text-brand-700 dark:border-slate-700 dark:text-slate-300">
                上传图片
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) void onUpload(file);
                    event.currentTarget.value = "";
                  }}
                />
              </label>
              <button
                type="button"
                onClick={() => paintSource(sourceKind)}
                className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
              >
                重置示例
              </button>
            </div>
          </LabPanel>

          <LabPanel title="统计">
            {mode === "dft" && bands ? (
              <div className="grid grid-cols-2 gap-2">
                <Stat label="低频能量" value={percent(bands.lowRatio)} />
                <Stat label="中频能量" value={percent(bands.midRatio)} />
                <Stat label="高频能量" value={percent(bands.highRatio)} />
                <Stat label="重建平均误差" value={Number.isFinite(lowPassError) ? lowPassError.toFixed(2) : "—"} />
              </div>
            ) : mode === "dct" ? (
              <div className="grid grid-cols-2 gap-2">
                <Stat label="保留系数" value={percent(dctKeepRatio)} />
                <Stat label="重建平均误差" value={Number.isFinite(dctError) ? dctError.toFixed(2) : "—"} />
                <Stat label="系数数" value={DCT_SIZE * DCT_SIZE} />
                <Stat label="重建尺寸" value={`${DCT_SIZE}×${DCT_SIZE}`} />
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                {dwtStats.map((item) => (
                  <Stat key={item.key} label={item.label} value={percent(item.energyRatio)} />
                ))}
                <Stat label="重建最大误差" value={Number.isFinite(dwtMaxError) ? dwtMaxError.toExponential(1) : "—"} />
                <Stat label="子带尺寸" value={dwt ? `${dwt.width}×${dwt.height}` : "—"} />
              </div>
            )}
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          <div className="grid gap-2 sm:grid-cols-3">
            {[
              { ref: originalRef, title: "原图", caption: `${FFT_SIZE}×${FFT_SIZE} 灰度` },
              { ref: spectrumRef, title: spectrumTitle, caption: mode === "dft" ? "显示用对数压缩" : mode === "dct" ? "低频集中在左上" : "四个子带独立归一化" },
              { ref: resultRef, title: resultTitle, caption: mode === "dwt" ? "单层 Haar 分解" : "由频域系数逆变换" },
            ].map((item) => (
              <div key={item.title} className="min-w-0 overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
                <canvas
                  ref={item.ref}
                  width={FFT_SIZE}
                  height={FFT_SIZE}
                  aria-label={item.title}
                  className="block h-auto w-full"
                  style={{ aspectRatio: "1 / 1" }}
                />
                <div className="border-t border-slate-100 px-2 py-1.5 dark:border-slate-800">
                  <p className="text-[11px] font-medium text-slate-600 dark:text-slate-300">{item.title}</p>
                  <p className="text-[10px] text-slate-400">{item.caption}</p>
                </div>
              </div>
            ))}
          </div>

          <LabPanel title="原理与口径">
            {mode === "dft" && (
              <>
                <Formula latex="F(u,v)=\sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x,y)\,e^{-j2\pi(ux/M+vy/N)}" fallback="F(u,v) = ΣΣ f(x,y) e^{-j2π(ux/M+vy/N)}" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  低频对应整体亮度与缓慢变化，高频对应边缘与纹理。谱图显示用 log(1+|F|) 压缩动态范围；
                  右侧低、中、高三段能量占比由原始功率 r² + i² 统计，不受对数压缩影响。
                </p>
              </>
            )}
            {mode === "dct" && (
              <>
                <Formula latex="C(u,v)=\alpha(u)\alpha(v)\sum_x\sum_y f(x,y)\cos\frac{\pi(2x+1)u}{2M}\cos\frac{\pi(2y+1)v}{2N}" fallback="C(u,v) = α(u)α(v) ΣΣ f(x,y) cos…" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  DCT 把能量集中到左上角低频系数。只保留一部分系数再逆变换，就是 JPEG 等压缩思路的简化演示；
                  保留比例越小，细节丢失越明显。
                </p>
              </>
            )}
            {mode === "dwt" && (
              <>
                <Formula latex="LL=\frac{a+b+c+d}{2},\; LH=\frac{a-b+c-d}{2},\; HL=\frac{a+b-c-d}{2},\; HH=\frac{a-b-c+d}{2}" fallback="LL/LH/HL/HH 为 2×2 邻域的和差组合" displayMode={false} />
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                  Haar 小波用四个正交滤波器把图像拆成低频近似与三个方向细节。LL 保留轮廓，LH/HL/HH
                  分别强调水平、垂直与对角变化；单层分解可由四个子带精确重建。
                </p>
              </>
            )}
          </LabPanel>
        </div>
      </div>
      <canvas ref={sourceRef} width={FFT_SIZE} height={FFT_SIZE} className="hidden" />
    </CaseFrame>
  );
}
