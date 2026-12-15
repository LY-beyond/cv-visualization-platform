import { useEffect, useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow, Stat } from "./shared/labUi";
import {
  IMAGE_SIZE,
  degrade,
  gaussianFilter,
  medianFilter,
  psnr,
  restoreLearnable,
  ssim,
  syntheticImage,
  type GrayImage,
} from "./restore/restoration";

type View = "degraded" | "median" | "gaussian" | "learnable";

const VIEWS: { value: View; label: string; title: string; hint: string }[] = [
  {
    value: "degraded",
    label: "退化图",
    title: "退化观测",
    hint: "模糊 + 高斯噪声的观测结果，作为所有滤波器的输入。",
  },
  {
    value: "median",
    label: "中值滤波",
    title: "中值滤波 3×3",
    hint: "取窗口内 9 个像素的中位数，对长尾/孤立噪点不敏感，但会抹掉细条纹。",
  },
  {
    value: "gaussian",
    label: "高斯滤波",
    title: "高斯滤波 5×5",
    hint: "可分离高斯核加权平均，压噪平滑但边缘随之模糊。",
  },
  {
    value: "learnable",
    label: "学习型复原",
    title: "学习型复原（演示算子）",
    hint: "固定算子组合：细尺度平滑压噪 + 按梯度加权的边缘引导锐化，不是训练好的网络。",
  },
];

/** 灰度图 → SVG（灰度图先画到离屏 canvas 再转 data URL，避免上万个小矩形拖慢渲染）。 */
function GraySvg({ image, label }: { image: GrayImage; label: string }) {
  const [href, setHref] = useState("");

  useEffect(() => {
    const height = image.length;
    const width = image[0]?.length ?? 0;
    if (!width || !height) return;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const data = ctx.createImageData(width, height);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const value = Math.max(0, Math.min(255, Math.round(image[y][x])));
        const offset = (y * width + x) * 4;
        data.data[offset] = value;
        data.data[offset + 1] = value;
        data.data[offset + 2] = value;
        data.data[offset + 3] = 255;
      }
    }
    ctx.putImageData(data, 0, 0);
    setHref(canvas.toDataURL("image/png"));
  }, [image]);

  return (
    <svg
      viewBox={`0 0 ${IMAGE_SIZE} ${IMAGE_SIZE}`}
      className="block aspect-square w-full rounded-lg bg-slate-950"
      role="img"
      aria-label={label}
    >
      {href && <image href={href} width={IMAGE_SIZE} height={IMAGE_SIZE} />}
    </svg>
  );
}

function formatDb(value: number): string {
  return Number.isFinite(value) ? `${value.toFixed(2)} dB` : "∞";
}

export function RestorationLab({ meta }: { meta: CaseMeta }) {
  const [noiseSigma, setNoiseSigma] = useState(18);
  const [blurMode, setBlurMode] = useState<"off" | "on">("off");
  const [view, setView] = useState<View>("median");

  const original = useMemo(() => syntheticImage(), []);
  const pair = useMemo(
    () => degrade(original, { noiseSigma, blur: blurMode === "on" }),
    [original, noiseSigma, blurMode],
  );

  const result = useMemo(() => {
    if (view === "degraded") return pair.degraded;
    if (view === "median") return medianFilter(pair.degraded, 3);
    if (view === "gaussian") return gaussianFilter(pair.degraded, 5);
    return restoreLearnable(pair.degraded);
  }, [pair, view]);

  const current = useMemo(
    () => ({ psnr: psnr(original, result), ssim: ssim(original, result, { window: 8 }) }),
    [original, result],
  );
  const baseline = useMemo(
    () => ({ psnr: psnr(original, pair.degraded), ssim: ssim(original, pair.degraded, { window: 8 }) }),
    [original, pair],
  );

  const active = VIEWS.find((item) => item.value === view) ?? VIEWS[0];

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：图像退化模型 → 空间域滤波 → 学习型复原。下图 96×96 灰度图、噪声、模糊、三种复原结果以及 PSNR / SSIM
        全部在本页真实计算（固定种子，可复现）；「学习型复原」是一组固定的平滑 + 边缘引导锐化算子，
        用来对比「手工算子 vs 可学习网络」的结构差异，不代表任何已训练模型的精度。
      </p>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel title="输入 · 退化观测" hint="条纹、圆、方块与缓慢渐变，方便观察不同滤波对细结构与边缘的影响。">
          <GraySvg image={pair.degraded} label="退化图预览" />
          <div className="mt-2 grid grid-cols-2 gap-2">
            <Stat label="噪声 σ" value={`${noiseSigma} 灰度级`} />
            <Stat label="模糊" value={blurMode === "on" ? "3×3 均值" : "无"} />
          </div>
        </LabPanel>

        <LabPanel title={`结果 · ${active.title}`} hint={active.hint}>
          <GraySvg image={result} label="复原结果预览" />
          <div className="mt-2 grid grid-cols-2 gap-2">
            <Stat label="PSNR" value={formatDb(current.psnr)} />
            <Stat label="SSIM" value={current.ssim.toFixed(4)} />
          </div>
        </LabPanel>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel title="视图与退化参数">
          <div className="space-y-3">
            <Segmented options={VIEWS} value={view} onChange={setView} label="复原方法" />
            <SliderRow
              label="噪声 σ"
              value={noiseSigma}
              min={0}
              max={40}
              step={1}
              onChange={setNoiseSigma}
              suffix=" 灰度级"
              hint="σ 越大，退化图 PSNR 越低；所有滤波器的提升幅度也随之变化。"
            />
            <div className="space-y-1">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">模糊</p>
              <Segmented
                options={[
                  { value: "off", label: "无模糊" },
                  { value: "on", label: "3×3 均值模糊" },
                ]}
                value={blurMode}
                onChange={setBlurMode}
                label="是否模糊"
              />
            </div>
          </div>
        </LabPanel>

        <LabPanel title="指标对比" hint="PSNR / SSIM 都以未退化的合成原图为参考；SSIM 采用不重叠 8×8 窗口的块版本。">
          <div className="grid grid-cols-2 gap-2">
            <Stat label="当前视图 PSNR" value={formatDb(current.psnr)} />
            <Stat label="当前视图 SSIM" value={current.ssim.toFixed(4)} />
            <Stat label="退化图 PSNR" value={formatDb(baseline.psnr)} />
            <Stat label="退化图 SSIM" value={baseline.ssim.toFixed(4)} />
          </div>
          <p className="mt-2 text-[11px] leading-relaxed text-slate-400">
            {Number.isFinite(baseline.psnr) ? (
              <>
                当前视图相对退化图的增益：PSNR {current.psnr - baseline.psnr >= 0 ? "+" : ""}
                {Number.isFinite(current.psnr) ? (current.psnr - baseline.psnr).toFixed(2) : "∞"} dB，SSIM{" "}
                {current.ssim - baseline.ssim >= 0 ? "+" : ""}
                {(current.ssim - baseline.ssim).toFixed(4)}。
              </>
            ) : (
              <>σ=0 且不加模糊时退化图与原图完全相同（PSNR ∞），此时任何滤波都只会带来损失。</>
            )}
            {view === "degraded" && " 当前选择的就是退化图本身。"}
          </p>
        </LabPanel>
      </div>

      <div className="grid gap-3 lg:grid-cols-3">
        <LabPanel title="SwinIR · 窗口自注意力">
          <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            把图像切成不重叠窗口，在每个窗口内部做多头自注意力，再用移位窗口在相邻窗口之间交换信息，
            从而在不引入全局注意力的前提下扩大感受野。同一套骨干可服务去噪、超分、压缩伪影去除等多个复原任务，
            只需替换退化建模与训练数据的组合。
          </p>
          <p className="mt-2 rounded-md bg-slate-50 px-2 py-1.5 text-[10px] leading-relaxed text-slate-400 dark:bg-slate-800/60">
            复杂度：窗口边长 M、共 N 个窗口（像素数为 N·M²），单个窗口内注意力是 O(M⁴)，总计 O(N·M⁴)，
            即随像素数线性增长；整图全局注意力则是 O((N·M²)²)，代价随分辨率平方增长。
          </p>
        </LabPanel>

        <LabPanel title="HAT · 混合注意力 + 重叠交叉注意力">
          <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            在窗口注意力的基础上并行加入通道注意力分支，形成「空间 + 通道」混合注意力块，用来放大高频细节的响应；
            再用重叠交叉注意力在窗口之间复用键值，使跨窗口的长程信息不需要靠移位窗口反复传递。
          </p>
          <p className="mt-2 rounded-md bg-slate-50 px-2 py-1.5 text-[10px] leading-relaxed text-slate-400 dark:bg-slate-800/60">
            复杂度：主体仍是窗口内注意力，与 Swin 同阶；重叠窗口会按重叠倍数带来常数级的额外开销，
            换来更密的跨窗口信息流。
          </p>
        </LabPanel>

        <LabPanel title="MambaIRv2 · 注意力态空间方程">
          <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            用选择性状态空间模型（SSM）替代注意力：把注意力式的全局交互写进状态转移方程，
            让每个 token 通过一次顺序扫描累积全局上下文，再配合非因果的扫描顺序补足双向信息，
            因此不需要窗口划分也能建模长程依赖。
          </p>
          <p className="mt-2 rounded-md bg-slate-50 px-2 py-1.5 text-[10px] leading-relaxed text-slate-400 dark:bg-slate-800/60">
            复杂度：对长度为 N 的 token 序列只需线性次状态更新，即 O(N)，显存与计算都随分辨率线性增长，
            这是它相对自注意力（O(N²)）的核心优势。
          </p>
        </LabPanel>
      </div>
    </CaseFrame>
  );
}

export default RestorationLab;
