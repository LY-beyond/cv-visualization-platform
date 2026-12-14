/**
 * 卷积滑窗动画（conv_slide）：参考站 convolution 演示的分阶段动效。
 * 窗口在输入特征图上平滑滑动，感受野与卷积核逐项相乘，累加后以弹入动画写入输出格。
 * 支持播放/暂停、按窗口前后跳转、重置与 0.5×/1×/2× 调速，并尊重 prefers-reduced-motion。
 */

import { useEffect, useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import ParamPanel from "../../components/ParamPanel";
import CaseFrame from "../CaseFrame";
import { numberValue, stringValue, useCaseValues } from "../params";
import {
  CONV_FEATURE,
  INPUT_SIZE,
  KERNEL_SIZE,
  STEPS_PER_WINDOW,
  convMap,
  cumulativeSums,
  extractPatch,
  frameState,
  kernelOf,
  outputSize,
  productsOf,
  stepDuration,
  windowPositions,
  windowSum,
} from "./conv/convAnim";
import { Segmented } from "./shared/labUi";
import { HEAT_DIVERGING, heatColor } from "./shared/vizPalette";

function formatValue(value: number): string {
  if (!Number.isFinite(value)) return "0";
  return Number.isInteger(value) ? String(value) : value.toFixed(2);
}

/** 与 StepPlayer 一致的降级判定：减少动效时不自动播放。 */
function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(query.matches);
    const listener = (event: MediaQueryListEvent) => setReduced(event.matches);
    query.addEventListener("change", listener);
    return () => query.removeEventListener("change", listener);
  }, []);
  return reduced;
}

function cellTint(value: number, maxAbs: number) {
  const t = Math.max(0, Math.min(1, (value / maxAbs + 1) / 2));
  return {
    backgroundColor: heatColor(t, HEAT_DIVERGING),
    color: Math.abs(value) / maxAbs > 0.55 ? "#ffffff" : "#0f172a",
  };
}

export default function ConvSlideCase({ meta }: { meta: CaseMeta }) {
  const { values, setValue } = useCaseValues(meta.params);
  const reduced = usePrefersReducedMotion();

  const kernel = kernelOf(stringValue(values, "kernel", "sobel_x"));
  const stride = Math.max(1, Math.min(4, Math.round(numberValue(values, "stride", 1))));
  const out = Math.max(1, outputSize(INPUT_SIZE, KERNEL_SIZE, stride));
  const positions = useMemo(() => windowPositions(INPUT_SIZE, KERNEL_SIZE, stride), [stride]);
  const total = Math.max(1, positions.length * STEPS_PER_WINDOW);

  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);

  const state = frameState(frame, positions.length);
  const current = positions[state.windowIndex] ?? { row: 0, col: 0, top: 0, left: 0, index: 0 };

  const patch = useMemo(() => extractPatch(CONV_FEATURE, current.top, current.left, KERNEL_SIZE), [current.top, current.left]);
  const products = useMemo(() => productsOf(patch, kernel.matrix), [patch, kernel]);
  const cumulative = useMemo(() => cumulativeSums(products), [products]);
  const revealedSum = state.productCount > 0 ? cumulative[state.productCount - 1] : 0;

  const fullOutput = useMemo(() => convMap(CONV_FEATURE, kernel.matrix, stride), [kernel, stride]);
  const maxAbs = useMemo(
    () => Math.max(1, ...fullOutput.flat().map((value) => Math.abs(value))),
    [fullOutput],
  );

  const completed = state.windowIndex + (state.writing ? 1 : 0);
  const productRow = state.productCount > 0 ? Math.floor((state.productCount - 1) / KERNEL_SIZE) : -1;
  const productCol = state.productCount > 0 ? (state.productCount - 1) % KERNEL_SIZE : -1;

  // 参数变化时回到第一个窗口，避免帧号越界看到错位窗口。
  useEffect(() => {
    setFrame(0);
  }, [kernel.key, stride]);

  useEffect(() => {
    if (reduced) setPlaying(false);
  }, [reduced]);

  // 逐帧推进：不同阶段停留时长不同，播到最后一帧自动停下。
  useEffect(() => {
    if (!playing) return;
    if (frame >= total - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => {
      setFrame((previous) => Math.min(previous + 1, total - 1));
    }, stepDuration(state.step, speed));
    return () => window.clearTimeout(timer);
  }, [playing, frame, total, speed, state.step]);

  const jumpWindow = (delta: number) => {
    setPlaying(false);
    const next = Math.max(0, Math.min(state.windowIndex + delta, positions.length - 1));
    setFrame(next * STEPS_PER_WINDOW);
  };

  const reset = () => {
    setPlaying(false);
    setFrame(0);
  };

  const stageText =
    state.step === 0
      ? `窗口就位：读取输入 (${current.top},${current.left}) 起 3×3 感受野，将写入输出 (${current.row},${current.col})`
      : state.writing
        ? `9 项累加完成：Σ = ${formatValue(windowSum(products))}，写入输出格 (${current.row},${current.col})`
        : `第 ${state.step} 项相乘：${CONV_FEATURE[current.top + productRow][current.left + productCol]} × ${
            Number.isInteger(kernel.matrix[productRow][productCol])
              ? kernel.matrix[productRow][productCol]
              : kernel.matrix[productRow][productCol].toFixed(2)
          } = ${formatValue(products[productRow][productCol])}`;

  return (
    <CaseFrame meta={meta}>
      <ParamPanel specs={meta.params} values={values} onChange={setValue} />

      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900">
        <button
          type="button"
          onClick={() => setPlaying((previous) => !previous)}
          className="rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700"
        >
          {playing ? "暂停" : "播放"}
        </button>
        <button
          type="button"
          onClick={() => jumpWindow(-1)}
          disabled={state.windowIndex <= 0}
          className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
        >
          上一窗口
        </button>
        <button
          type="button"
          onClick={() => jumpWindow(1)}
          disabled={state.windowIndex >= positions.length - 1}
          className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 disabled:cursor-not-allowed disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
        >
          下一窗口
        </button>
        <button
          type="button"
          onClick={reset}
          className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
        >
          重置
        </button>
        <span className="rounded-full bg-brand-50 px-2 py-0.5 text-[10px] font-semibold text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
          窗口 {state.windowIndex + 1}/{positions.length} · 阶段 {state.step + 1}/{STEPS_PER_WINDOW}
        </span>
        <div className="ml-auto flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
          <span>速度</span>
          <Segmented
            label="动画速度"
            value={String(speed)}
            onChange={(next) => setSpeed(Number(next))}
            options={[
              { value: "0.5", label: "0.5×" },
              { value: "1", label: "1×" },
              { value: "2", label: "2×" },
            ]}
          />
        </div>
      </div>

      <div className="grid gap-3 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)_minmax(0,0.85fr)]">
        <section className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">
            输入特征图 {INPUT_SIZE}×{INPUT_SIZE}
          </p>
          <p className="mb-2 mt-1 text-[10px] leading-relaxed text-slate-400">
            琥珀色窗口每次滑动 {stride} 格，窗口内 3×3 像素与卷积核逐项相乘。
          </p>
          <div className="relative mx-auto w-full max-w-[272px]">
            <div className="grid aspect-square grid-cols-7 grid-rows-7 overflow-hidden rounded-lg border border-slate-300 bg-slate-50 dark:border-slate-600 dark:bg-slate-800">
              {CONV_FEATURE.map((line, row) =>
                line.map((value, col) => (
                  <div
                    key={`${row}-${col}`}
                    className="flex items-center justify-center border-b border-r border-slate-200/80 font-mono text-[10px] text-slate-600 dark:border-slate-700 dark:text-slate-300 sm:text-[11px]"
                  >
                    {value}
                  </div>
                )),
              )}
            </div>

            {/* 滑动窗口覆盖层：百分比位移基于自身尺寸，步长恰好一个格子 */}
            <div
              className="pointer-events-none absolute left-0 top-0 z-10 rounded-md bg-amber-300/20 ring-2 ring-amber-400 transition-transform duration-300 ease-out"
              style={{
                width: `${(KERNEL_SIZE / INPUT_SIZE) * 100}%`,
                height: `${(KERNEL_SIZE / INPUT_SIZE) * 100}%`,
                transform: `translate(${(current.left / KERNEL_SIZE) * 100}%, ${(current.top / KERNEL_SIZE) * 100}%)`,
              }}
            />
            {/* 当前正在相乘的像素 */}
            {state.productCount > 0 && (
              <div
                className="pointer-events-none absolute left-0 top-0 z-20 rounded-sm bg-amber-400/30 ring-2 ring-amber-500 transition-transform duration-300 ease-out"
                style={{
                  width: `${100 / INPUT_SIZE}%`,
                  height: `${100 / INPUT_SIZE}%`,
                  transform: `translate(${(current.left + productCol) * 100}%, ${(current.top + productRow) * 100}%)`,
                }}
              />
            )}
          </div>
          <p className="mt-2 text-center text-[10px] text-slate-400">
            当前窗口左上角 ({current.top},{current.left}) · 输出位置 ({current.row},{current.col})
          </p>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">核 × 感受野 → 逐项乘积</p>
          <p className="mb-2 mt-1 text-[10px] leading-relaxed text-slate-400">
            {kernel.label} · 每乘一项就累加一项，9 项乘完得到输出值。
          </p>

          <div className="flex items-start justify-center gap-1.5">
            <MatrixGroup label="感受野 x" matrix={patch} />
            <span className="mt-8 text-xs text-slate-400">×</span>
            <MatrixGroup label="卷积核 w" matrix={kernel.matrix} activeIndex={state.productCount - 1} />
            <span className="mt-8 text-xs text-slate-400">=</span>
            <MatrixGroup
              label="乘积"
              matrix={products}
              visibleCount={state.productCount}
            />
          </div>

          <div className="mt-3 rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800">
            <div className="flex items-center justify-between">
              <span className="text-[10px] text-slate-400">累加和 Σ（{state.productCount}/9 项）</span>
              <span
                className={`font-mono text-xs font-semibold ${
                  state.writing ? "text-brand-700 dark:text-brand-300" : "text-brand-600 dark:text-brand-300"
                }`}
              >
                {formatValue(revealedSum)}
              </span>
            </div>
            <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700">
              <div
                className={`h-full rounded-full bg-gradient-to-r from-brand-500 to-violet-500 transition-all duration-200`}
                style={{ width: `${(state.productCount / 9) * 100}%` }}
              />
            </div>
          </div>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">
            输出特征图 {out}×{out}
          </p>
          <p className="mb-2 mt-1 text-[10px] leading-relaxed text-slate-400">
            输出尺寸 = ⌊(7 − 3) / {stride}⌋ + 1 = {out}
          </p>
          <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${out}, minmax(0, 1fr))` }}>
            {fullOutput.map((line, row) =>
              line.map((value, col) => {
                const index = row * out + col;
                const done = index < completed;
                const active = index === state.windowIndex && state.writing;
                return (
                  <div
                    key={`${row}-${col}`}
                    className={[
                      "flex aspect-square items-center justify-center rounded font-mono text-[10px] transition-all duration-300",
                      done ? "scale-100 opacity-100" : "scale-90 opacity-40",
                      active ? "ring-2 ring-brand-500 shadow-md" : "",
                    ].join(" ")}
                    style={
                      done
                        ? cellTint(value, maxAbs)
                        : { backgroundColor: "rgba(148,163,184,0.16)", color: "#94a3b8" }
                    }
                  >
                    {done ? formatValue(value) : "·"}
                  </div>
                );
              }),
            )}
          </div>
          <p className="mt-2 text-[10px] leading-relaxed text-slate-400">
            蓝负 / 白零 / 红正，颜色强度按当前卷积核的最大绝对值归一化。
          </p>
        </section>
      </div>

      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-gradient-to-r from-brand-50/70 to-white px-3 py-2 dark:border-slate-700 dark:from-brand-900/20 dark:to-slate-900/20">
        <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-semibold text-brand-700 shadow-sm dark:bg-slate-800 dark:text-brand-300">
          阶段 {state.step + 1}/{STEPS_PER_WINDOW}
        </span>
        <span className="text-[11px] text-slate-500 dark:text-slate-400">
          {stageText}
        </span>
      </div>

      <div className="h-1 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
        <div
          className="h-full rounded-full bg-gradient-to-r from-brand-500 via-violet-500 to-accent-400 transition-all duration-200"
          style={{ width: `${((frame + 1) / total) * 100}%` }}
        />
      </div>
    </CaseFrame>
  );
}

/** 3×3 小矩阵：支持高亮当前项与“逐项出现”的乘积展示。 */
function MatrixGroup({
  label,
  matrix,
  activeIndex,
  visibleCount,
}: {
  label: string;
  matrix: number[][];
  activeIndex?: number;
  visibleCount?: number;
}) {
  return (
    <div className="min-w-0 flex-1">
      <p className="mb-1 truncate text-center text-[10px] text-slate-400">{label}</p>
      <div className="grid grid-cols-3 gap-0.5">
        {matrix.map((line, row) =>
          line.map((value, col) => {
            const index = row * 3 + col;
            const active = activeIndex === index;
            const shown = visibleCount === undefined || index < visibleCount;
            const latest = visibleCount !== undefined && index === visibleCount - 1;
            return (
              <div
                key={`${row}-${col}`}
                className={[
                  "flex aspect-square items-center justify-center rounded font-mono text-[10px] transition-all duration-200",
                  active
                    ? "bg-amber-400 text-slate-900 ring-1 ring-amber-500"
                    : latest
                      ? "bg-amber-100 text-slate-900 ring-1 ring-amber-400 dark:bg-amber-900/40 dark:text-amber-100"
                      : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300",
                  shown ? "opacity-100" : "opacity-40",
                ].join(" ")}
              >
                {shown ? formatValue(value) : "·"}
              </div>
            );
          }),
        )}
      </div>
    </div>
  );
}
