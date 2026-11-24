/**
 * CNN 梯度 / 反向传播数值实验室：逐步回放前向、反向、参数更新，
 * 重点展示 dK 与 dX 的 scatter-add 累加。覆盖案例：conv_gradient_lab（新建）。
 */

import { useEffect, useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import Formula from "../../viz/Formula";
import CaseFrame from "../CaseFrame";
import { LabPanel, PlaybackBar, Segmented, StepStrip } from "./shared/labUi";
import { HEAT_DIVERGING, heatColor } from "./shared/vizPalette";
import {
  BIAS,
  buildSteps,
  matricesMaxAbs,
  type GradMatrices,
  type GradMode,
  type GradStep,
  type MatrixName,
} from "./conv/convGrad";

const MODE_LABELS: Record<GradMode, string> = {
  forward: "前向传播",
  backward: "反向传播",
  update: "参数更新",
};

function cellColor(value: number, maxAbs: number): string {
  const t = Math.max(0, Math.min(1, (value / maxAbs + 1) / 2));
  return heatColor(t, HEAT_DIVERGING);
}

function MatrixGrid({
  name,
  matrix,
  highlight,
  maxAbs,
  onPick,
  accent,
}: {
  name: string;
  matrix: number[][];
  highlight: string[];
  maxAbs: number;
  onPick?: (r: number, c: number) => void;
  accent: string;
}) {
  const rows = matrix.length;
  const cols = matrix[0]?.length ?? 0;
  return (
    <div className="flex flex-col items-center gap-1">
      <p className="text-[11px] font-bold" style={{ color: accent }}>
        {name}
      </p>
      <div
        className="grid gap-0.5 rounded-lg border border-slate-200 bg-slate-50 p-1 dark:border-slate-700 dark:bg-slate-800"
        style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
      >
        {matrix.map((row, r) =>
          row.map((value, c) => {
            const key = `${r},${c}`;
            const active = highlight.includes(key);
            return (
              <button
                key={key}
                type="button"
                onClick={() => onPick?.(r, c)}
                title={`${name}[${r},${c}] = ${value.toFixed(3)}`}
                className={`flex h-9 w-9 items-center justify-center rounded text-[10px] font-mono transition-all sm:h-10 sm:w-10 sm:text-[11px] ${
                  active ? "ring-2 ring-brand-500 ring-offset-1 animate-pulse" : "hover:scale-105"
                }`}
                style={{ backgroundColor: cellColor(value, maxAbs), color: Math.abs(value) > maxAbs * 0.55 ? "#fff" : "#0f172a" }}
              >
                {value.toFixed(2)}
              </button>
            );
          }),
        )}
      </div>
      <p className="text-[9px] text-slate-400">
        {rows}×{cols}
      </p>
    </div>
  );
}

function ScalarBox({
  label,
  value,
  highlight,
  maxAbs,
  accent,
}: {
  label: string;
  value: number;
  highlight?: boolean;
  maxAbs: number;
  accent: string;
}) {
  return (
    <div className="flex flex-col items-center gap-1">
      <p className="text-[11px] font-bold" style={{ color: accent }}>
        {label}
      </p>
      <div
        className={`flex h-14 w-24 items-center justify-center rounded-lg border font-mono text-sm ${
          highlight ? "border-brand-500 ring-2 ring-brand-400 animate-pulse" : "border-slate-200 dark:border-slate-700"
        }`}
        style={{ backgroundColor: cellColor(value, maxAbs), color: Math.abs(value) > maxAbs * 0.55 ? "#fff" : "#0f172a" }}
      >
        {value.toFixed(3)}
      </div>
    </div>
  );
}

export default function ConvGradientLab({ meta }: { meta: CaseMeta }) {
  const [mode, setMode] = useState<GradMode>("forward");
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1.5);
  const [probe, setProbe] = useState<{ name: string; value: string; note: string } | null>(null);

  const steps: GradStep[] = useMemo(() => buildSteps(mode), [mode]);
  const maxAbs = useMemo(() => {
    const last = steps[steps.length - 1];
    return last ? matricesMaxAbs(last.matrices) : 1;
  }, [steps]);

  const current = steps[Math.min(stepIndex, steps.length - 1)];
  const m: GradMatrices = current.matrices;

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setStepIndex((prev) => (prev + 1) % steps.length);
    }, Math.max(220, 850 / speed));
    return () => window.clearInterval(timer);
  }, [playing, speed, steps.length]);

  const changeMode = (next: GradMode) => {
    setMode(next);
    setStepIndex(0);
    setPlaying(false);
    setProbe(null);
  };

  const pickCell = (name: MatrixName, matrix: number[][], r: number, c: number) => {
    const value = matrix[r][c];
    setProbe({
      name: `${name}[${r},${c}]`,
      value: value.toFixed(4),
      note: describe(name, value),
    });
  };

  const matrixAccent: Record<MatrixName, string> = {
    X: "#3b82f6",
    K: "#f97316",
    Z: "#10b981",
    dZ: "#ef4444",
    dK: "#a855f7",
    dX: "#0ea5e9",
    Knew: "#7c3aed",
  };

  return (
    <CaseFrame meta={meta}>
      <div className="space-y-3">
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-700 dark:bg-slate-900">
          <Segmented<GradMode>
            value={mode}
            onChange={changeMode}
            options={[
              { value: "forward", label: "前向传播" },
              { value: "backward", label: "反向传播" },
              { value: "update", label: "参数更新" },
            ]}
          />
          <PlaybackBar
            playing={playing}
            onToggle={() => setPlaying((p) => !p)}
            step={stepIndex + 1}
            total={steps.length}
            speed={speed}
            onSpeed={setSpeed}
            onReset={() => {
              setStepIndex(0);
              setPlaying(false);
            }}
            stepLabel={MODE_LABELS[mode]}
          />
        </div>

        <div
          className="relative overflow-x-auto rounded-xl border border-slate-200 bg-gradient-to-br from-slate-50 to-white p-4 shadow-inner dark:border-slate-700 dark:from-slate-900 dark:to-slate-800"
          style={{ backgroundImage: "linear-gradient(180deg,#eef2ff 0%,#ffffff 60%,#f8fafc 100%)" }}
        >
          <div className="flex flex-wrap items-start justify-center gap-4">
            <MatrixGrid name="X 输入" matrix={m.X} highlight={current.highlight.X ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("X", m.X, r, c)} accent={matrixAccent.X} />
            <MatrixGrid name="K 卷积核" matrix={m.K} highlight={current.highlight.K ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("K", m.K, r, c)} accent={matrixAccent.K} />
            <ScalarBox label={`b = ${BIAS}`} value={m.bnew} maxAbs={maxAbs} accent="#94a3b8" />
            <MatrixGrid name="Z 输出" matrix={m.Z} highlight={current.highlight.Z ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("Z", m.Z, r, c)} accent={matrixAccent.Z} />
            <MatrixGrid name="dZ 上游梯度" matrix={m.dZ} highlight={current.highlight.dZ ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("dZ", m.dZ, r, c)} accent={matrixAccent.dZ} />
            <MatrixGrid name="dK 核梯度" matrix={m.dK} highlight={current.highlight.dK ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("dK", m.dK, r, c)} accent={matrixAccent.dK} />
            <MatrixGrid name="dX 输入梯度" matrix={m.dX} highlight={current.highlight.dX ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("dX", m.dX, r, c)} accent={matrixAccent.dX} />
            <ScalarBox label="db 偏置梯度" value={m.db} highlight={current.highlightDb} maxAbs={maxAbs} accent="#ec4899" />
            <MatrixGrid name="K_new 更新后" matrix={m.Knew} highlight={current.highlight.Knew ?? []} maxAbs={maxAbs} onPick={(r, c) => pickCell("Knew", m.Knew, r, c)} accent={matrixAccent.Knew} />
            <ScalarBox label="b_new 更新后" value={m.bnew} highlight={current.highlightB} maxAbs={maxAbs} accent="#0d9488" />
          </div>
          <p className="pointer-events-none mt-3 text-center text-[10px] text-slate-400">
            蓝色为负值、白色为 0、红色为正值；高亮格为当前步骤参与计算的元素。点击任意格查看数值。
          </p>
          {probe && (
            <div className="absolute right-3 top-3 z-10 w-52 rounded-xl border border-brand-200 bg-white/95 p-3 shadow-lg backdrop-blur dark:border-brand-800 dark:bg-slate-900/95">
              <div className="flex items-start justify-between">
                <p className="text-xs font-semibold text-slate-800 dark:text-slate-100">{probe.name}</p>
                <button type="button" onClick={() => setProbe(null)} className="text-xs text-slate-400 hover:text-rose-500">✕</button>
              </div>
              <p className="mt-1 font-mono text-lg text-brand-600 dark:text-brand-300">{probe.value}</p>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{probe.note}</p>
            </div>
          )}
        </div>

        <LabPanel title={`步骤 ${stepIndex + 1} / ${steps.length} · ${current.title}`}>
          <p className="text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{current.desc}</p>
          <Formula latex={current.latex} fallback={current.fallback} displayMode={false} className="mt-1.5 text-[12px]" />
        </LabPanel>

        <StepStrip steps={steps.map((s) => ({ title: s.title.length > 10 ? s.title.slice(0, 10) + "…" : s.title }))} active={stepIndex} onSelect={(i) => { setStepIndex(i); setPlaying(false); }} />

        <LabPanel title="观察要点" hint="与 cnn_learning 互补：那里是方向动画，这里是真实数值。">
          <ul className="list-disc space-y-1 pl-4 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
            <li>反向模式看 dX：被多个输出共享的输入格（如 X 中心）梯度累加多次，数值明显更大——这就是 scatter-add。</li>
            <li>dK 每一格 = 对应输入位置乘以上游梯度后累加；重叠感受野让 dK 也是累加结果。</li>
            <li>更新模式只改 K 和 b；dX 仅用于继续向前一层传播，不被当作参数更新。</li>
          </ul>
        </LabPanel>
      </div>
    </CaseFrame>
  );
}

function describe(name: string, value: number): string {
  switch (name) {
    case "X":
      return "输入特征图的一个像素值，前向时与卷积核相乘，反向时参与 dK 累加。";
    case "K":
      return "可学习的卷积权重；反向时由 dK 决定更新方向。";
    case "Z":
      return "卷积输出 = 感受野与 K 的乘加和 + 偏置。";
    case "dZ":
      return "上游传入的输出梯度，是反向传播的源头。";
    case "dK":
      return "卷积核的梯度，用于更新 K。";
    case "dX":
      return `输入的梯度（当前 ${value.toFixed(3)}），传回上一层；重叠区会累加。`;
    case "Knew":
      return "更新后的权重：K − η·dK。";
    default:
      return "";
  }
}
