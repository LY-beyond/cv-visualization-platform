/**
 * 各实时实验室共用的 UI 基元：面板、滑块、分段模式切换、播放控制、步骤条、探针卡。
 * 视觉风格与 cnn_learning 保持一致（浅色卡片 + brand 强调色）。
 */

import { useId, type KeyboardEvent, type ReactNode } from "react";

import Formula from "../../../viz/Formula";
import { rangeProgressPercent } from "../../../lib/rangeProgress";

export function LabPanel({
  title,
  right,
  hint,
  children,
  className = "",
}: {
  title?: string;
  right?: ReactNode;
  hint?: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={`rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-700 dark:bg-slate-900 ${className}`}>
      {(title || right) && (
        <div className="mb-2 flex items-center justify-between gap-2">
          {title && <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">{title}</p>}
          {right}
        </div>
      )}
      {hint && <p className="mb-2 text-[10px] leading-relaxed text-slate-400">{hint}</p>}
      {children}
    </div>
  );
}

export function SliderRow({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  suffix,
  hint,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  suffix?: string;
  hint?: string;
}) {
  const id = useId();
  const hintId = `${id}-hint`;
  const formatted = `${Number.isInteger(step) ? value : value.toFixed(2)}${suffix ?? ""}`;
  const percent = rangeProgressPercent(value, min, max);
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <label htmlFor={id} className="text-slate-500 dark:text-slate-400">{label}</label>
        <output htmlFor={id} className="font-mono text-slate-600 dark:text-slate-300">{formatted}</output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={formatted}
        aria-describedby={hint ? hintId : undefined}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ ["--range-progress" as string]: `${percent}%` }}
        className="w-full accent-brand-500"
      />
      {hint && <p id={hintId} className="text-[10px] leading-relaxed text-slate-400">{hint}</p>}
    </div>
  );
}

export interface SegOption<T extends string> {
  value: T;
  label: string;
}

export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label = "视图模式",
}: {
  options: SegOption<T>[];
  value: T;
  onChange: (value: T) => void;
  label?: string;
}) {
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const nextIndex = event.key === "Home"
      ? 0
      : event.key === "End"
        ? options.length - 1
        : (index + (event.key === "ArrowRight" ? 1 : -1) + options.length) % options.length;
    const buttons = event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>("button");
    buttons?.[nextIndex]?.focus();
    onChange(options[nextIndex].value);
  };
  return (
    <div role="group" aria-label={label} className="flex rounded-lg bg-slate-100 p-0.5 dark:bg-slate-800">
      {options.map((opt, index) => (
        <button
          key={opt.value}
          type="button"
          aria-pressed={value === opt.value}
          onClick={() => onChange(opt.value)}
          onKeyDown={(event) => onKeyDown(event, index)}
          className={`flex-1 rounded-md px-2.5 py-1 text-xs transition-colors ${
            value === opt.value
              ? "bg-white font-semibold text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300"
              : "text-slate-500 hover:text-slate-700 dark:text-slate-400 dark:hover:text-slate-200"
          }`}
        >
          {opt.label}
        </button>
      ))}
    </div>
  );
}

export function PlaybackBar({
  playing,
  onToggle,
  step,
  total,
  speed,
  onSpeed,
  onReset,
  stepLabel,
}: {
  playing: boolean;
  onToggle: () => void;
  step: number;
  total: number;
  speed: number;
  onSpeed: (speed: number) => void;
  onReset?: () => void;
  stepLabel?: string;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        type="button"
        onClick={onToggle}
        aria-label={playing ? "暂停步骤播放" : "开始步骤播放"}
        className="rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700"
      >
        {playing ? "暂停" : "播放"}
      </button>
      {onReset && (
        <button
          type="button"
          onClick={onReset}
          className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
        >
          重置
        </button>
      )}
      <span aria-live="polite" className="rounded-full bg-brand-50 px-2 py-0.5 text-[10px] font-semibold text-brand-700 dark:bg-brand-900/30 dark:text-brand-300">
        {stepLabel ?? "步骤"} {step}/{total}
      </span>
      <label className="ml-auto flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400">
        速度
        <input
          type="range"
          min={0.5}
          max={3}
          step={0.5}
          value={speed}
          onChange={(e) => onSpeed(Number(e.target.value))}
          style={{ ["--range-progress" as string]: `${rangeProgressPercent(speed, 0.5, 3)}%` }}
          className="w-16 accent-brand-500"
        />
        {speed}×
      </label>
    </div>
  );
}

export interface StripStep {
  title: string;
}

export function StepStrip({
  steps,
  active,
  onSelect,
}: {
  steps: StripStep[];
  active: number;
  onSelect: (index: number) => void;
}) {
  return (
    <div className="scrollbar-thin flex gap-1.5 overflow-x-auto pb-1">
      {steps.map((item, index) => (
        <button
          key={index}
          type="button"
          onClick={() => onSelect(index)}
          aria-current={index === active ? "step" : undefined}
          className={`shrink-0 rounded-full border px-2.5 py-1 text-[10px] transition-colors ${
            index === active
              ? "border-brand-400 bg-brand-50 font-semibold text-brand-700 dark:border-brand-600 dark:bg-brand-900/30 dark:text-brand-300"
              : "border-slate-200 text-slate-500 hover:border-brand-200 dark:border-slate-700 dark:text-slate-400"
          }`}
        >
          {index + 1}. {item.title}
        </button>
      ))}
    </div>
  );
}

export function ProbeCard({
  title,
  subtitle,
  children,
  formula,
  fallback,
  onClose,
}: {
  title: string;
  subtitle?: string;
  children?: ReactNode;
  formula?: string;
  fallback?: string;
  onClose?: () => void;
}) {
  return (
    <div className="absolute bottom-3 left-3 z-10 max-h-[72%] w-[min(280px,74%)] overflow-y-auto rounded-xl border border-brand-200 bg-white/95 p-3 shadow-lg backdrop-blur dark:border-brand-800 dark:bg-slate-900/95">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-semibold text-slate-800 dark:text-slate-100">{title}</p>
          {subtitle && <p className="text-[10px] text-slate-400">{subtitle}</p>}
        </div>
        {onClose && (
          <button type="button" onClick={onClose} aria-label={`关闭${title}探针`} className="text-xs text-slate-400 hover:text-rose-500">
            ✕
          </button>
        )}
      </div>
      {children && <div className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{children}</div>}
      {formula && (
        <Formula latex={formula} fallback={fallback ?? formula} displayMode={false} className="mt-1.5 text-[11px]" />
      )}
    </div>
  );
}

export function Stat({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="rounded-md bg-slate-50 py-1 text-center dark:bg-slate-800">
      <p className="text-[9px] text-slate-400">{label}</p>
      <p className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">{value}</p>
    </div>
  );
}
