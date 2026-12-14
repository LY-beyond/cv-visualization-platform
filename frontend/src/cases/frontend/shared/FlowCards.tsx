/**
 * 流程卡片条：参考站 SIFT 流水线的交互方式——卡片本身就是播放开关。
 * 点击某张卡片即把上方画布的动画相位归零并自动重播该步，卡片内嵌静态缩略预览。
 */

import { useEffect, useRef } from "react";

export interface FlowCardStep {
  title: string;
  hint?: string;
}

export function FlowCards({
  steps,
  active,
  onSelect,
  renderPreview,
  previewVersion = 0,
  label = "计算流程",
}: {
  steps: FlowCardStep[];
  active: number;
  onSelect: (index: number) => void;
  /** 给卡片缩略图绘制内容；version 变化时重绘 */
  renderPreview?: (index: number, canvas: HTMLCanvasElement) => void;
  previewVersion?: number;
  label?: string;
}) {
  return (
    <div role="group" aria-label={label} className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-6">
      {steps.map((item, index) => {
        const isActive = index === active;
        return (
          <button
            key={index}
            type="button"
            aria-current={isActive ? "step" : undefined}
            aria-label={`第 ${index + 1} 步：${item.title}，点击重播`}
            onClick={() => onSelect(index)}
            className={`group relative overflow-hidden rounded-xl border text-left transition-all ${
              isActive
                ? "border-brand-400 bg-brand-50/70 shadow-sm ring-2 ring-brand-200 dark:border-brand-600 dark:bg-brand-900/20 dark:ring-brand-800"
                : "border-slate-200 bg-white hover:-translate-y-0.5 hover:border-brand-300 hover:shadow-sm dark:border-slate-700 dark:bg-slate-900"
            }`}
          >
            <div className="flex items-center gap-1.5 px-2.5 pt-2">
              <span
                className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-md text-[9px] font-bold ${
                  isActive ? "bg-brand-600 text-white" : "bg-slate-100 text-slate-500 dark:bg-slate-800 dark:text-slate-400"
                }`}
              >
                {index + 1}
              </span>
              <span className="truncate text-[11px] font-semibold text-slate-700 dark:text-slate-200">{item.title}</span>
            </div>
            {item.hint && <p className="truncate px-2.5 pt-0.5 text-[9px] text-slate-400">{item.hint}</p>}
            {renderPreview && (
              <div className="mt-1.5 border-t border-slate-100 dark:border-slate-800">
                <FlowCardPreview index={index} render={renderPreview} version={previewVersion} />
              </div>
            )}
            {isActive && (
              <span className="absolute inset-x-0 bottom-0 h-0.5 bg-gradient-to-r from-brand-500 to-violet-500" aria-hidden="true" />
            )}
          </button>
        );
      })}
    </div>
  );
}

function FlowCardPreview({
  index,
  render,
  version,
}: {
  index: number;
  render: (index: number, canvas: HTMLCanvasElement) => void;
  version: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const renderRef = useRef(render);
  renderRef.current = render;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) renderRef.current(index, canvas);
  }, [index, version]);

  return (
    <canvas
      ref={canvasRef}
      width={220}
      height={130}
      aria-hidden="true"
      className="block w-full"
      style={{ aspectRatio: "220 / 130" }}
    />
  );
}
