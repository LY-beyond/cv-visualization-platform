import { useEffect, useState, type CSSProperties } from "react";
import type { EChartsOption } from "echarts";
import ReactECharts from "echarts-for-react";

import { useUiStore } from "../stores/uiStore";

/** 全站图表统一色板，与界面「蓝 → 紫 → 橙」的渐变主色保持一致。 */
export const CHART_PALETTE = [
  "#3385fb",
  "#8b5cf6",
  "#ff6b33",
  "#14b8a6",
  "#f59e0b",
  "#ec4899",
  "#0ea5e9",
  "#84cc16",
];

type AxisOption = Record<string, unknown>;

/** 为坐标轴补充统一的轴线、刻度与网格样式，保留图表自身已设置的属性。 */
function styleAxis(axis: AxisOption | AxisOption[] | undefined, isDark: boolean) {
  if (!axis) return axis;
  const base = {
    axisLine: { lineStyle: { color: isDark ? "#475569" : "#cbd5e1" } },
    axisTick: { show: false },
    axisLabel: { color: isDark ? "#94a3b8" : "#64748b", fontSize: 11 },
    splitLine: {
      lineStyle: {
        color: isDark ? "rgba(71, 85, 105, 0.35)" : "rgba(203, 213, 225, 0.65)",
        type: "dashed",
      },
    },
    nameTextStyle: { color: isDark ? "#94a3b8" : "#64748b", fontSize: 11 },
  };
  const apply = (item: AxisOption): AxisOption => {
    const axisLine = (item.axisLine as AxisOption | undefined) ?? {};
    const axisLabel = (item.axisLabel as AxisOption | undefined) ?? {};
    const splitLine = (item.splitLine as AxisOption | undefined) ?? {};
    const nameTextStyle = (item.nameTextStyle as AxisOption | undefined) ?? {};
    return {
      ...base,
      ...item,
      axisLine: {
        ...base.axisLine,
        ...axisLine,
        lineStyle: {
          ...base.axisLine.lineStyle,
          ...((axisLine.lineStyle as AxisOption | undefined) ?? {}),
        },
      },
      axisLabel: { ...base.axisLabel, ...axisLabel },
      splitLine: {
        ...base.splitLine,
        ...splitLine,
        lineStyle: {
          ...base.splitLine.lineStyle,
          ...((splitLine.lineStyle as AxisOption | undefined) ?? {}),
        },
      },
      nameTextStyle: { ...base.nameTextStyle, ...nameTextStyle },
    };
  };
  return Array.isArray(axis) ? axis.map(apply) : apply(axis);
}

/** 统一图表视觉：色板、字号、坐标轴与浮动提示框。 */
export function withChartTheme(option: EChartsOption, isDark: boolean, reducedMotion = false): EChartsOption {
  const tooltip = typeof option.tooltip === "object" && !Array.isArray(option.tooltip) ? option.tooltip : {};
  return {
    color: CHART_PALETTE,
    textStyle: {
      fontFamily: 'Inter, "PingFang SC", "Microsoft YaHei", system-ui, sans-serif',
      color: isDark ? "#cbd5e1" : "#475569",
    },
    ...option,
    animation: reducedMotion ? false : option.animation ?? true,
    animationDuration: reducedMotion ? 0 : option.animationDuration ?? 500,
    animationEasing: option.animationEasing ?? "cubicOut",
    tooltip: {
      backgroundColor: isDark ? "rgba(15, 23, 42, 0.94)" : "rgba(255, 255, 255, 0.97)",
      borderColor: isDark ? "rgba(71, 85, 105, 0.6)" : "rgba(203, 213, 225, 0.9)",
      borderWidth: 1,
      padding: [8, 12],
      textStyle: { color: isDark ? "#e2e8f0" : "#334155", fontSize: 12 },
      extraCssText:
        "border-radius: 10px; box-shadow: 0 8px 24px -6px rgba(15, 23, 42, 0.18); backdrop-filter: blur(6px);",
      ...tooltip,
    },
    xAxis: styleAxis(option.xAxis as AxisOption | AxisOption[], isDark),
    yAxis: styleAxis(option.yAxis as AxisOption | AxisOption[], isDark),
  };
}

interface ChartTextRow {
  series: string;
  label: string;
  value: string;
}

function primitiveText(value: unknown): string {
  if (Array.isArray(value)) return value.map(primitiveText).join(" / ");
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") {
    const item = value as Record<string, unknown>;
    if ("value" in item) return primitiveText(item.value);
    if ("name" in item) return primitiveText(item.name);
    return JSON.stringify(value);
  }
  return String(value);
}

/** 从常见 ECharts series 中提取可打印的数据表，图形不再是无障碍唯一信息源。 */
function chartTextRows(option: EChartsOption): ChartTextRow[] {
  const seriesList = (Array.isArray(option.series) ? option.series : option.series ? [option.series] : []) as Record<string, unknown>[];
  const axis = Array.isArray(option.xAxis) ? option.xAxis[0] : option.xAxis;
  const categories = axis && typeof axis === "object" && Array.isArray((axis as { data?: unknown[] }).data)
    ? ((axis as { data: unknown[] }).data)
    : [];
  const rows: ChartTextRow[] = [];
  seriesList.forEach((series, seriesIndex) => {
    if (!Array.isArray(series.data)) return;
    const seriesName = String(series.name ?? `系列 ${seriesIndex + 1}`);
    series.data.slice(0, 20).forEach((datum, index) => {
      const item = datum && typeof datum === "object" ? datum as Record<string, unknown> : null;
      const label = primitiveText(item?.name ?? categories[index] ?? index + 1);
      rows.push({ series: seriesName, label, value: primitiveText(datum) });
    });
  });
  return rows.slice(0, 60);
}

function chartTitle(option: EChartsOption): string {
  const title = Array.isArray(option.title) ? option.title[0] : option.title;
  return title && typeof title === "object" && "text" in title ? String(title.text) : "数据图表";
}

interface ThemedChartProps {
  option: EChartsOption;
  height?: number;
  style?: CSSProperties;
  onEvents?: Record<string, (params: unknown) => void>;
  description?: string;
}

/**
 * 图表统一外壳：注入共享色板与坐标轴样式，并跟随全局浅色/深色主题切换，
 * 同时强制背景透明以融入卡片，避免深色模式下出现深蓝底板。
 */
export default function ThemedChart({ option, height = 260, style, onEvents, description }: ThemedChartProps) {
  const theme = useUiStore((state) => state.theme);
  const [reducedMotion, setReducedMotion] = useState(() => window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const isDark = theme === "dark";
  const merged = withChartTheme({ backgroundColor: "transparent", ...option }, isDark, reducedMotion);
  const title = chartTitle(option);
  const rows = chartTextRows(option);

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return (
    <div>
      <div role="img" aria-label={description ?? `${title}。下方可展开文本数据表。`}>
        <ReactECharts
          option={merged}
          theme={isDark ? "dark" : undefined}
          style={{ height, ...style }}
          onEvents={onEvents}
          notMerge
        />
      </div>
      {rows.length > 0 && (
        <details className="mx-2 mb-2 rounded-lg border border-slate-200 text-xs dark:border-slate-700">
          <summary className="cursor-pointer px-3 py-2 font-medium text-slate-600 dark:text-slate-300">查看图表文本数据（{rows.length} 行）</summary>
          <div className="max-h-64 overflow-auto px-3 pb-3">
            <table className="w-full border-collapse text-left">
              <caption className="sr-only">{title}文本数据</caption>
              <thead><tr className="border-b border-slate-200 dark:border-slate-700"><th scope="col" className="py-1.5 pr-3">系列</th><th scope="col" className="py-1.5 pr-3">项目</th><th scope="col" className="py-1.5">数值</th></tr></thead>
              <tbody>{rows.map((row, index) => <tr key={`${row.series}-${row.label}-${index}`} className="border-b border-slate-100 last:border-0 dark:border-slate-800"><td className="py-1.5 pr-3">{row.series}</td><td className="py-1.5 pr-3">{row.label}</td><td className="max-w-64 break-all py-1.5 font-mono">{row.value}</td></tr>)}</tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  );
}
