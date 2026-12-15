/**
 * 学习助手数据摘要：从案例输出中提取图表数据表、指标与图像清单，
 * 供在线模型做数据分析和离线规则生成本地统计报告。全部数值可复算，不含模型自述。
 */

import type { CaseOutput } from "../api/types";
import { chartTables } from "../reports/reportModel";

export interface DigestNumericStats {
  column: string;
  count: number;
  min?: number;
  max?: number;
  mean?: number;
}

export interface DigestChartTable {
  title: string;
  columns: string[];
  rows: (string | number | boolean | null)[][];
  /** 数值列的极值与均值统计（数值占比不足的列不生成）。 */
  stats: DigestNumericStats[];
}

export interface DataDigest {
  metrics: string[];
  chart_tables: DigestChartTable[];
  /** 指标与图表统计的可读陈述行，直接供报告引用。 */
  statements: string[];
  images: { title: string; caption?: string }[];
}

const MAX_ROWS = 40;
const MAX_TABLES = 6;
const NUMERIC_RATIO = 0.6;

function scalar(value: unknown): string | number | boolean | null {
  if (value === null || ["string", "number", "boolean"].includes(typeof value)) {
    return value as string | number | boolean | null;
  }
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function fixed(value: number): string {
  if (Math.abs(value) >= 1000) return value.toFixed(0);
  return value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

/** 对一列数值求极值与均值；非数值为主的列返回无 min/max 的空统计。 */
function columnStats(rows: (string | number | boolean | null)[][], index: number, name: string): DigestNumericStats {
  const values = rows
    .map((row) => row[index])
    .filter((entry): entry is number => typeof entry === "number" && Number.isFinite(entry));
  if (values.length === 0 || values.length < rows.length * NUMERIC_RATIO) {
    return { column: name, count: values.length };
  }
  const sum = values.reduce((total, entry) => total + entry, 0);
  return {
    column: name,
    count: values.length,
    min: Math.min(...values),
    max: Math.max(...values),
    mean: sum / values.length,
  };
}

function statLine(entry: DigestNumericStats): string | null {
  if (entry.min === undefined || entry.max === undefined || entry.mean === undefined) return null;
  return `数值列「${entry.column}」：min=${fixed(entry.min)}，max=${fixed(entry.max)}，mean=${fixed(entry.mean)}`;
}

export function buildDataDigest(output: CaseOutput): DataDigest {
  const metrics = Object.entries(output.metrics ?? {}).map(([name, value]) => `${name} = ${scalar(value)}`);
  const statements = [...metrics];

  const charts = (output.charts ?? []) as unknown as { title?: string; option?: unknown }[];
  const chart_tables: DigestChartTable[] = [];
  for (const chart of charts) {
    if (chart_tables.length >= MAX_TABLES) break;
    const option = chart.option && typeof chart.option === "object" ? (chart.option as Record<string, unknown>) : {};
    const table = chartTables(option)[0];
    if (!table || table.rows.length === 0) continue;
    const rows = table.rows.slice(0, MAX_ROWS) as (string | number | boolean | null)[][];
    const stats = table.columns
      .map((column, columnIndex) => columnStats(rows, columnIndex, column))
      .filter((entry) => entry.min !== undefined);
    const title = chart.title ?? table.title;
    chart_tables.push({ title, columns: table.columns, rows, stats });
    statements.push(`表「${title}」共 ${rows.length} 行 × ${table.columns.length} 列`);
    for (const entry of stats) {
      const line = statLine(entry);
      if (line) statements.push(line);
    }
  }

  const images = ((output.images ?? []) as unknown as { title?: string; caption?: string }[])
    .slice(0, 8)
    .map((item, index) => ({
      title: item.title ?? `图像 ${index + 1}`,
      caption: typeof item.caption === "string" ? item.caption : undefined,
    }));

  return { metrics, chart_tables, statements, images };
}
