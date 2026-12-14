/**
 * 知识图谱的第三段：绘制配置。
 * 图模型与布局都已完成，这里只把节点/边翻译成 ECharts option。
 */

import type { EChartsOption } from "echarts";

import { CATEGORY_COLOR, CATEGORY_NAMES, nodeColor, type GraphModel, type GraphNode } from "./graphModel";
import { layeredLayout, type LayoutSize } from "./graphLayout";

export type GraphLayoutKind = "force" | "layered";

export interface GraphOptionOptions {
  layout: GraphLayoutKind;
  showCases: boolean;
  size?: LayoutSize;
}

const KIND_TEXT: Record<GraphNode["kind"], string> = {
  chapter: "章节",
  level: "关卡",
  case: "案例",
  lab: "上机实验",
};

const TOOLTIP_HINT: Record<GraphNode["kind"], string> = {
  chapter: "点击按该章节筛选图谱",
  level: "点击查看关卡信息与案例列表",
  case: "点击跳转到对应实验",
  lab: "点击打开实验档案",
};

export function buildGraphOption(model: GraphModel, options: GraphOptionOptions): EChartsOption {
  const positions = options.layout === "layered" ? layeredLayout(model.nodes, options.size) : null;
  const degraded = model.stats.degraded;

  const data = model.nodes.map((node) => ({
    id: node.id,
    name: node.name,
    category: node.category,
    symbolSize: node.symbolSize,
    itemStyle: {
      color: nodeColor(node),
      // 已浏览的案例用深绿描边标记，避免占用「案例黄」这一类别色
      ...(node.kind === "case" && node.visited ? { borderColor: "#15803d", borderWidth: 2 } : {}),
    },
    label: { show: node.kind !== "case" || options.showCases, fontSize: node.kind === "case" ? 9 : 11 },
    ...(positions ? positions[node.id] ?? { x: 0, y: 0 } : {}),
  }));

  return {
    animation: options.layout === "layered" ? false : !degraded,
    tooltip: {
      formatter: (params: unknown) => {
        const node = (params as { data?: { id?: string; name?: string; category?: number } }).data;
        if (!node) return "";
        const kind = CATEGORY_NAMES[node.category ?? 0] ?? "节点";
        const index = model.nodes.find((item) => item.id === node.id);
        const hint = index ? TOOLTIP_HINT[index.kind] : "";
        return `${kind}：${node.name ?? ""}<br/>${hint}`;
      },
    },
    legend: { top: 0, data: [...CATEGORY_NAMES] },
    series: [
      {
        type: "graph",
        layout: options.layout === "layered" ? "none" : "force",
        roam: true,
        draggable: true,
        top: 28,
        ...(options.layout === "layered"
          ? {}
          : { force: { repulsion: 220, edgeLength: [50, 120], gravity: 0.08 } }),
        label: { show: true, position: "right" },
        edgeSymbol: ["none", "arrow"],
        edgeSymbolSize: degraded ? 0 : 5,
        categories: CATEGORY_NAMES.map((name, index) => ({
          name,
          itemStyle: { color: CATEGORY_COLOR[index] },
        })),
        data,
        links: model.edges.map((edge) => ({
          source: edge.source,
          target: edge.target,
          lineStyle: { color: edge.color, width: edge.width },
        })),
        lineStyle: { opacity: degraded ? 0.35 : 0.6, curveness: 0.08 },
        emphasis: { focus: "adjacency", lineStyle: { width: 2 } },
      },
    ],
  };
}

export function graphKindText(kind: GraphNode["kind"]): string {
  return KIND_TEXT[kind];
}
