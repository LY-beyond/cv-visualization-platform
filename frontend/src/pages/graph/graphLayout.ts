/**
 * 知识图谱的第二段：布局。
 * 只接收图模型并输出确定坐标，方便对固定输入断言稳定结果（与绘制完全解耦）。
 */

import type { GraphNode } from "./graphModel";

export interface LayoutPoint {
  x: number;
  y: number;
}

export interface LayoutSize {
  width: number;
  height: number;
}

const DEFAULT_SIZE: LayoutSize = { width: 1200, height: 760 };
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

function spread(count: number, width: number, margin: number): number[] {
  if (count <= 0) return [];
  if (count === 1) return [width / 2];
  const usable = width - margin * 2;
  return Array.from({ length: count }, (_, index) => margin + (usable * index) / (count - 1));
}

/** 确定性分层布局：章节在顶部、关卡在中上、案例围绕所属关卡、实验在底部。 */
export function layeredLayout(nodes: GraphNode[], size: LayoutSize = DEFAULT_SIZE): Record<string, LayoutPoint> {
  const positions: Record<string, LayoutPoint> = {};
  const chapters = nodes.filter((node) => node.kind === "chapter");
  const levels = nodes.filter((node) => node.kind === "level");
  const labs = nodes.filter((node) => node.kind === "lab");
  const cases = nodes.filter((node) => node.kind === "case");

  spread(chapters.length, size.width, 90).forEach((x, index) => {
    positions[chapters[index].id] = { x, y: 40 };
  });

  const levelXs = spread(levels.length, size.width, 120);
  const levelY = Math.round(size.height * 0.3);
  levels.forEach((node, index) => {
    positions[node.id] = { x: levelXs[index], y: levelY };
  });

  spread(labs.length, size.width, 140).forEach((x, index) => {
    positions[labs[index].id] = { x, y: size.height - 50 };
  });

  const groups = new Map<string, GraphNode[]>();
  cases.forEach((node) => {
    const key = node.levelId ?? "unassigned";
    const list = groups.get(key) ?? [];
    list.push(node);
    groups.set(key, list);
  });

  groups.forEach((group, levelId) => {
    const base = positions[`level:${levelId}`] ?? { x: size.width / 2, y: levelY + 120 };
    group.forEach((node, index) => {
      const angle = index * GOLDEN_ANGLE;
      const radius = 54 + 16 * Math.sqrt(index);
      positions[node.id] = {
        x: Math.round(base.x + Math.cos(angle) * radius),
        y: Math.round(base.y + 70 + Math.sin(angle) * radius * 0.62),
      };
    });
  });

  return positions;
}
