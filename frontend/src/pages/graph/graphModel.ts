/**
 * 知识图谱的第一段：解析 → 图模型。
 * 纯函数只负责「有哪些节点、哪些边、是否需要降载」，不涉及任何绘制或 ECharts 类型。
 */

export type GraphNodeKind = "chapter" | "level" | "case" | "lab";

export interface GraphNode {
  id: string;
  name: string;
  kind: GraphNodeKind;
  category: number;
  symbolSize: number;
  chapterId?: string;
  levelId?: string;
  labId?: string;
  worldId?: string;
  visited?: boolean;
}

export interface GraphEdge {
  source: string;
  target: string;
  kind: "prerequisite" | "contains" | "member" | "lab";
  color: string;
  width: number;
}

export interface GraphModel {
  nodes: GraphNode[];
  edges: GraphEdge[];
  stats: {
    chapter: number;
    level: number;
    case: number;
    lab: number;
    total: number;
    foldedCases: number;
    degraded: boolean;
  };
}

export interface GraphSourceLevel {
  id: string;
  title: string;
  worldId: string;
  complete: boolean;
  prerequisites: string[];
  cases: { caseId: string; label?: string; chapterId: string }[];
}

export interface GraphSource {
  chapters: { id: string; title: string }[];
  levels: GraphSourceLevel[];
  labs: { id: string; title: string; chapterId: string; caseIds: string[] }[];
  visitedCases: string[];
}

export interface GraphBuildOptions {
  chapterFilter?: string;
  showCases?: boolean;
  /** 案例节点预算：超过后只保留前 N 个并标记降载。 */
  caseBudget?: number;
  /** 总节点阈值：超过后建议改用确定性布局并关闭动画。 */
  degradeThreshold?: number;
}

export const WORLD_COLOR: Record<string, string> = {
  foundations: "#2563eb",
  "deep-vision": "#7c3aed",
  "recognition-segmentation": "#0d9488",
  "recognition-frontier": "#d97706",
};

const CHAPTER_COLOR = "#2563eb";
const LEVEL_COLOR = "#16a34a";
const CASE_COLOR = "#f59e0b";
const LAB_COLOR = "#dc2626";

/** 四类节点配色：与图例、页面说明保持一致（章节蓝、关卡绿、案例黄、实验红）。 */
export const KIND_COLOR: Record<GraphNodeKind, string> = {
  chapter: CHAPTER_COLOR,
  level: LEVEL_COLOR,
  case: CASE_COLOR,
  lab: LAB_COLOR,
};

/** 图例顺序（章节、关卡、案例、实验）对应的颜色，供 ECharts categories 使用。 */
export const CATEGORY_COLOR = [CHAPTER_COLOR, LEVEL_COLOR, CASE_COLOR, LAB_COLOR];

export function buildGraphModel(source: GraphSource, options: GraphBuildOptions = {}): GraphModel {
  const chapterFilter = options.chapterFilter ?? "all";
  const showCases = options.showCases ?? true;
  const caseBudget = Math.max(0, options.caseBudget ?? 220);
  const degradeThreshold = options.degradeThreshold ?? 240;

  const chapters = source.chapters.filter((chapter) => chapterFilter === "all" || chapter.id === chapterFilter);
  const chapterIds = new Set(chapters.map((chapter) => chapter.id));
  const visited = new Set(source.visitedCases);

  const nodes: GraphNode[] = chapters.map((chapter) => ({
    id: `chapter:${chapter.id}`,
    name: chapter.title,
    kind: "chapter",
    category: 0,
    symbolSize: 42,
    chapterId: chapter.id,
  }));

  const levels = source.levels.filter(
    (level) => chapterFilter === "all" || level.cases.some((item) => chapterIds.has(item.chapterId)),
  );
  const levelIds = new Set(levels.map((level) => level.id));

  source.labs
    .filter((lab) => chapterFilter === "all" || lab.chapterId === chapterFilter)
    .forEach((lab) => {
      nodes.push({
        id: `lab:${lab.id}`,
        name: lab.title,
        kind: "lab",
        category: 3,
        symbolSize: 26,
        chapterId: lab.chapterId,
        labId: lab.id,
      });
    });

  levels.forEach((level) => {
    nodes.push({
      id: `level:${level.id}`,
      name: level.title,
      kind: "level",
      category: 1,
      symbolSize: level.complete ? 34 : 30,
      levelId: level.id,
      worldId: level.worldId,
    });
  });

  const caseCandidates: { id: string; label: string; chapterId: string; levelId: string; visited: boolean }[] = [];
  const seen = new Set<string>();
  levels.forEach((level) => {
    level.cases
      .filter((item) => chapterFilter === "all" || chapterIds.has(item.chapterId))
      .forEach((item) => {
        const id = `case:${item.caseId}`;
        if (seen.has(id)) return;
        seen.add(id);
        caseCandidates.push({
          id,
          label: item.label ?? item.caseId,
          chapterId: item.chapterId,
          levelId: level.id,
          visited: visited.has(item.caseId),
        });
      });
  });

  const foldedCases = showCases ? Math.max(0, caseCandidates.length - caseBudget) : caseCandidates.length;
  if (showCases) {
    caseCandidates.slice(0, caseBudget).forEach((item) => {
      nodes.push({
        id: item.id,
        name: item.label,
        kind: "case",
        category: 2,
        symbolSize: item.visited ? 16 : 12,
        chapterId: item.chapterId,
        levelId: item.levelId,
        visited: item.visited,
      });
    });
  }

  // 目标节点集合：只给仍然存在的节点建边，避免 ECharts 出现悬空链接
  const nodeIds = new Set(nodes.map((node) => node.id));
  const edges: GraphEdge[] = [];
  const edgeKeys = new Set<string>();
  const pushEdge = (edge: GraphEdge) => {
    const key = `${edge.kind}:${edge.source}->${edge.target}`;
    if (edgeKeys.has(key)) return;
    if (!nodeIds.has(edge.source) || !nodeIds.has(edge.target)) return;
    edgeKeys.add(key);
    edges.push(edge);
  };

  levels.forEach((level) => {
    const levelNodeId = `level:${level.id}`;
    const worldColor = WORLD_COLOR[level.worldId] ?? "#94a3b8";
    level.cases.forEach((item) => {
      pushEdge({
        source: levelNodeId,
        target: `case:${item.caseId}`,
        kind: "member",
        color: worldColor,
        width: 1,
      });
      pushEdge({
        source: `chapter:${item.chapterId}`,
        target: `case:${item.caseId}`,
        kind: "contains",
        color: "#cbd5e1",
        width: 0.6,
      });
    });
    level.prerequisites.forEach((prerequisite) => {
      pushEdge({
        source: `level:${prerequisite}`,
        target: levelNodeId,
        kind: "prerequisite",
        color: "#fb923c",
        width: 1.2,
      });
    });
    new Set(level.cases.map((item) => item.chapterId)).forEach((chapterId) => {
      pushEdge({
        source: `chapter:${chapterId}`,
        target: levelNodeId,
        kind: "contains",
        color: "#e2e8f0",
        width: 0.5,
      });
    });
  });

  source.labs.forEach((lab) => {
    const labNodeId = `lab:${lab.id}`;
    pushEdge({ source: `chapter:${lab.chapterId}`, target: labNodeId, kind: "lab", color: "#fdba74", width: 1.2 });
    lab.caseIds.forEach((caseId) => {
      pushEdge({ source: labNodeId, target: `case:${caseId}`, kind: "lab", color: "#fdba74", width: 0.9 });
    });
  });

  const visibleLevelCount = levels.filter((level) => levelIds.has(level.id)).length;
  const stats = {
    chapter: chapters.length,
    level: visibleLevelCount,
    case: nodes.filter((node) => node.kind === "case").length,
    lab: nodes.filter((node) => node.kind === "lab").length,
    total: nodes.length,
    foldedCases,
    degraded: nodes.length > degradeThreshold,
  };

  return { nodes, edges, stats };
}

export type GraphAction =
  | { kind: "navigate"; path: string }
  | { kind: "filter"; chapterId: string }
  | { kind: "select"; levelId: string }
  | null;

/** 命中/交互层：把节点映射为动作，与绘制解耦，便于键盘列表与点击共用同一套语义。 */
export function resolveGraphAction(node: GraphNode): GraphAction {
  if (node.kind === "case" && node.chapterId) {
    return { kind: "navigate", path: `/chapters/${node.chapterId}/case/${node.id.replace(/^case:/, "")}` };
  }
  if (node.kind === "lab" && node.labId) {
    return { kind: "navigate", path: `/labs/${node.labId}` };
  }
  if (node.kind === "level" && node.levelId) {
    return { kind: "select", levelId: node.levelId };
  }
  if (node.kind === "chapter" && node.chapterId) {
    return { kind: "filter", chapterId: node.chapterId };
  }
  return null;
}

export const CATEGORY_NAMES = ["章节", "关卡", "案例", "实验"] as const;

export function nodeColor(node: GraphNode): string {
  return KIND_COLOR[node.kind];
}
