import type { CaseMeta } from "../api/types";
import { findChapter } from "../chapters/config";
import { learningLevels, levelMeta, type LearningLevel } from "../chapters/learningPath";

export type LearningFilter = "all" | "visited" | "unvisited";

export interface CaseCatalogEntry {
  meta: CaseMeta;
  chapterTitle: string;
  levels: LearningLevel[];
  difficulty: number;
  capabilities: string[];
  searchText: string;
}

function capabilitiesFor(meta: CaseMeta, levels: LearningLevel[]): string[] {
  const capabilities = new Set<string>();
  if (meta.implementation === "backend") capabilities.add("后端计算");
  else capabilities.add("浏览器交互");
  if (meta.implementation === "hybrid") capabilities.add("前后端协同");
  if (meta.params.some((param) => /image|upload|文件|图像/i.test(`${param.name} ${param.label}`))) {
    capabilities.add("图像输入");
  }
  if (meta.params.some((param) => /dataset|sample|数据集/i.test(`${param.name} ${param.label}`))) {
    capabilities.add("数据集实验");
  }
  const concepts = levels.flatMap((level) => level.concepts).join(" ");
  if (/三维|相机|三角|视差|点云|极线|单应|光流/.test(`${concepts} ${meta.name}`)) capabilities.add("几何与运动");
  if (/训练|推理|CNN|YOLO|GAN|ViT|CLIP|SAM|Diffusion/i.test(`${meta.id} ${meta.name} ${concepts}`)) {
    capabilities.add("模型与训练");
  }
  if (meta.params.length > 0) capabilities.add("参数实验");
  return Array.from(capabilities);
}

export function buildCaseCatalog(items: CaseMeta[]): CaseCatalogEntry[] {
  return items.map((meta) => {
    const levels = learningLevels.filter((level) => level.cases.some((item) => item.caseId === meta.id));
    const stars = levels.map((level) => levelMeta[level.id]?.stars ?? 3);
    const difficulty = stars.length > 0 ? Math.min(...stars) : 2;
    const chapter = findChapter(meta.chapter);
    const concepts = levels.flatMap((level) => [...level.concepts, level.title, level.summary]);
    return {
      meta,
      chapterTitle: chapter?.title ?? meta.chapter,
      levels,
      difficulty,
      capabilities: capabilitiesFor(meta, levels),
      searchText: [meta.id, meta.name, meta.description, meta.chapter, chapter?.title, ...concepts]
        .filter(Boolean)
        .join(" ")
        .toLocaleLowerCase("zh-CN"),
    };
  });
}

export function casePath(entry: CaseCatalogEntry): string {
  const reference = entry.levels
    .flatMap((level) => level.cases)
    .find((item) => item.caseId === entry.meta.id);
  return `/chapters/${reference?.chapterId ?? entry.meta.chapter}/case/${entry.meta.id}`;
}

export function filterCaseCatalog(
  entries: CaseCatalogEntry[],
  options: {
    query: string;
    chapter: string;
    capability: string;
    difficulty: string;
    learning: LearningFilter;
    visitedCases: string[];
  },
): CaseCatalogEntry[] {
  const terms = options.query.trim().toLocaleLowerCase("zh-CN").split(/\s+/).filter(Boolean);
  return entries.filter((entry) => {
    if (!terms.every((term) => entry.searchText.includes(term))) return false;
    if (options.chapter !== "all" && entry.meta.chapter !== options.chapter) return false;
    if (options.capability !== "all" && !entry.capabilities.includes(options.capability)) return false;
    if (options.difficulty !== "all" && entry.difficulty !== Number(options.difficulty)) return false;
    const visited = options.visitedCases.includes(entry.meta.id);
    if (options.learning === "visited" && !visited) return false;
    if (options.learning === "unvisited" && visited) return false;
    return true;
  });
}
