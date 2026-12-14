// @vitest-environment node

import { describe, expect, it } from "vitest";

import { layeredLayout } from "./graphLayout";
import {
  CATEGORY_COLOR,
  KIND_COLOR,
  buildGraphModel,
  nodeColor,
  resolveGraphAction,
  type GraphSource,
} from "./graphModel";

const SOURCE: GraphSource = {
  chapters: [
    { id: "ch1", title: "概述" },
    { id: "ch2", title: "基础" },
  ],
  levels: [
    {
      id: "base-1",
      title: "图像表示",
      worldId: "foundations",
      complete: true,
      prerequisites: [],
      cases: [
        { caseId: "channel_viewer", chapterId: "ch1" },
        { caseId: "conv_slide", chapterId: "ch2", label: "卷积" },
      ],
    },
    {
      id: "base-2",
      title: "传统特征",
      worldId: "foundations",
      complete: false,
      prerequisites: ["base-1"],
      cases: [{ caseId: "sift_demo", chapterId: "ch2" }],
    },
  ],
  labs: [{ id: "lab1", title: "上机一", chapterId: "ch1", caseIds: ["channel_viewer"] }],
  visitedCases: ["conv_slide"],
};

describe("buildGraphModel", () => {
  it("按四类节点建图并统计", () => {
    const model = buildGraphModel(SOURCE);
    expect(model.nodes.filter((node) => node.kind === "chapter")).toHaveLength(2);
    expect(model.nodes.filter((node) => node.kind === "level")).toHaveLength(2);
    expect(model.nodes.filter((node) => node.kind === "case")).toHaveLength(3);
    expect(model.nodes.filter((node) => node.kind === "lab")).toHaveLength(1);
    expect(model.stats).toMatchObject({ chapter: 2, level: 2, case: 3, lab: 1, foldedCases: 0, degraded: false });
  });

  it("边只连接存在的节点且去重", () => {
    const model = buildGraphModel(SOURCE);
    const ids = new Set(model.nodes.map((node) => node.id));
    model.edges.forEach((edge) => {
      expect(ids.has(edge.source)).toBe(true);
      expect(ids.has(edge.target)).toBe(true);
    });
    const keys = model.edges.map((edge) => `${edge.kind}:${edge.source}->${edge.target}`);
    expect(new Set(keys).size).toBe(keys.length);
    expect(model.edges.some((edge) => edge.kind === "prerequisite")).toBe(true);
    expect(model.edges.some((edge) => edge.kind === "lab")).toBe(true);
  });

  it("章节筛选只保留该章节的案例", () => {
    const model = buildGraphModel(SOURCE, { chapterFilter: "ch1" });
    expect(model.nodes.filter((node) => node.kind === "case").map((node) => node.id)).toEqual(["case:channel_viewer"]);
    expect(model.nodes.filter((node) => node.kind === "chapter")).toHaveLength(1);
  });

  it("关闭案例节点时全部折叠但仍保留章节与关卡", () => {
    const model = buildGraphModel(SOURCE, { showCases: false });
    expect(model.nodes.some((node) => node.kind === "case")).toBe(false);
    expect(model.stats.foldedCases).toBe(3);
    expect(model.nodes.filter((node) => node.kind === "level")).toHaveLength(2);
  });

  it("案例超出预算时按顺序折叠并标记降载", () => {
    const model = buildGraphModel(SOURCE, { caseBudget: 2, degradeThreshold: 5 });
    expect(model.stats.case).toBe(2);
    expect(model.stats.foldedCases).toBe(1);
    expect(model.stats.degraded).toBe(true);
  });

  it("四类节点颜色与图例一致：章节蓝、关卡绿、案例黄、实验红", () => {
    const model = buildGraphModel(SOURCE);
    const byId = (id: string) => model.nodes.find((node) => node.id === id)!;
    expect(nodeColor(byId("chapter:ch2"))).toBe(KIND_COLOR.chapter);
    expect(nodeColor(byId("level:base-2"))).toBe(KIND_COLOR.level);
    expect(nodeColor(byId("case:conv_slide"))).toBe(KIND_COLOR.case);
    expect(nodeColor(byId("lab:lab1"))).toBe(KIND_COLOR.lab);
    // 四个类别色互不相同，且与图例顺序一一对应
    expect(CATEGORY_COLOR).toEqual([KIND_COLOR.chapter, KIND_COLOR.level, KIND_COLOR.case, KIND_COLOR.lab]);
    expect(new Set(CATEGORY_COLOR).size).toBe(4);
  });

  it("浏览状态只改变案例尺寸与描边，不改变类别色", () => {
    const model = buildGraphModel(SOURCE);
    const visited = model.nodes.find((node) => node.id === "case:conv_slide")!;
    const plain = model.nodes.find((node) => node.id === "case:sift_demo")!;
    expect(visited.visited).toBe(true);
    expect(plain.visited).toBe(false);
    expect(nodeColor(visited)).toBe(KIND_COLOR.case);
    expect(nodeColor(plain)).toBe(KIND_COLOR.case);
    expect(visited.symbolSize).toBeGreaterThan(plain.symbolSize);
  });
});

describe("resolveGraphAction", () => {
  it("案例与实验节点导航到对应路由", () => {
    const model = buildGraphModel(SOURCE);
    const caseNode = model.nodes.find((node) => node.id === "case:sift_demo")!;
    const labNode = model.nodes.find((node) => node.id === "lab:lab1")!;
    expect(resolveGraphAction(caseNode)).toEqual({ kind: "navigate", path: "/chapters/ch2/case/sift_demo" });
    expect(resolveGraphAction(labNode)).toEqual({ kind: "navigate", path: "/labs/lab1" });
  });

  it("章节筛选与关卡选中返回各自动作", () => {
    const model = buildGraphModel(SOURCE);
    const chapterNode = model.nodes.find((node) => node.id === "chapter:ch2")!;
    const levelNode = model.nodes.find((node) => node.id === "level:base-2")!;
    expect(resolveGraphAction(chapterNode)).toEqual({ kind: "filter", chapterId: "ch2" });
    expect(resolveGraphAction(levelNode)).toEqual({ kind: "select", levelId: "base-2" });
  });
});

describe("layeredLayout", () => {
  it("对固定输入输出稳定坐标", () => {
    const model = buildGraphModel(SOURCE);
    const first = layeredLayout(model.nodes, { width: 800, height: 600 });
    const second = layeredLayout(model.nodes, { width: 800, height: 600 });
    expect(first).toEqual(second);
    expect(Object.keys(first)).toHaveLength(model.nodes.length);
  });

  it("章节在上、实验在下、案例围绕所属关卡", () => {
    const model = buildGraphModel(SOURCE);
    const positions = layeredLayout(model.nodes, { width: 800, height: 600 });
    const chapterY = positions["chapter:ch1"].y;
    const levelY = positions["level:base-1"].y;
    const labY = positions["lab:lab1"].y;
    expect(chapterY).toBeLessThan(levelY);
    expect(labY).toBeGreaterThan(levelY);
    const casePos = positions["case:channel_viewer"];
    expect(Math.hypot(casePos.x - positions["level:base-1"].x, casePos.y - positions["level:base-1"].y)).toBeLessThan(260);
  });
});
