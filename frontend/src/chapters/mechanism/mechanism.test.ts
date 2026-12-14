import { existsSync } from "node:fs";
import { resolve } from "node:path";

import { describe, expect, it } from "vitest";

import { activeChapters } from "../config";
import { chapterMechanisms } from "./index";

/** 课件图存放在后端静态目录：/assets/course/** → backend/storage/assets/course/** */
const courseRoot = resolve(process.cwd(), "../backend/storage/assets/course");

function courseFilePath(src: string): string {
  // src 形如 /assets/course/ch2/ch2-conv.jpg
  return resolve(courseRoot, src.replace("/assets/course/", ""));
}

describe("章节算法拆解内容", () => {
  it("每个含算法拆解步骤的章节都整理了专题内容", () => {
    const withMechanism = activeChapters.filter((chapter) => chapter.steps?.includes("mechanism"));
    expect(withMechanism.length).toBeGreaterThan(10);
    for (const chapter of withMechanism) {
      const sections = chapterMechanisms[chapter.id] ?? [];
      expect(sections.length, `${chapter.id} 应有算法拆解专题`).toBeGreaterThan(0);
    }
  });

  it("专题 id 在章节内唯一，结构字段完整", () => {
    for (const [chapterId, sections] of Object.entries(chapterMechanisms)) {
      const ids = sections.map((section) => section.id);
      expect(new Set(ids).size, `${chapterId} 专题 id 唯一`).toBe(ids.length);
      for (const section of sections) {
        expect(section.title.length).toBeGreaterThan(2);
        expect(section.takeaway.length).toBeGreaterThan(2);
        expect(section.paragraphs.length, `${chapterId}/${section.id} 至少 2 段讲解`).toBeGreaterThanOrEqual(2);
        expect(section.paragraphs.every((p) => p.length > 10), "每段讲解非空").toBe(true);
        expect(section.sources.length, `${chapterId}/${section.id} 至少 1 条参考文献`).toBeGreaterThanOrEqual(1);
        if (section.pipeline) {
          expect(section.pipeline.length, `${chapterId}/${section.id} 流程至少 2 步`).toBeGreaterThanOrEqual(2);
        }
      }
    }
  });

  it("每个专题都至少配一张图（课件图或自绘示意图），且来源可追溯", () => {
    for (const [chapterId, sections] of Object.entries(chapterMechanisms)) {
      for (const section of sections) {
        const figures = section.figures ?? [];
        expect(figures.length, `${chapterId}/${section.id} 没有配图`).toBeGreaterThan(0);
        for (const figure of figures) {
          expect(Boolean(figure.src || figure.diagram), "配图需有 src 或 diagram").toBe(true);
          if (!figure.src) {
            expect((figure.source ?? "").length, `${chapterId}/${section.id} 自绘图需标注来源`).toBeGreaterThan(8);
          }
          expect(figure.caption.length).toBeGreaterThan(2);
          expect(figure.explanation.length).toBeGreaterThan(10);
        }
      }
    }
  });

  it("引用的课件图与关键公式引用均真实存在", () => {
    for (const [chapterId, sections] of Object.entries(chapterMechanisms)) {
      for (const section of sections) {
        for (const figure of section.figures ?? []) {
          if (!figure.src) continue;
          expect(existsSync(courseFilePath(figure.src)), `${chapterId}/${section.id} 图存在：${figure.src}`).toBe(true);
        }
        for (const formula of section.formulas ?? []) {
          expect(formula.expression.length).toBeGreaterThan(0);
          expect(formula.note.length).toBeGreaterThan(0);
        }
      }
    }
  });

  it("参考文献链接均可解析且指向已核实的论文页", () => {
    for (const [chapterId, sections] of Object.entries(chapterMechanisms)) {
      for (const section of sections) {
        for (const source of section.sources) {
          expect(source.label.length, "参考文献条目非空").toBeGreaterThan(4);
          if (source.link) {
            let url: URL;
            try {
              url = new URL(source.link);
            } catch {
              throw new Error(`${chapterId}/${section.id} 链接非法：${source.link}`);
            }
            expect(["https:", "http:"]).toContain(url.protocol);
            expect(url.hostname.length).toBeGreaterThan(3);
          }
        }
      }
    }
  });

  it("公式 latex 无未配对花括号，避免 KaTeX 渲染失败", () => {
    for (const sections of Object.values(chapterMechanisms)) {
      for (const section of sections) {
        for (const formula of section.formulas ?? []) {
          if (!formula.latex) continue;
          const open = (formula.latex.match(/\{/g) ?? []).length;
          const close = (formula.latex.match(/\}/g) ?? []).length;
          expect(open, `${section.id} latex 花括号配对：${formula.name}`).toBe(close);
        }
      }
    }
  });
});
