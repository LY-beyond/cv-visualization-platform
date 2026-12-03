import { describe, expect, it } from "vitest";

import {
  ANNOTATION_PALETTE,
  classColor,
  hashLabel,
  parseColor,
  smartTagPosition,
  withAlpha,
} from "./annotate";

describe("统一标注样式", () => {
  it("同一类别稳定取色，数字按索引循环", () => {
    expect(classColor(0)).toBe(ANNOTATION_PALETTE[0]);
    expect(classColor(ANNOTATION_PALETTE.length)).toBe(ANNOTATION_PALETTE[0]);
    expect(classColor("person")).toBe(classColor("person"));
    expect(classColor("person")).not.toBe(classColor("car"));
  });

  it("字符串哈希对相同输入确定，对顺序敏感", () => {
    expect(hashLabel("cyclist")).toBe(hashLabel("cyclist"));
    expect(hashLabel("ab")).not.toBe(hashLabel("ba"));
  });

  it("解析颜色支持 #rgb 与 #rrggbb，非法值回退灰色", () => {
    expect(parseColor("#fff")).toEqual({ r: 255, g: 255, b: 255 });
    expect(parseColor("#0ea5e9")).toEqual({ r: 14, g: 165, b: 233 });
    expect(parseColor("not-a-color")).toEqual({ r: 148, g: 163, b: 184 });
    expect(withAlpha("#3b82f6", 0.5)).toBe("rgba(59, 130, 246, 0.5)");
  });

  it("标签默认放在框上方，靠近上边界时翻到框内", () => {
    const normal = smartTagPosition({ x1: 40, y1: 60, x2: 120, y2: 140 }, 60, 17, 320, 240);
    expect(normal).toEqual({ left: 40, top: 41 });

    const topEdge = smartTagPosition({ x1: 40, y1: 4, x2: 120, y2: 80 }, 60, 17, 320, 240);
    expect(topEdge.left).toBe(40);
    expect(topEdge.top).toBe(6);
  });

  it("标签靠近右边界时水平夹回画布", () => {
    const right = smartTagPosition({ x1: 290, y1: 80, x2: 318, y2: 160 }, 80, 17, 320, 240);
    expect(right.left).toBe(320 - 80 - 2);
    expect(right.left + 80).toBeLessThanOrEqual(320);
  });
});
