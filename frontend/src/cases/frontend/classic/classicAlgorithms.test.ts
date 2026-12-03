import { describe, expect, it } from "vitest";

import {
  applyMorphology,
  artifactSummary,
  binaryFromGray,
  houghLines,
  morphPass,
  runClassicPipeline,
  runPipelineSteps,
  structuringElement,
  validatePipeline,
  type PipelineStep,
} from "./classicAlgorithms";

function lineEdges(width: number, height: number, vertical: number | null, horizontal: number | null): Uint8Array {
  const edges = new Uint8Array(width * height);
  if (vertical !== null) {
    for (let y = 5; y < height - 5; y += 1) edges[y * width + vertical] = 1;
  }
  if (horizontal !== null) {
    for (let x = 5; x < width - 5; x += 1) edges[horizontal * width + x] = 1;
  }
  return edges;
}

describe("Hough 直线检测", () => {
  it("对垂直线的峰值角度接近 0°、ρ 接近 x 坐标", () => {
    const width = 80;
    const height = 80;
    const result = houghLines(lineEdges(width, height, 40, null), width, height, { peakCount: 3 });
    expect(result.edgeCount).toBe(70);
    expect(result.peaks.length).toBeGreaterThan(0);
    const peak = result.peaks[0];
    expect(Math.min(peak.theta, 180 - peak.theta)).toBeLessThanOrEqual(2);
    expect(Math.abs(peak.rho - 40)).toBeLessThanOrEqual(2);
    expect(peak.votes).toBeGreaterThanOrEqual(60);
  });

  it("对水平线的峰值角度接近 90°、ρ 接近 y 坐标", () => {
    const width = 90;
    const height = 70;
    const result = houghLines(lineEdges(width, height, null, 30), width, height, { peakCount: 3 });
    const peak = result.peaks[0];
    expect(Math.abs(peak.theta - 90)).toBeLessThanOrEqual(2);
    expect(Math.abs(peak.rho - 30)).toBeLessThanOrEqual(2);
  });

  it("峰值抑制会去掉同一邻域内的重复峰值", () => {
    const width = 60;
    const height = 60;
    const dense = houghLines(lineEdges(width, height, 20, null), width, height, {
      peakCount: 8,
      suppressRho: 1,
      suppressTheta: 1,
    });
    const loose = houghLines(lineEdges(width, height, 20, null), width, height, {
      peakCount: 8,
      suppressRho: 10,
      suppressTheta: 10,
    });
    expect(loose.peaks.length).toBeLessThanOrEqual(dense.peaks.length);
  });
});

describe("形态学运算", () => {
  it("结构元素形状符合定义", () => {
    const rect = structuringElement("rect", 3);
    expect(rect.data.reduce((a, b) => a + b, 0)).toBe(9);
    const cross = structuringElement("cross", 3);
    expect(cross.data.reduce((a, b) => a + b, 0)).toBe(5);
    const ellipse = structuringElement("ellipse", 3);
    expect(ellipse.data.reduce((a, b) => a + b, 0)).toBe(5);
    const single = structuringElement("ellipse", 1);
    expect(single.data).toEqual(new Uint8Array([1]));
  });

  it("腐蚀缩小前景、膨胀扩大前景", () => {
    const width = 9;
    const height = 9;
    const binary = new Uint8Array(width * height);
    for (let y = 3; y <= 5; y += 1) {
      for (let x = 3; x <= 5; x += 1) binary[y * width + x] = 1;
    }
    const element = structuringElement("rect", 3);
    const eroded = morphPass(binary, width, height, element, "erode");
    const dilated = morphPass(binary, width, height, element, "dilate");
    const sum = (data: Uint8Array) => data.reduce((a, b) => a + b, 0);
    expect(sum(eroded)).toBe(1);
    expect(sum(dilated)).toBe(25);
  });

  it("开运算去掉孤立噪点，闭运算填补小孔洞", () => {
    const width = 11;
    const height = 11;
    const element = structuringElement("rect", 3);
    const noisy = new Uint8Array(width * height);
    noisy[0] = 1; // 孤立噪点
    for (let y = 3; y <= 7; y += 1) {
      for (let x = 3; x <= 7; x += 1) noisy[y * width + x] = 1;
    }
    const opened = applyMorphology(noisy, width, height, "open", element, 1);
    expect(opened.result[0]).toBe(0);
    expect(opened.result[5 * width + 5]).toBe(1);
    expect(opened.stages.map((stage) => stage.title)).toEqual(["二值输入", "腐蚀", "膨胀（开运算结果）"]);

    const holed = new Uint8Array(width * height);
    for (let y = 3; y <= 7; y += 1) {
      for (let x = 3; x <= 7; x += 1) holed[y * width + x] = x === 5 && y === 5 ? 0 : 1;
    }
    const closed = applyMorphology(holed, width, height, "close", element, 1);
    expect(closed.result[5 * width + 5]).toBe(1);
    expect(closed.result.reduce((a, b) => a + b, 0)).toBe(25);
  });

  it("二值化支持反相", () => {
    const gray = new Float32Array([0, 100, 200, 255]);
    expect(Array.from(binaryFromGray(gray, 2, 2, 128))).toEqual([0, 0, 1, 1]);
    expect(Array.from(binaryFromGray(gray, 2, 2, 128, true))).toEqual([1, 1, 0, 0]);
  });
});

describe("类型化经典视觉流水线", () => {
  const element = structuringElement("rect", 3);

  it("灰度→滤波→边缘→形态学 的类型链校验通过", () => {
    const gray = new Float32Array(24 * 24).fill(120);
    const result = runClassicPipeline(gray, 24, 24, {
      sigma: 1,
      lowRatio: 0.3,
      highRatio: 0.6,
      morphOp: "open",
      element,
      iterations: 1,
    });
    expect(result.errors).toEqual([]);
    expect(result.stages.map((item) => item.artifact.kind)).toEqual(["image", "image", "binary", "binary"]);
    expect(result.output?.kind).toBe("binary");
    expect(result.stages[0].artifact.data).toHaveLength(24 * 24);
  });

  it("把掩码送进需要灰度图的算子会被链式校验拦截", () => {
    const steps: PipelineStep[] = [
      {
        id: "gray",
        title: "灰度化",
        accepts: ["mask"],
        produces: "image",
        note: "测试用",
        run: (input) => ({ ...input, kind: "image" }),
      },
    ];
    expect(validatePipeline(steps, "image")).toEqual([
      "第 1 步「灰度化」需要 mask，但收到 image",
    ]);

    const run = runPipelineSteps(steps, {
      kind: "image",
      width: 2,
      height: 2,
      data: new Float32Array(4),
      label: "输入",
    });
    expect(run.stages).toHaveLength(0);
    expect(run.output).toBeNull();
    expect(run.errors).toHaveLength(1);
  });

  it("artifact 摘要区分二值前景数与灰度均值", () => {
    expect(artifactSummary({
      kind: "binary",
      width: 2,
      height: 1,
      data: new Uint8Array([1, 0]),
      label: "二值",
    })).toBe("前景 1 px");
    expect(artifactSummary({
      kind: "image",
      width: 2,
      height: 1,
      data: new Float32Array([10, 20]),
      label: "灰度",
    })).toBe("均值 15.0");
  });
});
