// @vitest-environment node

import { describe, expect, it } from "vitest";

import {
  BackpressureController,
  RollingWindow,
  countLabels,
  jitterDetections,
  syntheticFrame,
} from "./streamEngine";

describe("RollingWindow", () => {
  it("容量固定，超出后丢弃最早样本", () => {
    const window = new RollingWindow(3);
    [10, 20, 30, 40].forEach((value) => window.push(value));
    expect(window.values()).toEqual([20, 30, 40]);
    expect(window.size).toBe(3);
  });

  it("给出均值、p95 与极值", () => {
    const window = new RollingWindow(10);
    [10, 20, 30, 40, 50].forEach((value) => window.push(value));
    const stats = window.stats;
    expect(stats.count).toBe(5);
    expect(stats.avg).toBe(30);
    expect(stats.min).toBe(10);
    expect(stats.max).toBe(50);
    expect(stats.p95).toBe(50);
  });

  it("空窗口返回零值而不是 NaN", () => {
    expect(new RollingWindow(2).stats).toEqual({ count: 0, avg: 0, p95: 0, min: 0, max: 0 });
  });
});

describe("BackpressureController", () => {
  const config = { minIntervalMs: 100, windowSize: 10 };

  it("单帧在途：返回前一律 throttled", () => {
    const controller = new BackpressureController(config);
    controller.seeFrame(0);
    expect(controller.tryDispatch(0)).toEqual({ action: "dispatch" });
    controller.seeFrame(10);
    expect(controller.tryDispatch(10)).toEqual({ action: "throttled", reason: "in-flight", waitMs: 0 });
  });

  it("返回后必须等待最小间隔", () => {
    const controller = new BackpressureController(config);
    expect(controller.tryDispatch(0).action).toBe("dispatch");
    controller.complete(120, 120);
    expect(controller.tryDispatch(150)).toEqual({ action: "throttled", reason: "interval", waitMs: 70 });
    expect(controller.tryDispatch(220)).toEqual({ action: "dispatch" });
  });

  it("统计累计丢弃与丢弃率", () => {
    const controller = new BackpressureController(config);
    controller.seeFrame(0);
    controller.tryDispatch(0);
    controller.seeFrame(10);
    const decision = controller.tryDispatch(10);
    if (decision.action === "throttled") controller.recordDrop(decision.reason);
    controller.complete(80, 80);

    const snapshot = controller.snapshot();
    expect(snapshot.seenFrames).toBe(2);
    expect(snapshot.processedFrames).toBe(1);
    expect(snapshot.droppedFrames).toBe(1);
    expect(snapshot.throttledByFlight).toBe(1);
    expect(snapshot.dropRate).toBe(0.5);
    expect(snapshot.latency.avg).toBe(80);
  });

  it("失败后同样受最小间隔约束", () => {
    const controller = new BackpressureController(config);
    expect(controller.tryDispatch(0).action).toBe("dispatch");
    controller.fail(50);
    expect(controller.snapshot().processedFrames).toBe(0);
    expect(controller.tryDispatch(100).action).toBe("throttled");
    expect(controller.tryDispatch(150).action).toBe("dispatch");
  });

  it("reset 清空计数与窗口", () => {
    const controller = new BackpressureController(config);
    controller.seeFrame(0);
    controller.tryDispatch(0);
    controller.complete(10, 10);
    controller.reset();
    const snapshot = controller.snapshot();
    expect(snapshot.seenFrames).toBe(0);
    expect(snapshot.latency.count).toBe(0);
    expect(controller.busy).toBe(false);
  });
});

describe("合成场景", () => {
  it("框坐标始终落在 0~1", () => {
    for (let index = 0; index < 200; index += 1) {
      syntheticFrame(index).forEach((box) => {
        expect(box.x).toBeGreaterThanOrEqual(0);
        expect(box.y).toBeGreaterThanOrEqual(0);
        expect(box.x + box.w).toBeLessThanOrEqual(1.0001);
        expect(box.y + box.h).toBeLessThanOrEqual(1.0001);
        expect(box.score).toBeGreaterThan(0);
        expect(box.score).toBeLessThanOrEqual(1);
      });
    }
  });

  it("同一帧号输出确定，便于复现", () => {
    expect(syntheticFrame(42)).toEqual(syntheticFrame(42));
    expect(syntheticFrame(42)).not.toEqual(syntheticFrame(43));
  });

  it("抖动不越界且保持类别", () => {
    const boxes = jitterDetections(syntheticFrame(7), 7);
    expect(boxes.map((box) => box.label)).toEqual(syntheticFrame(7).map((box) => box.label));
    boxes.forEach((box) => {
      expect(box.score).toBeGreaterThanOrEqual(0.05);
      expect(box.score).toBeLessThanOrEqual(0.99);
    });
  });

  it("类别计数按数量降序", () => {
    expect(countLabels([
      { label: "a", score: 1, x: 0, y: 0, w: 0.1, h: 0.1 },
      { label: "b", score: 1, x: 0, y: 0, w: 0.1, h: 0.1 },
      { label: "a", score: 1, x: 0, y: 0, w: 0.1, h: 0.1 },
    ])).toEqual([{ label: "a", count: 2 }, { label: "b", count: 1 }]);
  });
});
