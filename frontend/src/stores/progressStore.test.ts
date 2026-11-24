import { describe, expect, it } from "vitest";

import {
  computeCompletedLevels,
  migrateStoredProgress,
  migrateV1Progress,
  PROGRESS_V2_KEY,
} from "./progressStore";

const legacy = {
  visitedCases: ["feature_matching", "ransac_filter"],
  completedLevels: ["base-4"],
  visitedLabs: ["lab2"],
  visitedChapters: ["ch2-stitch"],
  lastCase: { chapterId: "ch2-stitch", caseId: "ransac_filter", at: 10 },
};

describe("progress v2 migration", () => {
  it("只迁移浏览证据，旧完成不等于任务通过", () => {
    const migrated = migrateV1Progress(legacy);
    expect(migrated.visitedCases).toEqual(legacy.visitedCases);
    expect(migrated.legacyCompletedLevels).toEqual(["base-4"]);
    expect(migrated.completedLevels).toEqual([]);
    expect(migrated.taskEvidence).toEqual({});
    expect(migrated.successfulRuns).toEqual([]);
  });

  it("有效 v2 优先且重复迁移幂等", () => {
    const first = migrateStoredProgress(JSON.stringify(legacy), null);
    const v2Raw = JSON.stringify({ ...first, taskEvidence: {
      "base-4:base-4-predict-ransac": {
        levelId: "base-4",
        taskId: "base-4-predict-ransac",
        kind: "prediction",
        status: "passed",
        updatedAt: 20,
        answer: "robust-model",
        message: "ok",
      },
    } });
    const second = migrateStoredProgress(JSON.stringify(legacy), v2Raw);
    expect(second.taskEvidence["base-4:base-4-predict-ransac"]?.status).toBe("passed");
    expect(migrateStoredProgress(null, JSON.stringify(second))).toEqual(second);
  });

  it("损坏 v2 不丢 v1 浏览证据，损坏 v1 返回空状态", () => {
    const recovered = migrateStoredProgress(JSON.stringify(legacy), "{bad");
    expect(recovered.visitedCases).toEqual(legacy.visitedCases);
    expect(recovered.legacyCompletedLevels).toEqual(["base-4"]);
    const empty = migrateStoredProgress("not-json", "also-bad");
    expect(empty.visitedCases).toEqual([]);
    expect(empty.version).toBe(2);
    expect(PROGRESS_V2_KEY).not.toBe("cvp:progress:v1");
  });

  it("无关卡仅凭旧 completedLevels 不会进入新完成列表", () => {
    const migrated = migrateV1Progress({ ...legacy, visitedCases: [] });
    expect(computeCompletedLevels(migrated)).toEqual([]);
  });
});
