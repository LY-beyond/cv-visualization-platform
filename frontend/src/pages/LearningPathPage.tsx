import { Fragment, useEffect, useMemo, useState } from "react";
import type { CSSProperties } from "react";
import { useNavigate } from "react-router-dom";

import { api } from "../api/client";
import { findChapter } from "../chapters/config";
import {
  findLevel,
  findWorldOfLevel,
  learningLevels,
  learningWorlds,
  levelMeta,
  worldStyles,
  type LearningLevel,
} from "../chapters/learningPath";
import PathWorldCard from "../path/PathWorldCard";
import "../path/learningPath.css";
import { progressPercent, useProgressStore } from "../stores/progressStore";

/** 全局关卡编号：跨世界连续递增。 */
const worldStartNumbers = (() => {
  let cursor = 1;
  return learningWorlds.map((world) => {
    const start = cursor;
    cursor += world.levels.length;
    return start;
  });
})();

export default function LearningPathPage() {
  const navigate = useNavigate();
  const { visitedCases, completedLevels, lastCase, reset } = useProgressStore();
  const [selectedId, setSelectedId] = useState<string | null>(() => {
    if (lastCase) {
      const current = learningLevels.find((level) =>
        level.cases.some((item) => item.caseId === lastCase.caseId),
      );
      if (current) return current.id;
    }
    return learningLevels[0]?.id ?? null;
  });
  const [knownIds, setKnownIds] = useState<Set<string> | null>(null);

  useEffect(() => {
    api.cases
      .list()
      .then((items) => setKnownIds(new Set(items.map((item) => item.id))))
      .catch(() => setKnownIds(null));
  }, []);

  const pathCaseIds = useMemo(
    () => Array.from(new Set(learningLevels.flatMap((level) => level.cases.map((item) => item.caseId)))),
    [],
  );
  const visitedInPath = pathCaseIds.filter((id) => visitedCases.includes(id));
  const percent = progressPercent(visitedInPath.length, pathCaseIds.length);
  const missingIds = knownIds ? pathCaseIds.filter((id) => !knownIds.has(id)) : [];

  const stats = useMemo(() => {
    const total = learningLevels.length;
    const done = learningLevels.filter((level) => completedLevels.includes(level.id)).length;
    const demo = Object.values(levelMeta).filter((meta) => meta.kind === "demo").length;
    const real = Object.values(levelMeta).filter((meta) => meta.kind === "real").length;
    const chapters = new Set(
      learningLevels.flatMap((level) => level.cases.map((item) => item.chapterId)),
    ).size;
    return { total, done, demo, real, chapters };
  }, [completedLevels]);

  const selected = selectedId ? findLevel(selectedId) ?? null : null;
  const selectedWorld = selected ? findWorldOfLevel(selected.id) : undefined;
  const selectedStyle = selectedWorld ? worldStyles[selectedWorld.id] : undefined;
  const selectedNumber = selected
    ? String(learningLevels.findIndex((level) => level.id === selected.id) + 1).padStart(2, "0")
    : "";

  const enterLevel = (level: LearningLevel) => {
    const target = level.cases.find((item) => !visitedCases.includes(item.caseId)) ?? level.cases[0];
    if (!target) return;
    navigate(`/chapters/${target.chapterId}#case-${target.caseId}`);
  };

  const focusWorld = (worldId: string) => {
    const world = learningWorlds.find((item) => item.id === worldId);
    if (!world) return;
    if (world.levels[0]) setSelectedId(world.levels[0].id);
    document.getElementById(worldId)?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const continueLearning = () => {
    if (lastCase) {
      navigate(`/chapters/${lastCase.chapterId}#case-${lastCase.caseId}`);
      return;
    }
    const firstLevel = learningLevels.find((level) => level.cases.length > 0);
    if (firstLevel) enterLevel(firstLevel);
  };

  const worldTouched = (worldId: string) => {
    const world = learningWorlds.find((item) => item.id === worldId);
    if (!world) return false;
    return world.levels.some(
      (level) =>
        completedLevels.includes(level.id) ||
        level.cases.some((item) => visitedCases.includes(item.caseId)),
    );
  };

  const statItems = [
    { label: "总关卡", value: stats.total, tone: "" },
    { label: "已学习", value: stats.done, tone: "done" },
    { label: "机制演示", value: stats.demo, tone: "demo" },
    { label: "真实推理", value: stats.real, tone: "real" },
    { label: "覆盖章节", value: stats.chapters, tone: "chapter" },
    { label: "学习方向", value: learningWorlds.length, tone: "world" },
  ];

  return (
    <div className="cv-quest-page">
      <section className="cv-quest-hero">
        <div className="cv-quest-hero-copy">
          <h1>学习路径</h1>
          <p>以闯关地图的方式，串联从像素矩阵到多模态前沿的视觉算法；每一关都对应平台里可以直接动手的案例。</p>
          <div className="cv-quest-stats">
            {statItems.map((item) => (
              <div
                key={item.label}
                className={`cv-quest-stat${item.tone ? ` cv-quest-stat--${item.tone}` : ""}`}
              >
                <span>{item.value}</span>
                <strong>{item.label}</strong>
              </div>
            ))}
          </div>
        </div>

        <div className="cv-quest-hero-side">
          <div className="cv-quest-hero-actions">
            <button type="button" className="cv-quest-btn cv-quest-btn--ghost" onClick={() => navigate("/")}>
              返回首页
            </button>
            <button type="button" className="cv-quest-btn cv-quest-btn--primary" onClick={continueLearning}>
              继续学习
            </button>
          </div>
          <div className="cv-quest-progress">
            <span>
              案例进度
              <b>
                {visitedInPath.length}/{pathCaseIds.length} · {percent}%
              </b>
            </span>
            <i>
              <b style={{ width: `${percent}%` }} />
            </i>
            <button type="button" onClick={reset}>
              重置进度
            </button>
          </div>
        </div>
      </section>

      <section className="cv-quest-overview">
        <div className="cv-quest-overview-route">
          {learningWorlds.map((world, index) => {
            const style = worldStyles[world.id];
            const active = selectedWorld?.id === world.id;
            const nextWorld = learningWorlds[index + 1];
            const linkPlanned = !worldTouched(world.id) && (!nextWorld || !worldTouched(nextWorld.id));
            return (
              <Fragment key={world.id}>
                <button
                  type="button"
                  onClick={() => focusWorld(world.id)}
                  className={`overview-step${active ? " is-current" : ""}`}
                  style={{ "--step-color": style.accent } as CSSProperties}
                >
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  <strong>{world.title}</strong>
                </button>
                {nextWorld && <i className={`overview-link${linkPlanned ? " overview-link--planned" : ""}`} />}
              </Fragment>
            );
          })}
        </div>
      </section>

      {missingIds.length > 0 && (
        <p className="cv-quest-alert">
          学习路径中有 {missingIds.length} 个案例未注册：{missingIds.join("、")}。请检查案例 id 或后端注册表。
        </p>
      )}

      <section className="cv-quest-board">
        <div className="cv-quest-worlds">
          <div className="cv-quest-section-head">
            <div>
              <span>World Quest Map</span>
              <h2>四大学习世界</h2>
            </div>
            <p>悬停或点击关卡查看右侧详情，双击直接进入案例</p>
          </div>

          <div className="cv-quest-world-list">
            {learningWorlds.map((world, worldIndex) => (
              <PathWorldCard
                key={world.id}
                world={world}
                style={worldStyles[world.id]}
                startNumber={worldStartNumbers[worldIndex]}
                visitedCases={visitedCases}
                completedLevels={completedLevels}
                selectedId={selectedId}
                onSelect={setSelectedId}
                onEnter={(levelId) => {
                  const level = findLevel(levelId);
                  if (level) enterLevel(level);
                }}
              />
            ))}
          </div>
        </div>

        <aside
          className="cv-level-panel"
          style={{ "--panel-color": selectedStyle?.accent ?? "#1d63f2" } as CSSProperties}
        >
          {selected && selectedWorld && selectedStyle ? (
            <>
              <div className="cv-level-panel-head">
                <span>
                  {selectedStyle.code} · {selectedNumber}
                </span>
                <h2>{selected.title}</h2>
                <strong className="cv-level-status">
                  {completedLevels.includes(selected.id)
                    ? "已学习"
                    : selected.cases.some((item) => visitedCases.includes(item.caseId))
                      ? "进行中"
                      : levelMeta[selected.id]?.kind === "real"
                        ? "真实推理"
                        : "机制演示"}
                </strong>
              </div>

              <div className="cv-level-stars" aria-label={`难度 ${levelMeta[selected.id]?.stars ?? 3} 星`}>
                {Array.from({ length: 5 }, (_, index) => (
                  <span key={index} className={index < (levelMeta[selected.id]?.stars ?? 3) ? "is-active" : ""}>
                    ★
                  </span>
                ))}
              </div>

              <p className="cv-level-task">{selected.task}</p>

              <dl className="cv-level-detail-list">
                <div>
                  <dt>输入结构</dt>
                  <dd>{selected.input}</dd>
                </div>
                <div>
                  <dt>输出结构</dt>
                  <dd>{selected.output}</dd>
                </div>
                <div>
                  <dt>核心步骤</dt>
                  <dd>{selected.core.join(" → ")}</dd>
                </div>
                <div>
                  <dt>关键概念</dt>
                  <dd className="cv-level-tags">
                    {selected.concepts.map((concept) => (
                      <span key={concept}>{concept}</span>
                    ))}
                  </dd>
                </div>
                <div>
                  <dt>观察指标</dt>
                  <dd>{selected.metrics.join(" · ")}</dd>
                </div>
                {selected.prerequisites.length > 0 && (
                  <div>
                    <dt>前置关卡</dt>
                    <dd>
                      {selected.prerequisites.map((prerequisite) => (
                        <button
                          key={prerequisite}
                          type="button"
                          className="cv-level-prereq"
                          onClick={() => setSelectedId(prerequisite)}
                        >
                          {findLevel(prerequisite)?.title ?? prerequisite}
                        </button>
                      ))}
                    </dd>
                  </div>
                )}
                <div>
                  <dt>
                    关联案例
                    <span>
                      {" "}
                      {selected.cases.filter((item) => visitedCases.includes(item.caseId)).length}/
                      {selected.cases.length}
                    </span>
                  </dt>
                  <dd className="cv-level-cases">
                    {selected.cases.map((item) => {
                      const chapter = findChapter(item.chapterId);
                      const visited = visitedCases.includes(item.caseId);
                      return (
                        <button
                          key={item.caseId}
                          type="button"
                          onClick={() => navigate(`/chapters/${item.chapterId}#case-${item.caseId}`)}
                        >
                          <span>
                            {item.label ?? item.caseId}
                            <b> {chapter?.title ?? item.chapterId}</b>
                          </span>
                          <b>{visited ? "已访问" : "未访问"}</b>
                        </button>
                      );
                    })}
                    {selected.cases.length === 0 && <span>该关卡为规划内容，暂无案例。</span>}
                  </dd>
                </div>
              </dl>

              <button
                type="button"
                className="cv-quest-btn cv-quest-btn--primary cv-level-enter"
                onClick={() => enterLevel(selected)}
                disabled={selected.cases.length === 0}
              >
                进入模块
              </button>
              <p className="cv-level-note">进度仅保存在本地，不会上传任何数据</p>
            </>
          ) : (
            <p className="cv-level-note">点击任意关卡节点，查看输入输出、核心步骤与关联案例。</p>
          )}
        </aside>
      </section>
    </div>
  );
}
