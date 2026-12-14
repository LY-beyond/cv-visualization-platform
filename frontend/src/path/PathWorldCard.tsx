import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";

import { levelMeta, type LearningLevel, type LearningWorld, type WorldStyle } from "../chapters/learningPath";
import { deriveLevelProgress, type ProgressState } from "../stores/progressStore";

const MAP_HEIGHT = 344;
const NODE_WIDTH = 96;
const NODE_SPACING = 96;
const TOP_OFFSET = 28;

/** 关卡多于该数量时按可用宽度折行展示，避免横向滚动导致节点看不全。 */
const DENSE_THRESHOLD = 6;
const DENSE_MARGIN = 44;
const DENSE_BASE_Y = 96;
const DENSE_ROW_GAP = 128;
/** 折行布局中每个节点最小需要的水平空间。 */
const DENSE_SLOT = 72;

const DRIFT = [0, -8, 12, -14, 14, -6, 12, -10, 8, -8, 10, 0];
const WAVE = [142, 86, 154, 110, 76, 146, 104, 174, 126, 82, 158, 116];

interface Point {
  x: number;
  y: number;
}

interface MapLayout {
  dense: boolean;
  compact: boolean;
  height: number;
  points: Point[];
}

function wavePoints(count: number, width: number): Point[] {
  const startX = 58;
  const endX = width - 58;
  const span = Math.max(endX - startX, 1);
  return Array.from({ length: count }, (_, index) => {
    const ratio = count === 1 ? 0.5 : index / (count - 1);
    return {
      x: startX + span * ratio,
      y: WAVE[index % WAVE.length] + TOP_OFFSET + (DRIFT[index % DRIFT.length] ?? 0),
    };
  });
}

/**
 * 计算关卡节点布局。
 * 关卡较少时保持单行波浪；关卡较多时按可用宽度折成多行并反向排布，
 * 让每一关都能在当前卡片宽度内完整显示。
 */
function buildLayout(count: number, width: number): MapLayout {
  if (count <= DENSE_THRESHOLD) {
    return { dense: false, compact: false, height: MAP_HEIGHT, points: wavePoints(count, width) };
  }
  const span = Math.max(width - DENSE_MARGIN * 2, 1);
  const initialPerRow = Math.min(count, Math.max(3, Math.floor(span / DENSE_SLOT) + 1));
  let rows = Math.ceil(count / initialPerRow);
  const perRow = Math.ceil(count / rows);
  rows = Math.ceil(count / perRow);
  const slot = perRow > 1 ? span / (perRow - 1) : span;
  // 折行世界统一使用紧凑节点，保证相邻标签不互相遮挡
  const compact = true;

  const points = Array.from({ length: count }, (_, index) => {
    const row = Math.floor(index / perRow);
    const column = index % perRow;
    // 奇数行反向排布，路线像地图一样折返
    const slotIndex = row % 2 === 1 ? perRow - 1 - column : column;
    return {
      x: DENSE_MARGIN + slot * slotIndex,
      y: DENSE_BASE_Y + row * DENSE_ROW_GAP + (DRIFT[index % DRIFT.length] ?? 0) * 0.35,
    };
  });

  return {
    dense: true,
    compact,
    height: Math.max(MAP_HEIGHT, DENSE_BASE_Y + (rows - 1) * DENSE_ROW_GAP + 96),
    points,
  };
}

/** 用三次贝塞尔画一条柔和的波峰连接线。 */
function segmentPath(points: Point[], index: number): string {
  const from = points[index];
  const to = points[index + 1];
  const middle = (from.x + to.x) / 2;
  return `M ${from.x} ${from.y} C ${middle} ${from.y}, ${middle} ${to.y}, ${to.x} ${to.y}`;
}

type Status = "done" | "active" | "idle";

function statusOf(level: LearningLevel, progress: ProgressState): Status {
  const derived = deriveLevelProgress(level, progress);
  if (derived.complete) return "done";
  if (derived.browsed > 0 || derived.terminalTasks > 0) return "active";
  return "idle";
}

interface Props {
  world: LearningWorld;
  style: WorldStyle;
  startNumber: number;
  progress: ProgressState;
  selectedId: string | null;
  onSelect: (levelId: string) => void;
  onEnter: (levelId: string) => void;
}

export default function PathWorldCard({
  world,
  style,
  startNumber,
  progress,
  selectedId,
  onSelect,
  onEnter,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [viewport, setViewport] = useState(720);

  useEffect(() => {
    const node = containerRef.current;
    if (!node) return;
    const observer = new ResizeObserver((entries) => {
      const width = entries[0]?.contentRect.width;
      if (width && width > 0) setViewport(width);
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const minMapWidth = NODE_SPACING * (world.levels.length - 1) + NODE_WIDTH + 28;
  const mapWidth =
    world.levels.length > DENSE_THRESHOLD ? Math.max(viewport, 280) : Math.max(viewport, minMapWidth);
  const layout = buildLayout(world.levels.length, mapWidth);
  const points = layout.points;

  const derivedLevels = world.levels.map((level) => deriveLevelProgress(level, progress));
  const doneCount = derivedLevels.filter((item) => item.complete).length;
  const percent = Math.round((doneCount / world.levels.length) * 100);
  const browsedCases = derivedLevels.reduce((sum, item) => sum + item.browsed, 0);
  const totalCases = derivedLevels.reduce((sum, item) => sum + item.totalCases, 0);
  const terminalTasks = derivedLevels.reduce((sum, item) => sum + item.terminalTasks, 0);
  const totalTasks = derivedLevels.reduce((sum, item) => sum + item.totalTasks, 0);
  const backgroundIndex = style.code.slice(-2);

  return (
    <article
      id={world.id}
      className={[
        "cv-world-card",
        `cv-world-card--world-${backgroundIndex}`,
        layout.dense ? "cv-world-card--dense" : "",
        layout.compact ? "cv-world-card--compact" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      style={
        {
          "--world-color": style.accent,
          // 不能用 /assets 前缀：开发代理与生产后端的 /assets 都由后端静态目录接管
          "--world-bg-image": `url("${import.meta.env.BASE_URL}path-bg/world${Number(backgroundIndex)}.webp")`,
        } as CSSProperties
      }
    >
      <div className="cv-world-meta">
        <div className="cv-world-title">
          <span>{style.code}</span>
          <strong>{world.title}</strong>
        </div>
        <p>{style.desc}</p>

        <div className="cv-world-progress">
          <div>
            <span>学习进度</span>
            <strong>
              {doneCount}/{world.levels.length}
            </strong>
          </div>
          <i>
            <b style={{ width: `${percent}%` }} />
          </i>
        </div>

        <div className="cv-world-meta-grid">
          <span>
            <strong>{world.levels.length}</strong>关卡
          </span>
          <span>
            <strong>{browsedCases}/{totalCases}</strong>案例浏览
          </span>
          <span>
            <strong>{terminalTasks}/{totalTasks}</strong>任务完成
          </span>
        </div>
      </div>

      <div
        ref={containerRef}
        className="cv-world-map scrollbar-none"
        style={layout.dense ? { overflowX: "hidden" } : undefined}
      >
        <div className="cv-world-track" style={{ width: mapWidth, height: layout.height }}>
          <svg
            className="cv-world-route"
            width={mapWidth}
            height={layout.height}
            viewBox={`0 0 ${mapWidth} ${layout.height}`}
            aria-hidden="true"
          >
            <path
              d={points.slice(1).map((_, index) => segmentPath(points, index)).join(" ")}
              className="map-route-base"
            />
            {points.slice(1).map((_, index) => {
              const previous = world.levels[index];
              const current = world.levels[index + 1];
              const previousStatus = statusOf(previous, progress);
              const currentStatus = statusOf(current, progress);
              const bothDone = previousStatus === "done" && currentStatus === "done";
              const highlighted =
                bothDone ||
                previousStatus === "active" ||
                currentStatus === "active" ||
                previous.id === selectedId ||
                current.id === selectedId;
              return (
                <path
                  key={`${previous.id}-${current.id}`}
                  d={segmentPath(points, index)}
                  className={[
                    "map-route-segment",
                    highlighted ? "is-bright" : "map-route-segment--planned",
                  ].join(" ")}
                />
              );
            })}
          </svg>

          {world.levels.map((level, index) => {
            const point = points[index];
            const status = statusOf(level, progress);
            const levelProgress = derivedLevels[index];
            const selected = level.id === selectedId;
            const isFinal = index === world.levels.length - 1;
            const number = String(startNumber + index).padStart(2, "0");
            const kind = levelMeta[level.id]?.kind ?? "demo";
            const statusText =
              status === "done"
                ? levelProgress.taskComplete ? "任务通过" : "探索完成"
                : status === "active" ? "进行中" : kind === "real" ? "真实推理" : "机制演示";

            return (
              <button
                key={level.id}
                type="button"
                onClick={() => onSelect(level.id)}
                onFocus={() => onSelect(level.id)}
                onDoubleClick={() => onEnter(level.id)}
                aria-pressed={selected}
                style={
                  {
                    left: point.x,
                    top: point.y,
                    "--node-color": status === "done" ? "#089981" : kind === "real" ? "#0891b2" : style.accent,
                    "--reveal-index": startNumber + index,
                  } as CSSProperties
                }
                className={[
                  "world-level-node",
                  status === "done" ? "is-done" : status === "active" ? "is-active" : "is-planned",
                  selected ? "is-selected" : "",
                  isFinal ? "is-boss" : "",
                ].join(" ")}
              >
                <span className="level-node-marker">
                  <b>{number}</b>
                </span>
                {isFinal && <span className="level-boss-badge">FINAL</span>}
                <strong>{level.title}</strong>
                <em>{statusText}</em>
                <span className="level-tooltip">
                  <i>{level.summary}</i>
                </span>
                <span className="sr-only">
                  案例浏览 {levelProgress.browsed}/{levelProgress.totalCases}，任务 {levelProgress.terminalTasks}/{levelProgress.totalTasks}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    </article>
  );
}
