/**
 * 算法示意图：用可参数化的 SVG 原语绘制教学示意图。
 * 所有图形均为自绘，`MechanismFigure.source` 记录重绘依据的论文与图号，
 * 从而在不引入外部版权图片的前提下做到「有图有出处」。
 */

import { useId, type ReactNode } from "react";

export type Tone = "brand" | "violet" | "amber" | "emerald" | "rose" | "slate";

const BOX: Record<Tone, string> = {
  brand: "fill-brand-50 stroke-brand-400/80 dark:fill-brand-500/15 dark:stroke-brand-300/70",
  violet: "fill-violet-50 stroke-violet-400/80 dark:fill-violet-500/15 dark:stroke-violet-300/70",
  amber: "fill-amber-50 stroke-amber-400/80 dark:fill-amber-500/15 dark:stroke-amber-300/70",
  emerald: "fill-emerald-50 stroke-emerald-400/80 dark:fill-emerald-500/15 dark:stroke-emerald-300/70",
  rose: "fill-rose-50 stroke-rose-400/80 dark:fill-rose-500/15 dark:stroke-rose-300/70",
  slate: "fill-slate-100 stroke-slate-300 dark:fill-slate-700/40 dark:stroke-slate-500",
};

const TEXT: Record<Tone, string> = {
  brand: "fill-brand-800 dark:fill-brand-100",
  violet: "fill-violet-800 dark:fill-violet-100",
  amber: "fill-amber-800 dark:fill-amber-100",
  emerald: "fill-emerald-800 dark:fill-emerald-100",
  rose: "fill-rose-800 dark:fill-rose-100",
  slate: "fill-slate-700 dark:fill-slate-200",
};

const ACCENT: Record<Tone, string> = {
  brand: "fill-brand-500",
  violet: "fill-violet-500",
  amber: "fill-amber-500",
  emerald: "fill-emerald-500",
  rose: "fill-rose-500",
  slate: "fill-slate-500",
};

/** 一条流程节点；数组表示同一行内的并行分支。 */
export interface StackBlock {
  label: string;
  sub?: string;
  tone?: Tone;
}

export interface StackSpec {
  kind: "stack";
  rows: (StackBlock | StackBlock[])[];
  /** 跨行的跳连/残差连接，from/to 为行下标 */
  skips?: { from: number; to: number; label: string }[];
  footnote?: string;
}

export interface MatrixSpec {
  kind: "matrix";
  rowLabels: string[];
  colLabels: string[];
  cells: (number | string)[][];
  /** 高亮单元格，键为 "行-列"，从 0 开始 */
  highlight?: string[];
  /** 按数值深浅着色（用于热图/代价图） */
  heat?: boolean;
  footnote?: string;
}

export interface CurveSpec {
  kind: "curve";
  xLabel: string;
  yLabel: string;
  series: { label: string; tone?: Tone; points: [number, number][] }[];
  area?: boolean;
  annotations?: { x: number; y: number; label: string }[];
  footnote?: string;
}

export interface TimelineSpec {
  kind: "timeline";
  axisLabel: string;
  /** start/end 为 0~1 的归一化位置；无 end 时画成点事件 */
  items: { label: string; sub?: string; start: number; end?: number; tone?: Tone }[];
  footnote?: string;
}

export interface LoopSpec {
  kind: "loop";
  nodes: StackBlock[];
  center?: string;
  footnote?: string;
}

export interface GeoSpec {
  kind: "geo";
  mode: "stereo" | "epipolar";
  footnote?: string;
}

export interface ScatterSpec {
  kind: "scatter";
  xLabel?: string;
  yLabel?: string;
  clusters: { label: string; tone?: Tone; points: [number, number][]; marker?: "dot" | "cross" }[];
  footnote?: string;
}

export type DiagramSpec =
  | StackSpec
  | MatrixSpec
  | CurveSpec
  | TimelineSpec
  | LoopSpec
  | GeoSpec
  | ScatterSpec;

const W = 640;

function Block({
  x,
  y,
  w,
  h,
  label,
  sub,
  tone = "brand",
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  sub?: string;
  tone?: Tone;
}) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={9} className={BOX[tone]} strokeWidth={1.2} />
      <text
        x={x + w / 2}
        y={sub ? y + h / 2 - 2 : y + h / 2 + 4}
        textAnchor="middle"
        className={`text-[11px] font-medium ${TEXT[tone]}`}
      >
        {label}
      </text>
      {sub && (
        <text
          x={x + w / 2}
          y={y + h / 2 + 12}
          textAnchor="middle"
          className="text-[9px] fill-slate-500 dark:fill-slate-300/80"
        >
          {sub}
        </text>
      )}
    </g>
  );
}

function Arrow({ d, marker }: { d: string; marker: string }) {
  return <path d={d} className="fill-none stroke-slate-400 dark:stroke-slate-500" strokeWidth={1.3} markerEnd={marker} />;
}

function StackDiagram({ spec }: { spec: StackSpec }) {
  const uid = useId().replace(/:/g, "");
  const markerId = `arrow-${uid}`;
  const rows = spec.rows.map((row) => (Array.isArray(row) ? row : [row]));
  const rowH = 38;
  const gap = 28;
  const padL = 18;
  const padR = spec.skips?.length ? 56 : 18;
  const rowW = W - padL - padR;
  const top = 14;
  const height = top * 2 + rows.length * rowH + (rows.length - 1) * gap;

  const geometry = rows.map((cols, rowIndex) => {
    const colGap = cols.length > 1 ? 12 : 0;
    const colW = (rowW - colGap * (cols.length - 1)) / cols.length;
    return {
      y: top + rowIndex * (rowH + gap),
      cols: cols.map((_, colIndex) => ({
        x: padL + colIndex * (colW + colGap),
        w: colW,
        cx: padL + colIndex * (colW + colGap) + colW / 2,
      })),
    };
  });

  const connectors: ReactNode[] = [];
  for (let rowIndex = 1; rowIndex < geometry.length; rowIndex += 1) {
    const prev = geometry[rowIndex - 1];
    const current = geometry[rowIndex];
    const prevBottom = prev.y + rowH;
    const busY = prevBottom + gap / 2;
    const xs = current.cols.map((col) => col.cx);
    const startXs = prev.cols.map((col) => col.cx);
    const minX = Math.min(...startXs, ...xs);
    const maxX = Math.max(...startXs, ...xs);
    const key = `c-${rowIndex}`;
    connectors.push(
      <g key={key}>
        {[...new Set(startXs)].map((x) => (
          <Arrow key={`s-${x}`} d={`M ${x} ${prevBottom} L ${x} ${busY}`} marker={`url(#${markerId})`} />
        ))}
        {maxX - minX > 1 && (
          <path
            d={`M ${minX} ${busY} L ${maxX} ${busY}`}
            className="fill-none stroke-slate-400 dark:stroke-slate-500"
            strokeWidth={1.3}
          />
        )}
        {xs.map((x) => (
          <Arrow key={`e-${x}`} d={`M ${x} ${busY} L ${x} ${current.y}`} marker={`url(#${markerId})`} />
        ))}
      </g>,
    );
  }

  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="h-auto w-full" role="img">
      <defs>
        <marker id={markerId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M 0 0 L 10 5 L 0 10 z" className="fill-slate-400 dark:fill-slate-500" />
        </marker>
      </defs>
      {rows.map((cols, rowIndex) =>
        cols.map((block, colIndex) => (
          <Block
            key={`${rowIndex}-${colIndex}`}
            x={geometry[rowIndex].cols[colIndex].x}
            y={geometry[rowIndex].y}
            w={geometry[rowIndex].cols[colIndex].w}
            h={rowH}
            label={block.label}
            sub={block.sub}
            tone={block.tone}
          />
        )),
      )}
      {connectors}
      {spec.skips?.map((skip) => {
        const from = geometry[skip.from];
        const to = geometry[skip.to];
        const x = W - padR + 6;
        const fromY = from.y + rowH / 2;
        const toY = to.y + rowH / 2;
        const right = from.cols[from.cols.length - 1];
        return (
          <g key={`skip-${skip.from}-${skip.to}`}>
            <path
              d={`M ${right.x + right.w} ${fromY} L ${x} ${fromY} L ${x} ${toY} L ${right.x + right.w} ${toY}`}
              className="fill-none stroke-amber-500/80 dark:stroke-amber-300/70"
              strokeWidth={1.3}
              strokeDasharray="4 3"
            />
            <text
              x={x + 4}
              y={(fromY + toY) / 2}
              textAnchor="start"
              className="text-[9px] fill-amber-700 dark:fill-amber-300"
              transform={`rotate(90 ${x + 4} ${(fromY + toY) / 2})`}
            >
              {skip.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function MatrixDiagram({ spec }: { spec: MatrixSpec }) {
  const cell = Math.min(54, Math.floor(520 / Math.max(spec.colLabels.length, 1)));
  const gap = 3;
  const left = 118;
  const topPad = 30;
  const gridW = spec.colLabels.length * cell + (spec.colLabels.length - 1) * gap;
  const gridH = spec.rowLabels.length * cell + (spec.rowLabels.length - 1) * gap;
  const height = topPad + gridH + (spec.footnote ? 0 : 14);

  const values = spec.cells.flat().filter((value): value is number => typeof value === "number");
  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 1;
  const heatFill = (value: number | string) => {
    if (!spec.heat || typeof value !== "number" || max === min) return "";
    const ratio = (value - min) / (max - min);
    return `rgba(37, 99, 235, ${(0.08 + ratio * 0.72).toFixed(2)})`;
  };

  return (
    <svg viewBox={`0 0 ${W} ${height}`} className="h-auto w-full" role="img">
      {spec.colLabels.map((label, colIndex) => (
        <text
          key={`col-${colIndex}`}
          x={left + colIndex * (cell + gap) + cell / 2}
          y={18}
          textAnchor="middle"
          className="text-[9.5px] fill-slate-500 dark:fill-slate-400"
        >
          {label}
        </text>
      ))}
      {spec.rowLabels.map((label, rowIndex) => (
        <text
          key={`row-${rowIndex}`}
          x={left - 10}
          y={topPad + rowIndex * (cell + gap) + cell / 2 + 4}
          textAnchor="end"
          className="text-[9.5px] fill-slate-500 dark:fill-slate-400"
        >
          {label}
        </text>
      ))}
      {spec.cells.map((row, rowIndex) =>
        row.map((value, colIndex) => {
          const key = `${rowIndex}-${colIndex}`;
          const active = spec.highlight?.includes(key);
          const fill = heatFill(value);
          return (
            <g key={key}>
              <rect
                x={left + colIndex * (cell + gap)}
                y={topPad + rowIndex * (cell + gap)}
                width={cell}
                height={cell}
                rx={5}
                className={
                  active
                    ? "fill-brand-500 stroke-brand-600 dark:fill-brand-400 dark:stroke-brand-300"
                    : fill
                      ? "stroke-transparent"
                      : "fill-slate-50 stroke-slate-200 dark:fill-slate-800/60 dark:stroke-slate-700"
                }
                style={fill && !active ? { fill } : undefined}
                strokeWidth={1}
              />
              <text
                x={left + colIndex * (cell + gap) + cell / 2}
                y={topPad + rowIndex * (cell + gap) + cell / 2 + 4}
                textAnchor="middle"
                className={
                  active
                    ? "text-[10.5px] font-semibold fill-white"
                    : `text-[10.5px] font-mono ${fill && !spec.heat ? "fill-slate-700 dark:fill-slate-200" : "fill-slate-600 dark:fill-slate-300"}`
                }
              >
                {typeof value === "number" ? (Number.isInteger(value) ? value : value.toFixed(2)) : value}
              </text>
            </g>
          );
        }),
      )}
      {gridW > W - left - 20 && (
        <text x={left} y={topPad + gridH + 14} className="text-[9px] fill-slate-400">
          网格超出画布宽度时会自动缩放
        </text>
      )}
    </svg>
  );
}

function CurveDiagram({ spec }: { spec: CurveSpec }) {
  const uid = useId().replace(/:/g, "");
  const markerId = `dot-${uid}`;
  const x0 = 58;
  const x1 = W - 24;
  const y0 = 26;
  const y1 = 226;
  const px = (value: number) => x0 + (x1 - x0) * value;
  const py = (value: number) => y1 - (y1 - y0) * value;
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <svg viewBox={`0 0 ${W} 274`} className="h-auto w-full" role="img">
      <defs>
        <marker id={markerId} viewBox="0 0 8 8" refX="4" refY="4" markerWidth="6" markerHeight="6">
          <circle cx="4" cy="4" r="2.4" className="fill-brand-500" />
        </marker>
      </defs>
      {ticks.map((tick) => (
        <g key={tick}>
          <line
            x1={x0}
            y1={py(tick)}
            x2={x1}
            y2={py(tick)}
            className="stroke-slate-200 dark:stroke-slate-700"
            strokeWidth={1}
          />
          <text x={x0 - 8} y={py(tick) + 3} textAnchor="end" className="text-[9px] fill-slate-400">
            {tick}
          </text>
          <text x={px(tick)} y={y1 + 16} textAnchor="middle" className="text-[9px] fill-slate-400">
            {tick}
          </text>
        </g>
      ))}
      <line x1={x0} y1={y0 - 6} x2={x0} y2={y1} className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={1.2} />
      <line x1={x0} y1={y1} x2={x1} y2={y1} className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={1.2} />
      <text x={(x0 + x1) / 2} y={264} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
        {spec.xLabel}
      </text>
      <text
        x={14}
        y={(y0 + y1) / 2}
        textAnchor="middle"
        transform={`rotate(-90 14 ${(y0 + y1) / 2})`}
        className="text-[10px] fill-slate-500 dark:fill-slate-400"
      >
        {spec.yLabel}
      </text>
      {spec.series.map((series, index) => {
        const tone = series.tone ?? "brand";
        const points = series.points.map(([x, y]) => `${px(x)},${py(y)}`).join(" ");
        const areaPath =
          spec.area && index === 0
            ? `M ${px(series.points[0][0])} ${y1} L ${series.points
                .map(([x, y]) => `${px(x)} ${py(y)}`)
                .join(" L ")} L ${px(series.points[series.points.length - 1][0])} ${y1} Z`
            : null;
        return (
          <g key={series.label}>
            {areaPath && <path d={areaPath} className="fill-brand-500/12 dark:fill-brand-300/12" />}
            <polyline
              points={points}
              fill="none"
              strokeWidth={2}
              className={
                tone === "brand"
                  ? "stroke-brand-500 dark:stroke-brand-300"
                  : tone === "violet"
                    ? "stroke-violet-500 dark:stroke-violet-300"
                    : tone === "amber"
                      ? "stroke-amber-500 dark:stroke-amber-300"
                      : tone === "emerald"
                        ? "stroke-emerald-500 dark:stroke-emerald-300"
                        : "stroke-rose-500 dark:stroke-rose-300"
              }
              strokeLinejoin="round"
            />
            <text
              x={px(series.points[series.points.length - 1][0]) - 4}
              y={py(series.points[series.points.length - 1][1]) - 8}
              textAnchor="end"
              className="text-[9.5px] fill-slate-500 dark:fill-slate-400"
            >
              {series.label}
            </text>
          </g>
        );
      })}
      {spec.annotations?.map((item) => (
        <g key={item.label}>
          <circle cx={px(item.x)} cy={py(item.y)} r={3} className="fill-brand-500" />
          <text x={px(item.x) + 6} y={py(item.y) - 6} className="text-[9.5px] fill-brand-700 dark:fill-brand-300">
            {item.label}
          </text>
        </g>
      ))}
    </svg>
  );
}

function TimelineDiagram({ spec }: { spec: TimelineSpec }) {
  const x0 = 40;
  const x1 = W - 40;
  const axisY = 96;
  const px = (value: number) => x0 + (x1 - x0) * value;

  return (
    <svg viewBox={`0 0 ${W} 168`} className="h-auto w-full" role="img">
      <line x1={x0} y1={axisY} x2={x1} y2={axisY} className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={1.4} />
      <text x={W / 2} y={158} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
        {spec.axisLabel}
      </text>
      {spec.items.map((item, index) => {
        const tone = item.tone ?? (index % 2 === 0 ? "brand" : "violet");
        const above = index % 2 === 0;
        const labelY = above ? axisY - 26 : axisY + 34;
        return (
          <g key={item.label}>
            {item.end !== undefined ? (
              <g>
                <rect
                  x={px(item.start)}
                  y={axisY - 7}
                  width={Math.max(px(item.end) - px(item.start), 6)}
                  height={14}
                  rx={7}
                  className={BOX[tone]}
                  strokeWidth={1.2}
                />
                <line x1={px(item.start)} y1={labelY + (above ? 6 : -12)} x2={px(item.start)} y2={axisY - (above ? 8 : -8)} className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={1} strokeDasharray="3 3" />
              </g>
            ) : (
              <g>
                <circle cx={px(item.start)} cy={axisY} r={5} className={ACCENT[tone]} />
                <line
                  x1={px(item.start)}
                  y1={above ? axisY - 8 : axisY + 8}
                  x2={px(item.start)}
                  y2={labelY + (above ? 6 : -12)}
                  className="stroke-slate-300 dark:stroke-slate-600"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
              </g>
            )}
            <text
              x={px(item.start)}
              y={labelY}
              textAnchor={index === 0 ? "start" : index === spec.items.length - 1 ? "end" : "middle"}
              className={`text-[10px] font-medium ${TEXT[tone]}`}
            >
              {item.label}
            </text>
            {item.sub && (
              <text
                x={px(item.start)}
                y={labelY + (above ? -12 : 12)}
                textAnchor={index === 0 ? "start" : index === spec.items.length - 1 ? "end" : "middle"}
                className="text-[9px] fill-slate-500 dark:fill-slate-400"
              >
                {item.sub}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

function LoopDiagram({ spec }: { spec: LoopSpec }) {
  const uid = useId().replace(/:/g, "");
  const markerId = `loop-${uid}`;
  const cx = W / 2;
  const cy = 118;
  const rx = 190;
  const ry = 74;
  const nodes = spec.nodes.slice(0, 4);
  const positions = nodes.map((_, index) => {
    const angle = -Math.PI / 2 + (index * 2 * Math.PI) / nodes.length;
    return { x: cx + rx * Math.cos(angle), y: cy + ry * Math.sin(angle) };
  });

  return (
    <svg viewBox={`0 0 ${W} 236`} className="h-auto w-full" role="img">
      <defs>
        <marker id={markerId} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M 0 0 L 10 5 L 0 10 z" className="fill-slate-400 dark:fill-slate-500" />
        </marker>
      </defs>
      {positions.map((from, index) => {
        const to = positions[(index + 1) % nodes.length];
        const mx = (from.x + to.x) / 2;
        const my = (from.y + to.y) / 2;
        const bulgeX = mx + (mx - cx) * 0.28;
        const bulgeY = my + (my - cy) * 0.28;
        return (
          <Arrow
            key={`edge-${index}`}
            d={`M ${from.x} ${from.y} Q ${bulgeX} ${bulgeY} ${to.x} ${to.y}`}
            marker={`url(#${markerId})`}
          />
        );
      })}
      {nodes.map((node, index) => (
        <g key={node.label}>
          <rect
            x={positions[index].x - 78}
            y={positions[index].y - 24}
            width={156}
            height={48}
            rx={10}
            className={BOX[node.tone ?? "brand"]}
            strokeWidth={1.2}
          />
          <text x={positions[index].x} y={positions[index].y - 3} textAnchor="middle" className={`text-[10.5px] font-medium ${TEXT[node.tone ?? "brand"]}`}>
            {node.label}
          </text>
          {node.sub && (
            <text x={positions[index].x} y={positions[index].y + 12} textAnchor="middle" className="text-[9px] fill-slate-500 dark:fill-slate-400">
              {node.sub}
            </text>
          )}
        </g>
      ))}
      {spec.center && (
        <text x={cx} y={cy + 4} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
          {spec.center}
        </text>
      )}
    </svg>
  );
}

function GeoDiagram({ spec }: { spec: GeoSpec }) {
  if (spec.mode === "stereo") {
    return (
      <svg viewBox={`0 0 ${W} 250`} className="h-auto w-full" role="img">
        <line x1={120} y1={196} x2={520} y2={196} className="stroke-slate-400 dark:stroke-slate-500" strokeWidth={1.2} />
        <text x={320} y={214} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
          基线 B（两相机光心间距）
        </text>
        <circle cx={120} cy={196} r={5} className="fill-slate-600 dark:fill-slate-300" />
        <circle cx={520} cy={196} r={5} className="fill-slate-600 dark:fill-slate-300" />
        <text x={120} y={182} textAnchor="middle" className="text-[10px] fill-slate-600 dark:fill-slate-300">
          左相机
        </text>
        <text x={520} y={182} textAnchor="middle" className="text-[10px] fill-slate-600 dark:fill-slate-300">
          右相机
        </text>
        <rect x={196} y={70} width={7} height={126} rx={2} className="fill-slate-200 dark:fill-slate-700" />
        <rect x={438} y={70} width={7} height={126} rx={2} className="fill-slate-200 dark:fill-slate-700" />
        <text x={199} y={62} textAnchor="middle" className="text-[9px] fill-slate-500 dark:fill-slate-400">
          左像面
        </text>
        <text x={441} y={62} textAnchor="middle" className="text-[9px] fill-slate-500 dark:fill-slate-400">
          右像面
        </text>
        <circle cx={320} cy={48} r={6} className="fill-brand-500" />
        <text x={320} y={34} textAnchor="middle" className="text-[10px] fill-brand-700 dark:fill-brand-300">
          空间点 P
        </text>
        <line x1={320} y1={54} x2={122} y2={192} className="stroke-brand-400/70 dark:stroke-brand-300/60" strokeDasharray="4 3" strokeWidth={1.2} />
        <line x1={320} y1={54} x2={518} y2={192} className="stroke-brand-400/70 dark:stroke-brand-300/60" strokeDasharray="4 3" strokeWidth={1.2} />
        <circle cx={199} cy={126} r={4} className="fill-brand-600 dark:fill-brand-300" />
        <circle cx={441} cy={126} r={4} className="fill-brand-600 dark:fill-brand-300" />
        <text x={199} y={144} textAnchor="middle" className="text-[9px] fill-brand-700 dark:fill-brand-300">
          x_left
        </text>
        <text x={441} y={144} textAnchor="middle" className="text-[9px] fill-brand-700 dark:fill-brand-300">
          x_right
        </text>
        <line x1={199} y1={164} x2={441} y2={164} className="stroke-amber-500 dark:stroke-amber-300" strokeDasharray="3 2" strokeWidth={1.2} />
        <text x={320} y={158} textAnchor="middle" className="text-[9.5px] fill-amber-700 dark:fill-amber-300">
          视差 d = x_left − x_right
        </text>
        <text x={320} y={238} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
          Z = f · B / d：视差越小，深度越远
        </text>
      </svg>
    );
  }

  return (
    <svg viewBox={`0 0 ${W} 250`} className="h-auto w-full" role="img">
      <rect x={56} y={40} width={230} height={130} rx={6} className="fill-slate-50 stroke-slate-300 dark:fill-slate-800/60 dark:stroke-slate-600" />
      <rect x={354} y={40} width={230} height={130} rx={6} className="fill-slate-50 stroke-slate-300 dark:fill-slate-800/60 dark:stroke-slate-600" />
      <text x={171} y={30} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
        左图
      </text>
      <text x={469} y={30} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
        右图
      </text>
      <line x1={70} y1={150} x2={280} y2={88} className="stroke-amber-500 dark:stroke-amber-300" strokeWidth={1.4} />
      <line x1={366} y1={156} x2={576} y2={94} className="stroke-amber-500 dark:stroke-amber-300" strokeWidth={1.4} />
      <text x={262} y={80} textAnchor="end" className="text-[9px] fill-amber-700 dark:fill-amber-300">
        极线
      </text>
      <text x={560} y={86} textAnchor="end" className="text-[9px] fill-amber-700 dark:fill-amber-300">
        对应极线
      </text>
      <circle cx={148} cy={124} r={5} className="fill-brand-500" />
      <circle cx={452} cy={130} r={5} className="fill-brand-500" />
      <text x={148} y={112} textAnchor="middle" className="text-[9.5px] fill-brand-700 dark:fill-brand-300">
        p_L
      </text>
      <text x={452} y={118} textAnchor="middle" className="text-[9.5px] fill-brand-700 dark:fill-brand-300">
        p_R（必在此线上）
      </text>
      <circle cx={171} cy={206} r={5} className="fill-slate-600 dark:fill-slate-300" />
      <circle cx={469} cy={206} r={5} className="fill-slate-600 dark:fill-slate-300" />
      <text x={171} y={224} textAnchor="middle" className="text-[9.5px] fill-slate-600 dark:fill-slate-300">
        O_L
      </text>
      <text x={469} y={224} textAnchor="middle" className="text-[9.5px] fill-slate-600 dark:fill-slate-300">
        O_R
      </text>
      <line x1={148} y1={128} x2={171} y2={202} className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeDasharray="3 3" strokeWidth={1} />
      <line x1={452} y1={134} x2={469} y2={202} className="stroke-slate-400/70 dark:stroke-slate-500/70" strokeDasharray="3 3" strokeWidth={1} />
      <text x={320} y={242} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
        对应点只能落在极线上：二维搜索 → 一维搜索
      </text>
    </svg>
  );
}

function ScatterDiagram({ spec }: { spec: ScatterSpec }) {
  const x0 = 44;
  const x1 = W - 20;
  const y0 = 22;
  const y1 = 218;
  const px = (value: number) => x0 + (x1 - x0) * value;
  const py = (value: number) => y1 - (y1 - y0) * value;
  return (
    <svg viewBox={`0 0 ${W} 244`} className="h-auto w-full" role="img">
      <line x1={x0} y1={y1} x2={x1} y2={y1} className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={1.2} />
      <line x1={x0} y1={y0} x2={x0} y2={y1} className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={1.2} />
      {spec.xLabel && (
        <text x={(x0 + x1) / 2} y={236} textAnchor="middle" className="text-[10px] fill-slate-500 dark:fill-slate-400">
          {spec.xLabel}
        </text>
      )}
      {spec.clusters.map((cluster) => {
        const tone = cluster.tone ?? "brand";
        const centroid = cluster.points.reduce(
          (acc, [x, y]) => ({ x: acc.x + x / cluster.points.length, y: acc.y + y / cluster.points.length }),
          { x: 0, y: 0 },
        );
        return (
          <g key={cluster.label}>
            {cluster.points.map(([x, y], index) =>
              cluster.marker === "cross" ? (
                <g key={index} className="stroke-rose-500 dark:stroke-rose-300" strokeWidth={1.6}>
                  <line x1={px(x) - 4} y1={py(y) - 4} x2={px(x) + 4} y2={py(y) + 4} />
                  <line x1={px(x) + 4} y1={py(y) - 4} x2={px(x) - 4} y2={py(y) + 4} />
                </g>
              ) : (
                <circle key={index} cx={px(x)} cy={py(y)} r={3.6} className={ACCENT[tone]} opacity={0.85} />
              ),
            )}
            <text
              x={px(centroid.x)}
              y={py(centroid.y) - 14}
              textAnchor="middle"
              className={`text-[9.5px] ${TEXT[tone]}`}
            >
              {cluster.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/** 示意图渲染入口：按 kind 分派到具体原语。 */
export default function Diagram({ spec }: { spec: DiagramSpec }) {
  switch (spec.kind) {
    case "stack":
      return <StackDiagram spec={spec} />;
    case "matrix":
      return <MatrixDiagram spec={spec} />;
    case "curve":
      return <CurveDiagram spec={spec} />;
    case "timeline":
      return <TimelineDiagram spec={spec} />;
    case "loop":
      return <LoopDiagram spec={spec} />;
    case "geo":
      return <GeoDiagram spec={spec} />;
    case "scatter":
      return <ScatterDiagram spec={spec} />;
    default:
      return null;
  }
}
