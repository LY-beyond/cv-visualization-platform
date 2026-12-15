import { useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow } from "./shared/labUi";
import {
  DECODE_SIZE,
  LATENT_MAX,
  LATENT_MIN,
  interpolate,
  latentGrid,
  type DecodeMode,
  type Latent,
} from "./gen/vae";

const STEPS = 9;
/** 每格 8×8 显示单元 + 1 单元间隙。 */
const TILE = 9;
const BOARD = STEPS * TILE;

const PRESETS: { id: string; label: string; z: Latent }[] = [
  { id: "a", label: "潜点 A（−1.5, −1.2）", z: { z1: -1.5, z2: -1.2 } },
  { id: "b", label: "潜点 B（1.4, −1.0）", z: { z1: 1.4, z2: -1.0 } },
  { id: "c", label: "潜点 C（−1.2, 1.5）", z: { z1: -1.2, z2: 1.5 } },
  { id: "d", label: "潜点 D（1.3, 1.4）", z: { z1: 1.3, z2: 1.4 } },
  { id: "o", label: "潜点 O（0, 0）", z: { z1: 0, z2: 0 } },
  { id: "e", label: "潜点 E（0.2, −1.8）", z: { z1: 0.2, z2: -1.8 } },
];

const MODES: { value: DecodeMode; label: string }[] = [
  { value: "vae", label: "VAE 潜空间" },
  { value: "ae", label: "AE 潜空间" },
];

function gray(value: number): string {
  const level = Math.round(Math.max(0, Math.min(1, value)) * 255);
  return `rgb(${level}, ${level}, ${level})`;
}

/** 16×16 → size×size 的块均值降采样，仅用于网格缩略图。 */
function downsample(image: number[][], size: number): number[][] {
  const step = image.length / size;
  return Array.from({ length: size }, (_, row) =>
    Array.from({ length: size }, (_, col) => {
      let sum = 0;
      let count = 0;
      for (let y = Math.floor(row * step); y < Math.floor((row + 1) * step); y += 1) {
        for (let x = Math.floor(col * step); x < Math.floor((col + 1) * step); x += 1) {
          sum += image[y][x];
          count += 1;
        }
      }
      return count ? sum / count : 0;
    }),
  );
}

function ImageBlocks({ image, size }: { image: number[][]; size: number }) {
  const small = downsample(image, size);
  return (
    <>
      {small.map((row, y) =>
        row.map((value, x) => (
          <rect key={`${y}-${x}`} x={x} y={y} width={1} height={1} fill={gray(value)} />
        )),
      )}
    </>
  );
}

function FramePreview({ image, caption, active }: { image: number[][]; caption: string; active?: boolean }) {
  return (
    <div
      className={`overflow-hidden rounded-md border ${
        active
          ? "border-brand-400 ring-1 ring-brand-300 dark:border-brand-500 dark:ring-brand-700"
          : "border-slate-200 dark:border-slate-700"
      }`}
    >
      <svg viewBox={`0 0 ${DECODE_SIZE} ${DECODE_SIZE}`} className="block w-full" role="img" aria-label={caption}>
        <ImageBlocks image={image} size={DECODE_SIZE} />
      </svg>
      <p className="py-0.5 text-center text-[9px] text-slate-400">{caption}</p>
    </div>
  );
}

function meanAdjacentDiff(cells: { image: number[][] }[], steps: number): number {
  let total = 0;
  let pairs = 0;
  for (let row = 0; row < steps; row += 1) {
    for (let col = 0; col < steps; col += 1) {
      const index = row * steps + col;
      const current = cells[index].image;
      const neighbours = [
        col + 1 < steps ? cells[index + 1].image : null,
        row + 1 < steps ? cells[index + steps].image : null,
      ];
      neighbours.forEach((neighbour) => {
        if (!neighbour) return;
        let sum = 0;
        let count = 0;
        current.forEach((line, y) => {
          line.forEach((value, x) => {
            sum += Math.abs(value - neighbour[y][x]);
            count += 1;
          });
        });
        total += sum / count;
        pairs += 1;
      });
    }
  }
  return pairs ? total / pairs : 0;
}

export function VaeLab({ meta }: { meta: CaseMeta }) {
  const [mode, setMode] = useState<DecodeMode>("vae");
  const [t, setT] = useState(0.5);
  const [idA, setIdA] = useState("a");
  const [idB, setIdB] = useState("d");

  const zA = (PRESETS.find((item) => item.id === idA) ?? PRESETS[0]).z;
  const zB = (PRESETS.find((item) => item.id === idB) ?? PRESETS[3]).z;

  const grid = useMemo(() => latentGrid({ mode, steps: STEPS }), [mode]);
  const diff = useMemo(() => meanAdjacentDiff(grid, STEPS), [grid]);
  // 网格缩略图元素只依赖 mode，单独缓存，避免拖动 t 时重复协调 5000+ 个格子
  const gridTiles = useMemo(
    () =>
      grid.map((cell, index) => {
        const row = Math.floor(index / STEPS);
        const col = index % STEPS;
        return (
          <g key={`${row}-${col}`} transform={`translate(${col * TILE} ${row * TILE})`}>
            <ImageBlocks image={cell.image} size={TILE - 1} />
          </g>
        );
      }),
    [grid],
  );
  const current = useMemo(() => interpolate(zA, zB, t, mode), [zA, zB, t, mode]);
  const frames = useMemo(
    () => [0, 0.25, 0.5, 0.75, 1].map((value) => interpolate(zA, zB, value, mode)),
    [zA, zB, mode],
  );

  const project = (z: Latent) => ({
    x: 8 + ((z.z1 - LATENT_MIN) / (LATENT_MAX - LATENT_MIN)) * 84,
    y: 92 - ((z.z2 - LATENT_MIN) / (LATENT_MAX - LATENT_MIN)) * 84,
  });
  const cellOf = (z: Latent) => ({
    col: ((z.z1 - LATENT_MIN) / (LATENT_MAX - LATENT_MIN)) * (STEPS - 1),
    row: ((LATENT_MAX - z.z2) / (LATENT_MAX - LATENT_MIN)) * (STEPS - 1),
  });

  const markers = [
    { z: zA, mark: "A", tone: "stroke-emerald-400" },
    { z: zB, mark: "B", tone: "stroke-violet-400" },
  ];

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        课件对应小节：自编码器 → 变分自编码器 → 潜空间插值。下面 2 维潜空间里的每一格都由本页的示意解码器真实计算
        （4 个低频基函数的加权和，权重由 z 经 tanh 映射）；AE 模式换成 12 个固定记忆潜点的最近邻查询，
        用来复现「AE 潜空间不连续、插值破碎」的现象。这是教学示意解码器，不是训练好的 VAE。
      </p>

      <div className="grid gap-3 lg:grid-cols-2">
        <LabPanel
          title="潜空间网格 9×9"
          hint="每格是对应 z 的解码结果（缩略图按 2×2 均值降采样到 8×8 显示）。横轴 z₁、纵轴 z₂，范围 [−2, 2]。"
        >
          <svg
            viewBox={`0 0 ${BOARD} ${BOARD}`}
            className="block w-full rounded-lg border border-slate-200 bg-white dark:border-slate-700 dark:bg-slate-900"
            role="img"
            aria-label={`${mode === "vae" ? "VAE" : "AE"} 潜空间 9×9 网格缩略图`}
          >
            {gridTiles}
            {markers.map((marker) => {
              const cell = cellOf(marker.z);
              return (
                <g key={marker.mark}>
                  <rect
                    x={cell.col * TILE - 0.8}
                    y={cell.row * TILE - 0.8}
                    width={TILE + 0.6}
                    height={TILE + 0.6}
                    fill="none"
                    className={marker.tone}
                    strokeWidth={0.9}
                  />
                  <text x={cell.col * TILE + 1.2} y={cell.row * TILE + 3.4} fontSize={3} className="fill-white">
                    {marker.mark}
                  </text>
                </g>
              );
            })}
            <circle
              cx={cellOf(current.z).col * TILE + (TILE - 1) / 2}
              cy={cellOf(current.z).row * TILE + (TILE - 1) / 2}
              r={1.2}
              className="fill-rose-400"
            />
          </svg>
          <div className="mt-1 flex items-center justify-between text-[10px] text-slate-400">
            <span>z₁ = −2</span>
            <span>z₁ = 2</span>
          </div>
          <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
            相邻格平均像素差异：<b className="text-slate-600 dark:text-slate-300">{diff.toFixed(4)}</b>
            （VAE 相邻格平滑过渡，AE 在记忆格边界处突变，因此该值明显更大）。
          </p>
        </LabPanel>

        <div className="space-y-3">
          <LabPanel title="模式与插值控制">
            <div className="space-y-3">
              <Segmented options={MODES} value={mode} onChange={setMode} label="解码器类型" />
              <div className="grid grid-cols-2 gap-2">
                <label className="text-[11px] text-slate-500 dark:text-slate-400">
                  起点
                  <select
                    value={idA}
                    onChange={(event) => setIdA(event.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    {PRESETS.map((preset) => (
                      <option key={preset.id} value={preset.id}>
                        {preset.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="text-[11px] text-slate-500 dark:text-slate-400">
                  终点
                  <select
                    value={idB}
                    onChange={(event) => setIdB(event.target.value)}
                    className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                  >
                    {PRESETS.map((preset) => (
                      <option key={preset.id} value={preset.id}>
                        {preset.label}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <SliderRow
                label="插值系数 t"
                value={t}
                min={0}
                max={1}
                step={0.01}
                onChange={setT}
                hint="z(t) = (1 − t)·z_A + t·z_B，逐点解码；t=0 与 t=1 分别等于两个潜点的直接解码结果。"
              />
            </div>
          </LabPanel>

          <LabPanel title="插值路径与当前帧">
            <div className="grid grid-cols-[minmax(0,104px)_minmax(0,1fr)] gap-2">
              <div>
                <FramePreview image={current.image} caption={`当前 t=${current.t.toFixed(2)}`} active />
              </div>
              <svg viewBox="0 0 100 100" className="w-full rounded-lg bg-slate-50 dark:bg-slate-800/40" role="img" aria-label="潜空间插值路径">
                <rect x={8} y={8} width={84} height={84} fill="none" className="stroke-slate-300 dark:stroke-slate-600" strokeWidth={0.6} />
                <line x1={8} y1={50} x2={92} y2={50} className="stroke-slate-200 dark:stroke-slate-700" strokeWidth={0.4} strokeDasharray="2 2" />
                <line x1={50} y1={8} x2={50} y2={92} className="stroke-slate-200 dark:stroke-slate-700" strokeWidth={0.4} strokeDasharray="2 2" />
                <line
                  x1={project(zA).x}
                  y1={project(zA).y}
                  x2={project(zB).x}
                  y2={project(zB).y}
                  className="stroke-brand-400"
                  strokeWidth={1}
                />
                <circle cx={project(zA).x} cy={project(zA).y} r={2.2} className="fill-emerald-500" />
                <circle cx={project(zB).x} cy={project(zB).y} r={2.2} className="fill-violet-500" />
                <circle cx={project(current.z).x} cy={project(current.z).y} r={2.6} className="fill-rose-400" />
                <text x={project(zA).x + 2.6} y={project(zA).y - 1.6} fontSize={5} className="fill-slate-500 dark:fill-slate-300">
                  A
                </text>
                <text x={project(zB).x + 2.6} y={project(zB).y - 1.6} fontSize={5} className="fill-slate-500 dark:fill-slate-300">
                  B
                </text>
                <text x={50} y={98} textAnchor="middle" fontSize={4.5} className="fill-slate-400">
                  z₁
                </text>
              </svg>
            </div>

            <div className="mt-2 grid grid-cols-5 gap-1.5">
              {frames.map((frame) => (
                <FramePreview
                  key={frame.t}
                  image={frame.image}
                  caption={`t=${frame.t.toFixed(2)}`}
                  active={Math.abs(frame.t - current.t) < 0.13}
                />
              ))}
            </div>
            <p className="mt-1.5 text-[10px] leading-relaxed text-slate-400">
              当前 z = ({current.z.z1.toFixed(2)}, {current.z.z2.toFixed(2)})；相邻中间帧的差异越小，说明潜空间在该方向越连续。
            </p>
          </LabPanel>
        </div>
      </div>

      <LabPanel title="VAE 能插值、AE 插值破碎的原因">
        <div className="grid gap-3 lg:grid-cols-2">
          <div className="rounded-lg bg-gradient-to-br from-brand-50/70 to-white px-3 py-2 dark:from-brand-900/20 dark:to-slate-900/20">
            <p className="text-[11px] font-semibold text-brand-700 dark:text-brand-300">VAE：编码器输出分布</p>
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              编码器对每个样本输出均值 μ 与方差 σ²，训练时从分布中采样并加 KL 正则，把整个潜空间的一小块区域都绑定到「可解码」的区域。
              于是两个潜点之间的任意 z 都落在被训练过的分布内，解码结果随 z 连续变化，插值就是平滑过渡。
            </p>
          </div>
          <div className="rounded-lg bg-gradient-to-br from-amber-50/70 to-white px-3 py-2 dark:from-amber-900/20 dark:to-slate-900/20">
            <p className="text-[11px] font-semibold text-amber-700 dark:text-amber-300">AE：只记住训练样本</p>
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              普通自编码器没有分布约束，解码器只需要在训练样本对应的那些孤立潜点附近正确即可。
              两点之间的空白区域没有训练信号，插值时解码器只能给出记忆原型的拼凑或均值灰图，
              表现为块状破碎、对比度骤降——本页 AE 模式就是用最近邻记忆 + 破碎程度来复现这一现象。
            </p>
          </div>
        </div>
      </LabPanel>
    </CaseFrame>
  );
}

export default VaeLab;
