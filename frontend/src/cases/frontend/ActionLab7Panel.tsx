import { useMemo, useState } from "react";
import { Link } from "react-router-dom";

import type { CaseMeta } from "../../api/types";
import { lab7 } from "../../data/labs/lab7";
import { motionFrames } from "../../data/labs/lab7Motion";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, Stat } from "./shared/labUi";

type ViewMode = "fps" | "i3d" | "flow" | "track" | "pose";

interface BarData {
  categories: string[];
  series: { name: string; values: number[] }[];
  unit?: string;
}

interface TableData {
  columns: string[];
  rows: (string | number)[][];
}

function chartBySection<T>(sectionId: string): T | undefined {
  return lab7.charts.find((chart) => chart.sectionId === sectionId)?.data as T | undefined;
}

function Table({ data }: { data: TableData }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-[11px]">
        <thead className="text-slate-400">
          <tr>
            {data.columns.map((column) => (
              <th key={column} className="whitespace-nowrap py-1 pr-3 font-medium">
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="text-slate-600 dark:text-slate-300">
          {data.rows.map((row, index) => (
            <tr key={index} className="border-t border-slate-100 dark:border-slate-800">
              {row.map((cell, cellIndex) => (
                <td key={cellIndex} className="whitespace-nowrap py-1 pr-3 font-mono">
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function GroupedBars({ data }: { data: BarData }) {
  const max = Math.max(...data.series.flatMap((series) => series.values), 1);
  return (
    <div className="space-y-2">
      {data.categories.map((category, index) => (
        <div key={category} className="grid grid-cols-[88px_1fr] items-center gap-2">
          <span className="truncate text-[10px] text-slate-500 dark:text-slate-400">{category}</span>
          <div className="space-y-0.5">
            {data.series.map((series, seriesIndex) => {
              const value = series.values[index] ?? 0;
              return (
                <div key={series.name} className="flex items-center gap-1.5">
                  <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className={seriesIndex === 0 ? "h-full rounded-full bg-brand-500" : "h-full rounded-full bg-violet-500/80"}
                      style={{ width: `${(value / max) * 100}%` }}
                    />
                  </div>
                  <span className="w-12 text-right font-mono text-[10px] text-slate-500 dark:text-slate-400">
                    {value > 0 ? value.toFixed(value < 10 ? 1 : 0) : "—"}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      ))}
      <div className="flex gap-3 pt-1 text-[10px] text-slate-400">
        {data.series.map((series, index) => (
          <span key={series.name} className="flex items-center gap-1">
            <span className={`inline-block h-2 w-2 rounded-full ${index === 0 ? "bg-brand-500" : "bg-violet-500/80"}`} />
            {series.name}
          </span>
        ))}
        {data.unit && <span>单位：{data.unit}</span>}
      </div>
    </div>
  );
}

function FlowChart() {
  const sampled = useMemo(() => motionFrames.filter((_, index) => index % 7 === 0), []);
  const maxMean = Math.max(...motionFrames.map((item) => item.meanMagnitude));
  const maxMax = Math.max(...motionFrames.map((item) => item.maxMagnitude));
  const path = (key: "meanMagnitude" | "maxMagnitude", peak: number) =>
    sampled
      .map((item, index) => {
        const x = (index / (sampled.length - 1)) * 600;
        const y = 110 - (item[key] / peak) * 96;
        return `${index === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <div>
      <svg viewBox="0 0 600 120" className="h-auto w-full" role="img" aria-label="光流运动强度逐帧曲线">
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
          <line
            key={tick}
            x1={0}
            y1={110 - tick * 96}
            x2={600}
            y2={110 - tick * 96}
            className="stroke-slate-200 dark:stroke-slate-700"
            strokeWidth={1}
          />
        ))}
        <path d={path("maxMagnitude", maxMax)} fill="none" strokeWidth={1.6} className="stroke-amber-500 dark:stroke-amber-300" />
        <path d={path("meanMagnitude", maxMean)} fill="none" strokeWidth={1.6} className="stroke-brand-500 dark:stroke-brand-300" />
      </svg>
      <div className="mt-1 flex flex-wrap gap-3 text-[10px] text-slate-400">
        <span className="flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-brand-500" />
          mean_magnitude（峰值 {maxMean.toFixed(2)}）
        </span>
        <span className="flex items-center gap-1">
          <span className="inline-block h-2 w-2 rounded-full bg-amber-500" />
          max_magnitude（峰值 {maxMax.toFixed(2)}）
        </span>
        <span>共 {motionFrames.length} 帧（795 帧输入 → 794 帧光流）</span>
      </div>
    </div>
  );
}

const TABS: { value: ViewMode; label: string }[] = [
  { value: "fps", label: "处理速度" },
  { value: "i3d", label: "I3D 识别" },
  { value: "flow", label: "光流" },
  { value: "track", label: "多目标跟踪" },
  { value: "pose", label: "姿态与关节点" },
];

export default function ActionLab7Panel({ meta }: { meta: CaseMeta }) {
  const [view, setView] = useState<ViewMode>("fps");

  const fps = chartBySection<BarData>("summary");
  const i3d = chartBySection<TableData>("i3d");
  const jointKalman = chartBySection<BarData>("jointkalman");
  const deepsort = chartBySection<TableData>("deepsort");

  return (
    <CaseFrame meta={meta}>
      <p className="rounded-lg bg-slate-50 px-3 py-2 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
        本章没有可下载的动作数据集，下面的数字来自《计算机视觉实验七_完整实验报告》与 exp7_results 原始输出（summary.json / predictions.json / motion.csv / tracks.csv），
        与实验档案 <Link to="/labs/lab7" className="text-brand-600 underline dark:text-brand-300">实验七 · 人体姿态识别、行为识别与时序跟踪</Link> 同源，未做任何修改。
      </p>

      <Segmented options={TABS} value={view} onChange={setView} label="实验七结果视图" />

      {view === "fps" && (
        <LabPanel title="七个子实验处理速度（FPS）" hint="GPU 与 CPU 条目分开统计；OpenPose 为 CPU 原生程序，因此与 GPU 方案差距约 20 倍。">
          {fps ? <GroupedBars data={fps} /> : <p className="text-[11px] text-slate-400">数据缺失</p>}
        </LabPanel>
      )}

      {view === "i3d" && (
        <LabPanel title="I3D · Kinetics-400 两组视频 Top-5" hint="archery 与 throwing axe 相差约 9 个数量级；basketball 前两名只差 0.548——softmax 分数是单次判断，不是数据集准确率。">
          {i3d ? <Table data={i3d} /> : <p className="text-[11px] text-slate-400">数据缺失</p>}
        </LabPanel>
      )}

      {view === "flow" && (
        <LabPanel
          title="Farneback 稠密光流：逐帧运动强度"
          hint="报告正文写峰值 17.6（帧 300 采样点），CSV 全局峰值为 44.96——这里以 CSV 原始数据为准。"
        >
          <FlowChart />
          <div className="mt-2 grid grid-cols-3 gap-1.5">
            <Stat label="帧数" value={motionFrames.length} />
            <Stat label="mean 均值" value={(motionFrames.reduce((sum, item) => sum + item.meanMagnitude, 0) / motionFrames.length).toFixed(2)} />
            <Stat label="max 峰值" value={Math.max(...motionFrames.map((item) => item.maxMagnitude)).toFixed(2)} />
          </div>
        </LabPanel>
      )}

      {view === "track" && (
        <div className="space-y-3">
          <LabPanel
            title="Deep SORT 最长存活轨迹 Top-5"
            hint="unique_track_ids=31 不等于画面人数：超过 max_age=30 的遮挡/离场重入会换新 ID。"
          >
            {deepsort ? <Table data={deepsort} /> : <p className="text-[11px] text-slate-400">数据缺失</p>}
          </LabPanel>
          <LabPanel title="关节点卡尔曼滤波前后抖动" hint="抖动定义为帧间位移均值；平滑必然带来滞后，快速运动的腕/踝更明显。">
            {jointKalman ? <GroupedBars data={jointKalman} /> : <p className="text-[11px] text-slate-400">数据缺失</p>}
          </LabPanel>
        </div>
      )}

      {view === "pose" && (
        <div className="space-y-3">
          <LabPanel title="两种姿态估计范式的取舍" hint="数据取自实验七练习一/二（报告 表 1-1、表 2-1）。">
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <div className="rounded-lg border border-slate-200 p-2 dark:border-slate-700">
                <p className="font-semibold text-slate-700 dark:text-slate-200">AlphaPose（自顶向下）</p>
                <ul className="mt-1 space-y-0.5 text-slate-500 dark:text-slate-400">
                  <li>· YOLOv5s 检测 → FastPose ResNet50</li>
                  <li>· COCO-17 关键点</li>
                  <li>· 视频 205 帧 12.887s ≈ 15.9 FPS</li>
                  <li>· 失败：遮挡漏检来自热图弱；整人无骨架来自检测框缺失</li>
                </ul>
              </div>
              <div className="rounded-lg border border-slate-200 p-2 dark:border-slate-700">
                <p className="font-semibold text-slate-700 dark:text-slate-200">OpenPose（自底向上）</p>
                <ul className="mt-1 space-y-0.5 text-slate-500 dark:text-slate-400">
                  <li>· 部位检测 + 关联，BODY_25</li>
                  <li>· 25 点含脚趾/脚跟</li>
                  <li>· CPU 原生程序 ≈ 0.71 FPS</li>
                  <li>· 点数多 ≠ 精度高：标注体系不同</li>
                </ul>
              </div>
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              关节点序列可以直接作为动作识别的输入（姿态驱动路线）：每关节独立卡尔曼滤波后，左腕抖动从 5.39 降到 2.76（平滑比 0.51），
              再按滑窗统计关节角度与相对躯干幅度即可分类动作——这正是本章「姿态驱动」知识块对应的工程链路。
            </p>
          </LabPanel>
          <div className="flex flex-wrap gap-2">
            <Link to="/chapters/ch10/case/pose_lab" className="rounded-lg bg-brand-600 px-3 py-1.5 text-[11px] font-medium text-white hover:bg-brand-700">
              打开 MoveNet 姿态实验室 →
            </Link>
            <Link
              to="/chapters/ch7/case/tracking_kalman"
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-[11px] text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
            >
              卡尔曼滤波跟踪案例 →
            </Link>
            <Link
              to="/labs/lab7"
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-[11px] text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300"
            >
              实验七完整档案 →
            </Link>
          </div>
        </div>
      )}

      <p className="text-[10px] leading-relaxed text-slate-400 dark:text-slate-500">
        数据来源：实验七报告 表 1-1 ~ 表 7-2；exp7_results 03_i3d/predictions.json、04_optical_flow/motion.csv、07_deepsort/tracks.csv。
      </p>
    </CaseFrame>
  );
}
