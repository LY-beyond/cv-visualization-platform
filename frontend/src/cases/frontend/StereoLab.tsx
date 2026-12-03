/**
 * 双目立体匹配实验室：驱动后端块匹配，展示视差图、有效掩码、深度图与探针代价曲线。
 * 复用 block_matching 后端案例；真实双目输入必须已校正，且不提供真值误差。
 */

import { useEffect, useRef, useState } from "react";

import { api } from "../../api/client";
import type { CaseMeta, CaseOutput } from "../../api/types";
import CaseResult from "../CaseResult";
import CaseFrame from "../CaseFrame";
import { LabPanel, Segmented, SliderRow } from "./shared/labUi";

const readAsDataUrl = (file: File) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.readAsDataURL(file);
  });

export default function StereoLab({ meta }: { meta: CaseMeta }) {
  const runIdRef = useRef(0);
  const [leftImage, setLeftImage] = useState<string | null>(null);
  const [rightImage, setRightImage] = useState<string | null>(null);
  const [leftName, setLeftName] = useState("合成双目");
  const [rightName, setRightName] = useState("合成双目");

  const [method, setMethod] = useState<"block" | "sgbm">("block");
  const [cost, setCost] = useState<"SAD" | "SSD" | "NCC">("SAD");
  const [window, setWindow] = useState(7);
  const [disparity, setDisparity] = useState(48);
  const [uniqueness, setUniqueness] = useState(10);
  const [vShift, setVShift] = useState(0);
  const [noise, setNoise] = useState(0.3);
  const [focal, setFocal] = useState(600);
  const [baseline, setBaseline] = useState(0.12);
  const [probeX, setProbeX] = useState(0.35);
  const [probeY, setProbeY] = useState(0.5);
  const [median, setMedian] = useState(true);

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [output, setOutput] = useState<CaseOutput | null>(null);

  const run = async () => {
    const runId = runIdRef.current + 1;
    runIdRef.current = runId;
    setRunning(true);
    setError(null);
    try {
      const result = await api.cases.execute("block_matching", {
        params: {
          method, cost, window, disparity_range: disparity, noise, focal, baseline,
          uniqueness, v_shift: vShift, probe_x: probeX, probe_y: probeY, median,
        },
        inputs: leftImage && rightImage ? { left: leftImage, right: rightImage } : null,
      });
      if (runIdRef.current === runId) setOutput(result);
    } catch (cause) {
      if (runIdRef.current === runId) {
        setError(cause instanceof Error ? cause.message : "双目匹配失败");
      }
    } finally {
      if (runIdRef.current === runId) setRunning(false);
    }
  };

  useEffect(() => {
    void run();
    // 首次进入自动运行一次合成场景
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const upload = async (file: File, side: "left" | "right") => {
    const url = await readAsDataUrl(file);
    if (side === "left") {
      setLeftImage(url);
      setLeftName(file.name);
    } else {
      setRightImage(url);
      setRightName(file.name);
    }
  };

  const clearInputs = () => {
    setLeftImage(null);
    setRightImage(null);
    setLeftName("合成双目");
    setRightName("合成双目");
  };

  const real = Boolean(leftImage && rightImage);

  return (
    <CaseFrame meta={meta}>
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <div className="space-y-3">
          <LabPanel title="匹配参数">
            <div className="space-y-2.5">
              <Segmented<"block" | "sgbm">
                label="匹配方法"
                value={method}
                onChange={setMethod}
                options={[
                  { value: "block", label: "块匹配" },
                  { value: "sgbm", label: "SGBM" },
                ]}
              />
              {method === "block" ? (
                <Segmented<"SAD" | "SSD" | "NCC">
                  label="代价函数"
                  value={cost}
                  onChange={setCost}
                  options={[
                    { value: "SAD", label: "SAD" },
                    { value: "SSD", label: "SSD" },
                    { value: "NCC", label: "NCC" },
                  ]}
                />
              ) : (
                <SliderRow label="唯一性阈值" value={uniqueness} min={5} max={30} step={1} onChange={setUniqueness} suffix="%" hint="最优代价需比次优低该比例" />
              )}
              <SliderRow label="窗口大小" value={window} min={3} max={9} onChange={setWindow} hint="仅支持奇数窗口" />
              <SliderRow label="视差范围" value={disparity} min={16} max={96} step={8} onChange={setDisparity} />
              <SliderRow label="右图垂直错位" value={vShift} min={0} max={6} onChange={setVShift} suffix=" px" hint="大于 0 表示未校正，用来看极线约束被破坏后的退化" />
              <SliderRow label="合成噪声 σ" value={noise} min={0} max={1.2} step={0.1} onChange={setNoise} hint="仅合成场景生效" />
              <SliderRow label="焦距 f（像素）" value={focal} min={200} max={1500} step={50} onChange={setFocal} />
              <SliderRow label="基线 B（米）" value={baseline} min={0.02} max={0.6} step={0.02} onChange={setBaseline} />
              <SliderRow label="探针横坐标" value={probeX} min={0.02} max={0.98} step={0.01} onChange={setProbeX} />
              <SliderRow label="探针纵坐标" value={probeY} min={0.02} max={0.98} step={0.01} onChange={setProbeY} />
              <label className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
                <input type="checkbox" checked={median} onChange={(event) => setMedian(event.target.checked)} className="h-3 w-3" />
                中值滤波
              </label>
            </div>
          </LabPanel>

          <LabPanel title="双目输入" hint="上传时必须使用已校正、同一场景的左右图；不提供真值误差">
            <div className="space-y-2">
              {[
                { label: "左图", name: leftName, side: "left" as const },
                { label: "右图", name: rightName, side: "right" as const },
              ].map((item) => (
                <label key={item.label} className="block cursor-pointer rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 hover:border-brand-300 dark:border-slate-700 dark:text-slate-300">
                  {item.label}：{item.name}
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(event) => {
                      const file = event.target.files?.[0];
                      if (file) void upload(file, item.side);
                      event.currentTarget.value = "";
                    }}
                  />
                </label>
              ))}
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={running}
                  onClick={() => void run()}
                  className="flex-1 rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-medium text-white disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {running ? "计算中…" : "运行块匹配"}
                </button>
                <button type="button" onClick={clearInputs} className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300">
                  重置
                </button>
              </div>
              {error && <p role="alert" className="text-[11px] text-rose-600">{error}</p>}
              <p className="text-[10px] leading-relaxed text-slate-400">
                {real
                  ? "真实双目：仅报告有效视差占比与左右一致性；深度依赖你填写的焦距与基线。"
                  : "合成双目：彩色分层区域带已知真值，可观察平均绝对误差随参数的变化。"}
              </p>
            </div>
          </LabPanel>
        </div>

        <div className="min-w-0 space-y-3">
          {output ? (
            <CaseResult output={output} caseId="block_matching" caseName={meta.name} />
          ) : (
            <div className="flex h-60 items-center justify-center rounded-xl border border-dashed border-slate-200 text-xs text-slate-400 dark:border-slate-700">
              {running ? "正在运行后端块匹配…" : "暂无结果，点击运行块匹配。"}
            </div>
          )}
        </div>
      </div>
    </CaseFrame>
  );
}
