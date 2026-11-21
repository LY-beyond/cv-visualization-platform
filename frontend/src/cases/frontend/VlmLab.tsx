import { useCallback, useEffect, useMemo, useState } from "react";

import type { CaseMeta } from "../../api/types";
import CaseFrame from "../CaseFrame";

type ViewMode = "answer" | "evidence" | "tokens";

interface Evidence {
  id: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
}

interface VlmSample {
  id: string;
  label: string;
  scene: string;
  shape: string;
  prompt: string;
  answer: string;
  tokens: string[];
  evidence: Evidence[];
}

interface VlmDataset {
  defaultSample: string;
  questionTemplates: string[];
  samples: VlmSample[];
}

interface LabStep {
  id: string;
  title: string;
  short: string;
  description: string;
  mode: ViewMode;
}

const STEPS: LabStep[] = [
  {
    id: "input",
    title: "读图与问题",
    short: "Image + Prompt",
    description: "读取本地场景图与问题文本，图像按 384×384×3 的预设输入结构进入视觉编码流程。",
    mode: "answer",
  },
  {
    id: "evidence",
    title: "视觉证据定位",
    short: "Evidence regions",
    description: "在图像上叠加样本标注的证据框；颜色与分数展示不同区域对回答的支持程度。",
    mode: "evidence",
  },
  {
    id: "alignment",
    title: "问题-证据对齐",
    short: "Cross-Attention",
    description: "点击问题或答案 token，同步高亮对应区域，观察文本查询如何对齐到主体视觉证据。",
    mode: "tokens",
  },
  {
    id: "decoder",
    title: "逐 Token 生成答案",
    short: "Decoder stream",
    description: "按预设 tokens 顺序回放 Decoder 输出，可暂停、单步或调速；并非真实大模型在线推理。",
    mode: "answer",
  },
];

const VIEW_LABEL: Record<ViewMode, string> = {
  answer: "回答模式",
  evidence: "证据高亮",
  tokens: "Token 模式",
};

const VIEW_STEP: Record<ViewMode, number> = { answer: 3, evidence: 1, tokens: 2 };

const SCENE_IMAGES: Record<string, string> = {
  street: "/models/segformer_samples/bangkok_traffic.jpg",
  classroom: "/models/segformer_samples/classroom_students.jpg",
  food: "/models/segformer_samples/classroom_equipment.jpg",
  objects: "/models/segformer_samples/classroom_equipment.jpg",
};

function byScore(a: Evidence, b: Evidence): number {
  return b.score - a.score;
}

function scoreColor(score: number): string {
  if (score >= 0.85) return "#34d399";
  if (score >= 0.75) return "#fbbf24";
  return "#fb7185";
}

function questionTokens(question: string): string[] {
  return Array.from(question.replace(/\s+/g, ""));
}

// 名称优先匹配；其余 token 对齐到最高分主体区域，仅用于预设机制演示。
function alignedEvidenceId(token: string, evidence: Evidence[]): string {
  const normalized = token.replace(/[，。、？?！!]/g, "");
  const direct = normalized
    ? evidence.find((item) => item.label.includes(normalized) || normalized.includes(item.label))
    : undefined;
  return direct?.id ?? evidence[0]?.id ?? "";
}

interface SceneImageProps {
  sample: VlmSample;
  evidence: Evidence[];
  selectedEvidenceId: string | null;
  showEvidence: boolean;
  onSelectEvidence: (id: string) => void;
}

function SceneImage({ sample, evidence, selectedEvidenceId, showEvidence, onSelectEvidence }: SceneImageProps) {
  return (
    <div className="relative aspect-[4/3] w-full overflow-hidden rounded-xl border border-slate-200 bg-slate-100 dark:border-slate-700 dark:bg-slate-950">
      <img
        src={SCENE_IMAGES[sample.id] ?? SCENE_IMAGES.objects}
        alt={`${sample.label}本地示意图`}
        className="h-full w-full object-cover"
      />
      <div className="absolute left-3 top-3 rounded-md bg-slate-950/75 px-2 py-1 text-[11px] font-medium text-white backdrop-blur-sm">
        {sample.label} · {sample.shape}
      </div>
      {showEvidence && evidence.map((item) => {
        const active = item.id === selectedEvidenceId;
        const color = scoreColor(item.score);
        return (
          <button
            key={item.id}
            type="button"
            aria-label={`证据 ${item.label}，分数 ${item.score.toFixed(2)}`}
            onClick={() => onSelectEvidence(item.id)}
            className={`absolute border-2 transition-all duration-200 ${active ? "z-20 shadow-lg" : "z-10 opacity-60 hover:opacity-100"}`}
            style={{
              left: `${item.x}%`,
              top: `${item.y}%`,
              width: `${item.w}%`,
              height: `${item.h}%`,
              borderColor: color,
              backgroundColor: active ? `${color}30` : `${color}12`,
              boxShadow: active ? `0 0 0 2px rgba(255,255,255,0.85), 0 0 22px ${color}66` : undefined,
            }}
          >
            <span
              className="absolute left-0 top-0 flex max-w-max items-center gap-1 whitespace-nowrap rounded-br-md px-1.5 py-0.5 text-[10px] font-bold text-slate-950"
              style={{ backgroundColor: color }}
            >
              {item.label} · {item.score.toFixed(2)}
            </span>
          </button>
        );
      })}
    </div>
  );
}

function VlmWorkbench({ data }: { data: VlmDataset }) {
  const initialSample = data.samples.find((item) => item.id === data.defaultSample) ?? data.samples[0];
  const [sampleId, setSampleId] = useState(initialSample.id);
  const [question, setQuestion] = useState(initialSample.prompt);
  const [view, setView] = useState<ViewMode>("answer");
  const [stepIndex, setStepIndex] = useState(0);
  const [stepPlaying, setStepPlaying] = useState(false);
  const [tokenPlaying, setTokenPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [visibleTokenCount, setVisibleTokenCount] = useState(initialSample.tokens.length);
  const [selectedEvidenceId, setSelectedEvidenceId] = useState<string | null>(
    [...initialSample.evidence].sort(byScore)[0]?.id ?? null,
  );
  const [activeQuestionToken, setActiveQuestionToken] = useState<number | null>(null);
  const [activeAnswerToken, setActiveAnswerToken] = useState<number | null>(null);

  const currentSample = data.samples.find((item) => item.id === sampleId) ?? data.samples[0];
  const evidence = useMemo(() => [...currentSample.evidence].sort(byScore), [currentSample]);
  const promptTokens = useMemo(() => questionTokens(question), [question]);
  const currentStep = STEPS[stepIndex];
  const activeEvidence = evidence.find((item) => item.id === selectedEvidenceId) ?? evidence[0];
  const isTemplateDemo = question !== currentSample.prompt;
  const generatedAnswer = currentSample.tokens.slice(0, visibleTokenCount).join("");

  const questions = useMemo(
    () => Array.from(new Set([currentSample.prompt, ...data.questionTemplates])),
    [currentSample.prompt, data.questionTemplates],
  );

  const goToStep = useCallback((index: number, automatic = false) => {
    const next = Math.max(0, Math.min(STEPS.length - 1, index));
    setStepIndex(next);
    setView(STEPS[next].mode);
    setActiveQuestionToken(null);
    setActiveAnswerToken(null);
    if (next === STEPS.length - 1) {
      setVisibleTokenCount(automatic ? 0 : currentSample.tokens.length);
      setTokenPlaying(automatic);
    } else {
      setTokenPlaying(false);
      if (next === 0) setVisibleTokenCount(currentSample.tokens.length);
    }
  }, [currentSample.tokens.length]);

  useEffect(() => {
    if (!stepPlaying) return;
    if (stepIndex >= STEPS.length - 1) {
      setStepPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => goToStep(stepIndex + 1, true), Math.round(1800 / speed));
    return () => window.clearTimeout(timer);
  }, [goToStep, speed, stepIndex, stepPlaying]);

  useEffect(() => {
    if (!tokenPlaying) return;
    if (visibleTokenCount >= currentSample.tokens.length) {
      setTokenPlaying(false);
      return;
    }
    const timer = window.setTimeout(
      () => setVisibleTokenCount((count) => Math.min(count + 1, currentSample.tokens.length)),
      Math.round(420 / speed),
    );
    return () => window.clearTimeout(timer);
  }, [currentSample.tokens.length, speed, tokenPlaying, visibleTokenCount]);

  const handleSampleChange = (id: string) => {
    const next = data.samples.find((item) => item.id === id);
    if (!next) return;
    setStepPlaying(false);
    setTokenPlaying(false);
    setSampleId(next.id);
    setQuestion(next.prompt);
    setView("answer");
    setStepIndex(0);
    setVisibleTokenCount(next.tokens.length);
    setSelectedEvidenceId([...next.evidence].sort(byScore)[0]?.id ?? null);
    setActiveQuestionToken(null);
    setActiveAnswerToken(null);
  };

  const handleQuestionChange = (value: string) => {
    setStepPlaying(false);
    setTokenPlaying(false);
    setQuestion(value);
    setVisibleTokenCount(currentSample.tokens.length);
    setSelectedEvidenceId(evidence[0]?.id ?? null);
    setActiveQuestionToken(null);
    setActiveAnswerToken(null);
  };

  const handleViewChange = (mode: ViewMode) => {
    setStepPlaying(false);
    setTokenPlaying(false);
    setView(mode);
    setStepIndex(VIEW_STEP[mode]);
    setActiveQuestionToken(null);
    setActiveAnswerToken(null);
    if (mode === "answer") {
      setVisibleTokenCount(0);
      setTokenPlaying(true);
    }
  };

  const handleStepPlay = () => {
    if (stepPlaying) {
      setStepPlaying(false);
      return;
    }
    setTokenPlaying(false);
    if (stepIndex >= STEPS.length - 1) goToStep(0);
    setStepPlaying(true);
  };

  const handleTokenPlay = () => {
    setStepPlaying(false);
    setView("answer");
    setStepIndex(STEPS.length - 1);
    if (tokenPlaying) {
      setTokenPlaying(false);
      return;
    }
    if (visibleTokenCount >= currentSample.tokens.length) setVisibleTokenCount(0);
    setTokenPlaying(true);
  };

  const handleEvidenceSelect = (id: string) => {
    setSelectedEvidenceId(id);
    setActiveQuestionToken(null);
    setActiveAnswerToken(null);
    if (view === "answer") {
      setStepPlaying(false);
      setTokenPlaying(false);
      setView("evidence");
      setStepIndex(VIEW_STEP.evidence);
    }
  };

  const alignQuestionToken = (index: number) => {
    setStepPlaying(false);
    setActiveQuestionToken(index);
    setActiveAnswerToken(null);
    setSelectedEvidenceId(alignedEvidenceId(promptTokens[index] ?? "", evidence));
  };

  const alignAnswerToken = (index: number) => {
    setStepPlaying(false);
    setActiveAnswerToken(index);
    setActiveQuestionToken(null);
    setSelectedEvidenceId(alignedEvidenceId(currentSample.tokens[index] ?? "", evidence));
  };

  return (
    <div className="grid gap-4 xl:grid-cols-[250px_minmax(0,1fr)_290px]">
      <aside className="space-y-4">
        <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4">
            <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">01 · 输入与显示</span>
            <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">场景、问题与视图</h4>
          </div>
          <label className="block text-xs font-semibold text-slate-600 dark:text-slate-300">
            示例场景
            <select
              value={sampleId}
              onChange={(event) => handleSampleChange(event.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
            >
              {data.samples.map((sample) => (
                <option key={sample.id} value={sample.id}>{sample.id} / {sample.label}</option>
              ))}
            </select>
          </label>
          <label className="mt-4 block text-xs font-semibold text-slate-600 dark:text-slate-300">
            问题 / Prompt
            <select
              value={question}
              onChange={(event) => handleQuestionChange(event.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
            >
              {questions.map((item) => (
                <option key={item} value={item}>
                  {item}{item === currentSample.prompt ? "（样本标注）" : "（模板演示）"}
                </option>
              ))}
            </select>
          </label>
          <div className="mt-4">
            <span className="text-xs font-semibold text-slate-600 dark:text-slate-300">显示模式</span>
            <div className="mt-1.5 grid grid-cols-3 gap-1 rounded-lg bg-slate-100 p-1 dark:bg-slate-800" role="group" aria-label="VLM 显示模式">
              {(Object.keys(VIEW_LABEL) as ViewMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  aria-pressed={view === mode}
                  onClick={() => handleViewChange(mode)}
                  className={`rounded-md px-2 py-1.5 text-[11px] font-semibold transition-colors ${view === mode ? "bg-white text-brand-700 shadow-sm dark:bg-slate-700 dark:text-brand-300" : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300"}`}
                >
                  {VIEW_LABEL[mode]}
                </button>
              ))}
            </div>
          </div>
          <div className="mt-4 rounded-lg bg-slate-50 p-3 text-[11px] leading-relaxed text-slate-500 dark:bg-slate-800/60 dark:text-slate-400">
            食物与物体场景复用本地教室素材作示意；证据坐标来自预设 JSON，并非对图片重新检测。
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <div>
              <span className="text-[11px] font-bold uppercase tracking-wider text-violet-600 dark:text-violet-300">02 · 步骤回放</span>
              <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">{stepIndex + 1}/{STEPS.length} · {currentStep.title}</h4>
            </div>
            <span className="rounded-md bg-violet-50 px-2 py-1 font-mono text-[10px] text-violet-600 dark:bg-violet-900/30 dark:text-violet-300">{speed}×</span>
          </div>
          <div className="mt-3 grid grid-cols-4 gap-1">
            <button
              type="button"
              onClick={() => { setStepPlaying(false); setTokenPlaying(false); goToStep(stepIndex - 1); }}
              disabled={stepIndex === 0}
              className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
            >上一步</button>
            <button type="button" onClick={handleStepPlay} className="rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-semibold text-white hover:bg-brand-500">
              {stepPlaying ? "暂停" : "播放"}
            </button>
            <button
              type="button"
              onClick={() => { setStepPlaying(false); setTokenPlaying(false); goToStep(stepIndex + 1); }}
              disabled={stepIndex === STEPS.length - 1}
              className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
            >下一步</button>
            <button
              type="button"
              onClick={() => { setStepPlaying(false); setTokenPlaying(false); goToStep(0); setVisibleTokenCount(currentSample.tokens.length); }}
              className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300"
            >重置</button>
          </div>
          <label className="mt-3 flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            步骤 / Token 速度
            <select
              value={speed}
              onChange={(event) => setSpeed(Number(event.target.value))}
              className="ml-auto rounded-md border border-slate-200 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
            >
              <option value={0.5}>0.5×</option>
              <option value={1}>1×</option>
              <option value={1.5}>1.5×</option>
              <option value={2}>2×</option>
            </select>
          </label>
          <p className="mt-3 rounded-lg bg-violet-50/70 p-3 text-[11px] leading-relaxed text-slate-600 dark:bg-violet-900/15 dark:text-slate-300">
            {currentStep.description}
          </p>
        </section>
      </aside>

      <main className="min-w-0 space-y-4">
        <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3 dark:border-slate-800">
            <div>
              <span className="text-[11px] font-semibold text-brand-600 dark:text-brand-300">交互演示</span>
              <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">{VIEW_LABEL[view]} · {currentSample.label}</h4>
            </div>
            <div className="flex gap-1.5 text-[10px]">
              <span className="rounded-md bg-slate-100 px-2 py-1 font-mono text-slate-500 dark:bg-slate-800 dark:text-slate-300">{currentSample.id}</span>
              <span className="rounded-md bg-amber-50 px-2 py-1 text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">样本回放</span>
            </div>
          </div>

          <div className="p-4">
            {view === "answer" && (
              <div className="grid gap-4 lg:grid-cols-[minmax(0,0.9fr)_minmax(0,1.1fr)]">
                <SceneImage
                  sample={currentSample}
                  evidence={evidence}
                  selectedEvidenceId={selectedEvidenceId}
                  showEvidence={false}
                  onSelectEvidence={handleEvidenceSelect}
                />
                <div className="flex min-w-0 flex-col rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-700 dark:bg-slate-950/60">
                  <span className="text-[11px] font-semibold text-slate-400">QUESTION</span>
                  <p className="mt-1 text-sm font-semibold text-slate-700 dark:text-slate-200">{question}</p>
                  <div className="mt-4 flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold text-brand-600 dark:text-brand-300">DECODER 输出</span>
                    <span className="font-mono text-[10px] text-slate-400">{visibleTokenCount}/{currentSample.tokens.length} tokens</span>
                  </div>
                  <p aria-live="polite" className="mt-2 min-h-[3.5rem] text-base font-medium leading-7 text-slate-800 dark:text-slate-100">
                    {generatedAnswer || "等待开始生成…"}
                    {tokenPlaying && <span className="ml-1 inline-block h-4 w-0.5 animate-pulse bg-brand-500 align-middle" />}
                  </p>
                  <div className="mt-3 grid grid-cols-3 gap-1.5">
                    <button type="button" onClick={handleTokenPlay} className="rounded-lg bg-brand-600 px-2 py-1.5 text-[11px] font-semibold text-white hover:bg-brand-500">
                      {tokenPlaying ? "暂停 Token" : "播放 Token"}
                    </button>
                    <button
                      type="button"
                      disabled={visibleTokenCount >= currentSample.tokens.length}
                      onClick={() => { setStepPlaying(false); setTokenPlaying(false); setVisibleTokenCount((count) => Math.min(count + 1, currentSample.tokens.length)); }}
                      className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300"
                    >单步 +1</button>
                    <button
                      type="button"
                      onClick={() => { setStepPlaying(false); setTokenPlaying(false); setVisibleTokenCount(0); }}
                      className="rounded-lg border border-slate-200 px-2 py-1.5 text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300"
                    >重置 Token</button>
                  </div>
                  <div className="mt-4 flex flex-wrap gap-1.5" aria-label="答案 Token 序列">
                    {currentSample.tokens.map((token, index) => (
                      <span
                        key={`${token}-${index}`}
                        className={`rounded-md border px-2 py-1 font-mono text-xs transition-all ${index < visibleTokenCount ? "border-brand-200 bg-brand-50 text-brand-700 dark:border-brand-800 dark:bg-brand-900/25 dark:text-brand-300" : "border-dashed border-slate-200 text-slate-300 dark:border-slate-700 dark:text-slate-600"}`}
                      >
                        {token}
                      </span>
                    ))}
                  </div>
                  <p className="mt-auto pt-4 text-[11px] leading-relaxed text-slate-400">Token 按样本数组逐个显现；调整左侧速度可同时改变步骤与解码回放速度。</p>
                </div>
              </div>
            )}

            {view === "evidence" && (
              <div>
                <SceneImage
                  sample={currentSample}
                  evidence={evidence}
                  selectedEvidenceId={selectedEvidenceId}
                  showEvidence
                  onSelectEvidence={handleEvidenceSelect}
                />
                <div className="mt-3 flex flex-wrap items-center gap-3 text-[11px] text-slate-500 dark:text-slate-400">
                  <span className="font-semibold text-slate-600 dark:text-slate-300">证据分数配色</span>
                  <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-emerald-400" />高 ≥ 0.85</span>
                  <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-amber-400" />中 ≥ 0.75</span>
                  <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-rose-400" />较低 &lt; 0.75</span>
                </div>
                {activeEvidence && (
                  <p className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
                    当前证据：<strong>{activeEvidence.label}</strong> · score {activeEvidence.score.toFixed(2)} · 区域 ({activeEvidence.x}%, {activeEvidence.y}%, {activeEvidence.w}%, {activeEvidence.h}%)。点击图中框或右侧列表可联动。
                  </p>
                )}
              </div>
            )}

            {view === "tokens" && (
              <div className="grid gap-4 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)]">
                <div>
                  <SceneImage
                    sample={currentSample}
                    evidence={evidence}
                    selectedEvidenceId={selectedEvidenceId}
                    showEvidence
                    onSelectEvidence={handleEvidenceSelect}
                  />
                  <p className="mt-2 text-[11px] leading-relaxed text-slate-400">点击 token 后同步高亮图片区域；名称未直接匹配时对齐最高分主体区域。</p>
                </div>
                <div className="min-w-0 space-y-3">
                  <div className="rounded-xl border border-violet-200 bg-violet-50/60 p-3 dark:border-violet-900/50 dark:bg-violet-900/10">
                    <div className="flex items-center justify-between gap-2">
                      <strong className="text-xs text-violet-700 dark:text-violet-300">问题 Tokens</strong>
                      <span className="font-mono text-[10px] text-slate-400">{promptTokens.length}</span>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {promptTokens.map((token, index) => (
                        <button
                          key={`${token}-${index}`}
                          type="button"
                          onClick={() => alignQuestionToken(index)}
                          className={`rounded-md border px-2 py-1 text-xs transition-all ${activeQuestionToken === index ? "border-violet-500 bg-violet-600 text-white shadow-sm" : "border-violet-200 bg-white text-violet-700 hover:border-violet-400 dark:border-violet-800 dark:bg-slate-900 dark:text-violet-300"}`}
                        >
                          Q{index + 1} · {token}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="flex items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
                    <span className="text-lg text-brand-500">↓</span>
                    <div className="min-w-0">
                      <strong className="block text-[11px] text-slate-700 dark:text-slate-200">Cross-Attention · 文本查询视觉区域</strong>
                      <span className="block truncate font-mono text-[10px] text-slate-400">Q_text → {activeEvidence?.label ?? "主体区域"}</span>
                    </div>
                  </div>

                  <div className="rounded-xl border border-brand-200 bg-brand-50/60 p-3 dark:border-brand-900/50 dark:bg-brand-900/10">
                    <div className="flex items-center justify-between gap-2">
                      <strong className="text-xs text-brand-700 dark:text-brand-300">答案 Tokens</strong>
                      <span className="font-mono text-[10px] text-slate-400">{currentSample.tokens.length}</span>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {currentSample.tokens.map((token, index) => (
                        <button
                          key={`${token}-${index}`}
                          type="button"
                          onClick={() => alignAnswerToken(index)}
                          className={`rounded-md border px-2 py-1 text-xs transition-all ${activeAnswerToken === index ? "border-brand-500 bg-brand-600 text-white shadow-sm" : "border-brand-200 bg-white text-brand-700 hover:border-brand-400 dark:border-brand-800 dark:bg-slate-900 dark:text-brand-300"}`}
                        >
                          A{index + 1} · {token}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-200 p-3 text-xs dark:border-slate-700">
                    <span className="text-[11px] text-slate-400">当前对齐</span>
                    <p className="mt-1 font-semibold text-slate-700 dark:text-slate-200">
                      {activeQuestionToken !== null && `Q${activeQuestionToken + 1}「${promptTokens[activeQuestionToken]}」`}
                      {activeAnswerToken !== null && `A${activeAnswerToken + 1}「${currentSample.tokens[activeAnswerToken]}」`}
                      {activeQuestionToken === null && activeAnswerToken === null && "问题 token / 答案 token"}
                      {" → "}{activeEvidence?.label ?? "-"}{activeEvidence ? `（${activeEvidence.score.toFixed(2)}）` : ""}
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-px border-t border-slate-100 bg-slate-100 dark:border-slate-800 dark:bg-slate-800 md:grid-cols-4" aria-label="VLM 步骤流程">
            {STEPS.map((step, index) => (
              <button
                key={step.id}
                type="button"
                onClick={() => { setStepPlaying(false); setTokenPlaying(false); goToStep(index); }}
                className={`bg-white p-3 text-left transition-colors dark:bg-slate-900 ${index === stepIndex ? "bg-brand-50 dark:bg-brand-900/20" : "hover:bg-slate-50 dark:hover:bg-slate-800/70"}`}
              >
                <span className={`font-mono text-[10px] ${index <= stepIndex ? "text-brand-500" : "text-slate-400"}`}>{String(index + 1).padStart(2, "0")}</span>
                <strong className={`mt-1 block text-[11px] ${index === stepIndex ? "text-brand-700 dark:text-brand-300" : "text-slate-600 dark:text-slate-300"}`}>{step.title}</strong>
                <small className="mt-0.5 block text-[9px] text-slate-400">{step.short}</small>
              </button>
            ))}
          </div>
        </section>
      </main>

      <aside className="space-y-4">
        <section className="rounded-2xl border border-brand-100 bg-gradient-to-br from-brand-50/80 to-violet-50/50 p-4 dark:border-brand-900/50 dark:from-brand-900/15 dark:to-slate-900">
          <span className="text-[11px] font-bold uppercase tracking-wider text-brand-600 dark:text-brand-300">当前步说明</span>
          <h4 className="mt-1 text-sm font-bold text-slate-800 dark:text-slate-100">{currentStep.title}</h4>
          <p className="mt-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">{currentStep.description}</p>
          <code className="mt-3 block rounded-lg bg-white/70 p-2 text-[10px] leading-relaxed text-brand-700 dark:bg-slate-950/60 dark:text-brand-300">
            h = CrossAttention(Q_text, K_image, V_image)
          </code>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between gap-2">
            <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">答案文本</h4>
            <span className="rounded-md bg-amber-50 px-2 py-1 text-[10px] text-amber-700 dark:bg-amber-900/25 dark:text-amber-300">预设答案</span>
          </div>
          <p className="mt-3 text-sm leading-6 text-slate-700 dark:text-slate-200">{currentSample.answer}</p>
          {isTemplateDemo && (
            <p className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-[11px] leading-relaxed text-amber-800 dark:border-amber-900/50 dark:bg-amber-900/15 dark:text-amber-300">
              模板演示：此问题没有独立标注答案，当前沿用该场景默认答案与证据，不代表对新问题的真实推理。
            </p>
          )}
          <div className="mt-4 grid grid-cols-3 gap-2 text-center">
            <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
              <span className="block text-[10px] text-slate-400">问题 Tokens</span>
              <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{promptTokens.length}</strong>
            </div>
            <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
              <span className="block text-[10px] text-slate-400">答案 Tokens</span>
              <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{visibleTokenCount}/{currentSample.tokens.length}</strong>
            </div>
            <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800/60">
              <span className="block text-[10px] text-slate-400">证据区域</span>
              <strong className="mt-1 block font-mono text-sm text-slate-700 dark:text-slate-200">{evidence.length}</strong>
            </div>
          </div>
        </section>

        <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between gap-2">
            <h4 className="text-sm font-bold text-slate-800 dark:text-slate-100">证据列表</h4>
            <span className="text-[10px] text-slate-400">按 score 降序</span>
          </div>
          <div className="mt-3 space-y-2">
            {evidence.map((item, index) => {
              const active = item.id === activeEvidence?.id;
              const color = scoreColor(item.score);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleEvidenceSelect(item.id)}
                  className={`w-full rounded-xl border p-3 text-left transition-all ${active ? "border-brand-400 bg-brand-50/70 dark:border-brand-700 dark:bg-brand-900/15" : "border-slate-200 hover:border-brand-200 dark:border-slate-700 dark:hover:border-brand-800"}`}
                >
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[10px] text-slate-400">E{index + 1}</span>
                    <strong className="text-xs text-slate-700 dark:text-slate-200">{item.label}</strong>
                    <span className="ml-auto font-mono text-xs font-bold" style={{ color }}>{item.score.toFixed(2)}</span>
                  </div>
                  <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div className="h-full rounded-full" style={{ width: `${item.score * 100}%`, backgroundColor: color }} />
                  </div>
                  <span className="mt-2 block font-mono text-[10px] text-slate-400">x {item.x}% · y {item.y}% · w {item.w}% · h {item.h}%</span>
                </button>
              );
            })}
          </div>
        </section>
      </aside>
    </div>
  );
}

export default function VlmLab({ meta }: { meta: CaseMeta }) {
  const [dataset, setDataset] = useState<VlmDataset | null>(null);
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    let alive = true;
    fetch("/models/vlm/vlm_samples.json", { cache: "no-store" })
      .then(async (response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json() as VlmDataset;
        if (!payload.samples?.length) throw new Error("样本数据为空");
        if (alive) setDataset(payload);
      })
      .catch((error: unknown) => {
        if (alive) setLoadError(error instanceof Error ? error.message : "未知加载错误");
      });
    return () => {
      alive = false;
    };
  }, []);

  return (
    <CaseFrame meta={meta}>
      <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-amber-200 bg-amber-50/80 px-4 py-3 dark:border-amber-900/50 dark:bg-amber-900/15">
        <span className="rounded-full bg-amber-100 px-2.5 py-1 text-xs font-bold text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">预设样本回放</span>
        <p className="text-xs leading-relaxed text-amber-800 dark:text-amber-200/80">复刻参考站 VLM 演示机制，答案、Token 与证据框均来自本地 JSON，不调用真实视觉语言模型。</p>
      </div>
      {loadError && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-900/50 dark:bg-rose-900/15 dark:text-rose-300">
          VLM 样本加载失败：{loadError}。请检查 /models/vlm/vlm_samples.json。
        </div>
      )}
      {!dataset && !loadError && (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-400">正在加载 VLM 预设样本…</div>
      )}
      {dataset && <VlmWorkbench data={dataset} />}
    </CaseFrame>
  );
}
