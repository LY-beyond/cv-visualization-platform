import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";

import type { CaseMeta } from "../../api/types";
import {
  DEFAULT_CLIP_DATASET,
  applyTemperature,
  cosineSimilarity,
  createClipEngine,
  loadClipDataset,
  loadTrainedEmbeddings,
  promptForTemplate,
  sceneImageDataUrl,
  scoreColor,
  scorePercent,
  type ClipDataset,
  type ClipEmbeddingBundle,
} from "../../inference/clip";
import CaseFrame from "../CaseFrame";
import "../clipLab.css";

type DisplayMode = "space" | "matrix" | "ranking" | "pairs";

interface Step {
  id: string;
  label: string;
  short: string;
  note: string;
  summary: string;
  input: string;
  middle: string;
  compute: string;
  output: string;
}

const STEPS: Step[] = [
  {
    id: "input",
    label: "图像/文本输入",
    short: "图像 + prompt",
    note: "图像卡与文本 prompt 卡作为双塔编码器输入。",
    summary: "CLIP 的输入不是固定分类头，而是一组图像和一组候选文本。",
    input: "5 张图像 + 5 条文本 prompts",
    middle: "原始图像卡片 / prompt 字符串",
    compute: "构造图像批次和文本批次",
    output: "图像批次、文本批次",
  },
  {
    id: "encoder",
    label: "双塔编码器",
    short: "图像塔 / 文本塔",
    note: "图像进入 Image Encoder，文本进入 Text Encoder。",
    summary: "双塔结构让图像和文本可以分别编码，再在同一向量空间比较。",
    input: "image batch, text batch",
    middle: "图像编码器 + 文本编码器",
    compute: "encoder(image), encoder(text)",
    output: "图像向量 + 文本向量",
  },
  {
    id: "space",
    label: "Embedding 空间",
    short: "共享语义空间",
    note: "匹配的图文点靠近，不匹配的点远离。",
    summary: "二维散点是教学投影；相似度矩阵使用 512 维预设向量真实计算。",
    input: "归一化图像 / 文本 embeddings",
    middle: "二维语义空间投影",
    compute: "归一化 + 可视化投影",
    output: "对齐后的图文点",
  },
  {
    id: "matrix",
    label: "相似度矩阵",
    short: "image × text",
    note: "点击矩阵 cell 可同步高亮对应图像、文本和 cosine similarity。",
    summary: "对角线高表示正确图文配对相似度更高；非对角线是负样本对比。",
    input: "image embeddings I, text embeddings T",
    middle: "I × T score matrix",
    compute: "sim(i,t)= i·t / (||i|| ||t||)",
    output: "cosine 相似度矩阵",
  },
  {
    id: "contrast",
    label: "对比对齐",
    short: "正样本靠近",
    note: "正确匹配对角线发光，错误匹配淡化。",
    summary: "对比学习的目标是让匹配图文对分数高于其它候选文本。",
    input: "正样本对 + 负样本对",
    middle: "对角线正样本、非对角线负样本",
    compute: "拉近正样本、推远负样本",
    output: "对齐后的语义邻域",
  },
  {
    id: "zeroshot",
    label: "Zero-shot 输出",
    short: "Top-K 标签",
    note: "为一张图像构造多个 prompt，计算相似度并输出 Top-k。",
    summary: "zero-shot 分类本质上是图像与开放文本标签之间的相似度排序。",
    input: "一张图像 + 候选文本 prompts",
    middle: "文本标签的 cosine 分数",
    compute: "sort(sim(image, prompt_k))",
    output: "Top-1 / Top-2 / Top-3",
  },
];

const DISPLAY_LABEL: Record<DisplayMode, string> = {
  space: "Embedding 空间",
  matrix: "相似度矩阵",
  ranking: "Zero-shot 排名",
  pairs: "对比样本",
};

const DISPLAY_FOR_STEP: Record<string, DisplayMode> = {
  input: "space",
  encoder: "space",
  space: "space",
  matrix: "matrix",
  contrast: "pairs",
  zeroshot: "ranking",
};

const STEP_FOR_DISPLAY: Record<DisplayMode, number> = { space: 2, matrix: 3, ranking: 5, pairs: 4 };

interface ArchNode {
  key: string;
  title: string;
  tag: string;
  desc: string;
}

const ARCH_ORDER = ["input", "encoder", "space", "matrix", "output"];

const ARCH_LANES: { label: string; nodes: ArchNode[] }[] = [
  {
    label: "图像塔",
    nodes: [
      { key: "input", title: "图像输入", tag: "Image", desc: "图像 batch" },
      { key: "encoder", title: "图像编码器", tag: "ViT / ResNet", desc: "输出 image vector" },
      { key: "space", title: "共享空间", tag: "Embedding", desc: "归一化图像向量" },
    ],
  },
  {
    label: "文本塔",
    nodes: [
      { key: "input", title: "文本输入", tag: "Text", desc: "prompt batch" },
      { key: "encoder", title: "文本编码器", tag: "Transformer", desc: "输出 text vector" },
      { key: "space", title: "共享空间", tag: "Embedding", desc: "归一化文本向量" },
    ],
  },
];

const ARCH_FLOW: ArchNode[] = [
  { key: "matrix", title: "相似度矩阵", tag: "Similarity", desc: "图像 × 文本 cosine" },
  { key: "output", title: "Zero-shot 输出", tag: "Top-k", desc: "按文本标签排序" },
];

function archKeyForStep(stepId: string): string {
  if (stepId === "contrast") return "matrix";
  if (stepId === "zeroshot") return "output";
  return stepId;
}

function nodeClass(key: string, activeKey: string): string {
  const activeIndex = ARCH_ORDER.indexOf(activeKey);
  const index = ARCH_ORDER.indexOf(key);
  if (key === activeKey) return "is-active";
  if (index >= 0 && index < activeIndex) return "is-complete";
  return "";
}

function parseLabels(value: string): string[] {
  return Array.from(
    new Set(
      value
        .split(/[\n,，、;；]+/)
        .map((item) => item.trim())
        .filter(Boolean)
        .slice(0, 12),
    ),
  );
}

export default function ClipLab({ meta }: { meta: CaseMeta }) {
  const [dataset, setDataset] = useState<ClipDataset>(DEFAULT_CLIP_DATASET);
  const [sampleId, setSampleId] = useState(DEFAULT_CLIP_DATASET.defaultSample);
  const [template, setTemplate] = useState(DEFAULT_CLIP_DATASET.promptTemplates[0]);
  const [display, setDisplay] = useState<DisplayMode>("space");
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [matrixImageId, setMatrixImageId] = useState(DEFAULT_CLIP_DATASET.defaultSample);
  const [matrixTextId, setMatrixTextId] = useState(DEFAULT_CLIP_DATASET.defaultSample);
  const [temperature, setTemperature] = useState(0.2);
  const [customLabelsText, setCustomLabelsText] = useState("");
  const [trained, setTrained] = useState<ClipEmbeddingBundle | null>(null);
  const [trainedChecked, setTrainedChecked] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    let alive = true;
    loadClipDataset().then((payload) => {
      if (!alive) return;
      setDataset(payload);
      const first = payload.samples.find((item) => item.id === payload.defaultSample) ?? payload.samples[0];
      const defaultId = first?.id ?? DEFAULT_CLIP_DATASET.defaultSample;
      setSampleId(defaultId);
      setMatrixImageId(defaultId);
      setMatrixTextId(defaultId);
      setTemplate(payload.promptTemplates[0] ?? DEFAULT_CLIP_DATASET.promptTemplates[0]);
    });
    return () => {
      alive = false;
    };
  }, []);

  const refreshTrained = useCallback(() => {
    setTrainedChecked(false);
    loadTrainedEmbeddings().then((bundle) => {
      setTrained(bundle);
      setTrainedChecked(true);
    });
  }, []);

  useEffect(() => {
    refreshTrained();
  }, [refreshTrained]);

  const engine = useMemo(() => createClipEngine(dataset, template), [dataset, template]);
  const matrix = useMemo(() => engine.matrix(), [engine]);
  const currentSample = useMemo(
    () => dataset.samples.find((item) => item.id === sampleId) ?? dataset.samples[0] ?? DEFAULT_CLIP_DATASET.samples[0],
    [dataset, sampleId],
  );
  const customLabels = useMemo(() => parseLabels(customLabelsText), [customLabelsText]);
  const ranking = useMemo(
    () => engine.ranking(currentSample, customLabels.length ? customLabels : undefined),
    [engine, currentSample, customLabels],
  );
  const ranked = useMemo(() => applyTemperature(ranking, temperature), [ranking, temperature]);

  const selectedCell = useMemo(() => {
    const flat = matrix.flat();
    return (
      flat.find((cell) => cell.image.id === matrixImageId && cell.text.id === matrixTextId) ??
      flat.find((cell) => cell.image.id === currentSample.id) ??
      flat[0]
    );
  }, [matrix, matrixImageId, matrixTextId, currentSample.id]);

  const currentStep = STEPS[stepIndex];
  const activeArchKey = archKeyForStep(currentStep.id);
  const topItem = ranked[0];

  const trainedSummary = useMemo(() => {
    if (!trained || trained.images.length === 0 || trained.texts.length === 0) return null;
    const texts = trained.texts;
    let correct = 0;
    const examples: { name: string; top1: string; score: number; ok: boolean }[] = [];
    trained.images.forEach((image) => {
      let bestLabel = texts[0].label;
      let bestScore = -Infinity;
      texts.forEach((text) => {
        const score = cosineSimilarity(image.vector, text.vector);
        if (score > bestScore) {
          bestScore = score;
          bestLabel = text.label;
        }
      });
      const ok = bestLabel === image.label;
      if (ok) correct += 1;
      if (examples.length < 3) {
        examples.push({ name: image.name || image.label, top1: bestLabel, score: bestScore, ok });
      }
    });
    return {
      accuracy: correct / trained.images.length,
      total: trained.images.length,
      examples,
      meta: trained.meta,
    };
  }, [trained]);

  const goToStep = useCallback((index: number) => {
    const clamped = Math.max(0, Math.min(STEPS.length - 1, index));
    setStepIndex(clamped);
    setDisplay(DISPLAY_FOR_STEP[STEPS[clamped].id] ?? "space");
  }, []);

  const stopPlayback = useCallback(() => {
    setPlaying(false);
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  useEffect(() => {
    if (!playing) {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      return;
    }
    timerRef.current = window.setInterval(() => {
      setStepIndex((previous) => {
        if (previous >= STEPS.length - 1) {
          setPlaying(false);
          return previous;
        }
        const next = previous + 1;
        setDisplay(DISPLAY_FOR_STEP[STEPS[next].id] ?? "space");
        return next;
      });
    }, Math.round(2200 / speed));
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [playing, speed]);

  const handlePlay = () => {
    if (playing) {
      stopPlayback();
      return;
    }
    if (stepIndex >= STEPS.length - 1) goToStep(0);
    setPlaying(true);
  };

  const handleDisplay = (mode: DisplayMode) => {
    stopPlayback();
    setDisplay(mode);
    setStepIndex(STEP_FOR_DISPLAY[mode]);
  };

  const handleRemoveCustomLabels = () => {
    setCustomLabelsText("");
  };

  return (
    <CaseFrame meta={meta}>
      <div className="clip-lab">
        {/* 左栏：输入与参数 */}
        <div className="clip-col">
          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">01 · 输入</span>
                <h4>图像与 Prompt</h4>
              </div>
              <span className={`clip-source-badge ${trained ? "is-trained" : "is-preset"}`}>
                {trained ? "训练模型" : "预设向量"}
              </span>
            </div>
            <label className="clip-field">
              <span>示例图像</span>
              <select value={sampleId} onChange={(event) => {
                setSampleId(event.target.value);
                setMatrixImageId(event.target.value);
              }}>
                {dataset.samples.map((sample) => (
                  <option key={sample.id} value={sample.id}>
                    {sample.id} / {sample.title}
                  </option>
                ))}
              </select>
            </label>
            <label className="clip-field">
              <span>Prompt 模板</span>
              <select value={template} onChange={(event) => setTemplate(event.target.value)}>
                {dataset.promptTemplates.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </label>
            <div className="clip-segmented" role="group" aria-label="CLIP 显示模式">
              {(Object.keys(DISPLAY_LABEL) as DisplayMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  className={display === mode ? "is-active" : ""}
                  onClick={() => handleDisplay(mode)}
                >
                  {DISPLAY_LABEL[mode]}
                </button>
              ))}
            </div>
          </section>

          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">02 · 播放</span>
                <h4>计算步骤</h4>
              </div>
              <small>{stepIndex + 1}/{STEPS.length}</small>
            </div>
            <div className="clip-player">
              <button type="button" onClick={() => { stopPlayback(); goToStep(stepIndex - 1); }}>上一步</button>
              <button type="button" className="is-primary" onClick={handlePlay}>{playing ? "暂停" : "播放"}</button>
              <button type="button" onClick={() => { stopPlayback(); goToStep(stepIndex + 1); }}>下一步</button>
              <button type="button" onClick={() => { stopPlayback(); goToStep(0); }}>重置</button>
            </div>
            <label className="clip-field clip-field--inline">
              <span>速度</span>
              <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
                <option value={0.5}>0.5×</option>
                <option value={1}>1×</option>
                <option value={1.5}>1.5×</option>
                <option value={2}>2×</option>
              </select>
            </label>
            <div className="clip-current-step">
              <strong>{currentStep.label}</strong>
              <span>{currentStep.note}</span>
            </div>
          </section>

          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">03 · 相似度</span>
                <h4>统计与温度</h4>
              </div>
            </div>
            <div className="clip-kv">
              <div><span>图像数</span><strong>{dataset.samples.length}</strong></div>
              <div><span>文本数</span><strong>{dataset.samples.length}</strong></div>
              <div><span>向量维度</span><strong>{engine.dim}</strong></div>
              <div><span>当前计算</span><strong>cosine</strong></div>
              <div><span>Top-1 文本</span><strong>{topItem ? `${topItem.label} (${topItem.score.toFixed(2)})` : "-"}</strong></div>
            </div>
            <label className="clip-slider">
              <span>
                温度系数 T
                <em>{temperature.toFixed(2)}</em>
              </span>
              <input
                type="range"
                min={0.05}
                max={1}
                step={0.05}
                value={temperature}
                onChange={(event) => setTemperature(Number(event.target.value))}
              />
              <small>T 越小，softmax 越尖锐，Top-1 概率越接近 1。</small>
            </label>
            <label className="clip-field">
              <span>自定义标签（逗号分隔，最多 12 个）</span>
              <textarea
                rows={3}
                value={customLabelsText}
                placeholder="dog, cat, street, classroom, food"
                onChange={(event) => setCustomLabelsText(event.target.value)}
              />
            </label>
            {customLabels.length > 0 && (
              <div className="clip-custom-tags">
                {customLabels.map((label) => (
                  <span key={label}>{label}</span>
                ))}
                <button type="button" onClick={handleRemoveCustomLabels}>清空</button>
              </div>
            )}
            <div className="clip-source-note">
              <strong>数据源</strong>
              <p>
                {trained
                  ? `主舞台使用参考站预设 512 维向量；本平台训练产物（${trained.meta.dataset ?? "cifar10_text_pairs"}）已在右栏加载。`
                  : trainedChecked
                    ? "未检测到训练产物，仅使用预设向量演示。可在训练页运行 CLIP 双塔模型后重新加载。"
                    : "正在检测本平台 CLIP 训练产物…"}
              </p>
              <button type="button" onClick={refreshTrained}>重新加载训练产物</button>
            </div>
          </section>
        </div>

        {/* 中栏：架构图 + 主舞台 + 流程条 */}
        <div className="clip-col clip-col--stage">
          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">架构</span>
                <h4>CLIP 双塔网络</h4>
              </div>
              <small>双塔编码后只在向量空间比较</small>
            </div>
            <div className="clip-arch">
              {ARCH_LANES.map((lane) => (
                <div className="clip-arch-lane" key={lane.label}>
                  <span className="clip-arch-lane-label">{lane.label}</span>
                  <div className="clip-arch-nodes">
                    {lane.nodes.map((node) => (
                      <article key={`${lane.label}-${node.key}`} className={`clip-arch-node ${nodeClass(node.key, activeArchKey)}`}>
                        <span>{node.tag}</span>
                        <strong>{node.title}</strong>
                        <small>{node.desc}</small>
                      </article>
                    ))}
                  </div>
                </div>
              ))}
              <div className="clip-arch-flow">
                {ARCH_FLOW.map((node) => (
                  <article key={node.key} className={`clip-arch-node ${nodeClass(node.key, activeArchKey)}`}>
                    <span>{node.tag}</span>
                    <strong>{node.title}</strong>
                    <small>{node.desc}</small>
                  </article>
                ))}
              </div>
            </div>
          </section>

          <section className="clip-card clip-stage-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">交互演示</span>
                <h4>{currentStep.label} · {currentSample.title}</h4>
              </div>
              <div className="clip-chips">
                <span>{currentSample.id}</span>
                <span>{DISPLAY_LABEL[display]}</span>
                <span>
                  {selectedCell ? `${selectedCell.image.label} × ${selectedCell.text.label}: ${selectedCell.score.toFixed(3)}` : "sim(i,t)"}
                </span>
              </div>
            </div>

            <div className="clip-stage" data-display={display} data-step={currentStep.id}>
              {display === "space" && (
                <div className="clip-space" aria-label="二维语义空间投影">
                  <span className="clip-axis clip-axis--x" />
                  <span className="clip-axis clip-axis--y" />
                  <svg className="clip-space-lines" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                    {dataset.samples.map((sample, index) => {
                      const x = sample.position?.[0] ?? 50;
                      const y = sample.position?.[1] ?? 50;
                      const textX = Math.max(8, Math.min(92, x + (index % 2 ? 5 : -5)));
                      const textY = Math.max(8, Math.min(92, y + (index % 2 ? -4 : 5)));
                      const active = sample.id === currentSample.id || sample.id === matrixImageId || sample.id === matrixTextId;
                      return (
                        <line
                          key={sample.id}
                          x1={x}
                          y1={y}
                          x2={textX}
                          y2={textY}
                          className={active ? "is-active" : ""}
                          style={{ "--clip-delay": `${index * 75}ms` } as CSSProperties}
                        />
                      );
                    })}
                  </svg>
                  {dataset.samples.map((sample, index) => {
                    const x = sample.position?.[0] ?? 50;
                    const y = sample.position?.[1] ?? 50;
                    const textX = Math.max(8, Math.min(92, x + (index % 2 ? 5 : -5)));
                    const textY = Math.max(8, Math.min(92, y + (index % 2 ? -4 : 5)));
                    const active = sample.id === currentSample.id || sample.id === matrixImageId || sample.id === matrixTextId;
                    return (
                      <div key={sample.id}>
                        <button
                          type="button"
                          className={`clip-point clip-point--image ${active ? "is-active" : ""}`}
                          style={{ "--x": `${x}%`, "--y": `${y}%`, "--clip-delay": `${index * 75}ms` } as CSSProperties}
                          onClick={() => {
                            setSampleId(sample.id);
                            setMatrixImageId(sample.id);
                          }}
                        >
                          I:{sample.label}
                        </button>
                        <button
                          type="button"
                          className={`clip-point clip-point--text ${active ? "is-active" : ""}`}
                          style={{ "--x": `${textX}%`, "--y": `${textY}%`, "--clip-delay": `${index * 75 + 40}ms` } as CSSProperties}
                          onClick={() => setMatrixTextId(sample.id)}
                        >
                          T:{sample.label}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}

              {display === "matrix" && (
                <div className="clip-matrix-wrap">
                  <div
                    className="clip-matrix-top"
                    style={{ gridTemplateColumns: `86px repeat(${dataset.samples.length}, minmax(0, 1fr))` }}
                  >
                    <span />
                    {dataset.samples.map((sample) => (
                      <strong key={sample.id}>{sample.label}</strong>
                    ))}
                  </div>
                  <div
                    className="clip-matrix-grid"
                    style={{ gridTemplateColumns: `86px repeat(${dataset.samples.length}, minmax(0, 1fr))` }}
                  >
                    {matrix.map((row, rowIndex) => (
                      <div className="clip-matrix-row" key={dataset.samples[rowIndex].id}>
                        <strong className="clip-row-label">{dataset.samples[rowIndex].label}</strong>
                        {row.map((cell) => {
                          const positive = cell.image.id === cell.text.id;
                          const selected = cell.image.id === matrixImageId && cell.text.id === matrixTextId;
                          return (
                            <button
                              key={`${cell.image.id}-${cell.text.id}`}
                              type="button"
                              className={`clip-matrix-cell ${positive ? "is-positive" : ""} ${selected ? "is-selected" : ""}`}
                              style={{ background: scoreColor(cell.score), animationDelay: `${(rowIndex * 5 + row.indexOf(cell)) * 24}ms` }}
                              title={`${cell.image.label} → ${cell.text.label} · cosine ${cell.score.toFixed(3)}`}
                              onClick={() => {
                                stopPlayback();
                                setMatrixImageId(cell.image.id);
                                setMatrixTextId(cell.text.id);
                                setSampleId(cell.image.id);
                                goToStep(3);
                              }}
                            >
                              {cell.score.toFixed(2)}
                            </button>
                          );
                        })}
                      </div>
                    ))}
                  </div>
                  <p className="clip-stage-caption">
                    {selectedCell
                      ? `选中 cell：${selectedCell.image.label} ↔ ${selectedCell.text.label}，cosine = ${selectedCell.score.toFixed(4)}（配色由 -1~1 映射）`
                      : "点击任意 cell 同步高亮图像与文本。"}
                  </p>
                </div>
              )}

              {display === "ranking" && (
                <div className="clip-ranking">
                  <div className="clip-ranking-image">
                    <img src={sceneImageDataUrl(currentSample.scene)} alt={currentSample.title} />
                    <span>{currentSample.title} · zero-shot 输入</span>
                  </div>
                  <div className="clip-ranking-list">
                    {ranked.slice(0, customLabels.length ? 5 : 3).map((item, index) => (
                      <article key={item.label} className={`clip-rank-row ${index === 0 ? "is-top" : ""}`}>
                        <span>Top-{index + 1}</span>
                        <strong>{item.label}</strong>
                        <i><b style={{ width: `${Math.max(2, item.probability * 100)}%` }} /></i>
                        <em>{(item.probability * 100).toFixed(1)}%</em>
                        <small>{item.prompt} · cosine {item.score.toFixed(3)}</small>
                      </article>
                    ))}
                  </div>
                </div>
              )}

              {display === "pairs" && (
                <div className="clip-contrast-grid">
                  {dataset.samples.map((sample, index) => {
                    const row = matrix[index];
                    const positive = row?.[index]?.score ?? 0;
                    const hardest = row
                      ?.filter((cell) => cell.text.id !== sample.id)
                      .sort((a, b) => b.score - a.score)[0];
                    return (
                      <article key={sample.id} className="clip-pair-card">
                        <span>正样本</span>
                        <strong>{sample.label} ↔ {engine.promptForSample(sample)}</strong>
                        <i><b style={{ width: `${scorePercent(positive)}%` }} /></i>
                        <small>
                          难负样本：{hardest ? `${hardest.text.label} · ${hardest.score.toFixed(2)}` : "-"}
                        </small>
                      </article>
                    );
                  })}
                </div>
              )}
            </div>

            <div className="clip-pipeline" aria-label="CLIP 计算流程">
              {STEPS.map((step, index) => (
                <button
                  key={step.id}
                  type="button"
                  className={`${index === stepIndex ? "is-active" : ""} ${index < stepIndex ? "is-complete" : ""}`}
                  onClick={() => { stopPlayback(); goToStep(index); }}
                >
                  <span>{String(index + 1).padStart(2, "0")}</span>
                  <strong>{step.label}</strong>
                  <small>{step.short}</small>
                </button>
              ))}
            </div>
          </section>

          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">输入视图</span>
                <h4>图像卡 / 文本卡</h4>
              </div>
              <small>点击卡片同步当前样本</small>
            </div>
            <div className="clip-input-grid">
              <div className="clip-card-stack">
                {dataset.samples.map((sample, index) => {
                  const active = sample.id === currentSample.id || sample.id === matrixImageId;
                  return (
                    <button
                      key={sample.id}
                      type="button"
                      className={`clip-input-card ${active ? "is-active" : ""}`}
                      style={{ "--clip-delay": `${index * 55}ms` } as CSSProperties}
                      onClick={() => {
                        setSampleId(sample.id);
                        setMatrixImageId(sample.id);
                      }}
                    >
                      <img src={sceneImageDataUrl(sample.scene)} alt={sample.title} />
                      <span>
                        <strong>{sample.title}</strong>
                        <small>图像编码器输入</small>
                      </span>
                    </button>
                  );
                })}
              </div>
              <div className="clip-input-arrow">dual tower</div>
              <div className="clip-card-stack">
                {dataset.samples.map((sample, index) => {
                  const active = sample.id === matrixTextId;
                  return (
                    <button
                      key={sample.id}
                      type="button"
                      className={`clip-prompt-card ${active ? "is-active" : ""}`}
                      style={{ "--clip-delay": `${index * 55}ms` } as CSSProperties}
                      onClick={() => setMatrixTextId(sample.id)}
                    >
                      <span>T{index + 1}</span>
                      <strong>{engine.promptForSample(sample)}</strong>
                      <small>文本编码器输入</small>
                    </button>
                  );
                })}
              </div>
            </div>
          </section>
        </div>

        {/* 右栏：过程说明与输出 */}
        <div className="clip-col">
          <section className="clip-card clip-card--accent">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">02 · 过程说明</span>
                <h4>当前步骤</h4>
              </div>
            </div>
            <div className="clip-note-card">
              <span>当前步骤</span>
              <strong>{currentStep.label}</strong>
              <p>{currentStep.summary} {currentSample.summary}</p>
            </div>
            <div className="clip-note-grid">
              <div><span>输入结构</span><strong>{currentStep.input}</strong></div>
              <div><span>中间结构</span><strong>{currentStep.middle}</strong></div>
              <div><span>核心计算</span><strong>{currentStep.compute}</strong></div>
              <div><span>输出结构</span><strong>{currentStep.output}</strong></div>
              <div><span>与 ViT / DINO 的关系</span><strong>视觉编码器可使用 ViT，DINO 解释无标签表征预训练。</strong></div>
              <div><span>与 VLM 的关系</span><strong>CLIP 对齐语义空间，VLM 在此基础上接入语言生成。</strong></div>
            </div>
            <div className="clip-formula-card">
              <span>核心公式</span>
              <strong>sim(i,t)= i·t / (||i|| ||t||)</strong>
              <small>
                {selectedCell
                  ? `当前 cell：${selectedCell.image.label} ↔ ${selectedCell.text.label}，cosine=${selectedCell.score.toFixed(4)}。`
                  : "相似度由前端对预设 512 维向量真实计算。"}
              </small>
              <strong className="clip-formula-sub">p_k = softmax(sim(i, t_k) / T)</strong>
              <small>温度 T={temperature.toFixed(2)}，低 T 使分布更尖锐。</small>
            </div>
          </section>

          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">Zero-shot</span>
                <h4>Top-K 文本</h4>
              </div>
              <small>{customLabels.length ? "自定义标签" : "样本标签"}</small>
            </div>
            <ol className="clip-top-list">
              {ranked.slice(0, 5).map((item, index) => (
                <li key={item.label}>
                  <span>Top-{index + 1}</span>
                  <i><b style={{ width: `${Math.max(2, item.probability * 100)}%` }} /></i>
                  <strong>{item.label} {(item.probability * 100).toFixed(1)}%</strong>
                </li>
              ))}
            </ol>
            <p className="clip-hint">
              {customLabels.length
                ? `已按自定义标签重新计算：${customLabels.map((label) => promptForTemplate(template, label)).join(" / ")}`
                : "在左栏输入自定义标签，可在 200ms 内得到新的 Top-K。"}
            </p>
          </section>

          <section className="clip-card">
            <div className="clip-card-head">
              <div>
                <span className="clip-eyebrow">本平台训练</span>
                <h4>CLIP 双塔模型</h4>
              </div>
              <span className={`clip-source-badge ${trained ? "is-trained" : "is-preset"}`}>
                {trained ? "已加载" : "未训练"}
              </span>
            </div>
            {trainedSummary ? (
              <>
                <div className="clip-kv clip-kv--tight">
                  <div><span>数据集</span><strong>{trainedSummary.meta.dataset ?? "cifar10_text_pairs"}</strong></div>
                  <div><span>向量维度</span><strong>{trainedSummary.meta.dim ?? "-"}</strong></div>
                  <div><span>测试样本</span><strong>{trainedSummary.total}</strong></div>
                  <div><span>Top-1 准确率</span><strong>{(trainedSummary.accuracy * 100).toFixed(1)}%</strong></div>
                </div>
                <ul className="clip-trained-list">
                  {trainedSummary.examples.map((item, index) => (
                    <li key={`${item.name}-${index}`} className={item.ok ? "is-ok" : "is-bad"}>
                      <span>{item.name}</span>
                      <strong>{item.top1}</strong>
                      <em>{item.score.toFixed(3)}</em>
                    </li>
                  ))}
                </ul>
                <p className="clip-hint">训练产物：storage/exports/clip_embeddings.json（对称 InfoNCE + 可学习温度）。</p>
              </>
            ) : (
              <p className="clip-hint">
                {trainedChecked
                  ? "尚未检测到训练产物。进入训练页运行「CLIP 双塔图文对齐（可训练）」后点击重新加载，即可在这里查看真实 zero-shot 结果。"
                  : "正在检测 storage/exports/clip_embeddings.json…"}
              </p>
            )}
          </section>
        </div>
      </div>
    </CaseFrame>
  );
}
