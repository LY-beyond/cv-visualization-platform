/**
 * 右下角学习助手：页面上下文感知 + 流式对话 + 控制符回写页面 + 可选截图多模态。
 * 大模型不可用时自动回退离线规则答案。
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { api } from "../api/client";
import type {
  AssistantChatContext,
  AssistantChatRequest,
  AssistantStatus,
  CaseMeta,
  ParamSpec,
} from "../api/types";
import { chapters } from "../chapters/config";
import ReportDialog from "../reports/ReportDialog";
import { useExperimentStore } from "../stores/experimentStore";
import { useAssistantActionStore, useAssistantUiActions } from "./actions";
import { buildControls, useAssistantStore } from "./context";
import { buildDataDigest, type DataDigest } from "./dataDigest";
import { collectPageContent } from "./pageContent";
import { analyzeDataReport, analyzeParams, answerQuestion, diagnoseText, explainCase, generateScript, operationGuide } from "./rules";

interface ChatItem {
  id: number;
  role: "user" | "assistant";
  text: string;
  note?: string;
  source?: "llm" | "offline";
  streaming?: boolean;
}

interface ActionDef {
  id: string;
  label: string;
  action: string;
  question: string;
}

const ACTIONS: ActionDef[] = [
  { id: "explain", label: "解释算法", action: "explain_algorithm", question: "请解释当前案例的算法原理、核心步骤与关键公式。" },
  { id: "analyze", label: "分析参数", action: "analyze_params", question: "请分析当前参数的含义与取值影响，给出推荐范围和调参建议。" },
  { id: "diagnose", label: "诊断结果", action: "diagnose_result", question: "请诊断当前运行结果，指出异常、原因和下一步建议。" },
  { id: "guide", label: "操作指导", action: "operation_guide", question: "我不知道这个案例怎么操作，请结合页面内容给出分步操作指引。" },
  { id: "data", label: "分析数据", action: "analyze_data", question: "请基于当前结果的数据表与指标做统计分析，生成一份数据分析报告。" },
  { id: "script", label: "讲解稿", action: "video_script", question: "请生成一段可直接照读的课堂演示讲解稿。" },
  { id: "report", label: "实验报告", action: "report_text", question: "请生成实验报告中的功能说明段落。" },
];

const CONTROL_RE = /\[(SET_PARAM|SET_PARAMS|SWEEP_PARAM|HIGHLIGHT|NAVIGATE|CLICK|OPEN_URL)\s*:\s*([^\]]+)\]/g;

const ESCAPES: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (char) => ESCAPES[char] ?? char);
}

function renderInline(text: string): string {
  return text
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code class="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px] text-brand-600 dark:bg-slate-800 dark:text-brand-300">$1</code>');
}

/** 轻量 Markdown：标题、无序/有序列表、段落与行内粗体/代码，先转义再渲染。 */
function renderMarkdown(text: string): string {
  const lines = escapeHtml(text).split(/\r?\n/);
  const html: string[] = [];
  let list: "ul" | "ol" | null = null;
  const closeList = () => {
    if (list) {
      html.push(`</${list}>`);
      list = null;
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      closeList();
      continue;
    }
    const heading = /^(#{1,4})\s+(.*)$/.exec(trimmed);
    if (heading) {
      closeList();
      const size = heading[1].length <= 2 ? "text-sm" : "text-xs";
      html.push(`<p class="mb-1 mt-2 font-semibold ${size} text-slate-800 dark:text-slate-100">${renderInline(heading[2])}</p>`);
      continue;
    }
    const unordered = /^[-*•]\s+(.*)$/.exec(trimmed);
    if (unordered) {
      if (list !== "ul") {
        closeList();
        list = "ul";
        html.push('<ul class="my-1 list-disc space-y-0.5 pl-4">');
      }
      html.push(`<li>${renderInline(unordered[1])}</li>`);
      continue;
    }
    const ordered = /^\d+[.、)]\s+(.*)$/.exec(trimmed);
    if (ordered) {
      if (list !== "ol") {
        closeList();
        list = "ol";
        html.push('<ol class="my-1 list-decimal space-y-0.5 pl-4">');
      }
      html.push(`<li>${renderInline(ordered[1])}</li>`);
      continue;
    }
    closeList();
    html.push(`<p class="my-1">${renderInline(trimmed)}</p>`);
  }
  closeList();
  return html.join("");
}

function stripControls(text: string): string {
  return text.replace(CONTROL_RE, "").replace(/\n{3,}/g, "\n\n").trim();
}

function coerceValue(spec: ParamSpec | undefined, raw: string): unknown {
  const text = raw.trim().replace(/^["']|["']$/g, "");
  if (!spec) {
    const numeric = Number(text);
    return Number.isFinite(numeric) ? numeric : text;
  }
  if (spec.type === "switch") {
    return ["true", "1", "on", "yes", "开", "是"].includes(text.toLowerCase());
  }
  if (spec.type === "select") return text;
  let numeric = Number(text);
  if (!Number.isFinite(numeric)) return spec.default;
  if (typeof spec.minimum === "number") numeric = Math.max(spec.minimum, numeric);
  if (typeof spec.maximum === "number") numeric = Math.min(spec.maximum, numeric);
  return numeric;
}

async function capturePage(panel: HTMLElement | null): Promise<string | null> {
  const fab = document.querySelector<HTMLElement>("[data-assistant-fab]");
  const panelVisibility = panel?.style.visibility;
  const fabVisibility = fab?.style.visibility;
  if (panel) panel.style.visibility = "hidden";
  if (fab) fab.style.visibility = "hidden";
  try {
    const target = (document.querySelector("main") as HTMLElement | null) ?? document.body;
    const { default: html2canvas } = await import("html2canvas");
    const canvas = await html2canvas(target, {
      backgroundColor: null,
      scale: 1,
      useCORS: true,
      logging: false,
      width: Math.min(target.scrollWidth, 1280),
      height: Math.min(target.scrollHeight, 1400),
    });
    return canvas.toDataURL("image/jpeg", 0.7);
  } catch {
    return null;
  } finally {
    if (panel) panel.style.visibility = panelVisibility ?? "";
    if (fab) fab.style.visibility = fabVisibility ?? "";
  }
}

export default function AssistantPanel() {
  const { context, open, setOpen, toggle } = useAssistantStore();
  const navigate = useNavigate();

  const [messages, setMessages] = useState<ChatItem[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<AssistantStatus | null>(null);
  const [shotEnabled, setShotEnabled] = useState(false);
  const [shotBusy, setShotBusy] = useState(false);
  const [caseCache, setCaseCache] = useState<CaseMeta[]>([]);
  const [reportOpen, setReportOpen] = useState(false);
  const reportSnapshot = useExperimentStore((state) =>
    context?.caseId ? state.snapshots[context.caseId] : undefined,
  );

  const nextId = useRef(1);
  const historyRef = useRef<{ role: "user" | "assistant"; content: string }[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const executedRef = useRef<Set<string>>(new Set());
  const sweepsRef = useRef<number[]>([]);
  const panelRef = useRef<HTMLElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const chapterTitles = useMemo(
    () => new Map(chapters.map((item) => [item.id, item.title])),
    [],
  );

  // 助手自身也可被代执行：打开实验报告对话框。
  const assistantOwnActions = useMemo(
    () => [{ handle: "open_report", label: "打开实验报告", kind: "dialog" as const, run: () => setReportOpen(true) }],
    [],
  );
  useAssistantUiActions(assistantOwnActions);

  useEffect(() => {
    api.assistant.status().then(setStatus).catch(() => setStatus(null));
    api.cases.list().then(setCaseCache).catch(() => setCaseCache([]));
    setShotEnabled(window.localStorage.getItem("assistant.shot") === "1");
  }, []);

  useEffect(() => {
    const node = scrollRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [messages, loading]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
      sweepsRef.current.forEach((timer) => window.clearInterval(timer));
    };
  }, []);

  const updateMessage = useCallback((id: number, patch: Partial<ChatItem>) => {
    setMessages((previous) => previous.map((item) => (item.id === id ? { ...item, ...patch } : item)));
  }, []);

  const navCandidates = useCallback(
    (text: string) => {
      const query = text.replace(/[^\u4e00-\u9fa5a-zA-Z0-9]/g, "");
      const scored = caseCache
        .filter((item) => item.id !== context?.caseId)
        .map((item) => {
          let score = 0;
          for (let index = 0; index < item.name.length - 1; index += 1) {
            if (query.includes(item.name.slice(index, index + 2))) score += 1;
          }
          return { item, score };
        })
        .filter((entry) => entry.score > 0)
        .sort((left, right) => right.score - left.score)
        .slice(0, 6);
      return scored.map(({ item }) => ({
        path: `/chapters/${item.chapter}/case/${item.id}`,
        label: `${chapterTitles.get(item.chapter) ?? item.chapter} · ${item.name}`,
      }));
    },
    [caseCache, chapterTitles, context?.caseId],
  );

  const offlineAnswer = useCallback(
    (actionId: string, text: string, digest?: DataDigest): string => {
      if (!context) return "";
      if (actionId === "explain") return explainCase(context);
      if (actionId === "analyze") return analyzeParams(context);
      if (actionId === "diagnose") return diagnoseText(context);
      if (actionId === "guide") return operationGuide(context);
      if (actionId === "data") return analyzeDataReport(context, digest);
      if (actionId === "script" || actionId === "report") return generateScript(context);
      return answerQuestion(text, context, digest);
    },
    [context],
  );

  /** 控制符代执行后的本地反馈消息（不经过模型）。 */
  const pushLocalNote = useCallback((text: string) => {
    setMessages((previous) => [
      ...previous,
      { id: nextId.current++, role: "assistant", text, source: "offline" as const },
    ]);
  }, []);

  const executeControls = useCallback(
    (raw: string) => {
      const controller = useAssistantStore.getState().controller;
      for (const match of raw.matchAll(CONTROL_RE)) {
        const kind = match[1];
        const body = match[2].trim();
        const key = `${kind}:${body}`;
        if (executedRef.current.has(key)) continue;
        executedRef.current.add(key);

        if (kind === "HIGHLIGHT") {
          const element = document.querySelector<HTMLElement>(`[data-param="${body}"]`);
          if (element) {
            element.scrollIntoView({ behavior: "smooth", block: "center" });
            element.animate(
              [
                { boxShadow: "0 0 0 0 rgba(37,99,235,0)" },
                { boxShadow: "0 0 0 3px rgba(37,99,235,0.55)" },
                { boxShadow: "0 0 0 0 rgba(37,99,235,0)" },
              ],
              { duration: 1600 },
            );
          }
          continue;
        }

        if (kind === "NAVIGATE") {
          if (/^\/chapters\/[A-Za-z0-9_-]+\/case\/[A-Za-z0-9_-]+$/.test(body)) {
            navigate(body);
          }
          continue;
        }

        if (!controller) continue;

        if (kind === "SET_PARAMS") {
          // 多参数一次设定：a=1; b=2（支持中英文分号分隔），逐个按契约 clamp。
          for (const pair of body.split(/[;；]/)) {
            const separator = pair.indexOf("=");
            if (separator <= 0) continue;
            const pairName = pair.slice(0, separator).trim().replace(/^param:/, "");
            const pairSpec = controller.specs.find((item) => item.name === pairName);
            if (!pairSpec) continue;
            controller.setParam(pairName, coerceValue(pairSpec, pair.slice(separator + 1)));
          }
          continue;
        }

        if (kind === "CLICK") {
          void useAssistantActionStore
            .getState()
            .run(body)
            .then((action) => {
              pushLocalNote(action ? `⚙ 已代为执行：${action.label}` : `⚙ 页面没有注册可执行动作「${body}」，无法代点。`);
            });
          continue;
        }

        if (kind === "OPEN_URL") {
          if (/^https?:\/\/\S+$/i.test(body)) {
            window.open(body, "_blank", "noopener,noreferrer");
            pushLocalNote(`⚙ 已在新标签页打开链接：${body}`);
          } else {
            pushLocalNote(`⚙ 出于安全考虑，只允许打开 http(s) 链接，已忽略：${body}`);
          }
          continue;
        }

        const [rawName, ...args] = body.split("|").map((part) => part.trim());
        const name = rawName.replace(/^param:/, "");
        const spec = controller.specs.find((item) => item.name === name);
        if (!spec) continue;

        if (kind === "SET_PARAM") {
          controller.setParam(name, coerceValue(spec, args[0] ?? ""));
          continue;
        }

        if (kind === "SWEEP_PARAM") {
          const from = Number(coerceValue(spec, args[0] ?? ""));
          const to = Number(coerceValue(spec, args[1] ?? ""));
          const seconds = Math.max(1, Math.min(20, Number(args[2] ?? 6) || 6));
          if (!Number.isFinite(from) || !Number.isFinite(to) || from === to) continue;
          const steps = 8;
          let index = 0;
          const timer = window.setInterval(() => {
            index += 1;
            const value = from + ((to - from) * index) / steps;
            controller.setParam(name, coerceValue(spec, String(value)));
            if (index >= steps) window.clearInterval(timer);
          }, (seconds * 1000) / steps);
          sweepsRef.current.push(timer);
        }
      }
    },
    [navigate, pushLocalNote],
  );

  const send = useCallback(
    async (actionId: string, action: string, text: string, display: string) => {
      if (loading) return;
      if (!context) {
        setMessages((previous) => [
          ...previous,
          {
            id: nextId.current++,
            role: "assistant",
            text: "请先在章节页打开一个案例，助手才能读取参数、指标与步骤。",
            source: "offline",
          },
        ]);
        return;
      }

      const userId = nextId.current++;
      const replyId = nextId.current++;
      setMessages((previous) => [
        ...previous,
        { id: userId, role: "user", text: display },
        { id: replyId, role: "assistant", text: "", streaming: true },
      ]);
      setQuestion("");
      setLoading(true);
      executedRef.current = new Set();
      sweepsRef.current.forEach((timer) => window.clearInterval(timer));
      sweepsRef.current = [];

      const offline = offlineAnswer(actionId, text);
      const controller = useAssistantStore.getState().controller;
      // 实时采集：页面内容摘要、可代执行动作、以及本次运行的数据摘要（图表数据表 + 指标）。
      const snapshot = context.caseId ? useExperimentStore.getState().snapshots[context.caseId] : undefined;
      const digest = snapshot?.output ? buildDataDigest(snapshot.output) : undefined;
      const chatContext: AssistantChatContext = {
        chapter_id: context.chapterId,
        chapter_title: context.chapterTitle,
        case_id: context.caseId ?? "",
        case_name: context.caseName ?? "",
        page_title: document.title,
        params: context.params,
        metrics: context.metrics,
        steps: context.steps,
        controls: buildControls(controller?.specs ?? [], context.params),
        nav_candidates: navCandidates(text),
        images: context.resultSummary.images,
        charts: context.resultSummary.charts,
        page_content: collectPageContent(),
        ui_actions: useAssistantActionStore.getState().list(),
        data_digest: (digest ?? {}) as Record<string, unknown>,
      };

      let image: string | undefined;
      if (shotEnabled && status?.vision.configured) {
        setShotBusy(true);
        image = (await capturePage(panelRef.current)) ?? undefined;
        setShotBusy(false);
      }

      const payload: AssistantChatRequest = {
        question: text,
        action,
        context: chatContext,
        history: historyRef.current.slice(-6),
        image,
        offline_answer: offline,
      };

      const abort = new AbortController();
      abortRef.current = abort;
      let raw = "";
      let note = "";
      let source: "llm" | "offline" = "llm";

      try {
        const response = await api.assistant.chat(payload, abort.signal);
        if (!response.ok || !response.body) {
          throw new Error(`请求失败（HTTP ${response.status}）`);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const events = buffer.split("\n\n");
          buffer = events.pop() ?? "";
          for (const event of events) {
            const line = event.trim();
            if (!line.startsWith("data:")) continue;
            try {
              const data = JSON.parse(line.slice(5).trim());
              if (typeof data.content === "string") {
                raw += data.content;
                updateMessage(replyId, { text: stripControls(raw) });
                executeControls(raw);
              }
              if (typeof data.error === "string") note = data.error;
              if (data.done) {
                source = data.source === "offline" ? "offline" : "llm";
                if (typeof data.message === "string") note = data.message;
              }
            } catch {
              // 忽略不完整或非 JSON 的心跳行
            }
          }
        }
        if (!raw.trim()) {
          raw = offline || "（没有获得回答，请稍后重试）";
          source = "offline";
          if (!note) note = "在线回答为空，已使用离线规则";
        }
      } catch (error) {
        if (abort.signal.aborted) {
          note = "已停止生成";
        } else {
          if (!raw.trim()) {
            raw = offline;
            source = "offline";
          }
          note = error instanceof Error ? error.message : "网络异常";
        }
      } finally {
        setLoading(false);
        abortRef.current = null;
        const visible = stripControls(raw).trim();
        updateMessage(replyId, {
          text: visible || "（已停止生成）",
          streaming: false,
          source,
          note,
        });
        if (visible) {
          const entries: { role: "user" | "assistant"; content: string }[] = [
            { role: "user", content: display },
            { role: "assistant", content: visible },
          ];
          historyRef.current = [...historyRef.current, ...entries].slice(-6);
        }
      }
    },
    [context, executeControls, loading, navCandidates, offlineAnswer, shotEnabled, status, updateMessage],
  );

  const submitQuestion = () => {
    const text = question.trim();
    if (!text) return;
    void send("free", "free_chat", text, text);
  };

  const stop = () => {
    abortRef.current?.abort();
  };

  const copyMessage = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // 剪贴板不可用时静默失败
    }
  };

  const toggleShot = () => {
    if (!status?.vision.configured) return;
    const next = !shotEnabled;
    setShotEnabled(next);
    window.localStorage.setItem("assistant.shot", next ? "1" : "0");
  };

  return (
    <>
      {!open && (
        <button
          type="button"
          data-assistant-fab
          onClick={toggle}
          className="fixed bottom-5 right-5 z-40 flex items-center gap-2 rounded-full bg-brand-600 px-4 py-2.5 text-sm font-medium text-white shadow-lg shadow-brand-600/30 transition-transform hover:scale-105"
        >
          学习助手
        </button>
      )}

      {open && (
        <aside
          ref={panelRef}
          role="dialog"
          aria-label="学习助手"
          className="fixed bottom-4 right-4 z-40 flex h-[min(72vh,660px)] w-[380px] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl dark:border-slate-700 dark:bg-slate-900"
        >
          <header className="flex items-start justify-between gap-2 border-b border-slate-200 px-4 py-3 dark:border-slate-800">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <p className="text-sm font-semibold text-slate-800 dark:text-slate-100">学习助手</p>
                <span
                  className={`rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                    status?.configured
                      ? "bg-emerald-50 text-emerald-600 dark:bg-emerald-900/30 dark:text-emerald-300"
                      : "bg-amber-50 text-amber-600 dark:bg-amber-900/30 dark:text-amber-300"
                  }`}
                >
                  {status?.configured ? `在线 · ${status.model}` : "离线模式"}
                </span>
              </div>
              <p className="truncate text-xs text-slate-400">
                {context
                  ? `${context.chapterTitle} · ${context.caseName ?? context.caseId ?? "未选择案例"}`
                  : "尚未选择案例"}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="收起助手"
              className="rounded-md px-2 py-1 text-xs text-slate-400 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              ✕
            </button>
          </header>

          <div className="flex flex-wrap gap-1.5 border-b border-slate-100 px-3 py-2 dark:border-slate-800">
            {ACTIONS.map((item) => (
              <button
                key={item.id}
                type="button"
                disabled={loading}
                onClick={() => {
                  if (item.id === "report") setReportOpen(true);
                  else void send(item.id, item.action, item.question, item.label);
                }}
                className="rounded-lg border border-slate-200 px-2 py-1.5 text-xs text-slate-600 transition-colors hover:border-brand-300 hover:text-brand-700 disabled:opacity-50 dark:border-slate-700 dark:text-slate-300"
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="flex items-center justify-between gap-2 px-3 py-1.5 text-[11px] text-slate-400">
            <label className={`flex items-center gap-1.5 ${status?.vision.configured ? "cursor-pointer" : "cursor-not-allowed opacity-60"}`}>
              <input
                type="checkbox"
                checked={shotEnabled}
                disabled={!status?.vision.configured}
                onChange={toggleShot}
                className="h-3 w-3 rounded border-slate-300"
              />
              附带页面截图
            </label>
            <span className="truncate">
              {shotBusy
                ? "正在截取页面…"
                : status?.vision.configured
                  ? `视觉 · ${status.vision.model}`
                  : "未配置视觉模型"}
            </span>
          </div>

          <div ref={scrollRef} className="scrollbar-thin flex-1 space-y-3 overflow-y-auto px-3 py-3">
            {messages.length === 0 && !loading && (
              <p className="text-xs leading-relaxed text-slate-400">
                我能读取当前页面的参数、指标、步骤与内容，帮你答疑、指导操作、精准调参、分析图表数据，也能代你点按钮（导出图片、打开报告等）。可直接提问，例如「这个页面怎么操作」「把阈值从 30 调到 120」「分析当前图表数据」。
              </p>
            )}

            {messages.map((item) =>
              item.role === "user" ? (
                <div key={item.id} className="flex justify-end">
                  <p className="max-w-[85%] whitespace-pre-wrap break-words rounded-xl rounded-br-sm bg-brand-600 px-3 py-2 text-xs leading-relaxed text-white">
                    {item.text}
                  </p>
                </div>
              ) : (
                <div key={item.id} className="space-y-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {item.source && !item.streaming && (
                      <span
                        className={`rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                          item.source === "llm"
                            ? "bg-brand-50 text-brand-700 dark:bg-brand-900/30 dark:text-brand-300"
                            : "bg-amber-50 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300"
                        }`}
                      >
                        {item.source === "llm" ? "在线大模型" : "离线规则"}
                      </span>
                    )}
                    {item.streaming && <span className="text-[10px] text-slate-400">正在生成…</span>}
                    {item.note && (
                      <span className="min-w-0 flex-1 truncate text-[10px] text-slate-400" title={item.note}>
                        {item.note}
                      </span>
                    )}
                  </div>
                  <div
                    className="text-xs leading-relaxed text-slate-600 dark:text-slate-300"
                    dangerouslySetInnerHTML={{ __html: renderMarkdown(item.text || "…") }}
                  />
                  {!item.streaming && item.text && (
                    <button
                      type="button"
                      onClick={() => void copyMessage(item.text)}
                      className="text-[10px] text-slate-400 hover:text-brand-600"
                    >
                      复制
                    </button>
                  )}
                </div>
              ),
            )}
          </div>

          <footer className="border-t border-slate-200 p-2 dark:border-slate-800">
            <div className="flex items-end gap-2">
              <textarea
                rows={1}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    submitQuestion();
                  }
                }}
                placeholder="问点什么，或说“把阈值调到 80”…"
                className="max-h-24 min-h-[36px] flex-1 resize-none rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs text-slate-700 outline-none focus:border-brand-400 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              />
              {loading ? (
                <button
                  type="button"
                  onClick={stop}
                  className="rounded-lg bg-rose-500 px-3 py-2 text-xs font-medium text-white hover:bg-rose-600"
                >
                  停止
                </button>
              ) : (
                <button
                  type="button"
                  onClick={submitQuestion}
                  className="rounded-lg bg-brand-600 px-3 py-2 text-xs font-medium text-white hover:bg-brand-700"
                >
                  发送
                </button>
              )}
            </div>
          </footer>
        </aside>
      )}

      {reportOpen && (
        <ReportDialog
          snapshot={reportSnapshot}
          chapterTitle={context?.chapterTitle}
          onClose={() => setReportOpen(false)}
        />
      )}
    </>
  );
}
