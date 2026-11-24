import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { useNavigate } from "react-router-dom";

import { api } from "../../api/client";
import {
  buildCaseCatalog,
  casePath,
  filterCaseCatalog,
  type CaseCatalogEntry,
  type LearningFilter,
} from "../../cases/caseCatalog";
import { activeChapters } from "../../chapters/config";
import { useProgressStore } from "../../stores/progressStore";

const OPEN_SEARCH_EVENT = "cvp:open-case-search";
const focusableSelector =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';

export function openCaseSearch(): void {
  window.dispatchEvent(new CustomEvent(OPEN_SEARCH_EVENT));
}

export default function CaseSearch() {
  const navigate = useNavigate();
  const visitedCases = useProgressStore((state) => state.visitedCases);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [entries, setEntries] = useState<CaseCatalogEntry[]>([]);
  const [query, setQuery] = useState("");
  const [chapter, setChapter] = useState("all");
  const [capability, setCapability] = useState("all");
  const [difficulty, setDifficulty] = useState("all");
  const [learning, setLearning] = useState<LearningFilter>("all");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);

  const close = useCallback(() => setOpen(false), []);
  const show = useCallback(() => {
    restoreFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setOpen(true);
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLocaleLowerCase() === "k") {
        event.preventDefault();
        if (open) close();
        else show();
      }
    };
    const onOpen = () => show();
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener(OPEN_SEARCH_EVENT, onOpen);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener(OPEN_SEARCH_EVENT, onOpen);
    };
  }, [close, open, show]);

  useEffect(() => {
    if (!open) {
      restoreFocusRef.current?.focus();
      return;
    }
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    window.requestAnimationFrame(() => inputRef.current?.focus());
    if (entries.length === 0 && !loading) {
      setLoading(true);
      setError("");
      api.cases
        .list()
        .then((items) => setEntries(buildCaseCatalog(items)))
        .catch((reason: unknown) => setError(reason instanceof Error ? reason.message : "案例目录加载失败"))
        .finally(() => setLoading(false));
    }
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, [open]); // 目录仅在每次打开且尚为空时请求

  const capabilities = useMemo(
    () => Array.from(new Set(entries.flatMap((entry) => entry.capabilities))).sort((a, b) => a.localeCompare(b, "zh-CN")),
    [entries],
  );
  const results = useMemo(
    () => filterCaseCatalog(entries, { query, chapter, capability, difficulty, learning, visitedCases }),
    [capability, chapter, difficulty, entries, learning, query, visitedCases],
  );

  useEffect(() => setActiveIndex(0), [query, chapter, capability, difficulty, learning]);
  useEffect(() => {
    document.getElementById(`case-search-option-${activeIndex}`)?.scrollIntoView({ block: "nearest" });
  }, [activeIndex]);

  const openResult = useCallback(
    (entry: CaseCatalogEntry) => {
      navigate(casePath(entry));
      close();
    },
    [close, navigate],
  );

  const onInputKeyDown = (event: ReactKeyboardEvent<HTMLInputElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActiveIndex((index) => (results.length === 0 ? 0 : (index + 1) % results.length));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((index) => (results.length === 0 ? 0 : (index - 1 + results.length) % results.length));
    } else if (event.key === "Enter" && results[activeIndex]) {
      event.preventDefault();
      openResult(results[activeIndex]);
    }
  };

  const onDialogKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      close();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(focusableSelector) ?? []);
    if (focusable.length === 0) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  };

  return (
    <>
      <button
        type="button"
        onClick={show}
        className="ml-auto flex min-w-0 items-center gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-sm text-slate-500 transition-colors hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300 dark:hover:border-brand-700 dark:hover:text-brand-200"
        aria-label="搜索案例 Ctrl K"
        aria-keyshortcuts="Control+K Meta+K"
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4 shrink-0" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <circle cx="11" cy="11" r="7" />
          <path d="m20 20-4-4" />
        </svg>
        <span className="hidden md:inline">搜索案例</span>
        <kbd className="hidden rounded border border-slate-200 px-1.5 py-0.5 font-sans text-[10px] text-slate-500 dark:border-slate-700 dark:text-slate-400 lg:inline">Ctrl K</kbd>
      </button>

      {open && (
        <div
          className="fixed inset-0 z-[80] flex items-start justify-center bg-slate-950/60 px-3 pb-6 pt-[8vh] backdrop-blur-sm sm:px-6"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) close();
          }}
        >
          <div
            ref={dialogRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="case-search-title"
            className="flex max-h-[84vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl dark:border-slate-700 dark:bg-slate-900"
            onKeyDown={onDialogKeyDown}
          >
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4 dark:border-slate-800">
              <div>
                <h2 id="case-search-title" className="text-lg font-bold text-slate-900 dark:text-white">全局案例检索</h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">按名称、概念或案例 ID 搜索，使用方向键选择，Enter 打开</p>
              </div>
              <button type="button" onClick={close} aria-label="关闭案例搜索" className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800">✕</button>
            </div>

            <div className="space-y-3 border-b border-slate-200 p-4 dark:border-slate-800 sm:p-5">
              <label htmlFor="case-search-input" className="sr-only">搜索案例</label>
              <input
                ref={inputRef}
                id="case-search-input"
                role="combobox"
                aria-expanded="true"
                aria-controls="case-search-results"
                aria-autocomplete="list"
                aria-activedescendant={results[activeIndex] ? `case-search-option-${activeIndex}` : undefined}
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                onKeyDown={onInputKeyDown}
                placeholder="例如：RANSAC、光流、graph_cut"
                className="w-full rounded-xl border border-brand-300 bg-white px-4 py-3 text-base text-slate-900 outline-none ring-2 ring-brand-100 placeholder:text-slate-400 dark:border-brand-700 dark:bg-slate-950 dark:text-white dark:ring-brand-900/30"
              />
              <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
                <label className="text-xs text-slate-500 dark:text-slate-400">章节
                  <select value={chapter} onChange={(event) => setChapter(event.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200">
                    <option value="all">全部章节</option>
                    {activeChapters.map((item) => <option key={item.id} value={item.id}>{item.title}</option>)}
                  </select>
                </label>
                <label className="text-xs text-slate-500 dark:text-slate-400">能力
                  <select value={capability} onChange={(event) => setCapability(event.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200">
                    <option value="all">全部能力</option>
                    {capabilities.map((item) => <option key={item} value={item}>{item}</option>)}
                  </select>
                </label>
                <label className="text-xs text-slate-500 dark:text-slate-400">难度
                  <select value={difficulty} onChange={(event) => setDifficulty(event.target.value)} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200">
                    <option value="all">全部难度</option>
                    {[1, 2, 3, 4, 5].map((item) => <option key={item} value={item}>{item} 星</option>)}
                  </select>
                </label>
                <label className="text-xs text-slate-500 dark:text-slate-400">学习状态
                  <select value={learning} onChange={(event) => setLearning(event.target.value as LearningFilter)} className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2 py-2 text-sm text-slate-700 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200">
                    <option value="all">全部状态</option>
                    <option value="unvisited">未访问</option>
                    <option value="visited">已访问</option>
                  </select>
                </label>
              </div>
            </div>

            <div className="flex items-center justify-between px-5 py-2 text-xs text-slate-500 dark:text-slate-400">
              <span aria-live="polite">{loading ? "正在加载案例目录…" : `找到 ${results.length} 个案例`}</span>
              <span>Esc 关闭</span>
            </div>
            {error && <p role="alert" className="mx-5 mb-3 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700 dark:bg-red-950/40 dark:text-red-300">{error}，请确认后端服务已启动。</p>}
            <div id="case-search-results" role="listbox" aria-label="案例搜索结果" className="min-h-28 flex-1 overflow-y-auto px-3 pb-3">
              {!loading && !error && results.length === 0 && <p className="px-3 py-10 text-center text-sm text-slate-500">没有匹配案例，请减少关键词或重置筛选条件。</p>}
              {results.map((entry, index) => {
                const active = index === activeIndex;
                const visited = visitedCases.includes(entry.meta.id);
                return (
                  <button
                    id={`case-search-option-${index}`}
                    key={entry.meta.id}
                    type="button"
                    role="option"
                    aria-selected={active}
                    onMouseEnter={() => setActiveIndex(index)}
                    onClick={() => openResult(entry)}
                    className={`mb-1 flex w-full items-start gap-3 rounded-xl px-3 py-3 text-left ${active ? "bg-brand-50 dark:bg-brand-950/40" : "hover:bg-slate-50 dark:hover:bg-slate-800/60"}`}
                  >
                    <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${visited ? "bg-emerald-500" : "bg-slate-300 dark:bg-slate-600"}`} aria-hidden="true" />
                    <span className="min-w-0 flex-1">
                      <span className="flex flex-wrap items-center gap-2">
                        <strong className="text-sm text-slate-900 dark:text-white">{entry.meta.name}</strong>
                        <code className="text-[10px] text-slate-600 dark:text-slate-400">{entry.meta.id}</code>
                      </span>
                      <span className="mt-1 block line-clamp-1 text-xs text-slate-600 dark:text-slate-400">{entry.meta.description}</span>
                      <span className="mt-1.5 flex flex-wrap gap-1.5 text-[10px] text-slate-600 dark:text-slate-400">
                        <span>{entry.chapterTitle}</span><span>·</span><span>{entry.difficulty} 星</span><span>·</span><span>{visited ? "已访问" : "未访问"}</span>
                        {entry.capabilities.slice(0, 2).map((item) => <span key={item} className="rounded bg-slate-100 px-1.5 py-0.5 dark:bg-slate-800">{item}</span>)}
                      </span>
                    </span>
                    <span className="shrink-0 text-brand-600 dark:text-brand-300" aria-hidden="true">↵</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
