import { Link, useLocation } from "react-router-dom";

import { openCaseSearch } from "../components/search/CaseSearch";

/** 未知路由的友好 404：给出首页、学习路径与全局搜索三个恢复入口。 */
export default function NotFoundPage() {
  const location = useLocation();

  const linkClass =
    "inline-flex items-center justify-center rounded-xl border border-slate-200 bg-white px-4 py-2 text-sm font-medium text-slate-700 transition-colors hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:border-brand-700 dark:hover:text-brand-200";

  return (
    <section className="mx-auto max-w-xl py-10 text-center lg:py-16" aria-labelledby="not-found-title">
      <p className="text-5xl font-black text-gradient-brand">404</p>
      <h1 id="not-found-title" className="mt-3 text-2xl font-bold text-slate-900 dark:text-white">
        没有找到这个页面
      </h1>
      <p className="mt-3 text-sm leading-6 text-slate-600 dark:text-slate-400">
        地址 <code className="rounded bg-slate-100 px-1.5 py-0.5 text-xs text-slate-700 dark:bg-slate-800 dark:text-slate-300">{location.pathname}</code>{" "}
        不存在，可能已被移动或输入有误。可以从下面的入口继续学习。
      </p>
      <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
        <Link to="/" className={linkClass}>返回首页</Link>
        <Link to="/path" className={linkClass}>学习路径</Link>
        <button type="button" onClick={openCaseSearch} className={linkClass}>
          搜索案例
          <kbd className="ml-2 rounded border border-slate-200 px-1.5 py-0.5 font-sans text-[10px] text-slate-500 dark:border-slate-700 dark:text-slate-400">Ctrl K</kbd>
        </button>
      </div>
    </section>
  );
}
