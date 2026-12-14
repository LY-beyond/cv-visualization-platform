/**
 * 滑块已填充进度（--range-progress）。
 *
 * 全局 CSS 用 linear-gradient 画滑块的蓝色已填充段，比例来自 CSS 变量；
 * 变量缺省值是 30%，所以任何没有显式设置它的 input[type=range] 都会显示成
 * 「滑块在右边、蓝条卡在 30%」的错位。这里提供纯函数与一次性安装器：
 * - 组件内联设置（SliderRow 等）负责常规渲染；
 * - 安装器负责兜底那些直接写 <input type="range"> 的组件（挂载、交互与定时同步）。
 *
 * 组件里点「重置」这类按钮时，滑块 value 由 React 程序化改写，既不会触发
 * input 事件也不会改变 DOM 结构，因此安装器额外用低频定时器校正这类失同步。
 */

export function rangeProgressPercent(value: number, min: number, max: number): number {
  if (!Number.isFinite(value) || !Number.isFinite(min) || !Number.isFinite(max) || max <= min) return 0;
  const percent = ((value - min) / (max - min)) * 100;
  return Math.min(100, Math.max(0, percent));
}

function syncInput(input: HTMLInputElement): void {
  const min = Number(input.min === "" ? 0 : input.min);
  const max = Number(input.max === "" ? 100 : input.max);
  const value = Number(input.value);
  const percent = `${rangeProgressPercent(value, min, max)}%`;
  if (input.dataset.rangeProgress === percent) return;
  input.dataset.rangeProgress = percent;
  input.style.setProperty("--range-progress", percent);
}

function syncAll(): void {
  document.querySelectorAll<HTMLInputElement>('input[type="range"]').forEach(syncInput);
}

/** 在应用入口调用一次；返回卸载函数（测试或热更新时可用）。 */
export function installRangeProgress(): () => void {
  let scheduled = 0;
  const schedule = () => {
    if (scheduled) return;
    scheduled = requestAnimationFrame(() => {
      scheduled = 0;
      syncAll();
    });
  };
  const onInput = (event: Event) => {
    const target = event.target;
    if (target instanceof HTMLInputElement && target.type === "range") syncInput(target);
  };
  document.addEventListener("input", onInput, true);
  const observer = new MutationObserver(schedule);
  observer.observe(document.body, { childList: true, subtree: true });
  // 兜底程序化改值（如「重置」按钮把 value 写回默认），页面不可见时不做无谓计算
  const timer = window.setInterval(() => {
    if (!document.hidden) syncAll();
  }, 320);
  schedule();
  return () => {
    document.removeEventListener("input", onInput, true);
    observer.disconnect();
    window.clearInterval(timer);
    if (scheduled) cancelAnimationFrame(scheduled);
  };
}
