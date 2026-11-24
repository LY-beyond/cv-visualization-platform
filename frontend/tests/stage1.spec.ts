import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page, type Response } from "@playwright/test";

async function go(page: Page, path = ""): Promise<void> {
  const relative = path.replace(/^\/+/, "");
  await page.goto(relative ? `./${relative}` : "./");
}

async function expectNoSeriousViolations(page: Page): Promise<void> {
  const result = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  const violations = result.violations
    .filter((violation) => violation.impact === "serious" || violation.impact === "critical")
    .map((violation) => ({
      id: violation.id,
      impact: violation.impact,
      nodes: violation.nodes.map((node) => ({ target: node.target, summary: node.failureSummary })),
    }));
  expect(violations).toEqual([]);
}

test("搜索支持快捷键、筛选、焦点圈定归还和案例直达", async ({ page }) => {
  await go(page);
  const trigger = page.getByRole("button", { name: "搜索案例 Ctrl K" });
  await trigger.focus();
  await page.keyboard.press("Control+K");

  const dialog = page.getByRole("dialog", { name: "全局案例检索" });
  const input = page.getByRole("combobox", { name: "搜索案例" });
  const options = page.getByRole("listbox", { name: "案例搜索结果" }).getByRole("option");
  await expect(dialog).toBeVisible();
  await expect(input).toBeFocused();
  await expect(options.first()).toBeVisible();

  const total = await options.count();
  await page.keyboard.press("ArrowDown");
  await expect(input).toHaveAttribute("aria-activedescendant", "case-search-option-1");
  await page.keyboard.press("ArrowUp");
  await expect(input).toHaveAttribute("aria-activedescendant", "case-search-option-0");

  await page.getByLabel(/^章节/).selectOption("ch4");
  await expect(options.first()).toBeVisible();
  expect(await options.count()).toBeLessThan(total);
  for (const text of await options.allTextContents()) expect(text).toContain("图像语义分割");

  const capability = page.getByLabel(/^能力/);
  const firstCapability = await capability.locator("option").nth(1).getAttribute("value");
  expect(firstCapability).toBeTruthy();
  await capability.selectOption(firstCapability!);
  await expect(options.first()).toBeVisible();
  await page.getByLabel(/^学习状态/).selectOption("unvisited");
  await expect(options.first()).toBeVisible();

  await page.getByLabel(/^章节/).selectOption("all");
  await capability.selectOption("all");
  await input.fill("graph_cut");
  await expect(options).toHaveCount(1);
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/chapters\/ch4\/case\/graph_cut\/?$/);
  await expect(trigger).toBeFocused();

  await page.keyboard.press("Control+K");
  await expect(input).toBeFocused();
  await page.getByRole("button", { name: "关闭案例搜索" }).focus();
  await page.keyboard.press("Shift+Tab");
  expect(await page.evaluate(() => document.querySelector('[role="dialog"]')?.contains(document.activeElement))).toBe(true);
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(trigger).toBeFocused();
});

test("PATH 深链在刷新和前进后退后保持关卡联动", async ({ page }) => {
  await go(page, "path?level=geo-1");
  const title = page.locator(".cv-level-panel-head h2");
  await expect(title).toHaveText("运动估计与相机标定");
  await page.reload();
  await expect(title).toHaveText("运动估计与相机标定");

  await page.getByRole("button", { name: "目标跟踪", exact: true }).click();
  await expect(title).toHaveText("目标跟踪");
  await expect(page).toHaveURL(/[?&]level=track-1/);
  await page.goBack();
  await expect(title).toHaveText("运动估计与相机标定");
  await expect(page).toHaveURL(/[?&]level=geo-1/);
  await page.goForward();
  await expect(title).toHaveText("目标跟踪");
});

test("GRAPH 文本节点列表可用键盘进入案例", async ({ page }) => {
  await go(page, "graph");
  await page.getByText("使用文本列表浏览图谱", { exact: false }).click();
  const caseLink = page.getByRole("button", { name: /案例\s*optical_flow_lk/ });
  await caseLink.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/chapters\/ch8\/case\/optical_flow_lk\/?$/);
});

test("3D 场景支持键盘旋转重置并响应 reduced-motion", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await go(page, "chapters/ch8/case/epipolar_geometry");
  const canvas = page.locator("canvas[aria-keyshortcuts]").first();
  await expect(canvas).toBeVisible();
  expect(await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches)).toBe(true);
  await canvas.focus();
  await expect(canvas).toBeFocused();
  const before = await canvas.screenshot();
  await page.keyboard.press("ArrowRight");
  const rotated = await canvas.screenshot();
  expect(rotated.equals(before)).toBe(false);
  await page.keyboard.press("Home");
  const reset = await canvas.screenshot();
  expect(reset.equals(before)).toBe(true);
});

test("390px 代表页面无整页横向溢出", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const paths = [
    "",
    "path?level=geo-1",
    "graph",
    "chapters/ch8/case/epipolar_geometry",
    "chapters/ch4/case/graph_cut",
    "chapters/ch2-stitch/case/feature_matching",
  ];
  for (const path of paths) {
    await go(page, path);
    await expect(page.locator("main")).toBeVisible();
    await page.waitForLoadState("networkidle");
    const layout = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      offenders: Array.from(document.querySelectorAll<HTMLElement>("body *")).flatMap((element) => {
        const rect = element.getBoundingClientRect();
        if (rect.width <= 0 || rect.left >= innerWidth || rect.right <= innerWidth + 1) return [];
        const style = getComputedStyle(element);
        return [{
          selector: `${element.tagName.toLowerCase()}${element.id ? `#${element.id}` : ""}.${String(element.className).slice(0, 100)}`,
          left: Math.round(rect.left),
          right: Math.round(rect.right),
          width: Math.round(rect.width),
          overflowX: style.overflowX,
          position: style.position,
        }];
      }).slice(0, 16),
    }));
    expect(layout.scrollWidth, `页面横向溢出：${path || "首页"}；${JSON.stringify(layout.offenders)}`).toBeLessThanOrEqual(390);
  }
});

test("核心页面与搜索没有 serious/critical 无障碍问题", async ({ page }) => {
  await go(page);
  await expect(page.getByRole("heading", { level: 1 }).first()).toBeVisible();
  await expectNoSeriousViolations(page);
  await page.keyboard.press("Control+K");
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(page.getByRole("listbox", { name: "案例搜索结果" }).getByRole("option").first()).toBeVisible();
  await expectNoSeriousViolations(page);
  await page.keyboard.press("Escape");

  await go(page, "path?level=geo-1");
  await expect(page.locator(".cv-level-panel-head h2")).toHaveText("运动估计与相机标定");
  await expectNoSeriousViolations(page);

  await go(page, "chapters/ch8/case/epipolar_geometry");
  await expect(page.locator("canvas[aria-keyshortcuts]").first()).toBeVisible();
  await expectNoSeriousViolations(page);
});

test("暗色偏好与共享实验室默认视图在深链刷新后保持", async ({ page }) => {
  await go(page, "chapters/ch2-stitch/case/ransac_filter");
  const ransac = page.getByRole("button", { name: "RANSAC", exact: true });
  await expect(ransac).toHaveAttribute("aria-pressed", "true");
  await page.reload();
  await expect(ransac).toHaveAttribute("aria-pressed", "true");

  await page.getByRole("button", { name: "切换到暗色模式" }).click();
  await expect(page.locator("html")).toHaveClass(/\bdark\b/);
  expect(await page.evaluate(() => localStorage.getItem("cv-platform-theme"))).toBe("dark");

  await go(page, "chapters/ch2-stitch/case/stitch_preview");
  const stitch = page.getByRole("button", { name: "拼接预览", exact: true });
  await expect(stitch).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("html")).toHaveClass(/\bdark\b/);
  await page.reload();
  await expect(stitch).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("html")).toHaveClass(/\bdark\b/);
  await expect(page.getByRole("button", { name: "切换到亮色模式" })).toBeVisible();
});

test("首屏预算：未压缩 JS/CSS 小于 1 MB 且不加载无关实验", async ({ page }) => {
  const responses: Response[] = [];
  const baseURL = new URL(test.info().project.use.baseURL as string);
  const origin = baseURL.origin;
  const isProduction = baseURL.pathname.startsWith("/app/");
  page.on("response", (response) => {
    const request = response.request();
    if (new URL(response.url()).origin !== origin) return;
    if (request.resourceType() === "script" || request.resourceType() === "stylesheet") responses.push(response);
  });
  await go(page);
  await page.waitForLoadState("networkidle");

  const assets = await Promise.all(responses.map(async (response) => ({
    url: response.url(),
    bytes: (await response.body()).byteLength,
  })));
  const uniqueAssets = Array.from(new Map(assets.map((asset) => [asset.url, asset])).values());
  const totalBytes = uniqueAssets.reduce((sum, asset) => sum + asset.bytes, 0);
  const forbidden = uniqueAssets.filter((asset) => /three|tensorflow|onnxruntime|html2canvas|GanLab|PoseLab|Segmentation3DLab|GeometryLab|OpticalFlowLab|FeatureLab/i.test(asset.url));
  console.log("首屏预算实测", { totalBytes, assets: uniqueAssets.map((asset) => ({ name: asset.url.split("/").pop(), bytes: asset.bytes })) });
  expect(forbidden).toEqual([]);
  if (isProduction) expect(totalBytes).toBeLessThan(1_048_576);
  else test.info().annotations.push({ type: "预算口径", description: `开发资源含 Vite HMR，实测 ${totalBytes} 字节；1 MB 预算仅对生产 /app/ 断言。` });
});
