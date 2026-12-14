import { fileURLToPath } from "node:url";
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const sampleImage = fileURLToPath(new URL("../public/labs/lab2/images/panorama.jpg", import.meta.url));
const stereoLeft = fileURLToPath(new URL("./fixtures/stereo-left.jpg", import.meta.url));
const stereoRight = fileURLToPath(new URL("./fixtures/stereo-right.jpg", import.meta.url));

async function go(page: Page, path: string): Promise<void> {
  await page.goto(`./${path.replace(/^\/+/, "")}`);
}

test("第四阶段：Hough 累加器与形态学逐步结果可交互且窄屏不溢出", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "chapters/ch2/case/hough_transform");
  await expect(page.getByText("检测到的直线", { exact: true })).toBeVisible();
  await page.getByRole("group", { name: "Hough 视图" }).getByRole("button", { name: "累加器", exact: true }).click();
  await expect(page.getByLabel("Hough 变换视图：原图、边缘、参数空间累加器与直线回投")).toBeVisible();
  await expect(page.locator("table tbody tr").first()).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await go(page, "chapters/ch4/case/morphology_ops");
  await expect(page.getByLabel("二值输入二值图")).toBeVisible();
  await page.getByRole("group", { name: "形态学运算" }).getByRole("button", { name: "闭运算", exact: true }).click();
  await expect(page.getByLabel("最终结果二值图")).toBeVisible();
  expect(await page.locator("canvas").count()).toBeGreaterThanOrEqual(4);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("第四阶段：双目代价曲线与真实图像点云版本导出可用", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "chapters/ch8/case/block_matching");
  await expect(page.getByText(/探针块代价曲线/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("有效像素占比", { exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await go(page, "chapters/ch8/case/triangulation");
  const source = page.getByRole("group", { name: "重建来源" });
  await source.getByRole("button", { name: "真实图像", exact: true }).click();
  const inputs = page.locator('input[type="file"]');
  await inputs.nth(0).setInputFiles(stereoLeft);
  await inputs.nth(1).setInputFiles(stereoRight);
  await page.getByRole("button", { name: "运行真实图像重建", exact: true }).click();

  const versionSelect = page.getByLabel("点云版本");
  await expect(versionSelect).toBeVisible({ timeout: 60_000 });
  await expect(page.getByText("—", { exact: true }).first()).toBeVisible();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "导出 CSV", exact: true }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(/^points-\d+\.csv$/);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("第四阶段：后端 GrabCut 与后端双图匹配产出真实结果且窄屏不溢出", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "chapters/ch4/case/graph_cut");
  const engine = page.getByRole("group", { name: "分割引擎" });
  await expect(engine).toBeVisible();
  await engine.getByRole("button", { name: "后端 GrabCut", exact: true }).click();
  await page.getByRole("button", { name: "运行后端 GrabCut", exact: true }).click();

  const backendPanel = page.getByText("后端 GrabCut 结果", { exact: true });
  await expect(backendPanel).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('img[src^="data:image/png"]').first()).toBeVisible();
  await expect(page.locator('[role="alert"]', { hasText: "后端" })).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await go(page, "chapters/ch2-stitch/case/feature_matching");
  const source = page.getByRole("group", { name: "图像输入来源" });
  await source.getByRole("button", { name: "双图上传", exact: true }).click();
  const inputs = page.locator('input[type="file"]');
  await inputs.nth(0).setInputFiles(sampleImage);
  await inputs.nth(1).setInputFiles(sampleImage);

  const matchEngine = page.getByRole("group", { name: "特征匹配引擎" });
  await matchEngine.getByRole("button", { name: "后端 ORB/SIFT", exact: true }).click();
  await page.getByRole("button", { name: "运行后端匹配", exact: true }).click();

  const resultPanel = page.getByText("后端 OpenCV 结果", { exact: true });
  await expect(resultPanel).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('[role="alert"]')).toHaveCount(0);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("第四阶段：学习路径背景图可加载且实验档案窄屏不溢出", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "path");
  await expect(page.locator(".cv-world-card").first()).toBeVisible();
  const backgroundLoaded = await page.evaluate(async () => {
    const card = document.querySelector(".cv-world-card");
    const value = card ? getComputedStyle(card).getPropertyValue("--world-bg-image") : "";
    const url = value.match(/url\("(.+)"\)/)?.[1];
    if (!url) return false;
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
      return image.naturalWidth > 0;
    } catch {
      return false;
    }
  });
  expect(backgroundLoaded).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await go(page, "labs/lab5");
  await expect(page.getByRole("heading", { name: "Faster R-CNN" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("第四阶段：学习路径仅在点击关卡时切换右侧详情", async ({ page }) => {
  await go(page, "path");
  const card = page.locator("#foundations");
  await expect(card).toBeVisible();
  const panelTitle = page.locator(".cv-level-panel h2").first();
  const initial = (await panelTitle.textContent()) ?? "";

  // 悬停不再切换详情
  await card.locator(".world-level-node").nth(2).hover();
  await page.waitForTimeout(300);
  expect(await panelTitle.textContent()).toBe(initial);

  // 点击才切换
  await card.locator(".world-level-node").nth(2).click();
  await expect(panelTitle).not.toHaveText(initial);
});

test("第四阶段：识别与前沿 10 个关卡全部完整显示", async ({ page }) => {
  await go(page, "path");
  const card = page.locator("#recognition-frontier");
  await expect(card).toBeVisible();
  const nodes = card.locator(".world-level-node");
  await expect(nodes).toHaveCount(10);

  const map = await card.locator(".cv-world-map").boundingBox();
  expect(map).not.toBeNull();
  for (let index = 0; index < 10; index += 1) {
    const box = await nodes.nth(index).boundingBox();
    expect(box).not.toBeNull();
    expect(box!.x).toBeGreaterThanOrEqual(map!.x - 1);
    expect(box!.x + box!.width).toBeLessThanOrEqual(map!.x + map!.width + 1);
    expect(box!.y).toBeGreaterThanOrEqual(map!.y - 1);
    expect(box!.y + box!.height).toBeLessThanOrEqual(map!.y + map!.height + 1);
  }
});

test("第四阶段：程序化重置后滑块蓝条与数值保持同步", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "chapters/ch11/case/diffusion_lab");
  const slider = page.getByLabel("前向扩散步 t");
  await expect(slider).toBeVisible();
  await slider.evaluate((node) => {
    const input = node as HTMLInputElement;
    input.value = input.max;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await expect.poll(() => slider.evaluate((node) => node.style.getPropertyValue("--range-progress").trim())).toBe("100%");

  await page.getByRole("button", { name: "重置", exact: true }).first().click();
  await expect.poll(() => slider.evaluate((node) => node.style.getPropertyValue("--range-progress").trim())).toBe("0%");
});

test("第二阶段：卷积滑窗动画逐项相乘写入输出且窄屏不溢出", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });

  await go(page, "chapters/ch2/case/conv_slide");
  const section = page.locator("#case-conv_slide");
  await expect(section.getByText("输入特征图 7×7", { exact: true })).toBeVisible();

  // 自动播放：逐项乘积推进，累加项数从 0 增加到 9
  await expect(section.getByText(/累加和 Σ（[1-9]\/9 项）/)).toBeVisible({ timeout: 15_000 });
  await section.getByRole("button", { name: "暂停", exact: true }).click();

  // 重置回到第一个窗口，再按窗口前进一帧对齐
  await section.getByRole("button", { name: "重置", exact: true }).click();
  await expect(section.getByText("窗口 1/25 · 阶段 1/11", { exact: true })).toBeVisible();
  await section.getByRole("button", { name: "下一窗口", exact: true }).click();
  await expect(section.getByText("窗口 2/25 · 阶段 1/11", { exact: true })).toBeVisible();

  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("第三阶段：卷积梯度显微镜滑窗随步骤平移且逐项乘积递进", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "chapters/ch3/case/conv_gradient_lab");
  const section = page.locator("#case-conv_gradient_lab");
  await expect(section.getByText("X 输入", { exact: true })).toBeVisible();

  // 滑窗覆盖层随输出位置在 4×4 输入上平移
  const slideWindow = section.locator("div.pointer-events-none.ring-amber-400").first();
  const before = await slideWindow.evaluate((node) => getComputedStyle(node).transform);
  await section.getByRole("button", { name: /^13\./ }).click();
  await expect.poll(() => slideWindow.evaluate((node) => getComputedStyle(node).transform)).not.toBe(before);

  // 逐项乘积条随步骤推进
  await section.getByRole("button", { name: /^7\./ }).click();
  await expect(section.getByText("逐项乘积 X·K（5/9）")).toBeVisible();

  // 参数更新模式没有感受野窗口
  await section.getByRole("group", { name: "视图模式" }).getByRole("button", { name: "参数更新", exact: true }).click();
  await expect(section.locator("div.pointer-events-none.ring-amber-400")).toHaveCount(0);
});

test("第四阶段：Canny 流程卡片点击后自动重播该步动画", async ({ page }) => {
  await go(page, "chapters/ch4/case/canny_steps");
  const section = page.locator("#case-canny_steps");
  const mainCanvas = section.locator("canvas").first();
  await expect(section.getByRole("button", { name: /^第 1 步/ })).toBeVisible();

  // 点击流程卡片：当前步骤切换、卡片高亮，画布从相位 0 自动重播
  await section.getByRole("button", { name: /^第 3 步/ }).click();
  await expect(section.getByText("第 3/6 步 · 梯度幅值", { exact: true })).toBeVisible();
  await expect(section.getByRole("button", { name: /^第 3 步/ })).toHaveAttribute("aria-current", "step");
  const firstFrame = await mainCanvas.evaluate((canvas) => canvas.toDataURL());
  await page.waitForTimeout(600);
  const laterFrame = await mainCanvas.evaluate((canvas) => canvas.toDataURL());
  expect(firstFrame).not.toBe(laterFrame);

  // 暂停后画面冻结，重播本步可继续推进
  await section.getByRole("button", { name: "暂停", exact: true }).click();
  const paused = await mainCanvas.evaluate((canvas) => canvas.toDataURL());
  await page.waitForTimeout(500);
  expect(await mainCanvas.evaluate((canvas) => canvas.toDataURL())).toBe(paused);
});

test("第四阶段：未知路由显示友好 404 且恢复入口可用", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });

  await go(page, "no-such-page/deep/link");
  await expect(page.getByRole("heading", { name: "没有找到这个页面" })).toBeVisible();
  await expect(page.getByText("/no-such-page/deep/link", { exact: true })).toBeVisible();

  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  expect(results.violations.filter((item) => item.impact === "serious" || item.impact === "critical")).toEqual([]);

  await page.locator("#main-content").getByRole("link", { name: "学习路径", exact: true }).click();
  await expect(page).toHaveURL(/\/path$/);
  await page.goBack();
  await expect(page.getByRole("heading", { name: "没有找到这个页面" })).toBeVisible();

  await page.locator("#main-content").getByRole("button", { name: /搜索案例/ }).click();
  await expect(page.getByRole("dialog", { name: "全局案例检索" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("heading", { name: "没有找到这个页面" })).toBeVisible();
});
