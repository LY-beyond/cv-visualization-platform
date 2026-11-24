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
