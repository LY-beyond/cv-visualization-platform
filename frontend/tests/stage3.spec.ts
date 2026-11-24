import { readFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";

async function go(page: Page, path: string): Promise<void> {
  await page.goto(`./${path.replace(/^\/+/, "")}`);
}

async function keyboardClick(page: Page, locator: ReturnType<Page["getByRole"]>): Promise<void> {
  await locator.focus();
  await page.keyboard.press("Enter");
}

test("第三阶段：键盘完成预测实验解释、离线报告导出和全站进度同步", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await go(page, "chapters/ch5/case/iou_calc?level=det-1&task=det-1-predict-iou");

  const panel = page.getByTestId("level-task-panel");
  await expect(panel).toBeVisible();
  const prediction = panel.getByLabel("减小，分离后为 0", { exact: true });
  await prediction.focus();
  await page.keyboard.press("Space");
  await keyboardClick(page, panel.getByRole("button", { name: "记录预测", exact: true }));
  await expect(panel.getByRole("status")).toContainText("预测正确");

  await keyboardClick(page, panel.getByRole("tab", { name: /2\. 实验/ }));
  const slider = page.getByRole("slider").first();
  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await keyboardClick(page, panel.getByRole("button", { name: "验收本次实验结果", exact: true }));
  await expect(panel.getByRole("status")).toContainText("实验条件已满足");

  await keyboardClick(page, panel.getByRole("tab", { name: /3\. 解释/ }));
  const explanation = "本次两框存在交集，IoU 的分子是交集面积，分母是两框面积之和减去交集，分离后结果会降为零。";
  await panel.getByLabel(/我的结果解释/).fill(explanation);
  await keyboardClick(page, panel.getByRole("button", { name: "提交解释", exact: true }));
  await expect(panel.getByRole("status")).toContainText("解释已提交");
  await expect(panel).toContainText("任务 3/3");

  await keyboardClick(page, page.getByRole("button", { name: "学习助手", exact: true }));
  const reportEntry = page.getByRole("button", { name: "实验报告", exact: true });
  await keyboardClick(page, reportEntry);
  const dialog = page.getByRole("dialog", { name: "实验报告预览与导出" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByTestId("report-narrative")).toContainText("内置示例");
  await expect(dialog).toContainText("不生成或推断 EPE、准确率、深度真值误差");

  const notes = "交集与并集记录可复现。</p><script>alert(\"report-xss\")</script>";
  await dialog.getByLabel("我的实验结论（可选）").fill(notes);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await page.context().setOffline(true);
  const jsonEvent = page.waitForEvent("download");
  await keyboardClick(page, dialog.getByRole("button", { name: "导出 JSON", exact: true }));
  const jsonDownload = await jsonEvent;
  expect(jsonDownload.suggestedFilename()).toMatch(/\.json$/);
  const jsonPath = await jsonDownload.path();
  expect(jsonPath).toBeTruthy();
  const json = JSON.parse(await readFile(jsonPath!, "utf8")) as {
    schemaVersion: string;
    notes: string;
    imagePolicy: string;
    narrative: { source: string };
    groundTruth: { available: boolean };
    metrics: { name: string; value: unknown }[];
  };
  expect(json.schemaVersion).toBe("cvp.experiment-report.v1");
  expect(json.notes).toBe(notes);
  expect(json.imagePolicy).toBe("metadata-only");
  expect(json.narrative.source).toBe("offline");
  expect(json.groundTruth.available).toBe(false);
  expect(json.metrics.find((item) => item.name === "iou")?.value).toBeGreaterThan(0);

  const htmlEvent = page.waitForEvent("download");
  await keyboardClick(page, dialog.getByRole("button", { name: "导出 HTML", exact: true }));
  const htmlDownload = await htmlEvent;
  expect(htmlDownload.suggestedFilename()).toMatch(/\.html$/);
  const htmlPath = await htmlDownload.path();
  expect(htmlPath).toBeTruthy();
  const html = await readFile(htmlPath!, "utf8");
  expect(html).toContain("<!doctype html>");
  expect(html).toContain("离线事实模板");
  expect(html).not.toContain("<script>alert(\"report-xss\")</script>");
  expect(html).toContain("&lt;script&gt;alert(&quot;report-xss&quot;)&lt;/script&gt;");
  expect(html).not.toMatch(/<script\s+src=/i);

  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  await expect(reportEntry).toBeFocused();
  await page.context().setOffline(false);
  await keyboardClick(page, page.getByRole("button", { name: "收起助手", exact: true }));

  await go(page, "");
  await expect(page.getByTestId("home-learning-progress")).toContainText("3/18 项");
  await expect(page.getByTestId("home-learning-progress")).toContainText("任务关卡 1/6");

  await go(page, "path?level=det-1");
  await expect(page.getByTestId("path-learning-progress")).toContainText("3/18 项 · 1/6 关");
  await expect(page.locator(".cv-level-status")).toHaveText("任务通过");
  await expect(page.getByTestId("level-task-panel")).toContainText("任务 3/3");

  await go(page, "graph");
  await expect(page.getByTestId("graph-learning-progress")).toBeVisible();
  await expect(page.getByText("任务完成 3/18 项 · 1/6 关", { exact: true })).toBeVisible();
});
