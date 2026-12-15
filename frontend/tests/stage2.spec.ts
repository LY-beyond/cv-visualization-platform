import { expect, test, type Page } from "@playwright/test";

async function go(page: Page, path: string): Promise<void> {
  await page.goto(`./${path.replace(/^\/+/, "")}`);
}

async function makeImagePair(page: Page, smallShift = false) {
  const images = await page.evaluate((useSmallShift) => {
    const scene = document.createElement("canvas");
    scene.width = 400;
    scene.height = 300;
    const ctx = scene.getContext("2d")!;
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(0, 0, scene.width, scene.height);
    let state = 2026;
    const random = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 0x100000000;
    };
    for (let index = 0; index < 150; index += 1) {
      const x = random() * 380;
      const y = random() * 280;
      const light = 15 + Math.floor(random() * 65);
      ctx.fillStyle = `hsl(${Math.floor(random() * 360)} 65% ${light}%)`;
      ctx.fillRect(x, y, 5 + random() * 18, 5 + random() * 18);
      ctx.strokeStyle = `hsl(${Math.floor(random() * 360)} 70% 20%)`;
      ctx.beginPath();
      ctx.moveTo(x - 4, y + 3);
      ctx.lineTo(x + 24, y + 15);
      ctx.stroke();
    }
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 16px sans-serif";
    for (let index = 0; index < 12; index += 1) ctx.fillText(`CV ${index}`, 15 + (index % 4) * 95, 25 + Math.floor(index / 4) * 95);
    const crop = (x: number, y: number, width: number, height: number) => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      canvas.getContext("2d")!.drawImage(scene, x, y, width, height, 0, 0, width, height);
      return canvas.toDataURL("image/png").split(",")[1];
    };
    return useSmallShift
      ? { a: crop(0, 0, 256, 240), b: crop(4, 3, 256, 240) }
      : { a: crop(0, 0, 320, 240), b: crop(40, 20, 300, 230) };
  }, smallShift);
  return { a: Buffer.from(images.a, "base64"), b: Buffer.from(images.b, "base64") };
}

async function makeVideo(page: Page): Promise<Buffer> {
  const base64 = await page.evaluate(async () => {
    const canvas = document.createElement("canvas");
    canvas.width = 160;
    canvas.height = 120;
    const ctx = canvas.getContext("2d")!;
    const shapes = Array.from({ length: 36 }, (_, index) => ({
      x: (index * 47) % 150,
      y: (index * 29) % 110,
      size: 4 + (index % 7),
      color: `hsl(${(index * 71) % 360} 70% 55%)`,
    }));
    const stream = canvas.captureStream(30);
    const mimeType = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
      .find((candidate) => MediaRecorder.isTypeSupported(candidate));
    if (!mimeType) throw new Error("当前 Chromium 不支持 WebM 录制");
    const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 500_000 });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    const stopped = new Promise<void>((resolve, reject) => {
      recorder.onstop = () => resolve();
      recorder.onerror = () => reject(new Error("WebM 录制失败"));
    });
    recorder.start();
    for (let frame = 0; frame < 14; frame += 1) {
      ctx.fillStyle = "#111827";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      for (const shape of shapes) {
        ctx.fillStyle = shape.color;
        ctx.fillRect(shape.x, shape.y, shape.size, shape.size + 3);
      }
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(8 + frame * 3, 42, 24, 24);
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2;
      ctx.strokeRect(8 + frame * 3, 42, 24, 24);
      await new Promise((resolve) => setTimeout(resolve, 45));
    }
    recorder.stop();
    await stopped;
    stream.getTracks().forEach((track) => track.stop());
    const dataUrl = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("WebM 读取失败"));
      reader.readAsDataURL(new Blob(chunks, { type: mimeType }));
    });
    return dataUrl.split(",")[1];
  });
  return Buffer.from(base64, "base64");
}

function statValue(page: Page, label: string) {
  return page.getByText(label, { exact: true }).first().locator("..").locator("p").nth(1);
}

test.use({ hasTouch: true });

test("图割支持鼠标与触摸种子编辑、撤销、非法反馈和显式运行", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await go(page, "chapters/ch4/case/graph_cut");
  const canvas = page.getByLabel("图割种子编辑画布。拖拽涂抹；也可使用上方按钮恢复预设、撤销或清空。");
  await expect(canvas).toBeVisible();
  const foreground = statValue(page, "前景种子");
  const initialCount = Number(await foreground.textContent());
  expect(initialCount).toBeGreaterThan(0);
  await expect(statValue(page, "前景比例")).toHaveText("未运行");

  await page.getByRole("button", { name: "擦除", exact: true }).click();
  await canvas.scrollIntoViewIfNeeded();
  const bounds = await canvas.boundingBox();
  expect(bounds).toBeTruthy();
  await page.mouse.click(bounds!.x + bounds!.width / 2, bounds!.y + bounds!.height / 2);
  await expect.poll(async () => Number(await foreground.textContent())).toBeLessThan(initialCount);
  await expect(statValue(page, "前景比例")).toHaveText("未运行");

  await page.getByRole("button", { name: "撤销上一步种子编辑" }).click();
  await expect(foreground).toHaveText(String(initialCount));

  await page.getByRole("button", { name: "前景", exact: true }).click();
  await canvas.scrollIntoViewIfNeeded();
  const touchBounds = await canvas.boundingBox();
  expect(touchBounds).toBeTruthy();
  await page.touchscreen.tap(touchBounds!.x + touchBounds!.width * 0.3, touchBounds!.y + touchBounds!.height * 0.5);
  await expect.poll(async () => Number(await foreground.textContent())).toBeGreaterThan(initialCount);
  await page.getByRole("button", { name: "撤销上一步种子编辑" }).click();
  await expect(foreground).toHaveText(String(initialCount));

  await page.getByRole("button", { name: "运行图割", exact: true }).click();
  await expect(page.getByText("已按当前种子和 λ 完成图割。", { exact: true })).toBeVisible();
  await expect(statValue(page, "前景比例")).not.toHaveText("未运行");

  await page.getByRole("button", { name: "清空全部种子" }).click();
  await page.getByRole("button", { name: "运行图割", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("前景和背景都至少需要 1 个种子");
  await page.getByRole("button", { name: "默认预设", exact: true }).click();
  await expect(foreground).toHaveText(String(initialCount));
  expect(await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches)).toBe(true);
});

test("真实双图完成特征匹配、全景融合、键盘交换和清空且不发上传请求", async ({ page }) => {
  const images = await makeImagePair(page);
  await go(page, "chapters/ch2-stitch/case/stitch_preview");
  await page.getByRole("button", { name: "双图上传", exact: true }).click();
  const uploads: string[] = [];
  page.on("request", (request) => {
    if (request.method() !== "GET" && new URL(request.url()).pathname.startsWith("/api/")) uploads.push(request.url());
  });

  await page.getByLabel("选择 A 图", { exact: true }).setInputFiles({ name: "scene-a.png", mimeType: "image/png", buffer: images.a });
  await page.getByLabel("选择 B 图", { exact: true }).setInputFiles({ name: "scene-b.png", mimeType: "image/png", buffer: images.b });
  await expect(page.getByText(/A：本地 scene-a\.png · 原图 320×240/)).toBeVisible();
  await expect(page.getByText(/B：本地 scene-b\.png · 原图 300×230/)).toBeVisible();
  await expect(page.getByRole("table", { name: "B 到 A 的 3×3 单应矩阵" })).toBeVisible({ timeout: 20_000 });
  await expect(statValue(page, "匹配数")).not.toHaveText("0");
  await expect(statValue(page, "全景尺寸")).not.toHaveText("-");
  const panorama = page.getByRole("img", { name: "使用有效掩膜融合的全景拼接结果" });
  await expect(panorama).toBeVisible();
  expect(await panorama.evaluate((canvas: HTMLCanvasElement) => canvas.width * canvas.height)).toBeGreaterThan(0);

  const swap = page.getByRole("button", { name: "交换左右", exact: true });
  await swap.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText(/A：本地 scene-b\.png · 原图 300×230/)).toBeVisible();
  await expect(page.getByText(/B：本地 scene-a\.png · 原图 320×240/)).toBeVisible();
  await page.getByRole("button", { name: "清空双图", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("请先选择 A、B 两张图片");
  expect(uploads).toEqual([]);

  await page.setViewportSize({ width: 390, height: 844 });
  const closeNavigation = page.getByRole("button", { name: "关闭导航", exact: true });
  if (await closeNavigation.isVisible()) await closeNavigation.click({ position: { x: 370, y: 100 } });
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
  expect(layout.scrollWidth, `页面横向溢出：${JSON.stringify(layout.offenders)}`).toBeLessThanOrEqual(390);
});

test("光流区分合成真值与真实双图指标，并用键盘查看逐层轨迹", async ({ page }) => {
  const uploads: string[] = [];
  page.on("request", (request) => {
    if (request.method() !== "GET" && new URL(request.url()).pathname.startsWith("/api/")) uploads.push(request.url());
  });
  await go(page, "chapters/ch7/case/optical_flow_lk");
  await expect(statValue(page, "平均 EPE (px)")).not.toHaveText("—", { timeout: 20_000 });

  await page.getByRole("button", { name: "双图", exact: true }).click();
  const images = await makeImagePair(page, true);
  await page.getByLabel(/第一图 A/).setInputFiles({ name: "flow-a.png", mimeType: "image/png", buffer: images.a });
  await page.getByLabel(/第二图 B/).setInputFiles({ name: "flow-b.png", mimeType: "image/png", buffer: images.b });
  await expect(page.getByText("真实输入指标", { exact: true })).toBeVisible();
  await expect(statValue(page, "平均光度残差")).not.toHaveText("—", { timeout: 20_000 });
  await expect(statValue(page, "正反向误差 (px)")).not.toHaveText("—");
  await expect(statValue(page, "有效跟踪率")).not.toHaveText("—");
  await expect(statValue(page, "遮挡比例")).not.toHaveText("—");
  await expect(page.getByText("平均 EPE (px)", { exact: true })).toHaveCount(0);

  const flowCanvas = page.getByLabel("第一帧光流视图；点击选点，方向键切换采样点，Escape 关闭探针");
  await flowCanvas.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText("逐层轨迹（位移已换算到原图）", { exact: true })).toBeVisible();
  await expect(page.getByText(/^反向 \(/)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByText("逐层轨迹（位移已换算到原图）", { exact: true })).toHaveCount(0);

  await page.getByRole("button", { name: "清空双图", exact: true }).click();
  await expect(page.getByText("请分别选择 A、B 两幅图像。", { exact: true })).toBeVisible();
  expect(uploads).toEqual([]);
});

test("光流从本地 WebM 采样相邻帧，暗色窄屏下不发上传请求", async ({ page }) => {
  await page.addInitScript(() => window.localStorage.setItem("cv-platform-theme", "dark"));
  await page.emulateMedia({ reducedMotion: "reduce" });
  const video = await makeVideo(page);
  expect(video.byteLength).toBeGreaterThan(100);
  const uploads: string[] = [];
  page.on("request", (request) => {
    if (request.method() !== "GET" && new URL(request.url()).pathname.startsWith("/api/")) uploads.push(request.url());
  });
  await go(page, "chapters/ch7/case/optical_flow_lk");
  await expect(page.locator("html")).toHaveClass(/dark/);
  await page.getByRole("button", { name: "视频", exact: true }).click();
  await page.getByLabel("选择本地视频", { exact: true }).setInputFiles({ name: "moving-scene.webm", mimeType: "video/webm", buffer: video });
  const sample = page.getByRole("button", { name: "采样相邻帧", exact: true });
  await expect(sample).toBeVisible({ timeout: 20_000 });
  await sample.click();
  await expect(statValue(page, "平均光度残差")).not.toHaveText("—", { timeout: 20_000 });
  await expect(statValue(page, "正反向误差 (px)")).not.toHaveText("—");
  await expect(page.getByText("平均 EPE (px)", { exact: true })).toHaveCount(0);
  await expect(page.getByText(/160×120 · 缩放 100%/)).toBeVisible();
  expect(uploads).toEqual([]);

  await page.getByRole("button", { name: "清空视频", exact: true }).click();
  await expect(page.getByText("选择本地视频", { exact: true })).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  const closeNavigation = page.getByRole("button", { name: "关闭导航", exact: true });
  if (await closeNavigation.isVisible()) await closeNavigation.click({ position: { x: 370, y: 100 } });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  expect(await page.evaluate(() => matchMedia("(prefers-reduced-motion: reduce)").matches)).toBe(true);
});
