import { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";

import type { CaseMeta } from "../../api/types";
import StepPlayer, { type StepPlayerStep } from "../../viz/StepPlayer";
import CaseFrame from "../CaseFrame";

interface Point {
  x: number;
  y: number;
}

interface SamplePreset {
  id: string;
  label: string;
  url: string;
}

interface LoadedImage {
  name: string;
  format: string;
  bytes: number | null;
  width: number;
  height: number;
  data: Uint8ClampedArray;
  canvas: HTMLCanvasElement;
}

type InterpolationMode = "nearest" | "bilinear";

const ASSET_BASE = import.meta.env.BASE_URL;

/** 复用本地示例图（segformer_samples / yolo），避免依赖外网资源。 */
const SAMPLES: SamplePreset[] = [
  { id: "bangkok", label: "城市街景", url: `${ASSET_BASE}models/segformer_samples/bangkok_traffic.jpg` },
  { id: "equipment", label: "器材特写", url: `${ASSET_BASE}models/segformer_samples/classroom_equipment.jpg` },
  { id: "crosswalk", label: "人行横道", url: `${ASSET_BASE}models/yolo/crosswalk_people.jpg` },
  { id: "students", label: "课堂场景", url: `${ASSET_BASE}models/segformer_samples/classroom_students.jpg` },
];

const PREVIEW_W = 720;
const PREVIEW_H = 420;
const MAG_SIZE = 420;
const CHANNEL_REGION = 48;
const MAX_SIDE = 1600;
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 32;
const DEFAULT_ZOOM = 32;

const STEPS: StepPlayerStep[] = [
  {
    title: "1. 图像是离散的采样网格",
    description:
      "连续的光强经过传感器采样与量化后，变成 H×W×3 的整数矩阵。每个格子只有一个颜色，坐标 (x, y) 后面不再有“更小的像素”。",
    latex: "I(x,y)\\in\\{0,1,\\dots,255\\}^{3}",
  },
  {
    title: "2. 选中局部区域",
    description:
      "在左侧原图上移动鼠标，右侧放大镜只截取该点周围的一小块区域；点击可锁定探针，松开鼠标后读数仍停留在锁定像素。",
    latex: "\\Omega=[x_0,x_0+w)\\times[y_0,y_0+h)",
  },
  {
    title: "3. 放大到像素级",
    description:
      "把选中区域按倍率 s 绘制到画布：s=32 时一个源像素被画成 32×32 的方块，网格与坐标叠加后就能逐格读取颜色。",
    latex: "s=\\frac{32\\ \\mathrm{px}}{1\\ \\mathrm{source\\ pixel}}",
  },
  {
    title: "4. 插值方式决定放大结果",
    description:
      "最近邻直接复制原像素，保留硬边与真实色值，但会出现马赛克；双线性在相邻像素间做加权平均，边缘更平滑，却会生成原图中不存在的颜色。",
    latex: "I'(u,v)=(1-a)(1-b)I_{00}+a(1-b)I_{10}+(1-a)bI_{01}+abI_{11}",
  },
  {
    title: "5. 通道拆分看采样结构",
    description:
      "把 R/G/B 三个通道分别画成灰度图，可以看到同一像素在三个通道上的独立采样值；十六进制色值只是这三个 8 位整数的紧凑写法。",
    latex: "\\#RRGGBB,\\quad R,G,B\\in[0,255]",
  },
];

const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

const roundZoom = (value: number) => clamp(Math.round(value * 2) / 2, MIN_ZOOM, MAX_ZOOM);

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

function formatFromUrl(url: string): string {
  const match = /\.([a-z0-9]+)(?:[?#].*)?$/i.exec(url);
  return match ? match[1].toUpperCase() : "IMG";
}

function pixelAt(image: LoadedImage, x: number, y: number): [number, number, number] {
  const index = (y * image.width + x) * 4;
  return [image.data[index], image.data[index + 1], image.data[index + 2]];
}

function hexOf([r, g, b]: [number, number, number]): string {
  return `#${[r, g, b].map((value) => value.toString(16).padStart(2, "0")).join("").toUpperCase()}`;
}

function luminance(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

/** 放大镜每次截取的方形源区域；span 随倍率反比变化。 */
function magnifierRegion(width: number, height: number, center: Point, zoom: number) {
  const span = Math.max(1, Math.min(Math.round(MAG_SIZE / zoom), width, height));
  const startX = clamp(center.x - Math.floor(span / 2), 0, Math.max(0, width - span));
  const startY = clamp(center.y - Math.floor(span / 2), 0, Math.max(0, height - span));
  return { span, startX, startY };
}

export default function PixelZoomLab({ meta }: { meta: CaseMeta }) {
  const [image, setImage] = useState<LoadedImage | null>(null);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState(DEFAULT_ZOOM);
  const [grid, setGrid] = useState(true);
  const [interpolation, setInterpolation] = useState<InterpolationMode>("nearest");
  const [neighborSize, setNeighborSize] = useState<3 | 5>(3);
  const [probe, setProbe] = useState<Point | null>(null);
  const [hover, setHover] = useState<Point | null>(null);

  const previewRef = useRef<HTMLCanvasElement>(null);
  const magnifierRef = useRef<HTMLCanvasElement>(null);
  const channelRefs = useRef<Array<HTMLCanvasElement | null>>([]);
  const previewLayout = useRef<{ scale: number; ox: number; oy: number } | null>(null);
  const loadToken = useRef(0);

  const loadFromSrc = useCallback(
    (src: string, name: string, format: string, bytes: number | null) => {
      const token = loadToken.current + 1;
      loadToken.current = token;
      setLoading(true);
      setError(null);

      const element = new Image();
      element.onload = () => {
        if (token !== loadToken.current) return;
        try {
          const naturalWidth = element.naturalWidth;
          const naturalHeight = element.naturalHeight;
          if (!naturalWidth || !naturalHeight) throw new Error("empty image");
          // 超大图片先等比缩小，避免 getImageData 占用过多内存
          const scale = Math.min(1, MAX_SIDE / Math.max(naturalWidth, naturalHeight));
          const width = Math.max(1, Math.round(naturalWidth * scale));
          const height = Math.max(1, Math.round(naturalHeight * scale));
          const canvas = document.createElement("canvas");
          canvas.width = width;
          canvas.height = height;
          const ctx = canvas.getContext("2d", { willReadFrequently: true });
          if (!ctx) throw new Error("canvas 2d unavailable");
          ctx.drawImage(element, 0, 0, width, height);
          const data = ctx.getImageData(0, 0, width, height).data;
          setImage({ name, format, bytes, width, height, data, canvas });
          setProbe(null);
          setHover(null);
          setLoading(false);
        } catch {
          setImage(null);
          setError("图片像素读取失败，请换一张 PNG/JPG 图片重试。");
          setLoading(false);
        }
      };
      element.onerror = () => {
        if (token !== loadToken.current) return;
        setImage(null);
        setError(`示例图「${name}」加载失败，请检查网络或改用本地上传。`);
        setLoading(false);
      };
      element.src = src;
    },
    [],
  );

  const loadDefault = useCallback(() => {
    const sample = SAMPLES[0];
    setActiveSample(sample.id);
    loadFromSrc(sample.url, sample.label, formatFromUrl(sample.url), null);
  }, [loadFromSrc]);

  useEffect(() => {
    loadDefault();
  }, [loadDefault]);

  const handleUpload = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("仅支持 PNG / JPG / BMP 等图片格式。");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setError("图片超过 10MB，请压缩后再上传。");
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== "string") {
        setError("文件读取失败，请重试。");
        return;
      }
      setActiveSample(null);
      const format = (file.type.split("/")[1] ?? "IMG").toUpperCase();
      loadFromSrc(reader.result, file.name, format, file.size);
    };
    reader.onerror = () => setError("文件读取失败，请重试。");
    reader.readAsDataURL(file);
  };

  const handleSample = (sample: SamplePreset) => {
    setActiveSample(sample.id);
    loadFromSrc(sample.url, sample.label, formatFromUrl(sample.url), null);
  };

  // 当前焦点：鼠标悬停优先，其次锁定探针，最后取图像中心作为预览
  const focus: Point | null = hover ?? probe ?? (image ? { x: Math.floor(image.width / 2), y: Math.floor(image.height / 2) } : null);
  const focusX = focus?.x ?? 0;
  const focusY = focus?.y ?? 0;
  const focusMode: "hover" | "locked" | "center" = hover ? "hover" : probe ? "locked" : "center";

  const pointFromClient = useCallback(
    (clientX: number, clientY: number): Point | null => {
      if (!image) return null;
      const canvas = previewRef.current;
      const layout = previewLayout.current;
      if (!canvas || !layout) return null;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return null;
      const mx = ((clientX - rect.left) / rect.width) * PREVIEW_W;
      const my = ((clientY - rect.top) / rect.height) * PREVIEW_H;
      const x = Math.floor((mx - layout.ox) / layout.scale);
      const y = Math.floor((my - layout.oy) / layout.scale);
      if (x < 0 || y < 0 || x >= image.width || y >= image.height) return null;
      return { x, y };
    },
    [image],
  );

  // 原图预览：绘制缩略图、当前放大区域与锁定探针
  useEffect(() => {
    const canvas = previewRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, PREVIEW_W, PREVIEW_H);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, PREVIEW_W, PREVIEW_H);

    if (!image) {
      previewLayout.current = null;
      ctx.fillStyle = "#94a3b8";
      ctx.font = "16px ui-sans-serif, system-ui";
      ctx.textAlign = "center";
      ctx.fillText("图像尚未加载", PREVIEW_W / 2, PREVIEW_H / 2);
      return;
    }

    const scale = Math.min(PREVIEW_W / image.width, PREVIEW_H / image.height);
    const drawW = image.width * scale;
    const drawH = image.height * scale;
    const ox = (PREVIEW_W - drawW) / 2;
    const oy = (PREVIEW_H - drawH) / 2;
    previewLayout.current = { scale, ox, oy };

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(image.canvas, ox, oy, drawW, drawH);
    ctx.strokeStyle = "rgba(148,163,184,0.5)";
    ctx.lineWidth = 1;
    ctx.strokeRect(ox - 0.5, oy - 0.5, drawW + 1, drawH + 1);

    const region = magnifierRegion(image.width, image.height, { x: focusX, y: focusY }, zoom);
    const rx = ox + region.startX * scale;
    const ry = oy + region.startY * scale;
    const rw = region.span * scale;
    ctx.fillStyle = "rgba(51,133,251,0.16)";
    ctx.fillRect(rx, ry, rw, rw);
    ctx.strokeStyle = "#59a6ff";
    ctx.lineWidth = 2;
    ctx.strokeRect(rx, ry, rw, rw);

    if (probe) {
      const px = ox + (probe.x + 0.5) * scale;
      const py = oy + (probe.y + 0.5) * scale;
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px - 7, py);
      ctx.lineTo(px + 7, py);
      ctx.moveTo(px, py - 7);
      ctx.lineTo(px, py + 7);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.stroke();
    }
  }, [image, focusX, focusY, zoom, probe]);

  // 放大镜：最近邻 / 双线性 + 网格 + 逐格坐标
  useEffect(() => {
    const canvas = magnifierRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, MAG_SIZE, MAG_SIZE);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, MAG_SIZE, MAG_SIZE);

    if (!image) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "15px ui-sans-serif, system-ui";
      ctx.textAlign = "center";
      ctx.fillText("加载图像后显示像素块", MAG_SIZE / 2, MAG_SIZE / 2);
      return;
    }

    const region = magnifierRegion(image.width, image.height, { x: focusX, y: focusY }, zoom);
    const cellW = MAG_SIZE / region.span;
    const cellH = MAG_SIZE / region.span;

    ctx.imageSmoothingEnabled = interpolation === "bilinear";
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(
      image.canvas,
      region.startX,
      region.startY,
      region.span,
      region.span,
      0,
      0,
      MAG_SIZE,
      MAG_SIZE,
    );

    if (grid) {
      ctx.strokeStyle = "rgba(148,163,184,0.42)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let index = 0; index <= region.span; index += 1) {
        const x = index * cellW;
        const y = index * cellH;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, MAG_SIZE);
        ctx.moveTo(0, y);
        ctx.lineTo(MAG_SIZE, y);
      }
      ctx.stroke();

      // 单元格足够大时，在每格中央标注源图坐标
      if (Math.min(cellW, cellH) >= 26) {
        const fontSize = Math.max(6, Math.min(9, cellW * 0.22));
        ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        for (let row = 0; row < region.span; row += 1) {
          for (let col = 0; col < region.span; col += 1) {
            const sourceX = region.startX + col;
            const sourceY = region.startY + row;
            const [r, g, b] = pixelAt(image, sourceX, sourceY);
            ctx.fillStyle = luminance(r, g, b) > 145 ? "rgba(15,23,42,0.9)" : "rgba(255,255,255,0.92)";
            ctx.fillText(`${sourceX},${sourceY}`, (col + 0.5) * cellW, (row + 0.5) * cellH);
          }
        }
      }
    }

    const drawMarker = (point: Point, color: string) => {
      const col = point.x - region.startX;
      const row = point.y - region.startY;
      if (col < 0 || row < 0 || col >= region.span || row >= region.span) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, cellW * 0.07);
      ctx.strokeRect(col * cellW + 1, row * cellH + 1, Math.max(1, cellW - 2), Math.max(1, cellH - 2));
    };

    if (probe) drawMarker(probe, "#f59e0b");
    if (hover) drawMarker(hover, "#38bdf8");
  }, [image, focusX, focusY, zoom, grid, interpolation, probe, hover]);

  // 通道拆分：取焦点周围 48×48 区域，逐通道渲染为灰度图
  useEffect(() => {
    if (!image) return;
    const regionW = Math.min(CHANNEL_REGION, image.width);
    const regionH = Math.min(CHANNEL_REGION, image.height);
    const startX = clamp(focusX - Math.floor(regionW / 2), 0, Math.max(0, image.width - regionW));
    const startY = clamp(focusY - Math.floor(regionH / 2), 0, Math.max(0, image.height - regionH));

    channelRefs.current.forEach((canvas, channel) => {
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const output = ctx.createImageData(regionW, regionH);
      for (let row = 0; row < regionH; row += 1) {
        for (let col = 0; col < regionW; col += 1) {
          const sourceIndex = ((startY + row) * image.width + (startX + col)) * 4;
          const value = image.data[sourceIndex + channel];
          const target = (row * regionW + col) * 4;
          output.data[target] = value;
          output.data[target + 1] = value;
          output.data[target + 2] = value;
          output.data[target + 3] = 255;
        }
      }
      ctx.clearRect(0, 0, CHANNEL_REGION, CHANNEL_REGION);
      ctx.putImageData(output, 0, 0);
    });
  }, [image, focusX, focusY]);

  const focusRgb = image ? pixelAt(image, focusX, focusY) : null;
  const focusHex = focusRgb ? hexOf(focusRgb) : "#------";
  const focusGray = focusRgb ? Math.round(luminance(focusRgb[0], focusRgb[1], focusRgb[2])) : null;

  const half = Math.floor(neighborSize / 2);
  const neighborhood = image
    ? Array.from({ length: neighborSize }, (_, row) =>
        Array.from({ length: neighborSize }, (_, col) => {
          const x = focusX - half + col;
          const y = focusY - half + row;
          const inside = x >= 0 && y >= 0 && x < image.width && y < image.height;
          return { x, y, inside, rgb: inside ? pixelAt(image, x, y) : null };
        }),
      )
    : [];

  const region = image ? magnifierRegion(image.width, image.height, { x: focusX, y: focusY }, zoom) : null;
  const coordLabel = focus ? `(${focusX}, ${focusY})` : "(—, —)";
  const modeLabel = focusMode === "hover" ? "悬停读数" : focusMode === "locked" ? "已锁定" : "中心预览";

  return (
    <CaseFrame meta={meta}>
      {/* 输入区：内置示例图 + 本地上传 */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold text-slate-500 dark:text-slate-400">示例图</span>
        {SAMPLES.map((sample) => (
          <button
            key={sample.id}
            type="button"
            onClick={() => handleSample(sample)}
            className={[
              "rounded-lg border px-2.5 py-1 text-xs transition-all duration-200",
              activeSample === sample.id
                ? "border-brand-500 bg-brand-500/10 font-semibold text-brand-700 dark:border-brand-400 dark:text-brand-300"
                : "border-slate-200 text-slate-500 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-400 dark:hover:text-brand-300",
            ].join(" ")}
          >
            {sample.label}
          </button>
        ))}
        <label className="btn-ghost cursor-pointer !px-3 !py-1 !text-xs">
          上传图片
          <input type="file" accept="image/png,image/jpeg,image/bmp,image/webp" className="hidden" onChange={handleUpload} />
        </label>
        {image && (
          <span className="ml-auto max-w-[240px] truncate text-[11px] text-slate-400" title={image.name}>
            {image.name}
          </span>
        )}
      </div>

      {error && (
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-600 dark:border-rose-800/60 dark:bg-rose-900/20 dark:text-rose-300">
          <span>{error}</span>
          <button type="button" onClick={loadDefault} className="rounded-md bg-rose-500 px-2 py-0.5 text-white hover:bg-rose-600">
            重试示例图
          </button>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_420px]">
        {/* 左：原图预览与选区 */}
        <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">原图 · 移动鼠标选择区域</p>
            <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
              {coordLabel} · {modeLabel}
            </span>
          </div>
          <div className="relative mt-2 overflow-hidden rounded-xl bg-slate-950">
            <canvas
              ref={previewRef}
              width={PREVIEW_W}
              height={PREVIEW_H}
              className="block w-full cursor-crosshair touch-none"
              onPointerMove={(event) => setHover(pointFromClient(event.clientX, event.clientY))}
              onPointerLeave={() => setHover(null)}
              onClick={(event) => {
                const point = pointFromClient(event.clientX, event.clientY);
                if (point) setProbe(point);
              }}
            />
            {(loading || !image) && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/70 text-xs text-slate-300">
                {loading ? "正在解码图像…" : "等待图像"}
              </div>
            )}
          </div>
          <div className="mt-2 flex flex-wrap gap-2 text-[11px]">
            {image ? (
              <>
                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                  分辨率 {image.width} × {image.height}
                </span>
                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                  像素总数 {(image.width * image.height).toLocaleString()}
                </span>
                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                  {image.format}
                </span>
                <span className="rounded-md bg-slate-100 px-2 py-0.5 text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                  {image.bytes !== null ? formatBytes(image.bytes) : "示例图"}
                </span>
              </>
            ) : (
              <span className="text-slate-400">暂无图像信息</span>
            )}
          </div>
        </section>

        {/* 右：像素级放大镜 */}
        <section className="rounded-2xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">像素放大镜</p>
            <span className="rounded-md bg-gradient-to-r from-brand-500/10 to-violet-500/10 px-2 py-0.5 font-mono text-[11px] font-semibold text-brand-700 dark:text-brand-300">
              {zoom < 1 ? `${zoom.toFixed(2)}× 缩小预览` : `${zoom}×`}
            </span>
          </div>
          <canvas
            ref={magnifierRef}
            width={MAG_SIZE}
            height={MAG_SIZE}
            className="mx-auto mt-2 block w-full max-w-[420px] rounded-xl border border-slate-800 bg-slate-950"
          />
          <p className="mt-1 text-center font-mono text-[11px] text-slate-400">
            {region
              ? `源区域 x: ${region.startX}–${region.startX + region.span - 1} · y: ${region.startY}–${region.startY + region.span - 1}`
              : "—"}
          </p>

          <div className="mt-3 space-y-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setZoom((value) => roundZoom(value / 2))}
                className="h-7 w-7 rounded-lg border border-slate-200 text-sm text-slate-500 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-400"
                aria-label="缩小倍率"
              >
                −
              </button>
              <input
                type="range"
                min={MIN_ZOOM}
                max={MAX_ZOOM}
                step={0.5}
                value={zoom}
                onChange={(event) => setZoom(roundZoom(Number(event.target.value)))}
                className="w-full accent-brand-600"
                aria-label="缩放倍率"
              />
              <button
                type="button"
                onClick={() => setZoom((value) => roundZoom(value * 2))}
                className="h-7 w-7 rounded-lg border border-slate-200 text-sm text-slate-500 hover:border-brand-300 hover:text-brand-600 dark:border-slate-700 dark:text-slate-400"
                aria-label="放大倍率"
              >
                ＋
              </button>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2">
              <label className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300">
                <input
                  type="checkbox"
                  checked={grid}
                  onChange={(event) => setGrid(event.target.checked)}
                  className="h-4 w-4 cursor-pointer rounded border-slate-300 accent-brand-600"
                />
                显示像素网格
              </label>
              <div className="flex rounded-lg border border-slate-200 p-0.5 dark:border-slate-700">
                {(
                  [
                    ["nearest", "最近邻"],
                    ["bilinear", "双线性"],
                  ] as Array<[InterpolationMode, string]>
                ).map(([value, label]) => (
                  <button
                    key={value}
                    type="button"
                    onClick={() => setInterpolation(value)}
                    aria-pressed={interpolation === value}
                    className={[
                      "rounded-md px-2 py-0.5 text-[11px] transition-all duration-200",
                      interpolation === value
                        ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-sm"
                        : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300",
                    ].join(" ")}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>
            <p className="text-[11px] leading-relaxed text-slate-400">
              网格开启且倍率 ≥ 26× 时，每个像素格中央标注源图坐标；点击左侧原图可锁定探针。
            </p>
          </div>
        </section>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        {/* 探针读数 */}
        <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">探针像素</p>
            <div className="flex items-center gap-2">
              <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-500 dark:bg-slate-800 dark:text-slate-400">
                {coordLabel}
              </span>
              {probe && (
                <button
                  type="button"
                  onClick={() => setProbe(null)}
                  className="text-[11px] text-brand-600 hover:underline dark:text-brand-300"
                >
                  解除锁定
                </button>
              )}
            </div>
          </div>

          {focusRgb ? (
            <>
              <div className="mt-3 flex items-center gap-3">
                <span
                  className="h-16 w-16 shrink-0 rounded-xl border border-slate-200 shadow-inner dark:border-slate-700"
                  style={{ backgroundColor: focusHex }}
                  aria-label={`像素颜色 ${focusHex}`}
                />
                <div>
                  <p className="font-mono text-lg font-bold text-slate-800 dark:text-slate-100">{focusHex}</p>
                  <p className="text-[11px] text-slate-400">
                    灰度 {focusGray} · {modeLabel}
                  </p>
                  <p className="mt-1 text-[11px] text-slate-400">
                    {focusMode === "locked" ? "探针已锁定，移动鼠标仍可继续放大观察。" : "移动到原图上实时更新读数。"}
                  </p>
                </div>
              </div>

              <div className="mt-4 space-y-2">
                {(
                  [
                    ["R", focusRgb[0], "bg-rose-500", "text-rose-600 dark:text-rose-300"],
                    ["G", focusRgb[1], "bg-emerald-500", "text-emerald-600 dark:text-emerald-300"],
                    ["B", focusRgb[2], "bg-sky-500", "text-sky-600 dark:text-sky-300"],
                  ] as Array<[string, number, string, string]>
                ).map(([label, value, bar, text]) => (
                  <div key={label} className="flex items-center gap-2">
                    <span className={`w-4 font-mono text-xs font-bold ${text}`}>{label}</span>
                    <span className="w-9 text-right font-mono text-xs text-slate-600 dark:text-slate-300">{value}</span>
                    <span className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <span className={`block h-full rounded-full ${bar}`} style={{ width: `${(value / 255) * 100}%` }} />
                    </span>
                    <span className="w-10 text-right font-mono text-[10px] text-slate-400">
                      {((value / 255) * 100).toFixed(0)}%
                    </span>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <p className="mt-3 text-xs text-slate-400">加载图像后，将鼠标移到原图上即可读取像素。</p>
          )}
        </section>

        {/* 邻域数值表 + 通道拆分 */}
        <section className="rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-sm font-semibold text-slate-700 dark:text-slate-200">邻域数值表</p>
            <div className="flex rounded-lg border border-slate-200 p-0.5 dark:border-slate-700">
              {([3, 5] as const).map((size) => (
                <button
                  key={size}
                  type="button"
                  onClick={() => setNeighborSize(size)}
                  aria-pressed={neighborSize === size}
                  className={[
                    "rounded-md px-2 py-0.5 text-[11px] transition-all duration-200",
                    neighborSize === size
                      ? "bg-gradient-to-r from-brand-500 to-violet-500 text-white shadow-sm"
                      : "text-slate-500 hover:text-brand-600 dark:text-slate-400 dark:hover:text-brand-300",
                  ].join(" ")}
                >
                  {size}×{size}
                </button>
              ))}
            </div>
          </div>

          {image && neighborhood.length > 0 ? (
            <div
              className="mt-3 grid gap-1"
              style={{ gridTemplateColumns: `repeat(${neighborSize}, minmax(0, 1fr))` }}
            >
              {neighborhood.map((row) =>
                row.map((cell) => {
                  const center = cell.x === focusX && cell.y === focusY;
                  return (
                    <div
                      key={`${cell.x}-${cell.y}`}
                      title={cell.inside && cell.rgb ? `(${cell.x}, ${cell.y}) RGB ${cell.rgb.join(", ")}` : `(${cell.x}, ${cell.y}) 超出图像`}
                      className={[
                        "flex aspect-square items-center justify-center overflow-hidden rounded-md px-0.5 font-mono leading-none",
                        neighborSize === 5 ? "text-[8px]" : "text-[9px]",
                        center ? "ring-2 ring-brand-500 ring-offset-1 dark:ring-offset-slate-900" : "",
                        cell.inside ? "" : "bg-slate-100 text-slate-300 dark:bg-slate-800 dark:text-slate-600",
                      ].join(" ")}
                      style={
                        cell.inside && cell.rgb
                          ? {
                              backgroundColor: hexOf(cell.rgb),
                              color: luminance(cell.rgb[0], cell.rgb[1], cell.rgb[2]) > 145 ? "#0f172a" : "#ffffff",
                            }
                          : undefined
                      }
                    >
                      {cell.inside && cell.rgb ? cell.rgb.join(",") : "—"}
                    </div>
                  );
                }),
              )}
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-400">加载图像后显示焦点周围像素的 RGB 数值。</p>
          )}

          <div className="mt-4 border-t border-slate-100 pt-3 dark:border-slate-800">
            <div className="flex items-center justify-between">
              <p className="text-xs font-semibold text-slate-600 dark:text-slate-300">通道拆分（R / G / B 灰度）</p>
              <span className="text-[10px] text-slate-400">焦点周围 48×48</span>
            </div>
            <div className="mt-2 grid grid-cols-3 gap-2">
              {(
                [
                  ["R", "text-rose-600 dark:text-rose-300"],
                  ["G", "text-emerald-600 dark:text-emerald-300"],
                  ["B", "text-sky-600 dark:text-sky-300"],
                ] as Array<[string, string]>
              ).map(([label, text], index) => (
                <div key={label}>
                  <p className={`text-center font-mono text-[11px] font-bold ${text}`}>{label}</p>
                  <canvas
                    ref={(node) => {
                      channelRefs.current[index] = node;
                    }}
                    width={CHANNEL_REGION}
                    height={CHANNEL_REGION}
                    className="mt-1 aspect-square w-full rounded-md border border-slate-700 bg-slate-950"
                    style={{ imageRendering: "pixelated" }}
                  />
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* 原理说明 */}
      <section className="rounded-2xl border border-brand-100 bg-gradient-to-br from-brand-50/70 to-violet-50/40 p-4 text-xs leading-relaxed text-slate-600 dark:border-brand-900/50 dark:from-brand-900/20 dark:to-slate-900/20 dark:text-slate-300">
        <p className="text-sm font-semibold text-brand-700 dark:text-brand-300">为什么放大后会出现马赛克？</p>
        <ul className="mt-2 list-disc space-y-1.5 pl-4">
          <li>
            <b>像素是离散采样</b>：传感器把连续光强在空间上采样为固定网格，再把每个格子的亮度量化为 0–255 的整数。图像本身只有这些采样点，没有连续的“真值”。
          </li>
          <li>
            <b>最近邻插值</b>把同一个源像素复制成一个大方块，能忠实保留原始色值和硬边，但放大后就是明显的马赛克。
          </li>
          <li>
            <b>双线性插值</b>在 2×2 邻域内按距离加权平均，视觉上更平滑；代价是边缘变软，并生成原图中并不存在的过渡颜色。
          </li>
          <li>
            <b>通道拆分</b>把 R/G/B 分别看作三张灰度图；十六进制色值只是三个 8 位整数的紧凑写法，邻域表则展示相邻采样点之间的差异。
          </li>
        </ul>
      </section>

      <StepPlayer steps={STEPS} showImages={false} interval={2800} />
    </CaseFrame>
  );
}
