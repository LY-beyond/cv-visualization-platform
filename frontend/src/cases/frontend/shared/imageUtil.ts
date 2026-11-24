/**
 * 2D 实时实验室共用的图像处理工具：灰度、高斯、梯度、合成测试图、文件加载。
 * 全部在浏览器端用 TypedArray 计算，不依赖后端。
 */

export interface GrayscaleImage {
  data: Float32Array;
  width: number;
  height: number;
}

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export function getImageData(source: HTMLImageElement | HTMLCanvasElement | ImageBitmap, width?: number, height?: number): ImageData {
  const canvas = document.createElement("canvas");
  const w = width ?? (source as HTMLImageElement).naturalWidth ?? (source as HTMLCanvasElement).width;
  const h = height ?? (source as HTMLImageElement).naturalHeight ?? (source as HTMLCanvasElement).height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("无法创建 2D 上下文");
  ctx.drawImage(source, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

export function imageToGrayscale(image: ImageData): GrayscaleImage {
  const { data, width, height } = image;
  const gray = new Float32Array(width * height);
  for (let i = 0, p = 0; i < data.length; i += 4, p += 1) {
    gray[p] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  return { data: gray, width, height };
}

export function rgbToGrayscale(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

/** 可分离高斯模糊，sigma 决定核大小（半径 = ceil(3σ)）。 */
export function gaussianBlur(src: Float32Array, width: number, height: number, sigma: number): Float32Array {
  const s = Math.max(0.01, sigma);
  const radius = Math.max(1, Math.ceil(s * 3));
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i += 1) {
    const v = Math.exp(-(i * i) / (2 * s * s));
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i += 1) kernel[i] /= sum;

  const tmp = new Float32Array(src.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let k = -radius; k <= radius; k += 1) {
        const xx = clamp(x + k, 0, width - 1);
        acc += src[y * width + xx] * kernel[k + radius];
      }
      tmp[y * width + x] = acc;
    }
  }
  const out = new Float32Array(src.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let k = -radius; k <= radius; k += 1) {
        const yy = clamp(y + k, 0, height - 1);
        acc += tmp[yy * width + x] * kernel[k + radius];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

export interface GradientField {
  mag: Float32Array;
  angle: Float32Array; // 弧度，[-π, π]
  gx: Float32Array;
  gy: Float32Array;
  width: number;
  height: number;
}

/** Sobel 梯度：返回幅值与方向。 */
export function sobelGradients(src: Float32Array, width: number, height: number): GradientField {
  const gx = new Float32Array(src.length);
  const gy = new Float32Array(src.length);
  const mag = new Float32Array(src.length);
  const angle = new Float32Array(src.length);
  const kx = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
  const ky = [-1, -2, -1, 0, 0, 0, 1, 2, 1];
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      let sx = 0;
      let sy = 0;
      for (let ky2 = -1; ky2 <= 1; ky2 += 1) {
        for (let kx2 = -1; kx2 <= 1; kx2 += 1) {
          const v = src[(y + ky2) * width + (x + kx2)];
          const idx = (ky2 + 1) * 3 + (kx2 + 1);
          sx += v * kx[idx];
          sy += v * ky[idx];
        }
      }
      const i = y * width + x;
      gx[i] = sx;
      gy[i] = sy;
      mag[i] = Math.hypot(sx, sy);
      angle[i] = Math.atan2(sy, sx);
    }
  }
  return { mag, angle, gx, gy, width, height };
}

/** 非极大值抑制：沿梯度方向比较两侧幅值。 */
export function nonMaxSuppression(field: GradientField): Float32Array {
  const { mag, angle, width, height } = field;
  const out = new Float32Array(mag.length);
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const i = y * width + x;
      const m = mag[i];
      if (m === 0) continue;
      let a = (angle[i] * 180) / Math.PI;
      if (a < 0) a += 180;
      let q = 255;
      let r = 255;
      if (a < 22.5 || a >= 157.5) {
        q = mag[i + 1];
        r = mag[i - 1];
      } else if (a < 67.5) {
        q = mag[(y - 1) * width + (x + 1)];
        r = mag[(y + 1) * width + (x - 1)];
      } else if (a < 112.5) {
        q = mag[(y - 1) * width + x];
        r = mag[(y + 1) * width + x];
      } else {
        q = mag[(y - 1) * width + (x - 1)];
        r = mag[(y + 1) * width + (x + 1)];
      }
      if (m >= q && m >= r) out[i] = m;
    }
  }
  return out;
}

export function loadImageFile(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("图片加载失败"));
    };
    img.src = url;
  });
}

export function loadImageUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("图片加载失败"));
    img.src = url;
  });
}

/**
 * 生成一张离线合成测试图：浅色背景 + 多个彩色形状 + 渐变 + 文字噪声，
 * 保证角点 / 边缘 / 分割算法在无后端图片时也有内容可演示。
 */
export function drawSyntheticImage(canvas: HTMLCanvasElement, variant: "shapes" | "gradient" | "checker" = "shapes"): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  if (variant === "checker") {
    const cell = 24;
    for (let y = 0; y < h; y += cell) {
      for (let x = 0; x < w; x += cell) {
        ctx.fillStyle = ((x / cell + y / cell) % 2 === 0) ? "#1e293b" : "#f1f5f9";
        ctx.fillRect(x, y, cell, cell);
      }
    }
    return;
  }
  if (variant === "gradient") {
    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "#0f172a");
    grad.addColorStop(0.5, "#6366f1");
    grad.addColorStop(1, "#f59e0b");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
    return;
  }
  // shapes
  ctx.fillStyle = "#eef2ff";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#fde68a";
  ctx.fillRect(w * 0.08, h * 0.1, w * 0.28, h * 0.32);
  ctx.fillStyle = "#bfdbfe";
  ctx.beginPath();
  ctx.arc(w * 0.72, h * 0.3, w * 0.16, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#bbf7d0";
  ctx.beginPath();
  ctx.moveTo(w * 0.1, h * 0.85);
  ctx.lineTo(w * 0.42, h * 0.55);
  ctx.lineTo(w * 0.55, h * 0.88);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "#fecdd3";
  ctx.fillRect(w * 0.6, h * 0.62, w * 0.32, h * 0.28);
  ctx.fillStyle = "#a5f3fc";
  ctx.beginPath();
  ctx.arc(w * 0.3, h * 0.55, w * 0.07, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(w * 0.05, h * 0.5);
  ctx.lineTo(w * 0.95, h * 0.5);
  ctx.stroke();
}

export function putHeatmap(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, _h: number, data: Float32Array, max: number, toColor: (v: number) => string): void {
  const cell = 1;
  for (let i = 0; i < data.length; i += 1) {
    const v = max > 0 ? data[i] / max : 0;
    ctx.fillStyle = toColor(v);
    const px = (i % w) * cell;
    const py = Math.floor(i / w) * cell;
    ctx.fillRect(x + px, y + py, cell, cell);
  }
}
