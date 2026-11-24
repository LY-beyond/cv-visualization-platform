/**
 * 边缘检测算法（浏览器端）：Canny 五步流水线与四种经典算子对比。
 */

import { gaussianBlur, nonMaxSuppression, sobelGradients, type GradientField } from "../shared/imageUtil";

export interface CannyPipeline {
  smooth: Float32Array;
  mag: Float32Array;
  angle: Float32Array;
  nms: Float32Array;
  thresholded: Int8Array; // 0 非边缘, 1 弱边缘, 2 强边缘
  final: Uint8Array; // 0/1
  maxMag: number;
  width: number;
  height: number;
}

export function canny(gray: Float32Array, width: number, height: number, sigma: number, lowRatio: number, highRatio: number): CannyPipeline {
  const smooth = gaussianBlur(gray, width, height, sigma);
  const field: GradientField = sobelGradients(smooth, width, height);
  const nms = nonMaxSuppression(field);
  let maxMag = 0;
  for (let i = 0; i < nms.length; i += 1) maxMag = Math.max(maxMag, nms[i]);
  maxMag = maxMag || 1;
  const high = highRatio * maxMag;
  const low = lowRatio * high;
  const thresholded = new Int8Array(nms.length);
  const strong: number[] = [];
  for (let i = 0; i < nms.length; i += 1) {
    if (nms[i] >= high) {
      thresholded[i] = 2;
      strong.push(i);
    } else if (nms[i] >= low) {
      thresholded[i] = 1;
    }
  }
  // 滞后连接：弱边缘若 8 邻域含强边缘则提升
  const final = new Uint8Array(nms.length);
  const seen = new Uint8Array(nms.length);
  const queue = [...strong];
  for (const s of strong) {
    final[s] = 1;
    seen[s] = 1;
  }
  const offsets = [-1, 1, -width, width, -width - 1, -width + 1, width - 1, width + 1];
  while (queue.length) {
    const p = queue.shift() as number;
    const x = p % width;
    for (const d of offsets) {
      const n = p + d;
      if (n < 0 || n >= nms.length) continue;
      if (d === -1 && x === 0) continue;
      if (d === 1 && x === width - 1) continue;
      if (d === -width - 1 && x === 0) continue;
      if (d === -width + 1 && x === width - 1) continue;
      if (d === width - 1 && x === 0) continue;
      if (d === width + 1 && x === width - 1) continue;
      if (!seen[n] && thresholded[n] >= 1) {
        seen[n] = 1;
        final[n] = 1;
        queue.push(n);
      }
    }
  }
  return { smooth, mag: field.mag, angle: field.angle, nms, thresholded, final, maxMag, width, height };
}

export interface OperatorResults {
  roberts: Float32Array;
  prewitt: Float32Array;
  sobel: Float32Array;
  laplacian: Float32Array;
  max: number;
  width: number;
  height: number;
}

function convolve(src: Float32Array, w: number, h: number, kernel: number[][]): Float32Array {
  const kh = kernel.length;
  const kw = kernel[0].length;
  const sh = Math.floor(kh / 2);
  const sw = Math.floor(kw / 2);
  const out = new Float32Array(src.length);
  for (let y = sh; y < h - sh; y += 1) {
    for (let x = sw; x < w - sw; x += 1) {
      let sum = 0;
      for (let ky = 0; ky < kh; ky += 1) {
        for (let kx = 0; kx < kw; kx += 1) {
          sum += src[(y + ky - sh) * w + (x + kx - sw)] * kernel[ky][kx];
        }
      }
      out[y * w + x] = sum;
    }
  }
  return out;
}

export function computeOperators(gray: Float32Array, width: number, height: number): OperatorResults {
  const rx = [[1, 0], [0, -1]];
  const ry = [[0, 1], [-1, 0]];
  const gxr = convolve(gray, width, height, rx);
  const gyr = convolve(gray, width, height, ry);
  const roberts = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i += 1) roberts[i] = Math.hypot(gxr[i], gyr[i]);

  const px = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]];
  const py = [[-1, -1, -1], [0, 0, 0], [1, 1, 1]];
  const gxp = convolve(gray, width, height, px);
  const gyp = convolve(gray, width, height, py);
  const prewitt = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i += 1) prewitt[i] = Math.hypot(gxp[i], gyp[i]);

  const field = sobelGradients(gray, width, height);
  const sobel = field.mag;

  const lapKernel = [[0, 1, 0], [1, -4, 1], [0, 1, 0]];
  const lap = convolve(gray, width, height, lapKernel);
  const laplacian = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i += 1) laplacian[i] = Math.abs(lap[i]);

  let max = 0;
  for (let i = 0; i < gray.length; i += 1) {
    max = Math.max(max, roberts[i], prewitt[i], sobel[i], laplacian[i]);
  }
  return { roberts, prewitt, sobel, laplacian, max: max || 1, width, height };
}
