/**
 * MNIST CNN 浏览器端推理：与参考站 client_digit_model.js 等价的纯 JS 前向。
 * 结构：conv3x3(32) → ReLU → maxpool2 → conv3x3(64) → ReLU → maxpool2
 *      → flatten(3136) → dense(128) → ReLU → dense(10) → softmax
 */

const MODEL_URL = `${import.meta.env.BASE_URL}models/cnn/mnist_cnn_weights.json`;

export interface DigitActivations {
  input: Float32Array; // 28×28
  conv0: Float32Array; // 32×28×28
  pool0: Float32Array; // 32×14×14
  conv1: Float32Array; // 64×14×14
  pool1: Float32Array; // 64×7×7
  fc0: Float32Array; // 128
  logits: Float32Array; // 10
}

export interface DigitPrediction {
  prediction: number;
  confidence: number;
  probabilities: number[];
  elapsedMs: number;
  activations: DigitActivations;
}

interface Weights {
  layer0_weights: Float32Array;
  layer0_bias: Float32Array;
  layer3_weights: Float32Array;
  layer3_bias: Float32Array;
  layer6_weights: Float32Array;
  layer6_bias: Float32Array;
  layer8_weights: Float32Array;
  layer8_bias: Float32Array;
}

let cachedWeights: Weights | null = null;
let loading: Promise<void> | null = null;

function flattenNested(value: unknown, target: Float32Array, offset = 0): number {
  if (typeof value === "number") {
    target[offset] = value;
    return offset + 1;
  }
  let next = offset;
  for (const item of value as unknown[]) {
    next = flattenNested(item, target, next);
  }
  return next;
}

function toFloat32Array(value: unknown, expected: number, key: string): Float32Array {
  const array = new Float32Array(expected);
  const written = flattenNested(value, array);
  if (written !== expected) {
    throw new Error(`${key} 权重尺寸不匹配（期望 ${expected}，实际 ${written}）`);
  }
  return array;
}

function parseWeights(raw: Record<string, unknown>): Weights {
  return {
    layer0_weights: toFloat32Array(raw.layer0_weights, 32 * 1 * 3 * 3, "layer0_weights"),
    layer0_bias: toFloat32Array(raw.layer0_bias, 32, "layer0_bias"),
    layer3_weights: toFloat32Array(raw.layer3_weights, 64 * 32 * 3 * 3, "layer3_weights"),
    layer3_bias: toFloat32Array(raw.layer3_bias, 64, "layer3_bias"),
    layer6_weights: toFloat32Array(raw.layer6_weights, 3136 * 128, "layer6_weights"),
    layer6_bias: toFloat32Array(raw.layer6_bias, 128, "layer6_bias"),
    layer8_weights: toFloat32Array(raw.layer8_weights, 128 * 10, "layer8_weights"),
    layer8_bias: toFloat32Array(raw.layer8_bias, 10, "layer8_bias"),
  };
}

export async function loadDigitModel(): Promise<void> {
  if (cachedWeights) return;
  if (loading) return loading;
  loading = fetch(MODEL_URL, { cache: "force-cache" })
    .then((response) => {
      if (!response.ok) throw new Error(`权重加载失败（HTTP ${response.status}）`);
      return response.json();
    })
    .then((raw) => {
      cachedWeights = parseWeights(raw as Record<string, unknown>);
    })
    .catch((error) => {
      loading = null;
      throw error;
    });
  return loading;
}

function conv2d(
  input: Float32Array,
  inChannels: number,
  height: number,
  width: number,
  weights: Float32Array,
  bias: Float32Array,
  outChannels: number,
): Float32Array {
  const output = new Float32Array(outChannels * height * width);
  for (let oc = 0; oc < outChannels; oc += 1) {
    const outOffset = oc * height * width;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        let sum = bias[oc];
        for (let ic = 0; ic < inChannels; ic += 1) {
          const inOffset = ic * height * width;
          const weightBase = (oc * inChannels + ic) * 9;
          for (let ky = 0; ky < 3; ky += 1) {
            const iy = y + ky - 1;
            if (iy < 0 || iy >= height) continue;
            for (let kx = 0; kx < 3; kx += 1) {
              const ix = x + kx - 1;
              if (ix < 0 || ix >= width) continue;
              sum += input[inOffset + iy * width + ix] * weights[weightBase + ky * 3 + kx];
            }
          }
        }
        output[outOffset + y * width + x] = sum;
      }
    }
  }
  return output;
}

function relu(values: Float32Array): Float32Array {
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] < 0) values[i] = 0;
  }
  return values;
}

function maxPool2x2(input: Float32Array, channels: number, height: number, width: number): Float32Array {
  const outHeight = Math.floor(height / 2);
  const outWidth = Math.floor(width / 2);
  const output = new Float32Array(channels * outHeight * outWidth);
  for (let c = 0; c < channels; c += 1) {
    const inOffset = c * height * width;
    const outOffset = c * outHeight * outWidth;
    for (let y = 0; y < outHeight; y += 1) {
      for (let x = 0; x < outWidth; x += 1) {
        const base = inOffset + y * 2 * width + x * 2;
        output[outOffset + y * outWidth + x] = Math.max(
          input[base],
          input[base + 1],
          input[base + width],
          input[base + width + 1],
        );
      }
    }
  }
  return output;
}

function dense(input: Float32Array, weights: Float32Array, bias: Float32Array, outSize: number): Float32Array {
  const output = new Float32Array(outSize);
  for (let out = 0; out < outSize; out += 1) {
    let sum = bias[out];
    for (let i = 0; i < input.length; i += 1) {
      sum += input[i] * weights[i * outSize + out];
    }
    output[out] = sum;
  }
  return output;
}

function softmax(logits: Float32Array): { prediction: number; confidence: number; probabilities: number[] } {
  let maxValue = -Infinity;
  for (const value of logits) maxValue = Math.max(maxValue, value);
  const probabilities: number[] = [];
  let sum = 0;
  for (const value of logits) {
    const exp = Math.exp(value - maxValue);
    probabilities.push(exp);
    sum += exp;
  }
  let prediction = 0;
  let confidence = 0;
  probabilities.forEach((value, index) => {
    probabilities[index] = value / sum;
    if (probabilities[index] > confidence) {
      confidence = probabilities[index];
      prediction = index;
    }
  });
  return { prediction, confidence, probabilities };
}

/** 执行一次完整前向，返回各层激活。 */
export function predictDigit(input: Float32Array): DigitPrediction {
  if (!cachedWeights) throw new Error("模型尚未加载");
  if (input.length !== 28 * 28) throw new Error("输入必须是 28×28");
  const started = performance.now();
  const weights = cachedWeights;

  const conv0 = relu(conv2d(input, 1, 28, 28, weights.layer0_weights, weights.layer0_bias, 32));
  const pool0 = maxPool2x2(conv0, 32, 28, 28);
  const conv1 = relu(conv2d(pool0, 32, 14, 14, weights.layer3_weights, weights.layer3_bias, 64));
  const pool1 = maxPool2x2(conv1, 64, 14, 14);
  const fc0 = relu(dense(pool1, weights.layer6_weights, weights.layer6_bias, 128));
  const logits = dense(fc0, weights.layer8_weights, weights.layer8_bias, 10);
  const result = softmax(logits);

  return {
    ...result,
    elapsedMs: Math.round((performance.now() - started) * 100) / 100,
    activations: { input, conv0, pool0, conv1, pool1, fc0, logits },
  };
}

/**
 * 把手写画布归一化为 28×28 输入：
 * 墨迹提取 → 外接框裁剪 → 等比缩放至 20px → 居中 → 质心对齐到中心。
 */
export function preprocessDigitCanvas(source: HTMLCanvasElement): Float32Array {
  const size = source.width;
  const context = source.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("无法读取画布");
  const pixels = context.getImageData(0, 0, size, size).data;

  const ink = new Float32Array(size * size);
  let minX = size;
  let minY = size;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const index = y * size + x;
      const offset = index * 4;
      const alpha = pixels[offset + 3] / 255;
      const luminance = (0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2]) / 255;
      const value = alpha * (1 - luminance);
      ink[index] = value;
      if (value > 0.18) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
      }
    }
  }
  if (maxX < 0) return new Float32Array(28 * 28);

  const cropWidth = maxX - minX + 1;
  const cropHeight = maxY - minY + 1;
  const crop = document.createElement("canvas");
  crop.width = cropWidth;
  crop.height = cropHeight;
  const cropContext = crop.getContext("2d");
  if (!cropContext) throw new Error("无法创建裁剪画布");
  const image = cropContext.createImageData(cropWidth, cropHeight);
  for (let y = 0; y < cropHeight; y += 1) {
    for (let x = 0; x < cropWidth; x += 1) {
      const value = Math.min(1, ink[(minY + y) * size + (minX + x)] * 1.45) * 255;
      const offset = (y * cropWidth + x) * 4;
      image.data[offset] = value;
      image.data[offset + 1] = value;
      image.data[offset + 2] = value;
      image.data[offset + 3] = 255;
    }
  }
  cropContext.putImageData(image, 0, 0);

  const scaled = document.createElement("canvas");
  scaled.width = 28;
  scaled.height = 28;
  const scaledContext = scaled.getContext("2d");
  if (!scaledContext) throw new Error("无法创建缩放画布");
  scaledContext.fillStyle = "#000";
  scaledContext.fillRect(0, 0, 28, 28);
  scaledContext.imageSmoothingEnabled = true;
  const ratio = 20 / Math.max(cropWidth, cropHeight);
  const drawWidth = Math.max(1, Math.round(cropWidth * ratio));
  const drawHeight = Math.max(1, Math.round(cropHeight * ratio));
  scaledContext.drawImage(
    crop,
    Math.floor((28 - drawWidth) / 2),
    Math.floor((28 - drawHeight) / 2),
    drawWidth,
    drawHeight,
  );

  // 质心对齐，避免数字偏向一侧
  const scaledPixels = scaledContext.getImageData(0, 0, 28, 28).data;
  let total = 0;
  let sumX = 0;
  let sumY = 0;
  for (let y = 0; y < 28; y += 1) {
    for (let x = 0; x < 28; x += 1) {
      const value = scaledPixels[(y * 28 + x) * 4] / 255;
      total += value;
      sumX += x * value;
      sumY += y * value;
    }
  }

  let finalPixels = scaledPixels;
  if (total > 0) {
    const shiftX = Math.round(14 - sumX / total);
    const shiftY = Math.round(14 - sumY / total);
    if (shiftX !== 0 || shiftY !== 0) {
      const shifted = document.createElement("canvas");
      shifted.width = 28;
      shifted.height = 28;
      const shiftedContext = shifted.getContext("2d");
      if (shiftedContext) {
        shiftedContext.fillStyle = "#000";
        shiftedContext.fillRect(0, 0, 28, 28);
        shiftedContext.drawImage(scaled, shiftX, shiftY);
        finalPixels = shiftedContext.getImageData(0, 0, 28, 28).data;
      }
    }
  }

  const input = new Float32Array(28 * 28);
  for (let index = 0; index < input.length; index += 1) {
    input[index] = finalPixels[index * 4] / 255;
  }
  return input;
}
