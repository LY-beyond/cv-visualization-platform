/**
 * 统一视觉语言：配色、热力色阶、Three.js 标签精灵与带厚度层板。
 * 与 cnn/cnnScene.ts 的浅色教学风格保持一致，供所有 3D / 实时案例复用。
 */

import * as THREE from "three";

/** 聚类 / 分类用的离散配色，最多支持 12 类，颜色之间区分度高。 */
export const CLUSTER_COLORS: number[] = [
  0xef4444, // 红
  0x3b82f6, // 蓝
  0x22c55e, // 绿
  0xf59e0b, // 橙
  0xa855f7, // 紫
  0x06b6d4, // 青
  0xec4899, // 粉
  0x84cc16, // 黄绿
  0xf97316, // 深橙
  0x6366f1, // 靛
  0x14b8a6, // 墨绿
  0xeab308, // 黄
];

export function clusterHex(index: number): number {
  return CLUSTER_COLORS[index % CLUSTER_COLORS.length];
}

export function clusterColor(index: number): string {
  const hex = clusterHex(index);
  return `#${hex.toString(16).padStart(6, "0")}`;
}

export function rgbCss(hex: number, alpha = 1): string {
  const r = (hex >> 16) & 255;
  const g = (hex >> 8) & 255;
  const b = hex & 255;
  return alpha >= 1 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha})`;
}

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

/** 通用热力色阶（默认橙→红）。 */
export const HEAT_ORANGE: number[][] = [
  [255, 251, 235],
  [253, 186, 116],
  [249, 115, 22],
  [194, 65, 12],
  [120, 53, 15],
];

/** 蓝→青→紫 色阶，用于梯度 / 误差等。 */
export const HEAT_COOL: number[][] = [
  [239, 246, 255],
  [147, 197, 253],
  [34, 211, 238],
  [139, 92, 246],
  [76, 29, 149],
];

/** 发散色阶（负→白→正，蓝→白→红）。 */
export const HEAT_DIVERGING: number[][] = [
  [37, 99, 235],
  [147, 197, 253],
  [248, 250, 252],
  [253, 186, 116],
  [220, 38, 38],
];

/** 按 0~1 的值在多段色阶中插值取色。 */
export function heatColor(value: number, stops: number[][] = HEAT_ORANGE): string {
  const t = clamp01(value) * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(t));
  const local = t - index;
  const from = stops[index];
  const to = stops[index + 1];
  const ch = (o: number) => Math.round(from[o] + (to[o] - from[o]) * local);
  return `rgb(${ch(0)},${ch(1)},${ch(2)})`;
}

/** 把 |v|/max 映射到 0~1 的热力强度。 */
export function heatIntensity(value: number, max: number): number {
  if (!max || max <= 0) return 0;
  return clamp01(Math.abs(value) / max);
}

/** 创建带描边的浅色标签精灵。 */
export function makeLabelSprite(text: string, accent: number, scale = 1): THREE.Sprite {
  const canvas = document.createElement("canvas");
  canvas.width = 320;
  canvas.height = 64;
  const context = canvas.getContext("2d");
  if (context) {
    context.fillStyle = "rgba(255,255,255,0.94)";
    const radius = 16;
    context.beginPath();
    context.moveTo(8 + radius, 8);
    context.arcTo(312, 8, 312, 56, radius);
    context.arcTo(312, 56, 8, 56, radius);
    context.arcTo(8, 56, 8, 8, radius);
    context.arcTo(8, 8, 312, 8, radius);
    context.closePath();
    context.fill();
    context.strokeStyle = rgbCss(accent, 0.9);
    context.lineWidth = 3;
    context.stroke();
    context.fillStyle = "#0f172a";
    context.font = 'bold 22px "Microsoft YaHei", "PingFang SC", sans-serif';
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(text, 160, 33);
  }
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false }));
  sprite.scale.set(1.9 * scale, 0.38 * scale, 1);
  return sprite;
}

/** 创建一块有厚度的彩色层板（本体 + 描边），返回一个 Group。 */
export function makeSlab(width: number, height: number, depth: number, color: number): THREE.Group {
  const group = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(width, height, depth),
    new THREE.MeshStandardMaterial({ color, roughness: 0.5, metalness: 0.12, transparent: true, opacity: 0.92 }),
  );
  body.position.z = -depth / 2;
  group.add(body);
  const outline = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(width + 0.02, height + 0.02, depth + 0.02)),
    new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.7 }),
  );
  outline.position.z = -depth / 2;
  group.add(outline);
  return group;
}
