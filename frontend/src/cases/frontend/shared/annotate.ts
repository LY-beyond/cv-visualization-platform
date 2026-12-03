/**
 * 检测 / 分割结果的统一标注样式。
 *
 * 参考 Supervision 的调色板、ColorLookup 与标签定位思路，只移植“结构与规则”：
 * 1) 同一类别稳定取色（数字按索引、字符串按哈希）；
 * 2) 框线宽、标签字号、内边距、圆角统一；
 * 3) 标签默认贴在框左上角外侧，越界时翻到框内或下方，并水平夹回画布。
 * 纯 Canvas 2D 实现，不引入 matplotlib 或第三方绘图库。
 */

export interface BoxLike {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface AnnotationStyle {
  /** 框线宽（画布像素） */
  boxWidth: number;
  /** 标签字号与字体 */
  font: string;
  /** 标签高度 */
  tagHeight: number;
  /** 标签水平内边距 */
  tagPaddingX: number;
  /** 标签圆角 */
  tagRadius: number;
  /** 标签距框 / 画布边缘的最小间距 */
  margin: number;
}

export const ANNOTATION_STYLE: AnnotationStyle = {
  boxWidth: 2,
  font: "600 11px ui-sans-serif, system-ui, sans-serif",
  tagHeight: 17,
  tagPaddingX: 5,
  tagRadius: 4,
  margin: 2,
};

/**
 * 高区分度调色板（20 色），与 vizPalette 的聚类色板同源，
 * 但保持字符串形式，方便直接写入 Canvas 样式。
 */
export const ANNOTATION_PALETTE: string[] = [
  "#ef4444",
  "#3b82f6",
  "#22c55e",
  "#f59e0b",
  "#a855f7",
  "#06b6d4",
  "#ec4899",
  "#84cc16",
  "#f97316",
  "#6366f1",
  "#14b8a6",
  "#eab308",
  "#0ea5e9",
  "#d946ef",
  "#10b981",
  "#f43f5e",
  "#8b5cf6",
  "#0891b2",
  "#65a30d",
  "#db2777",
];

/** 掩码叠加的默认颜色（与标注调色板同一视觉语言）。 */
export const MASK_COLOR = "#0ea5e9";
/** 删除 / 抑制类标注的统一颜色。 */
export const SUPPRESSED_COLOR = "#ef4444";
/** 候选框 / 低置信度标注的统一颜色。 */
export const CANDIDATE_COLOR = "#94a3b8";

export function paletteColor(index: number): string {
  const size = ANNOTATION_PALETTE.length;
  return ANNOTATION_PALETTE[((index % size) + size) % size];
}

/** 稳定的字符串哈希，保证同一标签在多次绘制中取到同一颜色。 */
export function hashLabel(label: string): number {
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) {
    hash = (hash * 31 + label.charCodeAt(i)) >>> 0;
  }
  return hash;
}

/** 按类别编号或类别名取色：数字按索引循环，字符串走稳定哈希。 */
export function classColor(key: string | number): string {
  return typeof key === "number" ? paletteColor(key) : paletteColor(hashLabel(key));
}

export interface Rgb {
  r: number;
  g: number;
  b: number;
}

/** 解析 #rgb / #rrggbb，失败时回退为中性灰。 */
export function parseColor(color: string): Rgb {
  const value = color.trim().replace(/^#/, "");
  const normalized = value.length === 3
    ? value.split("").map((char) => `${char}${char}`).join("")
    : value;
  if (normalized.length !== 6 || !/^[0-9a-fA-F]{6}$/.test(normalized)) {
    return { r: 148, g: 163, b: 184 };
  }
  const parsed = Number.parseInt(normalized, 16);
  return {
    r: (parsed >> 16) & 255,
    g: (parsed >> 8) & 255,
    b: parsed & 255,
  };
}

/** 把十六进制颜色转成带透明度的 rgba 字符串。 */
export function withAlpha(color: string, alpha: number): string {
  const { r, g, b } = parseColor(color);
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, alpha))})`;
}

export function roundRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
): void {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + width, y, x + width, y + height, r);
  ctx.arcTo(x + width, y + height, x, y + height, r);
  ctx.arcTo(x, y + height, x, y, r);
  ctx.arcTo(x, y, x + width, y, r);
  ctx.closePath();
}

/**
 * 计算标签左上角位置（纯函数，便于单测）。
 * 规则：优先放在框上方左侧；上方空间不足时翻到框内顶部；最后夹回画布。
 */
export function smartTagPosition(
  box: BoxLike,
  tagWidth: number,
  tagHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  margin = ANNOTATION_STYLE.margin,
): { left: number; top: number } {
  const maxLeft = Math.max(margin, canvasWidth - tagWidth - margin);
  const left = Math.max(margin, Math.min(box.x1, maxLeft));

  let top = box.y1 - tagHeight - margin;
  if (top < margin) {
    // 上方越界：贴到框内顶部
    top = box.y1 + margin;
  }
  if (top + tagHeight > canvasHeight - margin) {
    // 下方也越界：回到框上方并夹住
    top = box.y1 - tagHeight - margin;
  }
  top = Math.max(margin, Math.min(top, Math.max(margin, canvasHeight - tagHeight - margin)));
  return { left, top };
}

export interface TagOptions {
  style?: Partial<AnnotationStyle>;
  textColor?: string;
  alpha?: number;
}

/** 绘制标签：先量文字宽度，再用统一样式画圆角底色与白字。 */
export function drawTag(
  ctx: CanvasRenderingContext2D,
  text: string,
  box: BoxLike,
  color: string,
  options: TagOptions = {},
): { left: number; top: number; width: number; height: number } {
  const style = { ...ANNOTATION_STYLE, ...options.style };
  ctx.save();
  ctx.font = style.font;
  const width = Math.ceil(ctx.measureText(text).width) + style.tagPaddingX * 2;
  const height = style.tagHeight;
  const { left, top } = smartTagPosition(box, width, height, ctx.canvas.width, ctx.canvas.height, style.margin);
  ctx.globalAlpha = options.alpha ?? 1;
  ctx.fillStyle = withAlpha(color, 0.94);
  roundRectPath(ctx, left, top, width, height, style.tagRadius);
  ctx.fill();
  ctx.fillStyle = options.textColor ?? "#ffffff";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(text, left + style.tagPaddingX, top + height / 2 + 0.5);
  ctx.restore();
  return { left, top, width, height };
}

export interface AnnotationOptions {
  color: string;
  /** 框线宽，缺省使用统一样式 */
  width?: number;
  alpha?: number;
  dash?: number[];
  /** 标签文本；为空则不绘制 */
  tag?: string;
  /** 在框中心画十字（表示候选 / 待筛选） */
  cross?: boolean;
  style?: Partial<AnnotationStyle>;
  tagAlpha?: number;
}

/**
 * 绘制一个带可选标签的检测框。
 * 输入坐标使用画布像素，调用方负责把原图坐标乘以显示缩放。
 */
export function drawAnnotationBox(
  ctx: CanvasRenderingContext2D,
  box: BoxLike,
  options: AnnotationOptions,
): void {
  const style = { ...ANNOTATION_STYLE, ...options.style };
  const x = Math.min(box.x1, box.x2);
  const y = Math.min(box.y1, box.y2);
  const width = Math.max(1, Math.abs(box.x2 - box.x1));
  const height = Math.max(1, Math.abs(box.y2 - box.y1));

  ctx.save();
  ctx.globalAlpha = options.alpha ?? 1;
  ctx.strokeStyle = options.color;
  ctx.lineWidth = options.width ?? style.boxWidth;
  ctx.setLineDash(options.dash ?? []);
  ctx.strokeRect(x, y, width, height);

  if (options.cross) {
    ctx.setLineDash([]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + width / 2 - 4, y + height / 2);
    ctx.lineTo(x + width / 2 + 4, y + height / 2);
    ctx.moveTo(x + width / 2, y + height / 2 - 4);
    ctx.lineTo(x + width / 2, y + height / 2 + 4);
    ctx.stroke();
  }

  if (options.tag) {
    ctx.globalAlpha = (options.alpha ?? 1) * (options.tagAlpha ?? 1);
    ctx.setLineDash([]);
    drawTag(ctx, options.tag, { x1: x, y1: y, x2: x + width, y2: y + height }, options.color, {
      style,
    });
  }
  ctx.restore();
}

/** 分割掩码的着色参数：同一实例号稳定取色。 */
export function maskFill(instanceIndex: number, opacity: number): string {
  return withAlpha(paletteColor(instanceIndex), opacity);
}
