"""第 8 章：双目块匹配（Block Matching）深度估计。

程序化生成分层深度的左右视图（固定随机种子），用 SAD / SSD / NCC
在视差范围内逐层计算块代价，WTA 取最优视差，再做左右一致性检查、
中值滤波，最后按 Z = f·B/d 换算深度。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.algorithms import numpy_ops
from app.cases.base import BaseCase, DecodedCaseInputs
from app.cases.imaging import (
    chart_item,
    decode_extended_image,
    image_item,
    montage,
    param_float,
    param_int,
    to_data_url,
)
from app.schemas.common import CaseOutput

_HEIGHT, _WIDTH = 240, 360
_BACKGROUND_DISPARITY = 8

# (视差, 形状, 几何) —— 由远到近依次绘制，视差越大越近
_LAYERS: List[Tuple[int, str, Tuple[int, int, int, int]]] = [
    (14, "rect", (56, 206, 152, 232)),
    (20, "rect", (202, 62, 330, 150)),
    (36, "rect", (42, 42, 180, 198)),
    (48, "circle", (272, 196, 46)),
]


# ---------------------------------------------------------------------------
# 合成双目场景
# ---------------------------------------------------------------------------
def _texture(seed: int, height: int, width: int) -> np.ndarray:
    """生成高频纹理 + 低频起伏的灰度贴图，保证块匹配有足够唯一性。"""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(
        rng.normal(0.0, 1.0, (height, width)).astype(np.float32), (0, 0), 6.0,
    )
    base /= max(float(np.abs(base).max()), 1e-6)
    xx = np.arange(width, dtype=np.float32)[None, :]
    yy = np.arange(height, dtype=np.float32)[:, None]
    texture = 120.0 + 62.0 * base + 10.0 * rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    # 相位随另一坐标缓变，避免固定周期的条纹造成视差混叠
    texture += 12.0 * np.sin(xx * 0.13 + 2.5 * np.sin(yy * 0.045))
    texture += 8.0 * np.cos(yy * 0.19 + 2.0 * np.sin(xx * 0.06))
    for _ in range(16):
        cx = int(rng.integers(14, width - 14))
        cy = int(rng.integers(14, height - 14))
        radius = int(rng.integers(6, 15))
        cv2.circle(texture, (cx, cy), radius, float(rng.integers(55, 205)), -1)
        cv2.rectangle(
            texture, (cx + 5, cy + 3),
            (cx + 5 + radius, cy + 3 + radius // 2),
            float(rng.integers(60, 200)), -1,
        )
    return np.clip(texture, 0, 255).astype(np.float32)


def _stereo_scene(noise_level: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (左图, 右图, 左图真值视差图)；同名点只在水平方向位移。"""
    height, width = _HEIGHT, _WIDTH
    gt = np.full((height, width), _BACKGROUND_DISPARITY, dtype=np.int32)
    for disparity, kind, geom in _LAYERS:
        if kind == "rect":
            x0, y0, x1, y1 = geom
            gt[y0:y1, x0:x1] = disparity
        else:
            cx, cy, radius = geom
            cv2.circle(gt, (cx, cy), radius, disparity, -1)

    left = _texture(31, height, width)
    for index, (disparity, _, _) in enumerate(_LAYERS):
        mask = gt == disparity
        left[mask] = _texture(101 + index * 7, height, width)[mask]
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        left[mask & ~eroded] = 28.0

    # 正向投影：左图 (x, y) 的点在右图的 (x - d, y)，近处覆盖远处
    right = np.zeros_like(left)
    right_gt = np.zeros((height, width), dtype=np.int32)
    levels = sorted({_BACKGROUND_DISPARITY} | {layer[0] for layer in _LAYERS})
    for disparity in levels:
        ys, xs = np.nonzero(gt == disparity)
        target_x = xs - disparity
        keep = target_x >= 0
        right[ys[keep], target_x[keep]] = left[ys[keep], xs[keep]]
        right_gt[ys[keep], target_x[keep]] = disparity
    # 遮挡/边界空洞用背景平面补齐，并标记为无效匹配目标
    holes = right_gt == 0
    background = _texture(31, height, width)
    right[holes] = background[holes]

    if noise_level > 0:
        rng = np.random.default_rng(77)
        sigma = 22.0 * float(noise_level)
        left = np.clip(left + rng.normal(0.0, sigma, left.shape), 0, 255)
        right = np.clip(right + rng.normal(0.0, sigma, right.shape), 0, 255)
    return left.astype(np.uint8), right.astype(np.uint8), gt


# ---------------------------------------------------------------------------
# 块匹配
# ---------------------------------------------------------------------------
def _block_cost(a: np.ndarray, b: np.ndarray, window: int, cost_name: str) -> np.ndarray:
    ksize = (window, window)
    if cost_name == "SSD":
        return cv2.boxFilter((a - b) ** 2, -1, ksize, normalize=False, borderType=cv2.BORDER_REFLECT)
    if cost_name == "NCC":
        mean_a = cv2.boxFilter(a, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
        mean_b = cv2.boxFilter(b, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
        mean_aa = cv2.boxFilter(a * a, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
        mean_bb = cv2.boxFilter(b * b, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
        mean_ab = cv2.boxFilter(a * b, -1, ksize, normalize=True, borderType=cv2.BORDER_REFLECT)
        var_a = np.maximum(mean_aa - mean_a * mean_a, 0.0)
        var_b = np.maximum(mean_bb - mean_b * mean_b, 0.0)
        cov = mean_ab - mean_a * mean_b
        ncc = np.clip(cov / (np.sqrt(var_a * var_b) + 1e-6), -1.0, 1.0)
        return (1.0 - ncc).astype(np.float32)
    return cv2.boxFilter(np.abs(a - b), -1, ksize, normalize=False, borderType=cv2.BORDER_REFLECT)


def _disparity_map(source: np.ndarray, target: np.ndarray, max_disparity: int,
                   window: int, cost_name: str, reverse: bool = False,
                   keep_costs: bool = True):
    """逐视差计算块代价并 WTA；越界区域代价保持 +inf。"""
    height, width = source.shape
    costs = np.full((max_disparity, height, width), np.inf, dtype=np.float32)
    for offset in range(1, max_disparity + 1):
        if reverse:
            a, b = source[:, : width - offset], target[:, offset:]
            costs[offset - 1, :, : width - offset] = _block_cost(a, b, window, cost_name)
        else:
            a, b = source[:, offset:], target[:, : width - offset]
            costs[offset - 1, :, offset:] = _block_cost(a, b, window, cost_name)
    best = costs.min(axis=0)
    disparity = costs.argmin(axis=0).astype(np.float32) + 1.0
    return disparity, best, (costs if keep_costs else None)


def _sgbm_disparity(left: np.ndarray, right: np.ndarray, max_disparity: int,
                    window: int, uniqueness: int) -> Tuple[np.ndarray, int]:
    """OpenCV SGBM：半全局代价聚合 + 唯一性检验 + 内部左右一致性。

    返回 (视差图（像素），实际搜索上界)。SGBM 要求 numDisparities 为 16 的倍数。
    """
    num_disparities = max(16, int(np.ceil(max_disparity / 16.0) * 16))
    block_size = int(min(11, max(3, window)))
    if block_size % 2 == 0:
        block_size += 1
    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=int(uniqueness),
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    raw = matcher.compute(left, right).astype(np.float32) / 16.0
    return raw, num_disparities


def _zoom_patch(gray: np.ndarray, cx: int, cy: int, size: int, label: str) -> np.ndarray:
    """放大显示单个匹配窗口，用于展示窗口在右图上的搜索位置。"""
    height, width = gray.shape
    half = size // 2
    x0 = int(np.clip(cx - half, 0, max(0, width - size)))
    y0 = int(np.clip(cy - half, 0, max(0, height - size)))
    patch = gray[y0:y0 + size, x0:x0 + size]
    scale = max(6, 210 // max(size, 1))
    patch = cv2.resize(patch, (size * scale, size * scale), interpolation=cv2.INTER_NEAREST)
    patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    canvas = np.full((patch.shape[0] + 30, patch.shape[1] + 20, 3), 248, dtype=np.uint8)
    canvas[30:, 10:10 + patch.shape[1]] = patch
    cv2.putText(canvas, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (32, 38, 48), 1, cv2.LINE_AA)
    return canvas


class BlockMatchingCase(BaseCase):
    """双目块匹配：SAD/SSD/NCC 块代价 + WTA + 左右一致性 + 深度换算。"""

    supported_inputs = ("left", "right")

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        left, right, gt = _stereo_scene(
            param_float(params, "noise", 0.3, 0.0, 1.2))
        return self._run(left, right, gt, params, real=False)

    def execute_extended(
        self,
        params: Dict[str, Any],
        image: Any = None,
        inputs: Optional[DecodedCaseInputs] = None,
    ) -> CaseOutput:
        if inputs is None or not inputs.provided():
            return self.execute(params, image)
        if not inputs.left or not inputs.right:
            raise ValueError("双目块匹配需要同时提供 left 与 right 图像")
        left = decode_extended_image(inputs.left, "左图")
        right = decode_extended_image(inputs.right, "右图")
        left = cv2.resize(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), (_WIDTH, _HEIGHT),
                          interpolation=cv2.INTER_AREA)
        right = cv2.resize(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), (_WIDTH, _HEIGHT),
                           interpolation=cv2.INTER_AREA)
        return self._run(left, right, None, params, real=True)

    def _run(self, left: np.ndarray, right: np.ndarray, gt: Optional[np.ndarray],
             params: Dict[str, Any], real: bool) -> CaseOutput:
        cost_name = str(params.get("cost", "SAD")).upper()
        if cost_name not in ("SAD", "SSD", "NCC"):
            cost_name = "SAD"
        method = str(params.get("method", "block")).lower()
        if method not in ("block", "sgbm"):
            method = "block"
        window = param_int(params, "window", 7, 3, 9)
        window = min((3, 5, 7, 9), key=lambda value: abs(value - window))
        max_disparity = param_int(params, "disparity_range", 48, 16, 96)
        uniqueness = param_int(params, "uniqueness", 10, 5, 30)
        v_shift = param_int(params, "v_shift", 0, 0, 6)
        noise = param_float(params, "noise", 0.3, 0.0, 1.2)
        focal = param_float(params, "focal", 600.0, 200.0, 1500.0)
        baseline = param_float(params, "baseline", 0.12, 0.02, 0.6)
        probe_x = param_float(params, "probe_x", 0.35, 0.02, 0.98)
        probe_y = param_float(params, "probe_y", 0.5, 0.02, 0.98)
        median_raw = params.get("median", True)
        use_median = median_raw not in (False, 0, "0", "false", "False", "off")

        # 未校正演示：给右图加入垂直错位，同名点不再位于同一极线
        if v_shift > 0:
            right = np.roll(right, v_shift, axis=0)
        rectified = v_shift == 0

        height, width = left.shape
        half = window // 2
        ys, xs = np.mgrid[0:height, 0:width]
        search_max = max_disparity
        cost_volume = None

        if method == "sgbm":
            disparity, search_max = _sgbm_disparity(
                left, right, max_disparity, window, uniqueness)
            best_cost = np.where(disparity > 0, 1.0, np.inf)
            valid = (disparity > 0) & (disparity < search_max)
            valid &= (xs - disparity >= half) & (xs + half <= width - 1)
            valid &= (ys >= half) & (ys + half <= height - 1)
        else:
            left_f = left.astype(np.float32)
            right_f = right.astype(np.float32)
            disparity, best_cost, cost_volume = _disparity_map(
                left_f, right_f, max_disparity, window, cost_name,
            )
            right_disparity, right_best, _ = _disparity_map(
                right_f, left_f, max_disparity, window, cost_name,
                reverse=True, keep_costs=False,
            )
            valid = np.isfinite(best_cost)
            valid &= (xs - disparity >= half) & (xs + half <= width - 1)
            valid &= (ys >= half) & (ys + half <= height - 1)

            # 左右一致性：左图视差 d 的点应能在右图 x-d 处得到相近视差
            right_valid = np.isfinite(right_best)
            sample_x = np.clip(xs - disparity.astype(np.int32), 0, width - 1)
            counterpart = np.take_along_axis(
                np.where(right_valid, right_disparity, 0.0), sample_x, axis=1,
            )
            valid &= (counterpart > 0) & (np.abs(disparity - counterpart) <= 1.0)

        if use_median:
            filtered = cv2.medianBlur(np.clip(disparity, 0, search_max).astype(np.uint8), 5)
            disparity_out = np.where(valid, filtered.astype(np.float32), 0.0)
        else:
            disparity_out = np.where(valid, disparity, 0.0)

        depth = numpy_ops.depth_from_disparity(disparity_out, focal, baseline)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[~valid] = 0.0
        valid_count = int(valid.sum())

        disparity_vis = np.clip(disparity_out / max(search_max, 1) * 255, 0, 255).astype(np.uint8)
        disparity_color = cv2.applyColorMap(disparity_vis, cv2.COLORMAP_TURBO)
        disparity_color[~valid] = 0

        # 用有效像素的分位数做稳健归一化，避免个别错误视差把动态范围拉爆
        if valid_count > 0:
            near, far = np.percentile(depth[valid], [2.0, 98.0])
        else:
            near, far = 0.0, 1.0
        span = max(float(far - near), 1e-6)
        depth_norm = np.clip(1.0 - (depth - float(near)) / span, 0.0, 1.0)
        depth_vis = (depth_norm * 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)
        depth_color[~valid] = 0

        base = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
        tint = np.zeros_like(base)
        tint[valid] = (90, 200, 110)
        tint[~valid] = (60, 60, 210)
        consistency = cv2.addWeighted(base, 0.45, tint, 0.55, 0)

        # 探针位置：SGBM 没有显式代价体，改用有效视差分布直方图
        cy = int(np.clip(round(probe_y * (height - 1)), half, height - 1 - half))
        cx = int(np.clip(round(probe_x * (width - 1)), half, width - 1 - half))
        best_d = int(max(1, round(float(disparity[cy, cx]))))

        if cost_volume is not None:
            curve = cost_volume[:, cy, cx]
            curve_data = [
                [index + 1, round(float(value), 4)]
                for index, value in enumerate(curve) if np.isfinite(value)
            ]
            truth_d = int(gt[cy, cx]) if gt is not None else None
            mark_lines = []
            if truth_d is not None:
                mark_lines.append({
                    "xAxis": truth_d,
                    "label": {"formatter": f"真值 {truth_d}px"},
                    "lineStyle": {"type": "dashed", "color": "#ef4444"},
                })
            option = {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 62, "right": 24, "top": 48, "bottom": 42},
                "xAxis": {"type": "value", "name": "视差 d（像素）", "min": 0, "max": max_disparity},
                "yAxis": {"type": "value", "name": f"{cost_name} 块代价"},
                "series": [{
                    "name": cost_name,
                    "type": "line",
                    "smooth": True,
                    "showSymbol": False,
                    "data": curve_data,
                    "lineStyle": {"color": "#0d9488", "width": 2},
                    "markLine": {
                        "symbol": "none",
                        "silent": True,
                        "data": mark_lines,
                    },
                    "markPoint": {
                        "symbolSize": 46,
                        "data": [{"type": "min", "name": "WTA"}],
                        "label": {"formatter": "min"},
                    },
                }],
            }
            chart_title = f"探针块代价曲线（第 {cy} 行 / 第 {cx} 列）"
        else:
            bins = 20
            hist, edges = np.histogram(
                disparity_out[valid], bins=bins, range=(1, max(search_max, 2)))
            centers = (edges[:-1] + edges[1:]) / 2.0
            option = {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 62, "right": 24, "top": 48, "bottom": 42},
                "xAxis": {"type": "value", "name": "视差 d（像素）", "min": 0, "max": search_max},
                "yAxis": {"type": "value", "name": "有效像素数"},
                "series": [{
                    "name": "SGBM 视差分布",
                    "type": "bar",
                    "data": [[round(float(c), 1), int(n)] for c, n in zip(centers, hist)],
                    "itemStyle": {"color": "#0d9488"},
                }],
            }
            chart_title = "有效视差分布（SGBM）"

        left_patch = _zoom_patch(left, cx, cy, window, f"LEFT {window}x{window}")
        right_patch = _zoom_patch(
            right, int(np.clip(cx - best_d, 0, width - 1)), cy, window, f"RIGHT @x-{best_d}",
        )
        gap = np.full((left_patch.shape[0], 48, 3), 248, dtype=np.uint8)
        cv2.putText(gap, "=>", (5, left_patch.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (32, 38, 48), 1, cv2.LINE_AA)
        window_pair = np.hstack([left_patch, gap, right_patch])

        if gt is not None and valid_count > 0:
            mae_text = f"{float(np.abs(disparity_out[valid] - gt[valid]).mean()):.2f} px"
        elif real:
            mae_text = "—（真实输入无真值）"
        else:
            mae_text = "-"
        method_label = "SGBM" if method == "sgbm" else f"块匹配 {cost_name}"
        metrics = {
            "输入类型": "真实双目图像" if real else "合成双目场景",
            "匹配方法": method_label,
            "窗口大小": f"{window} × {window}",
            "代价函数": "SGBM 块代价" if method == "sgbm" else cost_name,
            "视差范围": f"1 ~ {search_max} px",
            "有效像素占比": f"{valid_count / float(valid.size) * 100:.1f}%",
            "视差平均绝对误差": mae_text,
            "校正状态": "已校正" if rectified else f"未校正（垂直错位 {v_shift} px）",
            "中值滤波": "开启" if use_median else "关闭",
            "基线 / 焦距": f"{baseline:.2f} m / {int(focal)} px",
            "探针位置": f"({cx}, {cy})",
        }
        if method == "sgbm":
            metrics["唯一性阈值"] = f"{uniqueness}%"

        if method == "sgbm":
            steps = [
                {"title": "① 极线校正检查", "description":
                 (f"右图被人为下移 {v_shift} px，同名点不再位于同一极线，一维搜索失效；"
                  "把垂直错位调回 0 可对比 SGBM 的恢复情况。" if not rectified else
                  "左右图已校正到同一极线，同名点只在水平方向存在位移，"
                  "SGBM 只需沿行方向搜索视差。"),
                 "formula": "y_L = y_R，x_L − x_R = d",
                 "image": to_data_url(montage([("LEFT", left), ("RIGHT", right)],
                                              cols=2, cell=(300, 220)))},
                {"title": "② 块代价与半全局聚合", "description":
                 f"SGBM 先计算 {window}×{window} 块代价，再沿多个方向做动态规划平滑；"
                 "P1 惩罚相邻视差变化 1，P2 惩罚更大跳变，弱纹理区域因此更连续。",
                 "formula": "E(D) = Σ C + Σ P1·[|Δd|=1] + Σ P2·[|Δd|>1]",
                 "image": to_data_url(window_pair)},
                {"title": "③ 唯一性检验", "description":
                 f"最优代价必须比次优代价低 {uniqueness}% 才保留，抑制重复纹理造成的歧义匹配；"
                 "SGBM 内部同时用 disp12MaxDiff 做左右一致性检查。",
                 "formula": "C_second − C_best > uniqueness/100 · C_best",
                 "image": to_data_url(disparity_color)},
                {"title": "④ 中值滤波与深度换算", "description":
                 ("对离群视差做 5×5 中值滤波后，按 Z = f·B/d 换算深度；"
                  "无效像素（越界、唯一性不足、左右不一致）置 0。") if use_median else
                 ("关闭中值滤波，仅保留唯一性检验与左右一致性；"
                  "无效像素置 0 后按 Z = f·B/d 换算深度。"),
                 "formula": "Z = f · B / d",
                 "image": to_data_url(depth_color)},
            ]
        else:
            steps = [
                {"title": "① 左右校正", "description":
                 (f"右图存在 {v_shift} px 垂直错位，未满足极线约束；先把它调回 0 再比较匹配质量。"
                  if not rectified else
                  "已按校正后的双目输入处理：同名点只在水平方向存在位移，垂直误差会直接影响匹配。"
                  if real else
                  "把左右相机图像校正到同一极线，同名点只在水平方向存在位移，"
                  "搜索从二维降为一维。"),
                 "formula": "x_L − x_R = d，y_L = y_R",
                 "image": to_data_url(montage([("LEFT", left), ("RIGHT", right)],
                                              cols=2, cell=(300, 220)))},
                {"title": "② 选择匹配窗口", "description":
                 f"以每个像素为中心取 {window}×{window} 的块作为描述子，"
                 "窗口越大越稳健，但边缘与细小结构会被过度平滑。",
                 "formula": "C(x, y, d) = cost(W_L(x, y), W_R(x − d, y))",
                 "image": to_data_url(_zoom_patch(left, cx, cy, window, f"window {window}x{window}"))},
                {"title": "③ 逐视差计算块代价", "description":
                 f"在 1 ~ {max_disparity} px 内逐个视差滑动窗口并计算 {cost_name}，"
                 "得到代价体；示意图中右侧窗口向左移动 d 个像素后与左侧窗口比较。",
                 "formula": {
                     "SAD": "C = Σ |I_L − I_R|",
                     "SSD": "C = Σ (I_L − I_R)²",
                     "NCC": "C = 1 − Σ(a−ā)(b−b̄) / √(Σ(a−ā)²Σ(b−b̄)²)",
                 }[cost_name],
                 "image": to_data_url(window_pair)},
                {"title": "④ WTA 取最小代价", "description":
                 ("对每个像素在代价体中取代价最小的视差作为估计值。"
                  if real else
                  "对每个像素在代价体中取代价最小的视差作为估计值；"
                  "代价曲线图中红色虚线为合成场景真值。"),
                 "formula": "d*(x, y) = argmin_d C(x, y, d)",
                 "image": to_data_url(disparity_color)},
                {"title": "⑤ 亚像素 / 后处理", "description":
                 ("对显著离群点做 5×5 中值滤波，并用左右一致性检查剔除遮挡与匹配歧义像素，"
                  "未通过像素置 0。") if use_median else
                 ("关闭中值滤波，仅保留左右一致性检查；未通过像素置 0。"),
                 "formula": "|d_L(x, y) − d_R(x − d_L, y)| ≤ 1",
                 "image": to_data_url(consistency)},
                {"title": "⑥ 深度换算", "description":
                 "视差与深度成反比：视差越大越近；无效像素（边缘、视差越界、"
                 "遮挡）深度置 0 并显示为黑色。",
                 "formula": "Z = f · B / d",
                 "image": to_data_url(depth_color)},
            ]

        images = [
            image_item("左图（参考）", cv2.cvtColor(left, cv2.COLOR_GRAY2BGR),
                       "程序化分层场景，纹理固定随机种子生成"),
            image_item("右图（目标）", cv2.cvtColor(right, cv2.COLOR_GRAY2BGR),
                       "由真值视差正向投影得到，仅存在水平位移"
                       if rectified else f"演示未校正：右图额外下移 {v_shift} px"),
            image_item("视差图（伪彩色）", disparity_color,
                       f"{method_label} + 后处理；无效像素置黑，范围 1 ~ {search_max} px"),
            image_item("深度图（伪彩色）", depth_color,
                       "按 Z = f·B/d 换算；无效像素深度置 0（黑色）"),
            image_item("有效像素标记", consistency,
                       "绿色为通过检查的有效像素，红色为无效像素"),
        ]

        return CaseOutput(
            images=images,
            charts=[chart_item(chart_title, option)],
            steps=steps,
            metrics=metrics,
            message=(
                "真实双目输入按已校正图像处理；未提供真值，仅报告有效视差占比与左右一致性，"
                "深度结果依赖你填写的焦距与基线，不应解释为精度指标。"
                if real else
                f"当前 {method_label} + {window}×{window} 窗口，"
                f"视差搜索 1 ~ {search_max} px；"
                + ("右图存在垂直错位，用于对照“未校正”对匹配的影响。"
                   if not rectified else
                   "彩色块状区域对应分层的已知真值视差，可用于检验匹配精度。")
            ),
        )
