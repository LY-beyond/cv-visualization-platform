"""第 2 章特征检测案例：Harris / FAST 角点检测的分步可视化。

均为经典算法，不做训练，改为「参数实验 + 中间结果回放」：
- 后端用 NumPy / OpenCV 计算梯度、结构张量、响应图与 NMS；
- 返回 CaseOutput：中间步骤图（含公式）、对比图、指标与 ECharts 曲线；
- 参数走 CaseMeta.params，前端 CaseWorkbench 会在参数变化后自动重算。
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from app.cases.base import BaseCase
from app.cases.imaging import (
    colorize,
    example_image,
    image_item,
    load_image,
    param_float,
    param_int,
    to_data_url,
)
from app.schemas.common import CaseOutput

# 半径为 3 的 16 点圆周（Bresenham），P0 起始于正右方，逆时针编号。
FAST_OFFSETS: List[Tuple[int, int]] = [
    (3, 0), (3, -1), (2, -2), (1, -3), (0, -3), (-1, -3), (-2, -2), (-3, -1),
    (-3, 0), (-3, 1), (-2, 2), (-1, 3), (0, 3), (1, 3), (2, 2), (3, 1),
]


# ---------------------------------------------------------------------------
# 共享计算
# ---------------------------------------------------------------------------
def _sobel_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ix = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    iy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return ix, iy


def _structure_tensor(ix: np.ndarray, iy: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ixx = ix * ix
    iyy = iy * iy
    ixy = ix * iy
    ksize = 0  # sigma 决定核大小
    sxx = cv2.GaussianBlur(ixx, (ksize, ksize), sigma)
    syy = cv2.GaussianBlur(iyy, (ksize, ksize), sigma)
    sxy = cv2.GaussianBlur(ixy, (ksize, ksize), sigma)
    return sxx, syy, sxy


def _harris_response(gray: np.ndarray, k: float, sigma: float) -> np.ndarray:
    ix, iy = _sobel_gradients(gray)
    sxx, syy, sxy = _structure_tensor(ix, iy, sigma)
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    return det - k * trace * trace


def _harris_run(gray: np.ndarray, k: float, sigma: float,
                threshold_frac: float, nms_radius: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (响应图 R, 阈值候选 mask, NMS 后保留 mask)。"""
    response = _harris_response(gray, k, sigma)
    positive = np.clip(response, 0, None)
    r_max = float(positive.max()) if positive.size else 0.0
    if r_max <= 0:
        empty = np.zeros_like(gray, dtype=bool)
        return response, empty, empty
    thresh = threshold_frac * r_max
    candidate = (response > thresh) & (response > 0)
    # 局部最大值：膨胀取邻域最大，相等处即保留点。必须用相同 dtype 比较，
    # 否则 float64 与 dilate 后的 float32 精度差异会导致恒不相等。
    kernel = np.ones((2 * nms_radius + 1, 2 * nms_radius + 1), np.uint8)
    response_32 = response.astype(np.float32)
    local_max = response_32 == cv2.dilate(response_32, kernel)
    kept = candidate & local_max
    return response, candidate, kept


def _draw_ring_profile(center: int, ring: np.ndarray, threshold: int,
                       run_start: int, run_len: int, brighter: bool) -> np.ndarray:
    """绘制单个候选点的 16 点圆周判定示意图。"""
    canvas = np.full((200, 360, 3), 250, dtype=np.uint8)
    cx, cy, r = 180, 100, 60
    cv2.circle(canvas, (cx, cy), r, (180, 180, 180), 1, cv2.LINE_AA)
    hi = center + threshold
    lo = center - threshold
    for index, (dx, dy) in enumerate(FAST_OFFSETS):
        px = int(cx + dx * (r / 3))
        py = int(cy + dy * (r / 3))
        value = int(ring[index])
        in_run = run_len > 0 and (run_start <= index < run_start + run_len or
                                   (run_start + run_len > 16 and index < (run_start + run_len) % 16))
        if value > hi:
            color = (40, 40, 220)  # 更亮：红
        elif value < lo:
            color = (220, 120, 40)  # 更暗：蓝
        else:
            color = (170, 170, 170)
        cv2.circle(canvas, (px, py), 9, color, -1 if in_run else 1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (px - 4, py - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (90, 90, 90), 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 7, (30, 30, 30), -1, cv2.LINE_AA)
    cv2.putText(canvas, f"C={center}", (cx - 20, cy + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (30, 30, 30), 1, cv2.LINE_AA)
    label = f"run: P{run_start}..P{(run_start + run_len - 1) % 16} ({'brighter' if brighter else 'darker'})"
    cv2.putText(canvas, label, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def _find_fast_run(mask: np.ndarray, n: int) -> Tuple[int, int]:
    """在 16 维环状布尔数组中找长度≥n 的连续段，返回 (起点, 长度)。"""
    doubled = np.concatenate([mask, mask])
    for start in range(16):
        if doubled[start:start + n].all():
            length = n
            while start + length < 2 * 16 and doubled[start + length]:
                length += 1
            return start, min(length, 16)
    return -1, 0


# ---------------------------------------------------------------------------
# 图表辅助
# ---------------------------------------------------------------------------
def _bar_chart(title: str, categories: List[str], values: List[float],
               color: str = "#2563eb", suffix: str = "") -> Dict[str, Any]:
    return {
        "title": title,
        "option": {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
            "xAxis": {"type": "category", "data": categories},
            "yAxis": {"type": "value"},
            "series": [{
                "type": "bar",
                "data": [round(v, 2) for v in values],
                "itemStyle": {"color": color},
                "label": {"show": True, "position": "top",
                          "formatter": "{c}" + suffix},
            }],
        },
    }


def _histogram_chart(title: str, values: np.ndarray, bins: int = 30) -> Dict[str, Any]:
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {"title": title, "option": {}}
    counts, edges = np.histogram(clean, bins=bins)
    labels = [f"{edges[i]:.2g}" for i in range(len(counts))]
    return {
        "title": title,
        "option": {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
            "xAxis": {"type": "category", "data": labels, "name": "R"},
            "yAxis": {"type": "value", "name": "像素数", "type_log": None},
            "series": [{"type": "bar", "data": counts.tolist(),
                        "itemStyle": {"color": "#7c3aed"}}],
        },
    }


# ---------------------------------------------------------------------------
# Harris
# ---------------------------------------------------------------------------
class HarrisCornerCase(BaseCase):
    """Harris 角点检测：梯度 → 结构张量 → 响应 R → 阈值 → NMS。"""

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        src = load_image(image, example_image())
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float64)
        k = param_float(params, "k", 0.04, 0.02, 0.08)
        sigma = param_float(params, "sigma", 1.5, 0.5, 3.0)
        threshold_frac = param_float(params, "threshold", 0.02, 0.001, 0.2)
        nms_radius = param_int(params, "nms_radius", 3, 1, 7)

        ix, iy = _sobel_gradients(gray)
        magnitude = cv2.magnitude(ix, iy)
        response, candidate, kept = _harris_run(gray, k, sigma, threshold_frac, nms_radius)

        # 响应图做百分位裁剪，避免极大值冲淡细节
        positive = response[response > 0]
        clip_value = float(np.percentile(positive, 99)) if positive.size else 1.0
        response_vis = np.clip(response, 0, max(clip_value, 1e-6))

        before = src.copy()
        after = src.copy()
        cand_pts = np.argwhere(candidate)[:, ::-1]  # (x,y)
        kept_pts = np.argwhere(kept)[:, ::-1]
        for x, y in cand_pts[:1200]:
            cv2.circle(before, (int(x), int(y)), 1, (0, 0, 255), -1, cv2.LINE_AA)
        for x, y in kept_pts[:400]:
            cv2.circle(after, (int(x), int(y)), nms_radius + 1, (40, 200, 80), 1, cv2.LINE_AA)
            cv2.drawMarker(after, (int(x), int(y)), (0, 220, 120), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)

        compare = src.copy()
        suppressed = candidate & ~kept
        sup_pts = np.argwhere(suppressed)[:, ::-1]
        for x, y in sup_pts[:800]:
            cv2.circle(compare, (int(x), int(y)), 1, (0, 0, 255), -1, cv2.LINE_AA)
        for x, y in kept_pts[:400]:
            cv2.circle(compare, (int(x), int(y)), nms_radius + 2, (40, 200, 80), 1, cv2.LINE_AA)

        sxx, syy, sxy = _structure_tensor(ix, iy, sigma)
        images = [
            image_item("输入图像", src, "丰富纹理与几何形状，适合观察角点与边缘响应差异。"),
            image_item("梯度幅值 |∇I|", colorize(magnitude.astype(np.float32), cv2.COLORMAP_JET),
                       "Sobel 计算水平与垂直梯度，颜色越亮梯度越强。"),
            image_item("Harris 响应 R", colorize(response_vis.astype(np.float32), cv2.COLORMAP_TURBO),
                       "R = det(M) − k·trace(M)²；角点区域响应高，边缘区域为负。"),
            image_item("阈值化候选（NMS 前）", before, "红点为 R 高于阈值的全部候选点，数量较多且密集。"),
            image_item("NMS 后角点（保留）", after, "绿圈为局部极大值保留的角点，红点在对比图中表示被抑制。"),
            image_item("NMS 前后对比", compare, "绿圈=保留，红点=被邻域更强响应抑制。"),
        ]
        steps = [
            {"title": "灰度化", "latex": "G = 0.299R + 0.587G + 0.114B",
             "description": "结构张量基于灰度梯度，单通道减少通道干扰。",
             "image": to_data_url(cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR))},
            {"title": "梯度计算 Ix / Iy", "latex": "I_x = G * S_x,\\quad I_y = G * S_y",
             "description": "Sobel 算子分别求水平与垂直梯度。",
             "image": to_data_url(colorize(magnitude.astype(np.float32), cv2.COLORMAP_JET))},
            {"title": "二阶矩原始项", "latex": "I_x^2,\\ I_y^2,\\ I_xI_y",
             "description": "逐像素计算梯度平方与交叉项，记录局部能量与方向相关性。",
             "image": to_data_url(colorize((ix * ix).astype(np.float32), cv2.COLORMAP_TURBO))},
            {"title": "结构张量 M", "latex": "M = \\begin{bmatrix}S_{xx}&S_{xy}\\\\S_{xy}&S_{yy}\\end{bmatrix}",
             "description": f"对二阶项做高斯窗口（σ={sigma:.1f}）加权求和，两个特征值都大即为角点。",
             "image": to_data_url(colorize(sxx.astype(np.float32), cv2.COLORMAP_VIRIDIS))},
            {"title": "Harris 响应 R", "latex": "R = \\det(M) - k\\cdot \\operatorname{trace}(M)^2",
             "description": f"k={k:.3f}；R 为正且大更像角点，负值对应边缘。",
             "image": to_data_url(colorize(response_vis.astype(np.float32), cv2.COLORMAP_TURBO))},
            {"title": "阈值与 NMS", "latex": "keep(p) = R(p) = \\max_{q\\in\\Omega_r(p)}R(q)",
             "description": f"阈值={threshold_frac:.3f}·max(R)，NMS 半径={nms_radius}；绿圈保留、红点抑制。",
             "image": to_data_url(compare)},
        ]
        charts = [
            _bar_chart("候选点 vs 最终角点（NMS）",
                       ["阈值候选", "NMS 保留", "被抑制"],
                       [int(candidate.sum()), int(kept.sum()), int((candidate & ~kept).sum())],
                       color="#2563eb"),
            _histogram_chart("Harris 响应分布（R>0）", positive, bins=30),
        ]
        metrics = {
            "阈值候选数": int(candidate.sum()),
            "NMS 后角点数": int(kept.sum()),
            "被抑制数": int((candidate & ~kept).sum()),
            "最大响应 R": round(float(response.max()), 3),
            "保留点平均 R": round(float(response[kept].mean()), 4) if kept.any() else 0,
            "k": round(k, 4),
            "窗口 σ": round(sigma, 2),
        }
        return CaseOutput(
            images=images,
            charts=charts,
            steps=steps,
            metrics=metrics,
            message=f"Harris 在阈值 {threshold_frac:.3f}·max(R)、NMS 半径 {nms_radius} 下得到 {int(kept.sum())} 个角点。",
        )


# ---------------------------------------------------------------------------
# FAST
# ---------------------------------------------------------------------------
class FastCornerCase(BaseCase):
    """FAST 角点：16 点圆周连续阈值判定 + NMS，并与 Harris 对比数量与耗时。"""

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        src = load_image(image, example_image())
        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.int32)
        threshold = param_int(params, "threshold", 20, 5, 50)
        radius = param_int(params, "radius", 3, 2, 4)
        contiguous = param_int(params, "contiguous", 9, 9, 12)
        nms_radius = param_int(params, "nms_radius", 4, 2, 9)
        max_corners = param_int(params, "max_corners", 400, 100, 800)

        h, w = gray.shape
        # 按 radius 取圆周偏移（半径 3 的 16 点等比例缩放）
        scale = radius / 3.0
        offsets = [(int(round(dx * scale)), int(round(dy * scale))) for dx, dy in FAST_OFFSETS]
        n = len(offsets)

        stacked = np.zeros((h, w, n), dtype=np.int32)
        for index, (dx, dy) in enumerate(offsets):
            stacked[..., index] = np.roll(np.roll(gray, -dy, axis=0), -dx, axis=1)
        center = gray[..., None]
        brighter = (stacked > center + threshold)
        darker = (stacked < center - threshold)

        # 环状连续判定：对每个起点检查长度 n_contiguous 的窗口是否全亮/全暗
        any_bright = np.zeros((h, w), dtype=bool)
        any_dark = np.zeros((h, w), dtype=bool)
        for start in range(n):
            idx = [(start + k) % n for k in range(contiguous)]
            window_b = np.ones((h, w), dtype=bool)
            window_d = np.ones((h, w), dtype=bool)
            for j in idx:
                window_b &= brighter[..., j]
                window_d &= darker[..., j]
            any_bright |= window_b
            any_dark |= window_d
        candidate = any_bright | any_dark
        # 边界清零（半径范围内偏移越界会卷绕）
        candidate[:radius, :] = False
        candidate[-radius:, :] = False
        candidate[:, :radius] = False
        candidate[:, -radius:] = False

        diff = np.abs(stacked.astype(np.float32) - center.astype(np.float32))
        score = diff.max(axis=-1)  # V 评分近似
        kernel = np.ones((2 * nms_radius + 1, 2 * nms_radius + 1), np.uint8)
        local_max = (score == cv2.dilate(score.astype(np.float32), kernel))
        kept = candidate & local_max

        # 按评分排序取前 max_corners
        kept_pts = np.argwhere(kept)[:, ::-1]
        kept_scores = score[kept]
        if len(kept_pts) > max_corners:
            order = np.argsort(-kept_scores)[:max_corners]
            kept_pts = kept_pts[order]

        # 选一个示例候选点展示 16 点圆周
        example_corner = None
        run_start, run_len, is_bright = -1, 0, True
        for x, y in kept_pts[:50]:
            ring = np.array([gray[y + dy, x + dx] for dx, dy in offsets], dtype=np.int32)
            c = int(gray[y, x])
            bm = ring > c + threshold
            dm = ring < c - threshold
            rs, rl = _find_fast_run(bm, contiguous)
            if rl == 0:
                rs, rl = _find_fast_run(dm, contiguous)
                is_bright = False
            else:
                is_bright = True
            if rl >= contiguous:
                example_corner = (int(x), int(y), ring, c, rs, rl, is_bright)
                break

        # 与 Harris 对比
        t0 = time.perf_counter()
        _, _, harris_kept = _harris_run(gray.astype(np.float64), 0.04, 1.5, 0.02, 3)
        harris_ms = (time.perf_counter() - t0) * 1000
        fast_ms = 0.0  # 上面已计算，重新计时一遍
        t0 = time.perf_counter()
        self._fast_detect(gray, offsets, threshold, contiguous, nms_radius)
        fast_ms = (time.perf_counter() - t0) * 1000

        before = src.copy()
        after = src.copy()
        cand_pts = np.argwhere(candidate)[:, ::-1]
        for x, y in cand_pts[:1500]:
            cv2.circle(before, (int(x), int(y)), 1, (0, 0, 255), -1, cv2.LINE_AA)
        for x, y in kept_pts:
            cv2.drawMarker(after, (int(x), int(y)), (0, 215, 255), cv2.MARKER_DIAMOND, 10, 1, cv2.LINE_AA)

        compare = src.copy()
        harris_pts = np.argwhere(harris_kept)[:, ::-1]
        for x, y in harris_pts[:300]:
            cv2.circle(compare, (int(x), int(y)), 3, (40, 200, 80), 1, cv2.LINE_AA)
        for x, y in kept_pts:
            cv2.drawMarker(compare, (int(x), int(y)), (0, 215, 255), cv2.MARKER_DIAMOND, 9, 1, cv2.LINE_AA)
        cv2.putText(compare, "green=Harris  yellow=FAST", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (20, 20, 20), 1, cv2.LINE_AA)

        ring_image = None
        ring_series: List[float] = []
        if example_corner:
            x, y, ring, c, rs, rl, bright = example_corner
            ring_image = _draw_ring_profile(c, ring, threshold, rs, rl, bright)
            ring_series = ring.astype(float).tolist()

        images = [
            image_item("输入图像", src),
            image_item("FAST 候选（NMS 前）", before, f"红色为通过连续 {contiguous} 点判定的全部候选。"),
            image_item("FAST 角点（NMS 后）", after, "黄色菱形为按评分 NMS 后保留的角点。"),
            image_item("Harris vs FAST 对比", compare, "同一图像上 Harris 绿圈与 FAST 黄菱形的分布与数量差异。"),
        ]
        if ring_image is not None:
            images.append(image_item("16 点圆周判定示意", ring_image,
                                     "红/蓝点分别表示亮于/暗于中心超过阈值；高亮段为满足连续条件的圆周点。"))

        steps = [
            {"title": "灰度化", "latex": "G = 0.299R + 0.587G + 0.114B",
             "description": "圆周比较全部基于单通道强度。",
             "image": to_data_url(cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR))},
            {"title": "16 点圆周采样", "latex": "P_i = G(x+dx_i, y+dy_i),\\ r=3",
             "description": f"以候选中心为圆心，取半径 {radius} 的 16 个离散圆周点。",
             "image": to_data_url(ring_image) if ring_image is not None else to_data_url(src)},
            {"title": "连续阈值判定", "latex": "\\exists\\ N\\ \\text{contiguous}:\\ |P_i-C|>t",
             "description": f"存在连续 {contiguous} 个点同时亮于或暗于中心超过阈值 {threshold} 即为候选。",
             "image": to_data_url(before)},
            {"title": "非极大值抑制 NMS", "latex": "keep(p) = score(p) = \\max_{q\\in\\Omega_r(p)}score(q)",
             "description": f"按 FAST 评分在半径 {nms_radius} 邻域内只保留最大点。",
             "image": to_data_url(after)},
            {"title": "最终角点与 Harris 对比", "latex": "Corners = NMS(FAST(G, t, N))",
             "description": f"FAST 不计算结构张量与亚像素；耗时显著低于 Harris。",
             "image": to_data_url(compare)},
        ]
        charts: List[Dict[str, Any]] = [
            _bar_chart("角点数量对比", ["Harris", "FAST"],
                       [int(harris_kept.sum()), len(kept_pts)], color="#0ea5e9"),
            _bar_chart("耗时对比（ms）", ["Harris", "FAST"],
                       [round(harris_ms, 2), round(fast_ms, 2)], color="#f59e0b", suffix="ms"),
        ]
        if ring_series:
            center_val = float(example_corner[3]) if example_corner else 0.0
            charts.append({
                "title": "示例角点 16 点圆周响应",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category", "data": [f"P{i}" for i in range(16)], "name": "圆周点"},
                    "yAxis": {"type": "value", "name": "灰度值"},
                    "series": [
                        {"type": "line", "data": [round(v, 1) for v in ring_series],
                         "name": "P_i", "itemStyle": {"color": "#2563eb"},
                         "lineStyle": {"width": 2}, "markLine": {
                            "silent": True, "symbol": "none",
                            "data": [{"yAxis": center_val + threshold, "lineStyle": {"color": "#ef4444"}},
                                     {"yAxis": center_val - threshold, "lineStyle": {"color": "#3b82f6"}},
                                     {"yAxis": center_val, "lineStyle": {"color": "#888", "type": "dashed"}}]}},
                    ],
                    "legend": {"show": False},
                },
            })
        metrics = {
            "FAST 候选数": int(candidate.sum()),
            "FAST 最终角点数": len(kept_pts),
            "Harris 角点数": int(harris_kept.sum()),
            "FAST 耗时": f"{fast_ms:.2f} ms",
            "Harris 耗时": f"{harris_ms:.2f} ms",
            "阈值": threshold,
            "连续点数": contiguous,
            "圆周半径": radius,
            "NMS 半径": nms_radius,
        }
        return CaseOutput(
            images=images,
            charts=charts,
            steps=steps,
            metrics=metrics,
            message=f"FAST 检测到 {len(kept_pts)} 个角点（候选 {int(candidate.sum())}），"
                    f"与 Harris（{int(harris_kept.sum())} 个）相比数量与耗时见图表。",
        )

    def _fast_detect(self, gray: np.ndarray, offsets: List[Tuple[int, int]],
                     threshold: int, contiguous: int, nms_radius: int) -> np.ndarray:
        """仅供计时复用的快速检测，返回 NMS 后保留 mask。"""
        h, w = gray.shape
        n = len(offsets)
        stacked = np.zeros((h, w, n), dtype=np.int32)
        for index, (dx, dy) in enumerate(offsets):
            stacked[..., index] = np.roll(np.roll(gray, -dy, axis=0), -dx, axis=1)
        center = gray[..., None]
        brighter = (stacked > center + threshold)
        darker = (stacked < center - threshold)
        any_b = np.zeros((h, w), dtype=bool)
        any_d = np.zeros((h, w), dtype=bool)
        for start in range(n):
            idx = [(start + k) % n for k in range(contiguous)]
            wb = np.ones((h, w), dtype=bool)
            wd = np.ones((h, w), dtype=bool)
            for j in idx:
                wb &= brighter[..., j]
                wd &= darker[..., j]
            any_b |= wb
            any_d |= wd
        candidate = any_b | any_d
        diff = np.abs(stacked.astype(np.float32) - center.astype(np.float32)).max(axis=-1)
        kernel = np.ones((2 * nms_radius + 1, 2 * nms_radius + 1), np.uint8)
        return candidate & (diff == cv2.dilate(diff.astype(np.float32), kernel))
