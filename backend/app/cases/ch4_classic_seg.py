"""第 4 章传统分割案例：图模型交互分割（GraphCut）与区域分割属性分析（Watershed）。"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from app.cases.base import BaseCase
from app.cases.imaging import (
    chart_item,
    colorize,
    image_item,
    load_image,
    param_float,
    param_int,
    param_str,
    to_data_url,
)
from app.schemas.common import CaseOutput

_PALETTE = [
    (60, 130, 240), (80, 200, 120), (230, 200, 60),
    (200, 90, 200), (60, 190, 220), (240, 120, 80),
    (120, 160, 240), (160, 220, 90), (240, 170, 90),
]


def _downscale(image: np.ndarray, max_width: int = 360) -> Tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    if width <= max_width:
        return image.copy(), 1.0
    scale = max_width / width
    return cv2.resize(image, (max_width, max(1, int(height * scale))),
                      interpolation=cv2.INTER_AREA), scale


def _graph_image() -> np.ndarray:
    """确定性合成图：渐变背景 + 居中的高亮目标，适合矩形种子 GrabCut。"""
    height, width = 300, 380
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[..., 0] = 68 + 38 * x
    base[..., 1] = 88 + 30 * y
    base[..., 2] = 112 + 24 * (1.0 - x)
    image = np.clip(base, 0, 255).astype(np.uint8)
    for offset in range(-height, width, 36):
        cv2.line(image, (offset, 0), (offset + height, height), (58, 76, 98), 3)

    cv2.ellipse(image, (width // 2, height // 2), (98, 84), 12, 0, 360, (58, 148, 232), -1)
    cv2.circle(image, (width // 2 - 38, height // 2 - 26), 32, (72, 186, 244), -1)
    cv2.ellipse(image, (width // 2, height // 2), (72, 58), 12, 0, 360, (248, 240, 210), 2, cv2.LINE_AA)

    noise = rng.normal(0.0, 4.0, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _bimodal_image() -> np.ndarray:
    """确定性双峰图：暗背景上放置亮目标与中等灰度孔洞，便于观察图割分簇。"""
    height, width = 260, 360
    rng = np.random.default_rng(13)
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    base = np.full((height, width, 3), 52.0, dtype=np.float32)
    base[..., 0] += 14 * x
    base[..., 1] += 9 * y
    base[..., 2] += 11 * (1.0 - x)
    image = np.clip(base, 0, 255).astype(np.uint8)

    cv2.rectangle(image, (42, 46), (152, 172), (222, 214, 202), -1)
    cv2.circle(image, (252, 112), 62, (208, 226, 236), -1)
    cv2.circle(image, (252, 112), 24, (152, 126, 104), -1)
    triangle = np.array([[206, 236], [312, 236], [258, 158]], dtype=np.int32)
    cv2.fillPoly(image, [triangle], (218, 198, 186))

    noise = rng.normal(0.0, 5.0, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _kmeans_split(image: np.ndarray, k: int, max_iter: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """颜色空间 k-means，作为图割最小割的聚类近似；返回标签图、簇中心、背景簇。"""
    cv2.setRNGSeed(7)
    pixels = image.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max(1, int(max_iter)), 0.5)
    _, labels, centers = cv2.kmeans(pixels, max(2, k), None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(image.shape[:2])
    counts = np.bincount(labels.ravel(), minlength=centers.shape[0])
    return labels, centers, int(np.argmax(counts))


def _cut_energy(image: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> Tuple[float, float, float]:
    """近似图割能量：数据项（簇内残差）+ 平滑项（割边界梯度）。"""
    reconstructed = centers[labels].reshape(image.shape)
    residual = image.astype(np.float32) - reconstructed.astype(np.float32)
    data = float(np.mean(residual ** 2)) / (255.0 ** 2)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    changed = np.zeros(labels.shape, dtype=bool)
    changed[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    changed[:-1, :] |= labels[:-1, :] != labels[1:, :]
    smooth = float(magnitude[changed].mean()) / 255.0 if np.any(changed) else 0.0
    return data, smooth, data + 0.5 * smooth


class GraphCutSegCase(BaseCase):
    """图模型与交互分割：GrabCut 真实迭代 / GraphCut、Ncut 聚类近似。"""

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        method = param_str(params, "method", "graphcut").lower()
        if method not in ("graphcut", "ncut", "grabcut"):
            method = "graphcut"
        fg_scale = param_float(params, "fg_scale", 0.7, 0.4, 0.95)
        iterations = param_int(params, "iterations", 5, 1, 10)

        if method != "grabcut":
            return self._color_cut(method, iterations, _bimodal_image())

        src = load_image(image, _graph_image())
        small, _ = _downscale(src, 360)
        height, width = small.shape[:2]
        box_w = max(8, int(width * fg_scale))
        box_h = max(8, int(height * fg_scale))
        x0 = (width - box_w) // 2
        y0 = (height - box_h) // 2
        x1, y1 = x0 + box_w, y0 + box_h

        seed_vis = (small.astype(np.float32) * 0.35).astype(np.uint8)
        inside = np.zeros((height, width), dtype=bool)
        inside[y0:y1, x0:x1] = True
        seed_vis[inside] = np.clip(
            0.35 * small[inside].astype(np.float32) + 0.65 * np.array([0, 165, 255], dtype=np.float32),
            0, 255).astype(np.uint8)
        seed_vis[~inside] = np.clip(
            0.35 * small[~inside].astype(np.float32) + 0.65 * np.array([140, 70, 40], dtype=np.float32),
            0, 255).astype(np.uint8)
        cv2.rectangle(seed_vis, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), 1, cv2.LINE_AA)

        mask = np.zeros((height, width), dtype=np.uint8)
        bgd_model = np.zeros((1, 65), dtype=np.float64)
        fgd_model = np.zeros((1, 65), dtype=np.float64)
        ratios: List[float] = []
        try:
            cv2.grabCut(small, mask, (x0, y0, box_w, box_h), bgd_model, fgd_model, 1,
                        cv2.GC_INIT_WITH_RECT)
            for _ in range(iterations):
                cv2.grabCut(small, mask, None, bgd_model, fgd_model, 1, cv2.GC_INIT_WITH_MASK)
                ratios.append(float(np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).mean()))
            foreground = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        except Exception as exc:  # OpenCV 版本不支持 GrabCut 时明确降级
            return self._color_cut(
                "graphcut", iterations, small,
                f"当前 OpenCV 的 GrabCut 不可用（{type(exc).__name__}: {exc}），已降级为颜色聚类近似分割。")

        fg_ratio = float(foreground.mean())
        bg_ratio = 1.0 - fg_ratio
        mask_vis = foreground.astype(np.uint8) * 255
        cutout = small.copy()
        cutout[~foreground] = (0, 0, 0)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        boundary = np.zeros((height, width), dtype=bool)
        boundary[:, :-1] |= foreground[:, :-1] != foreground[:, 1:]
        boundary[:-1, :] |= foreground[:-1, :] != foreground[1:, :]
        boundary_energy = float(magnitude[boundary].mean()) if np.any(boundary) else 0.0

        charts: List[Dict[str, Any]] = []
        if ratios:
            option = {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 48, "right": 20, "top": 28, "bottom": 30},
                "xAxis": {"type": "category", "name": "迭代",
                          "data": [str(index + 1) for index in range(len(ratios))]},
                "yAxis": {"type": "value", "name": "前景占比"},
                "series": [{
                    "type": "line", "smooth": True, "showSymbol": False,
                    "data": [round(value, 4) for value in ratios],
                    "lineStyle": {"color": "#2563eb", "width": 2},
                    "areaStyle": {"opacity": 0.12},
                }],
            }
            charts.append(chart_item("每轮迭代前景占比", option))

        metrics = {
            "实现方式": "OpenCV GrabCut（GMM + 迭代最小割）",
            "迭代次数": iterations,
            "前景框": f"({x0}, {y0}) {box_w} × {box_h}",
            "前景像素占比": f"{fg_ratio * 100:.1f}%",
            "背景像素占比": f"{bg_ratio * 100:.1f}%",
            "边界能量（梯度均值）": round(boundary_energy, 1),
        }
        steps = [
            {"title": "① 构图", "description": "把像素视为图节点，四邻域像素之间建立边，构成带权无向图。",
             "formula": "G = (V, E), V = {p}, E = {(p, q) | p ~ q}",
             "image": to_data_url(small)},
            {"title": "② 定义数据项与平滑项", "description": "矩形框外标记为确定背景，框内为可能前景，GMM 拟合颜色分布形成数据项。",
             "formula": "E = Σ D_p(l_p) + λ Σ [l_p ≠ l_q] · exp(−β‖I_p − I_q‖²)"},
            {"title": "③ 迭代最小割", "description": f"调用 cv2.grabCut 执行 {iterations} 轮真实 GMM 迭代与最小割求解。",
             "formula": "l* = argmin_l E(l)",
             "image": to_data_url(seed_vis)},
            {"title": "④ 更新 GMM 与种子", "description": "用当前分割结果重新估计前景/背景 GMM，并更新可能前景、确定背景标签。",
             "formula": "θ_fg, θ_bg ← fit(GMM, {I_p | l_p = fg/bg})"},
            {"title": "⑤ 输出 Mask 与抠图", "description": "把确定前景与可能前景合并为二值 Mask，应用后得到前景抠图。",
             "formula": "M(p) = 1 if l_p ∈ {FGD, PR_FGD} else 0",
             "image": to_data_url(mask_vis)},
        ]
        images = [
            image_item("原始图像", small),
            image_item("种子标记图", seed_vis, "橙色=可能前景（框内），蓝色=确定背景（框外）"),
            image_item("分割 Mask", mask_vis, "白色为 GrabCut 判定的前景"),
            image_item("前景抠图", cutout, "背景置黑后的前景像素"),
        ]
        return CaseOutput(images=images, charts=charts, steps=steps, metrics=metrics,
                          message="GrabCut 使用矩形种子与 GMM 迭代最小割；缩小前景框可减少背景像素被误纳入。")

    def _color_cut(self, method: str, iterations: int, src: np.ndarray,
                   note: str = "") -> CaseOutput:
        small, _ = _downscale(src, 360)
        k = 2 if method == "graphcut" else 4
        labels, centers, background = _kmeans_split(small, k, iterations)
        foreground = labels != background
        data_energy, smooth_energy, total_energy = _cut_energy(small, labels, centers)

        label_vis = np.zeros_like(small)
        for index in range(centers.shape[0]):
            color = (58, 58, 70) if index == background else _PALETTE[index % len(_PALETTE)]
            label_vis[labels == index] = color
        mask_vis = foreground.astype(np.uint8) * 255
        cutout = small.copy()
        cutout[~foreground] = (0, 0, 0)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        histogram = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel()
        option = {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 48, "right": 20, "top": 28, "bottom": 30},
            "xAxis": {"type": "category", "name": "灰度级",
                      "data": [str(index * 8) for index in range(32)]},
            "yAxis": {"type": "value", "name": "像素数"},
            "series": [{
                "type": "bar", "data": [int(value) for value in histogram],
                "itemStyle": {"color": "#0d9488"},
            }],
        }

        algorithm = ("GraphCut（K=2，颜色聚类近似最小割）" if method == "graphcut"
                     else "Normalized Cut（K=4，多区域聚类近似）")
        metrics = {
            "实现方式": algorithm,
            "迭代上限": iterations,
            "簇数 K": k,
            "前景像素占比": f"{float(foreground.mean()) * 100:.1f}%",
            "背景像素占比": f"{(1.0 - float(foreground.mean())) * 100:.1f}%",
            "数据项能量": round(data_energy, 4),
            "平滑项能量": round(smooth_energy, 4),
            "总能量（近似）": round(total_energy, 4),
        }
        steps = [
            {"title": "① 构图", "description": "以像素为节点、邻接关系为边，构造带权无向图。",
             "formula": "G = (V, E), w(p, q) = exp(−β‖I_p − I_q‖²)",
             "image": to_data_url(small)},
            {"title": "② 定义数据项与平滑项", "description": "数据项倾向颜色相近的像素同标签，平滑项惩罚相邻异标签。",
             "formula": "E(l) = Σ D_p(l_p) + λ Σ [l_p ≠ l_q] · w(p, q)"},
            {"title": "③ 迭代最小割", "description": f"用颜色特征 k-means（K={k}）近似求解最小割，把像素划入不同簇。",
             "formula": "l* = argmin_l Σ_k Σ_{p∈C_k} ‖I_p − μ_k‖²",
             "image": to_data_url(label_vis)},
            {"title": "④ 更新簇中心/种子", "description": "按当前标签重新计算各簇中心，直到标签稳定或达到迭代上限。",
             "formula": "μ_k = mean(C_k)"},
            {"title": "⑤ 输出 Mask 与抠图", "description": "像素最多的簇视为背景，其余簇合并为前景 Mask。",
             "formula": "M(p) = 1 if l_p ≠ argmax_k |C_k| else 0",
             "image": to_data_url(mask_vis)},
        ]
        images = [
            image_item("原始图像", small),
            image_item("种子标记图（簇标签）", label_vis, "深灰为背景簇，其余颜色为前景簇"),
            image_item("分割 Mask", mask_vis),
            image_item("前景抠图", cutout, "背景置黑后的前景像素"),
        ]
        message = ("GraphCut 二类分割演示：当前以颜色聚类近似最小割获得前景/背景两簇；"
                   "切换 GrabCut 可观察 GMM 迭代最小割。" if method == "graphcut" else
                   "Normalized Cut 多类演示：先按颜色切成多个区域，再合并为前景；"
                   "切换 GrabCut 可观察交互种子分割。")
        return CaseOutput(images=images, charts=[chart_item("灰度直方图（双峰分布）", option)],
                          steps=steps, metrics=metrics, message=(note + message).strip())


def _watershed_image() -> np.ndarray:
    """确定性合成图：浅色背景上多个可分离圆形/多边形目标，含轻微重叠与噪声。"""
    height, width = 300, 420
    rng = np.random.default_rng(21)
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[..., 0] = 230 + 12 * x
    base[..., 1] = 234 + 8 * y
    base[..., 2] = 226 + 10 * x
    image = np.clip(base, 0, 255).astype(np.uint8)

    circles = [
        (70, 82, 34, (74, 110, 188)), (132, 86, 30, (86, 168, 92)),
        (222, 72, 40, (188, 136, 62)), (322, 96, 33, (92, 82, 178)),
        (84, 202, 42, (70, 150, 176)), (168, 196, 36, (176, 96, 84)),
        (302, 206, 46, (96, 172, 116)), (356, 182, 26, (168, 108, 190)),
    ]
    for cx, cy, radius, color in circles:
        cv2.circle(image, (cx, cy), radius, color, -1)
    cv2.fillPoly(image, [np.array([[214, 262], [336, 262], [276, 176]], dtype=np.int32)],
                 (200, 118, 90))
    pentagon = cv2.ellipse2Poly((102, 260), (46, 38), 18, 0, 360, 5)
    cv2.fillPoly(image, [pentagon], (110, 128, 196))

    noise = rng.normal(0.0, 5.0, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _marker_vis(markers: np.ndarray) -> np.ndarray:
    """把分水岭标记可视化为彩色区域图。"""
    height, width = markers.shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[markers == 1] = (52, 52, 64)
    canvas[markers == -1] = (255, 255, 255)
    labels = [int(value) for value in np.unique(markers) if value > 1]
    for index, label in enumerate(labels):
        canvas[markers == label] = _PALETTE[index % len(_PALETTE)]
    return canvas


class WatershedSegCase(BaseCase):
    """区域分割与属性分析：距离变换 + 标记 + 分水岭 + 区域几何统计。"""

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        src = load_image(image, _watershed_image())
        src = _downscale(src, 420)[0]
        threshold = param_float(params, "distance_threshold", 0.5, 0.2, 0.9)
        min_area = param_int(params, "min_area", 50, 10, 500)
        opening = param_int(params, "opening", 3, 0, 9)
        if opening > 0 and opening % 2 == 0:
            opening = min(9, opening + 1)

        gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        otsu, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((opening, opening), np.uint8) if opening > 0 else None
        if kernel is not None and binary.size:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        peak = float(distance.max()) if distance.size else 0.0
        normalized = distance / peak if peak > 0 else np.zeros_like(distance)
        sure_fg = (normalized > threshold).astype(np.uint8) * 255

        fallback_note = ""
        if not np.any(sure_fg):
            sure_fg = binary.copy()
            fallback_note = "距离阈值过高未找到前景标记，已回退为二值前景作为标记。"

        sure_bg = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=2)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers.astype(np.int32) + 1
        unknown = cv2.subtract(sure_bg, sure_fg)
        markers[unknown == 255] = 0
        markers[sure_bg == 0] = 1
        cv2.watershed(src.copy(), markers)

        region_labels = [int(value) for value in np.unique(markers) if value > 1]
        regions: List[Dict[str, Any]] = []
        for label in region_labels:
            region_mask = (markers == label).astype(np.uint8)
            area = int(np.count_nonzero(region_mask))
            if area < min_area:
                continue
            contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
            moments = cv2.moments(region_mask, True)
            if moments["m00"] > 0:
                centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
            else:
                centroid = (0.0, 0.0)
            circularity = 4.0 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
            regions.append({
                "label": label,
                "area": area,
                "perimeter": perimeter,
                "centroid": centroid,
                "circularity": float(circularity),
                "contours": contours,
            })
        regions.sort(key=lambda item: item["area"], reverse=True)

        overlay = src.copy()
        annotated = src.copy()
        for index, region in enumerate(regions):
            cv2.drawContours(overlay, region["contours"], -1, (0, 0, 255), 2, cv2.LINE_AA)
            color = _PALETTE[index % len(_PALETTE)]
            cv2.drawContours(annotated, region["contours"], -1, color, 2, cv2.LINE_AA)
            center = (int(region["centroid"][0]), int(region["centroid"][1]))
            cv2.circle(annotated, center, 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(annotated, str(index + 1), (center[0] + 5, center[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (32, 32, 32), 3, cv2.LINE_AA)
            cv2.putText(annotated, str(index + 1), (center[0] + 5, center[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 250, 250), 1, cv2.LINE_AA)

        distance_heat = colorize((normalized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        marker_image = _marker_vis(markers)

        areas = [region["area"] for region in regions]
        average_area = float(np.mean(areas)) if areas else 0.0
        max_area = int(max(areas)) if areas else 0
        min_area_value = int(min(areas)) if areas else 0
        average_circularity = (float(np.mean([region["circularity"] for region in regions]))
                               if regions else 0.0)

        option = {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 56, "right": 20, "top": 28, "bottom": 34},
            "xAxis": {"type": "category", "name": "区域编号",
                      "data": [f"R{index + 1}" for index in range(len(regions))]},
            "yAxis": {"type": "value", "name": "面积（px²）"},
            "series": [{
                "type": "bar", "data": areas,
                "itemStyle": {"color": "#0d9488", "borderRadius": [3, 3, 0, 0]},
            }],
        }

        metrics = {
            "区域数": len(regions),
            "平均面积": round(average_area, 1),
            "最大面积": max_area,
            "最小面积": min_area_value,
            "平均圆度": round(average_circularity, 3),
            "Otsu 阈值": int(otsu),
            "距离阈值": threshold,
            "最小面积过滤": min_area,
            "开运算核": f"{opening} × {opening}" if opening > 0 else "关闭",
        }
        steps = [
            {"title": "① 灰度与去噪", "description": f"灰度化后高斯去噪，Otsu 自动二值化并用 {opening}×{opening} 开运算去除噪点。",
             "formula": "B = Otsu(GaussianBlur(I_gray)); B ← open(B, K)",
             "image": to_data_url(binary)},
            {"title": "② 距离变换", "description": "计算每个前景像素到最近背景像素的距离，目标中心形成局部峰值。",
             "formula": "D(p) = min_q ‖p − q‖, q ∈ 背景",
             "image": to_data_url(distance_heat)},
            {"title": "③ 前景标记", "description": f"按阈值 τ={threshold:.2f} 截取距离峰值作为确定前景标记，并构造背景标记。",
             "formula": "M_fg = {p | D(p) > τ · max D}",
             "image": to_data_url(marker_image)},
            {"title": "④ 分水岭膨胀边界", "description": "以标记为种子在梯度图上注水，相邻区域相遇处形成分水岭边界。",
             "formula": "∂Ω = {p | ∇I(p) 最大且位于两标记之间}",
             "image": to_data_url(overlay)},
            {"title": "⑤ 区域属性统计", "description": f"按最小面积 {min_area} px² 过滤小区域，统计面积、周长、质心与圆度。",
             "formula": "C = 4πA / P²，质心 = (m10/m00, m01/m00)",
             "image": to_data_url(annotated)},
        ]
        images = [
            image_item("原始图像", src),
            image_item("距离变换热力图", distance_heat, "暖色表示离背景更远的区域中心"),
            image_item("分水岭边界叠加", overlay, "红色为分水岭边界"),
            image_item("区域编号标注", annotated, "编号按面积从大到小排序"),
        ]
        message = ("调节距离阈值可控制前景标记数量：阈值越高越容易把相邻目标分开；"
                   "min_area 用于过滤面积过小的碎片区域。")
        if fallback_note:
            message = fallback_note + message
        return CaseOutput(images=images, charts=[chart_item("区域面积分布", option)],
                          steps=steps, metrics=metrics, message=message)
