"""第 8 章多目视觉案例：Lucas-Kanade 光流 与 相机标定。

经典算法，不做训练，改为「参数实验 + 迭代收敛可视化」：
- LK 光流：金字塔粗到细追踪，每轮迭代记录运动增量残差 → 误差曲线；
  向量场按运动方向 HSV 着色；并对比不同金字塔层数的末端误差。
- 相机标定：对已知畸变的合成棋盘格检测角点、求解内参与畸变；
  重投影误差热力图 / 直方图；以递增迭代预算复现 LM 收敛曲线。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.cases.base import BaseCase
from app.cases.imaging import (
    colorize,
    image_item,
    param_float,
    param_int,
    param_str,
    scene,
    to_data_url,
)
from app.schemas.common import CaseOutput


# ---------------------------------------------------------------------------
# Lucas-Kanade 光流
# ---------------------------------------------------------------------------
_GT_DISPLACEMENT = (12.0, 7.0)  # 合成帧间运动（像素），用于末端误差评估


def _flow_frames() -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    base = scene(seed=7, size=(300, 420))
    dx, dy = _GT_DISPLACEMENT
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    frame2 = cv2.warpAffine(base, matrix, (base.shape[1], base.shape[0]),
                            borderMode=cv2.BORDER_REPLICATE)
    # 加入少量亮度抖动，避免完全线性亮度下的歧义
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 4.0, frame2.shape).astype(np.float32)
    frame2 = np.clip(frame2.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return base, frame2, (dx, dy)


def _build_pyramid(gray: np.ndarray, levels: int) -> List[np.ndarray]:
    pyramid = [gray]
    for _ in range(levels - 1):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


def _lk_track_one(ix: np.ndarray, iy: np.ndarray, gray0: np.ndarray, gray1: np.ndarray,
                  x: float, y: float, win: int, max_iter: int, eps: float
                  ) -> Tuple[float, float, List[float]]:
    """对单点执行迭代 LK（牛顿法），返回 (u, v, 每轮增量残差)。"""
    size = (win, win)
    template = cv2.getRectSubPix(gray0, size, (x, y)).astype(np.float64)
    gx = cv2.getRectSubPix(ix, size, (x, y)).astype(np.float64)
    gy = cv2.getRectSubPix(iy, size, (x, y)).astype(np.float64)
    axx = float(np.sum(gx * gx))
    axy = float(np.sum(gx * gy))
    ayy = float(np.sum(gy * gy))
    det = axx * ayy - axy * axy
    u, v = 0.0, 0.0
    residuals: List[float] = []
    if abs(det) < 1e-9:
        return u, v, [0.0]
    for _ in range(max_iter):
        patch = cv2.getRectSubPix(gray1, size, (x + u, y + v)).astype(np.float64)
        it = patch - template
        bx = -float(np.sum(gx * it))
        by = -float(np.sum(gy * it))
        du = (bx * ayy - by * axy) / det
        dv = (axx * by - axy * bx) / det
        residuals.append(float(math.hypot(du, dv)))
        u += du
        v += dv
        if math.hypot(du, dv) < eps:
            break
    return u, v, residuals


def _track_point(pyr0: List[np.ndarray], pyr1: List[np.ndarray],
                 x: float, y: float, use_levels: int, win: int, max_iter: int, eps: float
                 ) -> Tuple[float, float, List[float], List[int]]:
    """金字塔粗到细追踪，返回最细层位移、各层残差序列、层边界下标。"""
    u, v = 0.0, 0.0
    all_res: List[float] = []
    breaks: List[int] = []
    for level in range(use_levels - 1, -1, -1):
        scale = 2 ** level
        ix = cv2.Sobel(pyr0[level], cv2.CV_32F, 1, 0)
        iy = cv2.Sobel(pyr0[level], cv2.CV_32F, 0, 1)
        du, dv, res = _lk_track_one(ix, iy, pyr0[level], pyr1[level],
                                    x / scale + u, y / scale + v, win, max_iter, eps)
        u += du
        v += dv
        all_res.extend(res)
        breaks.append(len(all_res))
        if level > 0:
            u *= 2.0
            v *= 2.0
    return u, v, all_res, breaks


def _arrow_color(angle: float) -> Tuple[int, int, int]:
    """按运动方向 HSV 着色，返回 BGR。"""
    hue = int(((angle + math.pi) / (2 * math.pi)) * 180) % 180
    hsv = np.uint8([[[hue, 230, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


class LucasKanadeFlowCase(BaseCase):
    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        levels = param_int(params, "pyramid_levels", 2, 1, 3)
        win = int(param_str(params, "win_size", "21"))
        if win not in (15, 21, 31):
            win = 21
        max_iter = param_int(params, "max_iter", 20, 8, 40)
        max_corners = param_int(params, "max_corners", 90, 30, 200)

        frame1, frame2, gt = _flow_frames()
        gray0 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray1 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY).astype(np.float32)
        pyr0 = _build_pyramid(gray0, 3)
        pyr1 = _build_pyramid(gray1, 3)

        corners = cv2.goodFeaturesToTrack(gray0, maxCorners=max_corners,
                                          qualityLevel=0.01, minDistance=10)
        if corners is None:
            corners = np.array([[[gray0.shape[1] / 2, gray0.shape[0] / 2]]], dtype=np.float32)
        points = corners.reshape(-1, 2)
        # 剔除过于靠近边界的点：窗口越界会用边缘外推，破坏亮度恒常假设。
        h_img, w_img = gray0.shape
        margin = win + 4
        in_bounds = ((points[:, 0] > margin) & (points[:, 0] < w_img - margin) &
                     (points[:, 1] > margin) & (points[:, 1] < h_img - margin))
        points = points[in_bounds]
        if len(points) == 0:
            points = np.array([[w_img / 2.0, h_img / 2.0]], dtype=np.float32)

        # 对 1..3 层都计算，用于末端误差对比图；展示选择当前层数
        results: Dict[int, List[Tuple[float, float, List[float]]]] = {}
        for lv in (1, 2, 3):
            rows = []
            for (px, py) in points:
                u, v, res, _ = _track_point(pyr0, pyr1, float(px), float(py),
                                            lv, win, max_iter, eps=0.02)
                rows.append((u, v, res))
            results[lv] = rows

        rows = results[levels]
        flow_field = frame2.copy()
        magnitudes: List[float] = []
        errors: List[float] = []
        for (px, py), (u, v, _) in zip(points, rows):
            mag = math.hypot(u, v)
            magnitudes.append(mag)
            errors.append(math.hypot(u - gt[0], v - gt[1]))
            angle = math.atan2(v, u)
            color = _arrow_color(angle)
            ex, ey = int(px + u * 3.0), int(py + v * 3.0)
            cv2.arrowedLine(flow_field, (int(px), int(py)), (ex, ey), color, 1,
                            cv2.LINE_AA, tipLength=0.35)
            cv2.circle(flow_field, (int(px), int(py)), 1, color, -1, cv2.LINE_AA)
        cv2.putText(flow_field, "color = motion direction", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)

        # 帧差分
        diff = cv2.absdiff(gray0, gray1)
        diff_vis = colorize(diff.astype(np.float32), cv2.COLORMAP_JET)

        # 金字塔层级展示（最细 → 最粗）
        pyrs = [cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_GRAY2BGR) for p in pyr0]
        # 局部窗口放大
        px0, py0 = int(points[0][0]), int(points[0][1])
        half = 40
        zoom = frame1[max(0, py0 - half):py0 + half, max(0, px0 - half):px0 + half].copy()
        zoom = cv2.resize(zoom, (240, 240), interpolation=cv2.INTER_NEAREST)
        win_color = (0, 215, 255)
        cv2.rectangle(zoom, (120 - win, 120 - win), (120 + win, 120 + win), win_color, 2, cv2.LINE_AA)
        boxed = frame1.copy()
        cv2.rectangle(boxed, (px0 - half, py0 - half), (px0 + half, py0 + half), win_color, 2, cv2.LINE_AA)

        # 残差收敛曲线：当前层数下各点残差按迭代对齐求均值
        max_len = max((len(r) for _, _, r in rows), default=0)
        aligned = np.full((len(rows), max_len), np.nan, dtype=np.float64)
        for i, (_, _, r) in enumerate(rows):
            aligned[i, :len(r)] = r
        mean_res = np.nanmean(aligned, axis=0)
        x_axis = list(range(1, max_len + 1))

        # 不同金字塔层数的末端误差
        lv_errors = []
        for lv in (1, 2, 3):
            errs = [math.hypot(u - gt[0], v - gt[1]) for (u, v, _) in results[lv]]
            lv_errors.append(float(np.mean(errs)) if errs else 0.0)

        steps = [
            {"title": "输入两帧与帧差分", "latex": "I_t(x,y),\\ I_{t+1}(x,y)",
             "description": f"合成帧间位移 dx={gt[0]:.0f}, dy={gt[1]:.0f} 像素，差分高亮运动区域。",
             "image": to_data_url(diff_vis)},
            {"title": "梯度与时空项", "latex": "I_x,\\ I_y,\\ I_t = I_{t+1}-I_t",
             "description": "Sobel 求空间梯度，帧差作为时间梯度，构造局部最小二乘。",
             "image": to_data_url(colorize(cv2.magnitude(
                 cv2.Sobel(gray0, cv2.CV_32F, 1, 0).astype(np.float32),
                 cv2.Sobel(gray0, cv2.CV_32F, 0, 1).astype(np.float32)), cv2.COLORMAP_JET))},
            {"title": "图像金字塔", "latex": "G_L = \\operatorname{down}(G_{L-1})",
             "description": "先在粗层估计大位移，再逐层细化，突破单窗口位移上限。",
             "image": to_data_url(self._make_pyr_image(pyrs))},
            {"title": "迭代 LK 追踪", "latex": "\\Delta v = (A^TA)^{-1}A^T(-I_t)",
             "description": "每轮用位移增量更新 warp，残差（增量模长）逐轮下降直至收敛。",
             "image": to_data_url(boxed)},
            {"title": "光流向量场（方向着色）", "latex": "v(x,y)=(u,v),\\ \\theta=\\operatorname{atan2}(v,u)",
             "description": "箭头颜色按运动方向 HSV 编码，长度表示速度，叠在第二帧上。",
             "image": to_data_url(flow_field)},
        ]
        images = [
            image_item("第一帧", frame1),
            image_item("第二帧（运动后）", frame2),
            image_item("帧差分", diff_vis, "运动区域呈现高响应。"),
            image_item("光流向量场（方向着色）", flow_field,
                       f"追踪 {len(points)} 个特征点，颜色编码运动方向。"),
            image_item("局部窗口放大", zoom, f"黄框为 LK 搜索窗口（{win}×{win}）。"),
        ]
        charts = [
            {
                "title": "LK 迭代残差收敛曲线",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category", "data": x_axis, "name": "迭代次数"},
                    "yAxis": {"type": "value", "name": "平均增量残差", "min": 0},
                    "series": [{"type": "line", "data": [round(float(v), 4) for v in mean_res],
                                "smooth": True, "itemStyle": {"color": "#2563eb"},
                                "areaStyle": {"opacity": 0.15}}],
                },
            },
            {
                "title": "末端误差 vs 金字塔层数",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category", "data": ["1 层", "2 层", "3 层"], "name": "金字塔层数"},
                    "yAxis": {"type": "value", "name": "平均末端误差（px）"},
                    "series": [{"type": "bar", "data": [round(e, 3) for e in lv_errors],
                                "itemStyle": {"color": "#f59e0b"},
                                "label": {"show": True, "position": "top"}}],
                },
            },
        ]
        metrics = {
            "追踪点数": len(points),
            "金字塔层数": levels,
            "搜索窗口": f"{win}×{win}",
            "最大迭代": max_iter,
            "平均位移": f"{float(np.mean(magnitudes)):.2f} px",
            "真值位移": f"({gt[0]:.0f}, {gt[1]:.0f}) px",
            "平均末端误差": f"{float(np.mean(errors)):.2f} px",
        }
        return CaseOutput(
            images=images,
            charts=charts,
            steps=steps,
            metrics=metrics,
            message=f"Lucas-Kanade 在 {levels} 层金字塔、{win}×{win} 窗口下追踪 {len(points)} 个点；"
                    f"残差曲线展示迭代收敛，层数越多末端误差越小。",
        )

    @staticmethod
    def _make_pyr_image(pyrs: List[np.ndarray]) -> np.ndarray:
        target_h = 180
        tiles = []
        for idx, img in enumerate(pyrs):
            scale = target_h / img.shape[0]
            resized = cv2.resize(img, (max(1, int(img.shape[1] * scale)), target_h),
                                 interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(resized, (0, 0), (resized.shape[1] - 1, target_h - 1), (30, 30, 30), 1)
            cv2.putText(resized, f"L{idx} 1/{2**idx}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (20, 20, 20), 1, cv2.LINE_AA)
            tiles.append(resized)
        width = sum(t.shape[1] for t in tiles) + 8 * (len(tiles) - 1)
        canvas = np.full((target_h, width, 3), 248, dtype=np.uint8)
        x = 0
        for tile in tiles:
            canvas[:, x:x + tile.shape[1]] = tile
            x += tile.shape[1] + 8
        return canvas


# ---------------------------------------------------------------------------
# 相机标定
# ---------------------------------------------------------------------------
_BOARD_COLS = 9  # 内角点列数（x 方向）
_BOARD_ROWS = 6  # 内角点行数（y 方向）
_TRUE_K1, _TRUE_K2 = -0.22, 0.06


def _chessboard_image() -> np.ndarray:
    square = 54
    cols, rows = _BOARD_COLS + 1, _BOARD_ROWS + 1
    width = cols * square
    height = rows * square
    image = np.full((height, width), 255, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                image[r * square:(r + 1) * square, c * square:(c + 1) * square] = 30
    # 留出白边便于角点检测
    bordered = cv2.copyMakeBorder(image, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    return bordered


def _distort_board(board: np.ndarray, k1: float, k2: float) -> np.ndarray:
    h, w = board.shape
    fx = fy = float(w)
    cx, cy = w / 2.0, h / 2.0
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    d = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
    map_x, map_y = cv2.initUndistortRectifyMap(k, d, None, None, (w, h), cv2.CV_32FC1)
    return cv2.remap(board, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=200)


def _hsv_to_bgr(h: int, s: int, v: int) -> Tuple[int, int, int]:
    bgr = cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _project_views(w: int, h: int, k_true: np.ndarray, d_true: np.ndarray,
                   noise: float = 0.3) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """用多个带外倾角的 3D 姿态把棋盘格投影到像平面，返回 (obj_pts, img_pts, rvecs)。

    仅靠图像内的旋转/平移是退化的，必须有平面外（倾斜）姿态才能稳定求解内参与畸变。
    """
    obj = np.zeros((_BOARD_COLS * _BOARD_ROWS, 3), np.float32)
    obj[:, :2] = np.mgrid[0:_BOARD_COLS, 0:_BOARD_ROWS].T.reshape(-1, 2).astype(np.float32)
    rng = np.random.default_rng(123)
    tz = 22.0
    poses = [
        (-0.20, -0.12, 0.04), (-0.15, 0.22, -0.06), (0.04, -0.26, 0.09),
        (0.18, 0.16, -0.04), (0.22, -0.08, 0.13), (-0.22, 0.04, -0.11),
        (0.09, 0.26, 0.06), (-0.06, -0.21, -0.08),
    ]
    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    rvecs: List[np.ndarray] = []
    for rx, ry, rz in poses:
        rvec = np.array([rx, ry, rz], dtype=np.float64)
        tvec = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), tz], dtype=np.float64)
        projected, _ = cv2.projectPoints(obj, rvec, tvec, k_true, d_true)
        pts = projected.reshape(-1, 2)
        if (pts[:, 0].min() < 4 or pts[:, 0].max() > w - 4 or
                pts[:, 1].min() < 4 or pts[:, 1].max() > h - 4):
            continue
        if noise > 0:
            pts = pts + rng.normal(0.0, noise, pts.shape)
        obj_points.append(obj)
        img_points.append(pts.astype(np.float32))
        rvecs.append(rvec)
    return obj_points, img_points, rvecs


class CameraCalibrationCase(BaseCase):
    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        # 仅用一个固定视角完成演示；num_views 参数控制展示用的扫描分组步数
        num_scan_groups = param_int(params, "scan_groups", 3, 1, 6)

        board = _chessboard_image()
        distorted = _distort_board(board, _TRUE_K1, _TRUE_K2)
        h, w = distorted.shape

        pattern = (_BOARD_COLS, _BOARD_ROWS)
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

        # 展示用：渲染一个含畸变的棋盘格并真实检测角点，用于可视化叠加。
        display_gray = distorted
        display_bgr = cv2.cvtColor(display_gray, cv2.COLOR_GRAY2BGR)
        found, corners = cv2.findChessboardCorners(display_gray, pattern, flags)
        if found:
            corners = cv2.cornerSubPix(display_gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        else:
            raise RuntimeError("展示视角角点检测失败")

        # 标定用：真实内参 K_true / 畸变 D_true 下，把棋盘格投影到多个倾斜姿态，
        # 加入少量检测噪声，反解内参与畸变，验证收敛与参数恢复。
        k_true = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float64)
        d_true = np.array([_TRUE_K1, _TRUE_K2, 0.0, 0.0], dtype=np.float64)
        obj_points, img_points, true_rvecs = _project_views(w, h, k_true, d_true)
        if len(img_points) < 4:
            raise RuntimeError(f"可用投影视角不足（{len(img_points)}），无法稳定标定")

        # 标定一次得到最终参数
        rms, cam_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, (w, h), None, None)

        # 复现优化收敛：递增迭代预算，记录 RMS
        iter_budgets = [1, 2, 4, 8, 16, 30]
        rms_curve: List[float] = []
        for budget in iter_budgets:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, budget, 1e-6)
            try:
                r, _, _, _, _ = cv2.calibrateCamera(
                    obj_points, img_points, (w, h), None, None, criteria=criteria)
                rms_curve.append(float(r))
            except cv2.error:
                rms_curve.append(float("nan"))

        # 逐角点重投影误差
        reprojected, _ = cv2.projectPoints(obj_points[0], rvecs[0], tvecs[0], cam_matrix, dist)
        repro = reprojected.reshape(-1, 2)
        per_corner_err = np.linalg.norm(repro - img_points[0], axis=1)
        err_grid = per_corner_err.reshape(_BOARD_ROWS, _BOARD_COLS)
        err_heat = colorize(err_grid.astype(np.float32), cv2.COLORMAP_JET)
        err_heat = cv2.resize(err_heat, (w, h), interpolation=cv2.INTER_NEAREST)

        detected = display_bgr.copy()
        cv2.drawChessboardCorners(detected, pattern, corners, True)

        scan_images: List[np.ndarray] = []
        corners_grid = corners.reshape(_BOARD_ROWS, _BOARD_COLS, 2)
        for group in range(num_scan_groups):
            canvas = display_bgr.copy()
            start_row = int(group * _BOARD_ROWS / num_scan_groups)
            end_row = int((group + 1) * _BOARD_ROWS / num_scan_groups)
            for r in range(start_row, end_row):
                for c in range(_BOARD_COLS):
                    x, y = corners_grid[r, c]
                    color = _hsv_to_bgr(int(r * 18), 220, 255)
                    cv2.circle(canvas, (int(x), int(y)), 5, color, -1, cv2.LINE_AA)
            cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (30, 30, 30), 1)
            cv2.putText(canvas, f"scan rows {start_row}-{end_row - 1}", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
            scan_images.append(canvas)

        undistorted = cv2.undistort(display_bgr, cam_matrix, dist)
        before_after = np.hstack([
            cv2.resize(detected, (w // 2, h // 2)),
            cv2.resize(undistorted, (w // 2, h // 2)),
        ])
        cv2.putText(before_after, "distorted (detected)", (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(before_after, "undistorted", (w // 2 + 8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)

        fx, fy = float(cam_matrix[0, 0]), float(cam_matrix[1, 1])
        cx, cy = float(cam_matrix[0, 2]), float(cam_matrix[1, 2])
        k1, k2, p1, p2 = (float(dist[0, i]) for i in range(4))

        images = [
            image_item("捕获的畸变棋盘格", display_bgr,
                       f"注入径向畸变 k1={_TRUE_K1}, k2={_TRUE_K2}，共采集 {len(img_points)} 个姿态。"),
            image_item("角点检测结果", detected, "彩色连线为检测到的内角点顺序。"),
            image_item("逐行扫描着色", scan_images[-1] if scan_images else display_bgr,
                       "不同行用不同颜色标记，模拟逐行扫描过程。"),
            image_item("重投影误差热力图", err_heat,
                       "颜色越亮表示该角点重投影误差越大。"),
            image_item("畸变校正前后", before_after, "左：含畸变；右：用估计内参/畸变校正。"),
        ]
        steps = [
            {"title": "捕获畸变棋盘格", "latex": "I = \\operatorname{distort}(B; K, D)",
             "description": "对标准棋盘格注入已知径向畸变，多姿态采集以稳定求解内参。",
             "image": to_data_url(display_bgr)},
            {"title": "角点检测", "latex": "\\{p_i\\} = \\operatorname{findChessboardCorners}(I)",
             "description": "OpenCV 检测全部内角点并用亚像素精化。",
             "image": to_data_url(detected)},
            {"title": "逐行扫描", "latex": "rows = 0..{}".format(_BOARD_ROWS - 1),
             "description": "按行分组高亮角点，可视化扫描检测过程。",
             "image": to_data_url(scan_images[len(scan_images) // 2] if scan_images else detected)},
            {"title": "求解内参与畸变", "latex": "K, D = \\arg\\min \\sum \\|\\pi(X_i; K, D) - p_i\\|^2",
             "description": "LM 优化最小化全部角点的重投影误差。",
             "image": to_data_url(before_after)},
            {"title": "重投影误差", "latex": "e_i = \\|\\pi(X_i) - p_i\\|",
             "description": "每个角点的重投影误差以热力图呈现，并统计分布。",
             "image": to_data_url(err_heat)},
        ]
        counts, edges = np.histogram(per_corner_err, bins=12)
        charts = [
            {
                "title": "标定优化：重投影误差随迭代下降",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 56, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category", "data": [str(b) for b in iter_budgets],
                              "name": "最大迭代次数"},
                    "yAxis": {"type": "value", "name": "RMS 重投影误差", "min": 0},
                    "series": [{"type": "line", "data": [round(r, 4) for r in rms_curve],
                                "smooth": True, "itemStyle": {"color": "#7c3aed"},
                                "areaStyle": {"opacity": 0.15}}],
                },
            },
            {
                "title": "重投影误差分布",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category",
                              "data": [f"{edges[i]:.2f}" for i in range(len(counts))],
                              "name": "误差（像素）"},
                    "yAxis": {"type": "value", "name": "角点数"},
                    "series": [{"type": "bar", "data": counts.tolist(),
                                "itemStyle": {"color": "#10b981"}}],
                },
            },
        ]
        metrics = {
            "fx": round(fx, 2),
            "fy": round(fy, 2),
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "k1": round(k1, 4),
            "k2": round(k2, 4),
            "p1": round(p1, 5),
            "p2": round(p2, 5),
            "平均重投影误差": f"{float(per_corner_err.mean()):.3f} px",
            "最大重投影误差": f"{float(per_corner_err.max()):.3f} px",
            "RMS": round(rms, 4),
        }
        return CaseOutput(
            images=images,
            charts=charts,
            steps=steps,
            metrics=metrics,
            message=f"相机标定：检测 {_BOARD_COLS}×{_BOARD_ROWS} 角点，RMS={rms:.4f}px；"
                    f"估计 k1={k1:.4f}（注入 {_TRUE_K1}），误差曲线展示优化收敛。",
        )
