"""第 8 章多视图几何：对极几何、本质矩阵位姿与三角化。

三个案例都用固定随机种子合成「3D 世界点 + 两个相机位姿 → 投影」，
再调用 OpenCV 的真实算法求解：

- 对极几何：findFundamentalMat(FM_RANSAC) 估计基础矩阵 F，
  统计内点/外点并度量点到极线的像素距离；
- 本质矩阵位姿：findEssentialMat + recoverPose，并对 E 做 SVD
  得到四组 (R, t)，用三角化后的手性（正深度）检验选出唯一解；
- 三角化：triangulatePoints（DLT）恢复 3D 点，与真值比较重投影、
  深度误差，并扫描基线观察误差变化。
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.cases.base import BaseCase, DecodedCaseInputs
from app.cases.ch2_stitch import _match_pair
from app.cases.imaging import (
    decode_extended_image,
    image_item,
    param_float,
    param_int,
    param_str,
    stitch_pair,
    to_data_url,
)
from app.schemas.common import CaseOutput

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_WIDTH, _HEIGHT = 480, 320
_FOCAL = 0.95 * _WIDTH
_MARGIN = 22
_X_SPAN, _Y_SPAN = 1.0, 0.8
_Z_RANGE = (4.0, 6.5)


# ---------------------------------------------------------------------------
# 合成几何与通用绘制
# ---------------------------------------------------------------------------
def _intrinsics(width: int = _WIDTH, height: int = _HEIGHT) -> np.ndarray:
    return np.array(
        [[_FOCAL, 0.0, width / 2.0], [0.0, _FOCAL, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """按 X→Y→Z 顺序合成旋转矩阵，角度单位为度。"""
    ax, ay, az = (math.radians(value) for value in (rx, ry, rz))
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def _project(k: np.ndarray, rot: np.ndarray, trans: np.ndarray,
             points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """世界点 → 像素坐标，同时返回相机坐标系深度。"""
    cam = points @ rot.T + trans
    depth = cam[:, 2]
    uvw = cam @ k.T
    uv = uvw[:, :2] / np.where(np.abs(uvw[:, 2:3]) < 1e-9, 1e-9, uvw[:, 2:3])
    return uv, depth


def _sample_correspondences(
    count: int,
    seed: int,
    rot_angles: Tuple[float, float, float],
    translation: Tuple[float, float, float],
    noise: float,
    outlier_ratio: float = 0.0,
    depth_range: Tuple[float, float] = _Z_RANGE,
    x_span: float = _X_SPAN,
    y_span: float = _Y_SPAN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """合成双视图对应点：返回 K, R, t, X, p1, p2, 外点标记。"""
    rng = np.random.default_rng(seed)
    k = _intrinsics()
    rot = _rotation(*rot_angles)
    trans = np.asarray(translation, dtype=np.float64)
    identity = np.eye(3)
    zero = np.zeros(3)

    world: List[np.ndarray] = []
    first: List[np.ndarray] = []
    second: List[np.ndarray] = []
    guard = 0
    while len(world) < count and guard < 40000:
        batch = 96
        points = np.column_stack([
            rng.uniform(-x_span, x_span, batch),
            rng.uniform(-y_span, y_span, batch),
            rng.uniform(depth_range[0], depth_range[1], batch),
        ])
        uv1, z1 = _project(k, identity, zero, points)
        uv2, z2 = _project(k, rot, trans, points)
        keep = (z1 > 0.2) & (z2 > 0.2)
        keep &= (uv1[:, 0] > _MARGIN) & (uv1[:, 0] < _WIDTH - _MARGIN)
        keep &= (uv1[:, 1] > _MARGIN) & (uv1[:, 1] < _HEIGHT - _MARGIN)
        keep &= (uv2[:, 0] > _MARGIN) & (uv2[:, 0] < _WIDTH - _MARGIN)
        keep &= (uv2[:, 1] > _MARGIN) & (uv2[:, 1] < _HEIGHT - _MARGIN)
        for index in np.flatnonzero(keep):
            world.append(points[index])
            first.append(uv1[index])
            second.append(uv2[index])
            if len(world) >= count:
                break
        guard += batch

    if len(world) < count:
        raise RuntimeError("合成双视图对应点数量不足，请检查相机位姿设置")

    x_world = np.asarray(world, dtype=np.float64)
    p1 = np.asarray(first, dtype=np.float64)
    p2 = np.asarray(second, dtype=np.float64)
    if noise > 0:
        p1 = p1 + rng.normal(0.0, noise, p1.shape)
        p2 = p2 + rng.normal(0.0, noise, p2.shape)

    # 按比例注入外点：随机替换第二视图中的对应点。
    outlier_count = min(int(round(count * outlier_ratio)), max(0, count - 8))
    is_outlier = np.zeros(count, dtype=bool)
    if outlier_count > 0:
        chosen = rng.choice(count, size=outlier_count, replace=False)
        is_outlier[chosen] = True
        p2[chosen, 0] = rng.uniform(_MARGIN, _WIDTH - _MARGIN, outlier_count)
        p2[chosen, 1] = rng.uniform(_MARGIN, _HEIGHT - _MARGIN, outlier_count)

    return k, rot, trans, x_world, p1, p2, is_outlier


def _view_backgrounds() -> Tuple[np.ndarray, np.ndarray]:
    left, right = stitch_pair()
    left = cv2.resize(left, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
    return left.copy(), right.copy()


def _hsv_color(index: int, total: int) -> Tuple[int, int, int]:
    hue = int(180 * index / max(total, 1)) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 210, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_matches(left: np.ndarray, right: np.ndarray, p1: np.ndarray,
                  p2: np.ndarray, inlier_mask: np.ndarray) -> np.ndarray:
    """左右视图并排，绘制匹配连线（内点绿色、外点红色）。"""
    canvas = np.hstack([left, right])
    for index in range(len(p1)):
        color = (70, 180, 80) if inlier_mask[index] else (60, 60, 225)
        start = (int(round(p1[index, 0])), int(round(p1[index, 1])))
        end = (int(round(p2[index, 0])) + _WIDTH, int(round(p2[index, 1])))
        cv2.line(canvas, start, end, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, start, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, end, 2, color, -1, cv2.LINE_AA)
    cv2.putText(canvas, "left view", (10, 18), _FONT, 0.45, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "right view", (_WIDTH + 10, 18), _FONT, 0.45, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "green = inlier   red = outlier", (10, _HEIGHT - 10),
                _FONT, 0.42, (250, 250, 250), 1, cv2.LINE_AA)
    return canvas


def _draw_line(image: np.ndarray, line: np.ndarray, color: Tuple[int, int, int],
               thickness: int = 1) -> None:
    a, b, c = (float(value) for value in line[:3])
    norm = math.hypot(a, b)
    if norm < 1e-9:
        return
    center_x, center_y = -a * c / (norm * norm), -b * c / (norm * norm)
    dx, dy = -b / norm, a / norm
    start = (int(round(center_x - dx * 6000)), int(round(center_y - dy * 6000)))
    end = (int(round(center_x + dx * 6000)), int(round(center_y + dy * 6000)))
    ok, clipped_a, clipped_b = cv2.clipLine(
        (0, 0, image.shape[1], image.shape[0]), start, end)
    if ok:
        cv2.line(image, clipped_a, clipped_b, color, thickness, cv2.LINE_AA)


def _null_vector(matrix: np.ndarray) -> np.ndarray:
    _, _, vh = np.linalg.svd(matrix)
    return vh[-1]


def _draw_epipole(image: np.ndarray, epipole: np.ndarray, name: str) -> None:
    if abs(float(epipole[2])) < 1e-9:
        cv2.putText(image, f"{name}: at infinity", (8, image.shape[0] - 10),
                    _FONT, 0.4, (250, 250, 250), 1, cv2.LINE_AA)
        return
    x = float(epipole[0] / epipole[2])
    y = float(epipole[1] / epipole[2])
    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
        cv2.drawMarker(image, (int(round(x)), int(round(y))), (255, 255, 255),
                       cv2.MARKER_STAR, 14, 2, cv2.LINE_AA)
        text_x = int(np.clip(x + 8, 2, image.shape[1] - 30))
        text_y = int(np.clip(y - 8, 14, image.shape[0] - 6))
        cv2.putText(image, name, (text_x, text_y), _FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(image, f"{name}=({x:.0f},{y:.0f}) outside", (8, image.shape[0] - 10),
                    _FONT, 0.38, (250, 250, 250), 1, cv2.LINE_AA)


def _draw_epipolar_views(fundamental: np.ndarray, p1: np.ndarray, p2: np.ndarray,
                         inlier_mask: np.ndarray) -> np.ndarray:
    """两幅视图中分别绘制由另一视图点诱导的极线，并标出极点。"""
    left, right = _view_backgrounds()
    inliers = np.flatnonzero(inlier_mask)[:12]
    for order, index in enumerate(inliers):
        color = _hsv_color(order, len(inliers))
        line2 = fundamental @ np.array([p1[index, 0], p1[index, 1], 1.0])
        line1 = fundamental.T @ np.array([p2[index, 0], p2[index, 1], 1.0])
        _draw_line(right, line2, color)
        _draw_line(left, line1, color)
        cv2.circle(left, (int(round(p1[index, 0])), int(round(p1[index, 1]))),
                   3, color, -1, cv2.LINE_AA)
        cv2.circle(right, (int(round(p2[index, 0])), int(round(p2[index, 1]))),
                   3, color, -1, cv2.LINE_AA)

    epipole1 = _null_vector(fundamental)
    epipole2 = _null_vector(fundamental.T)
    _draw_epipole(left, epipole1, "e1")
    _draw_epipole(right, epipole2, "e2")

    canvas = np.hstack([left, right])
    cv2.putText(canvas, "epipolar lines l' = F x", (10, 18), _FONT, 0.45,
                (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "epipolar lines l = F^T x'", (_WIDTH + 10, 18), _FONT, 0.45,
                (250, 250, 250), 1, cv2.LINE_AA)
    return canvas


def _epipolar_distances(fundamental: np.ndarray, p1: np.ndarray,
                        p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """点到对方极线的像素距离（对称）。"""
    ones = np.ones((len(p1), 1), dtype=np.float64)
    h1 = np.hstack([p1, ones])
    h2 = np.hstack([p2, ones])
    line2 = (fundamental @ h1.T).T
    line1 = (fundamental.T @ h2.T).T
    d2 = np.abs(np.sum(h2 * line2, axis=1)) / np.maximum(
        np.linalg.norm(line2[:, :2], axis=1), 1e-9)
    d1 = np.abs(np.sum(h1 * line1, axis=1)) / np.maximum(
        np.linalg.norm(line1[:, :2], axis=1), 1e-9)
    return d1, d2


def _triangulate_multi(cameras: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
                       pixels: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """多视图 DLT：每个视图贡献两条方程，联立 SVD 求齐次最小二乘解。"""
    if len(cameras) < 2:
        raise ValueError("多视图三角化至少需要两个视图")
    projections = [k @ np.hstack([rot, trans.reshape(3, 1)])
                   for k, rot, trans in cameras]
    count = len(pixels[0])
    points = np.full((count, 3), np.nan, dtype=np.float64)
    valid = np.zeros(count, dtype=bool)
    for index in range(count):
        rows: List[np.ndarray] = []
        for projection, uv in zip(projections, pixels):
            x, y = float(uv[index, 0]), float(uv[index, 1])
            rows.append(x * projection[2] - projection[0])
            rows.append(y * projection[2] - projection[1])
        matrix = np.asarray(rows, dtype=np.float64)
        _, _, vh = np.linalg.svd(matrix)
        solution = vh[-1]
        if abs(float(solution[3])) < 1e-12:
            continue
        points[index] = solution[:3] / solution[3]
        valid[index] = True
    return points, valid


def _real_pair_reconstruction(params: Dict[str, Any],
                              inputs: DecodedCaseInputs) -> Dict[str, Any]:
    """真实图像对：ORB/SIFT 匹配 → F/E → recoverPose → 手性 → 三角化。

    内参无法从单张图恢复，这里使用用户给定的焦距（默认按图像宽度估计），
    并在指标中明确标注“内参假设、未标定、无真值”。
    """
    if not inputs.left or not inputs.right:
        raise ValueError("真实图像对必须同时提供 left 与 right")
    left = decode_extended_image(inputs.left, "左图")
    right = decode_extended_image(inputs.right, "右图")
    left = cv2.resize(left, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)

    method = param_str(params, "method", "orb").lower()
    ratio = param_float(params, "ratio", 0.75, 0.5, 0.95)
    focal_default = 1.1 * _WIDTH
    focal = param_float(params, "focal", float(focal_default), 150.0, 3000.0)
    kp_left, kp_right, good = _match_pair(left, right, method, ratio)
    if len(good) < 8:
        raise ValueError("匹配点少于 8 对，无法估计本质矩阵；请更换纹理更丰富的图像")

    p1 = np.float32([kp_left[match.queryIdx].pt for match in good]).astype(np.float64)
    p2 = np.float32([kp_right[match.trainIdx].pt for match in good]).astype(np.float64)
    k = np.array([[focal, 0.0, _WIDTH / 2.0],
                  [0.0, focal, _HEIGHT / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)

    threshold = param_float(params, "threshold", 1.5, 0.5, 5.0)
    essential, mask = cv2.findEssentialMat(
        p1, p2, k, method=cv2.RANSAC, prob=0.999,
        threshold=threshold, maxIters=3000)
    if essential is None or essential.size == 0:
        raise ValueError("本质矩阵估计失败，可提高 RANSAC 阈值或更换图像")
    essential = np.asarray(essential, dtype=np.float64)
    if essential.shape == (9, 3):
        essential = essential[:3]
    if essential.shape != (3, 3):
        raise ValueError("本质矩阵形状异常，无法继续")
    essential = essential / max(float(np.linalg.norm(essential)), 1e-12)
    mask = np.ones((len(p1), 1), dtype=np.uint8) if mask is None else np.asarray(mask)
    inlier_mask = mask.reshape(-1) > 0

    _, rot, trans, pose_mask = cv2.recoverPose(essential, p1, p2, k)
    trans = trans.reshape(3)
    pose_inliers = np.asarray(pose_mask).reshape(-1) > 0

    projection1 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    projection2 = k @ np.hstack([rot, trans.reshape(3, 1)])
    homogeneous = cv2.triangulatePoints(
        projection1, projection2, p1.T.astype(np.float64), p2.T.astype(np.float64))
    weights = homogeneous[3]
    points = np.full((homogeneous.shape[1], 3), np.nan, dtype=np.float64)
    finite_weight = np.abs(weights) > 1e-12
    points[finite_weight] = (homogeneous[:3, finite_weight] / weights[finite_weight]).T
    depth1 = points[:, 2]
    depth2 = (points @ rot.T + trans.reshape(3))[:, 2]
    valid = (np.isfinite(points).all(axis=1) & finite_weight
             & (depth1 > 0) & (depth2 > 0))

    # 重投影与极线残差
    reprojection = np.full(len(points), np.nan, dtype=np.float64)
    if np.any(valid):
        uv1, _ = _project(k, np.eye(3), np.zeros(3), points[valid])
        uv2, _ = _project(k, rot, trans, points[valid])
        reprojection[valid] = 0.5 * (
            np.linalg.norm(uv1 - p1[valid], axis=1) +
            np.linalg.norm(uv2 - p2[valid], axis=1))
    fundamental = np.linalg.inv(k).T @ essential @ np.linalg.inv(k)
    dist1, dist2 = _epipolar_distances(fundamental, p1, p2)
    epipolar = 0.5 * (dist1 + dist2)

    return {
        "left": left, "right": right,
        "kp_left": kp_left, "kp_right": kp_right, "matches": good,
        "p1": p1, "p2": p2, "k": k, "focal": focal,
        "essential": essential, "fundamental": fundamental,
        "inlier_mask": inlier_mask, "pose_inliers": pose_inliers,
        "rot": rot, "trans": trans, "points": points, "valid": valid,
        "reprojection": reprojection, "epipolar": epipolar,
        "method": "SIFT" if method == "sift" else "ORB",
    }


def _draw_cloud_estimated(points: np.ndarray, rot: np.ndarray,
                          trans: np.ndarray) -> np.ndarray:
    """无真值时的点云视图：俯视 / 侧视两面板，只画估计点与相机中心。"""
    canvas = np.full((360, 570, 3), 250, dtype=np.uint8)
    center2 = -rot.T @ trans
    panels = [
        ("Top view (X-Z)", 0, 12, "X", center2[0]),
        ("Side view (Y-Z)", 1, 300, "Y", center2[1]),
    ]
    for title, axis, offset_x, axis_name, cam2_x in panels:
        left, top, width, height = offset_x + 18, 34, 240, 286
        x_limit = max(float(np.max(np.abs(points[:, axis]))) * 1.2, 0.3)
        z_limit = max(float(np.max(points[:, 2])) * 1.12, 1.0)

        def to_px(value: float) -> int:
            return int(left + (value + x_limit) / (2 * x_limit) * width)

        def to_py(value: float) -> int:
            return int(top + height - value / z_limit * height)

        cv2.putText(canvas, title, (left, 22), _FONT, 0.46, (50, 50, 50), 1, cv2.LINE_AA)
        for step in range(5):
            gx = left + int(step * width / 4)
            gy = top + int(step * height / 4)
            cv2.line(canvas, (gx, top), (gx, top + height), (228, 228, 228), 1)
            cv2.line(canvas, (left, gy), (left + width, gy), (228, 228, 228), 1)
        cv2.rectangle(canvas, (left, top), (left + width, top + height), (200, 200, 200), 1)
        for point in points:
            cv2.circle(canvas, (to_px(float(point[axis])), to_py(float(point[2]))),
                       3, (37, 99, 235), -1, cv2.LINE_AA)
        cv2.drawMarker(canvas, (to_px(0.0), to_py(0.0)), (40, 40, 40),
                       cv2.MARKER_TRIANGLE_UP, 10, 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (to_px(cam2_x), to_py(0.0)), (0, 140, 230),
                       cv2.MARKER_TRIANGLE_UP, 10, 2, cv2.LINE_AA)
        cv2.putText(canvas, "C1  C2", (left + 4, top + 14), _FONT, 0.35,
                    (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, axis_name, (left + width // 2, top + height + 16), _FONT,
                    0.4, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Z", (left + 4, top), _FONT, 0.4, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(canvas, "blue = triangulated (uncalibrated, relative scale)",
                (12, 348), _FONT, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
    return canvas


def _rotation_error_deg(estimated: np.ndarray, truth: np.ndarray) -> float:
    value = (float(np.trace(estimated.T @ truth)) - 1.0) / 2.0
    return float(math.degrees(math.acos(max(-1.0, min(1.0, value)))))


def _direction_error_deg(estimated: np.ndarray, truth: np.ndarray) -> float:
    est = np.asarray(estimated, dtype=np.float64).reshape(3)
    ref = np.asarray(truth, dtype=np.float64).reshape(3)
    denominator = max(float(np.linalg.norm(est) * np.linalg.norm(ref)), 1e-12)
    cosine = abs(float(est @ ref) / denominator)
    return float(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))


def _triangulate(k: np.ndarray, rot: np.ndarray, trans: np.ndarray,
                 p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    projection1 = k @ np.hstack([np.eye(3), np.zeros((3, 1))])
    projection2 = k @ np.hstack([rot, trans.reshape(3, 1)])
    homogeneous = cv2.triangulatePoints(
        projection1, projection2,
        p1.T.astype(np.float64), p2.T.astype(np.float64))
    weight = homogeneous[3]
    valid = np.abs(weight) > 1e-9
    points = np.full((homogeneous.shape[1], 3), np.nan, dtype=np.float64)
    points[valid] = (homogeneous[:3, valid] / weight[valid]).T
    return points, valid


def _cheirality_count(k: np.ndarray, rot: np.ndarray, trans: np.ndarray,
                      p1: np.ndarray, p2: np.ndarray) -> int:
    points, valid = _triangulate(k, rot, trans, p1, p2)
    finite = valid & np.isfinite(points).all(axis=1)
    depth1 = points[:, 2]
    depth2 = (points @ rot.T + trans.reshape(3))[:, 2]
    return int(np.sum(finite & (depth1 > 0) & (depth2 > 0)))


def _cheirality_panel(k: np.ndarray, candidates: List[Tuple[np.ndarray, np.ndarray]],
                      counts: List[int], p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """2×2 手性图：每格画出候选人解三角化后的 (z1, z2)，绿色表示双正深度。"""
    p1 = p1.astype(np.float64)
    p2 = p2.astype(np.float64)
    panels: List[np.ndarray] = []
    for index, ((rot, trans), count) in enumerate(zip(candidates, counts)):
        points, valid = _triangulate(k, rot, trans, p1, p2)
        depth1 = points[:, 2]
        depth2 = (points @ rot.T + trans.reshape(3))[:, 2]
        ok = valid & np.isfinite(depth1) & np.isfinite(depth2)
        panel = np.full((180, 240, 3), 252, dtype=np.uint8)
        left, right, top, bottom = 34, 12, 26, 22
        if np.any(ok):
            z1, z2 = depth1[ok], depth2[ok]
            x_min = min(float(z1.min()), 0.0) - 0.4
            x_max = max(float(z1.max()), 0.0) + 0.4
            y_min = min(float(z2.min()), 0.0) - 0.4
            y_max = max(float(z2.max()), 0.0) + 0.4
        else:
            x_min, x_max, y_min, y_max = -1.0, 1.0, -1.0, 1.0

        def to_px(value: float) -> int:
            return int(left + (value - x_min) / (x_max - x_min) * (240 - left - right))

        def to_py(value: float) -> int:
            return int(180 - bottom - (value - y_min) / (y_max - y_min) * (180 - top - bottom))

        if x_min < 0.0 < x_max:
            cv2.line(panel, (to_px(0.0), top), (to_px(0.0), 180 - bottom),
                     (205, 205, 205), 1)
        if y_min < 0.0 < y_max:
            cv2.line(panel, (left, to_py(0.0)), (240 - right, to_py(0.0)),
                     (205, 205, 205), 1)
        for z1_value, z2_value in zip(depth1[ok], depth2[ok]):
            color = (70, 170, 70) if (z1_value > 0 and z2_value > 0) else (150, 150, 150)
            cv2.circle(panel, (to_px(float(z1_value)), to_py(float(z2_value))),
                       2, color, -1, cv2.LINE_AA)
        cv2.putText(panel, f"C{index + 1}: {count}/{len(p1)}", (6, 17),
                    _FONT, 0.42, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(panel, "z1", (240 - right - 8, 180 - 6), _FONT, 0.38,
                    (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(panel, "z2", (3, top - 4), _FONT, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (0, 0), (239, 179), (215, 215, 215), 1)
        panels.append(panel)

    while len(panels) < 4:
        panels.append(np.full((180, 240, 3), 252, dtype=np.uint8))
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])])


def _error_color(value: float, maximum: float) -> Tuple[int, int, int]:
    ratio = 0.0 if maximum <= 1e-9 else max(0.0, min(1.0, value / maximum))
    bgr = cv2.applyColorMap(np.uint8([[int(255 * ratio)]]), cv2.COLORMAP_TURBO)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_cloud_scene(x_truth: np.ndarray, x_estimated: np.ndarray,
                      depth_error: np.ndarray, rot: np.ndarray,
                      trans: np.ndarray) -> np.ndarray:
    """俯视 (X-Z) 与侧视 (Y-Z) 双面板点云，叠加两个相机中心。"""
    canvas = np.full((360, 570, 3), 250, dtype=np.uint8)
    max_error = float(np.max(depth_error)) if len(depth_error) else 1.0
    center2 = -rot.T @ trans
    panels = [
        ("Top view (X-Z)", 0, 12, "X", center2[0], 0.0),
        ("Side view (Y-Z)", 1, 300, "Y", center2[1], 0.0),
    ]
    for title, axis, offset_x, axis_name, cam2_x, cam1_x in panels:
        left, top, width, height = offset_x + 18, 34, 240, 286
        x_values = np.concatenate([x_truth[:, axis], x_estimated[:, axis]])
        x_limit = max(float(np.max(np.abs(x_values))) * 1.2, 0.3)
        z_limit = max(float(np.max(x_truth[:, 2])) * 1.12, 1.0)

        def to_px(value: float) -> int:
            return int(left + (value + x_limit) / (2 * x_limit) * width)

        def to_py(value: float) -> int:
            return int(top + height - value / z_limit * height)

        cv2.putText(canvas, title, (left, 22), _FONT, 0.46, (50, 50, 50), 1, cv2.LINE_AA)
        for step in range(5):
            gx = left + int(step * width / 4)
            gy = top + int(step * height / 4)
            cv2.line(canvas, (gx, top), (gx, top + height), (228, 228, 228), 1)
            cv2.line(canvas, (left, gy), (left + width, gy), (228, 228, 228), 1)
        cv2.rectangle(canvas, (left, top), (left + width, top + height), (200, 200, 200), 1)
        for point, color in zip(x_truth, [(190, 130, 40)] * len(x_truth)):
            cv2.circle(canvas, (to_px(float(point[axis])), to_py(float(point[2]))),
                       4, color, -1, cv2.LINE_AA)
        for point, error in zip(x_estimated, depth_error):
            cv2.circle(canvas, (to_px(float(point[axis])), to_py(float(point[2]))),
                       3, _error_color(error, max_error), -1, cv2.LINE_AA)
        # 相机中心：C1 在原点，C2 = -R^T t
        cv2.drawMarker(canvas, (to_px(cam1_x), to_py(0.0)), (40, 40, 40),
                       cv2.MARKER_TRIANGLE_UP, 10, 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (to_px(cam2_x), to_py(0.0)), (0, 140, 230),
                       cv2.MARKER_TRIANGLE_UP, 10, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"C1  C2", (left + 4, top + 14), _FONT, 0.35,
                    (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, axis_name, (left + width // 2, top + height + 16), _FONT,
                    0.4, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Z", (left + 4, top - 0), _FONT, 0.4, (80, 80, 80), 1, cv2.LINE_AA)

    cv2.putText(canvas, "orange = truth   colored = triangulated (color ~ depth error)",
                (12, 348), _FONT, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
    return canvas


def _matrix_metrics(prefix: str, matrix: np.ndarray) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            values[f"{prefix}{row + 1}{col + 1}"] = f"{float(matrix[row, col]):.3e}"
    return values


# ---------------------------------------------------------------------------
# 1. 对极几何
# ---------------------------------------------------------------------------
class EpipolarGeometryCase(BaseCase):
    """合成匹配点 → RANSAC 基础矩阵 → 极线/极点可视化。"""

    supported_inputs = ("left", "right")

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        matches = param_int(params, "matches", 30, 12, 90)
        outlier_ratio = param_float(params, "outlier_ratio", 0.15, 0.0, 0.45)
        threshold = param_float(params, "threshold", 1.5, 0.6, 4.5)

        _, _, _, _, p1, p2, injected = _sample_correspondences(
            matches, seed=2024,
            rot_angles=(2.0, -5.0, 1.5),
            translation=(0.5, 0.04, 1.2),
            noise=0.25, outlier_ratio=outlier_ratio)

        p1f = p1.astype(np.float64)
        p2f = p2.astype(np.float64)
        fundamental, mask = cv2.findFundamentalMat(
            p1f, p2f, cv2.FM_RANSAC, threshold, 0.999, 2000)
        if fundamental is None or fundamental.shape != (3, 3):
            fundamental, mask = cv2.findFundamentalMat(p1f, p2f, cv2.FM_8POINT)
        if fundamental is None or fundamental.shape != (3, 3):
            raise RuntimeError("基础矩阵估计失败")
        if mask is None:
            mask = np.ones((len(p1f), 1), dtype=np.uint8)
        inlier_mask = mask.reshape(-1).astype(bool)
        if not np.any(inlier_mask):
            raise RuntimeError("RANSAC 未找到内点，请增大阈值或减少外点比例")

        dist1, dist2 = _epipolar_distances(fundamental, p1f, p2f)
        distance = 0.5 * (dist1 + dist2)
        inlier_distance = distance[inlier_mask]

        left, right = _view_backgrounds()
        match_image = _draw_matches(left, right, p1, p2, inlier_mask)
        epipolar_image = _draw_epipolar_views(fundamental, p1, p2, inlier_mask)

        sample_image = match_image.copy()
        sample_indices = np.flatnonzero(inlier_mask)[:8]
        for index in sample_indices:
            cv2.circle(sample_image, (int(round(p1[index, 0])), int(round(p1[index, 1]))),
                       7, (0, 235, 255), 2, cv2.LINE_AA)
        cv2.putText(sample_image, "8-point minimal sample", (10, 36), _FONT, 0.5,
                    (0, 235, 255), 1, cv2.LINE_AA)

        detected_inliers = int(np.sum(inlier_mask))
        detected_outliers = int(len(inlier_mask) - detected_inliers)
        injected_outliers = int(np.sum(injected))
        caught = int(np.sum(injected & ~inlier_mask))

        inlier_indices = np.flatnonzero(inlier_mask)
        distance_series = [
            [int(index) + 1, round(float(distance[index]), 3)] for index in inlier_indices
        ]
        mean_distance = float(np.mean(inlier_distance))

        charts = [
            {
                "title": "RANSAC 内点 / 外点统计",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category",
                              "data": ["检测内点", "检测外点", "注入外点"]},
                    "yAxis": {"type": "value", "name": "点数"},
                    "series": [{
                        "type": "bar",
                        "data": [detected_inliers, detected_outliers, injected_outliers],
                        "itemStyle": {"color": "#2563eb"},
                        "label": {"show": True, "position": "top"},
                    }],
                },
            },
            {
                "title": "内点的极线距离（像素）",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 52, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category",
                              "data": [str(item[0]) for item in distance_series],
                              "name": "内点序号"},
                    "yAxis": {"type": "value", "name": "对称极线距离（px）", "min": 0},
                    "series": [{
                        "type": "bar",
                        "data": [item[1] for item in distance_series],
                        "itemStyle": {"color": "#0d9488"},
                        "markLine": {
                            "silent": True,
                            "symbol": "none",
                            "data": [{"yAxis": round(mean_distance, 3)}],
                            "label": {"formatter": "均值"},
                            "lineStyle": {"color": "#dc2626", "type": "dashed"},
                        },
                    }],
                },
            },
        ]

        steps = [
            {"title": "① 特征匹配得到对应点",
             "formula": "p_i = (u_i, v_i)  ↔  p'_i = (u'_i, v'_i)",
             "description": f"合成 {matches} 组双视图对应点，按比例注入 {injected_outliers} 个外点。",
             "image": to_data_url(match_image)},
            {"title": "② 八点法最小解",
             "formula": "x'^T F x = 0,  A f = 0,  f = argmin‖Af‖",
             "description": "每次随机取 8 组匹配，线性求解齐次方程组，并强制 F 的秩为 2。",
             "image": to_data_url(sample_image)},
            {"title": "③ RANSAC 采样与验证",
             "formula": "I = { i : d(p'_i, F p_i) < τ }",
             "description": f"以 τ={threshold:.2f}px 统计一致集，保留内点最多的模型。",
             "image": to_data_url(match_image)},
            {"title": "④ 内点重估基础矩阵",
             "formula": "F* = argmin_F Σ_{i∈I} d(p'_i, F p_i)²",
             "description": f"用 {detected_inliers} 个内点重新估计 F，提升数值精度。",
             "image": to_data_url(match_image)},
            {"title": "⑤ 极线校验与极点",
             "formula": "l' = F x,  d = |x'^T F x| / √(l_1² + l_2²)",
             "description": f"内点平均极线距离 {mean_distance:.3f}px；极点由 F e₁=0 与 F^T e₂=0 求得。",
             "image": to_data_url(epipolar_image)},
        ]

        metrics: Dict[str, Any] = {
            "匹配点数": matches,
            "注入外点": injected_outliers,
            "RANSAC 内点": detected_inliers,
            "RANSAC 外点": detected_outliers,
            "外点正确剔除": f"{caught}/{injected_outliers}" if injected_outliers else "0/0",
            "平均极线距离": f"{mean_distance:.3f} px",
            "最大极线距离": f"{float(np.max(inlier_distance)):.3f} px",
            "RANSAC 阈值": f"{threshold:.2f} px",
        }
        metrics.update(_matrix_metrics("F", fundamental))

        return CaseOutput(
            images=[
                image_item("左右视图匹配连线", match_image,
                           "绿色为 RANSAC 内点，红色为被判定的外点。"),
                image_item("极线与极点", epipolar_image,
                           "两幅视图分别绘制由对方点诱导的极线，星形标记为极点。"),
            ],
            charts=charts,
            steps=steps,
            metrics=metrics,
            message=f"对极几何：{matches} 组匹配中检出 {detected_inliers} 个内点、"
                    f"{detected_outliers} 个外点；内点平均极线距离 {mean_distance:.3f}px，"
                    f"阈值 τ={threshold:.2f}px。",
        )

    def execute_extended(self, params: Dict[str, Any], image: Any = None,
                         inputs: Optional[DecodedCaseInputs] = None) -> CaseOutput:
        if inputs is None or not inputs.provided():
            return self.execute(params, image)
        data = _real_pair_reconstruction(params, inputs)
        p1, p2 = data["p1"], data["p2"]
        threshold = param_float(params, "threshold", 1.5, 0.5, 5.0)
        fundamental, mask = cv2.findFundamentalMat(
            p1, p2, cv2.FM_RANSAC, threshold, 0.999, 3000)
        if fundamental is None or fundamental.shape != (3, 3):
            raise ValueError("真实图像对的基础矩阵估计失败")
        inlier_mask = (np.ones(len(p1), dtype=bool) if mask is None
                       else mask.reshape(-1).astype(bool))
        if not np.any(inlier_mask):
            raise ValueError("真实图像对没有 RANSAC 内点")
        dist1, dist2 = _epipolar_distances(fundamental, p1, p2)
        distance = 0.5 * (dist1 + dist2)
        inlier_distance = distance[inlier_mask]
        left, right = data["left"], data["right"]
        match_image = _draw_matches(left, right, p1, p2, inlier_mask)
        epipolar_image = _draw_epipolar_views(fundamental, p1, p2, inlier_mask)
        mean_distance = float(np.mean(inlier_distance))
        metrics: Dict[str, Any] = {
            "输入类型": "真实图像对（未标定，无真值）",
            "特征方法": data["method"],
            "匹配点数": len(p1),
            "RANSAC 内点": int(np.sum(inlier_mask)),
            "RANSAC 外点": int(np.sum(~inlier_mask)),
            "内点比例": f"{float(np.mean(inlier_mask)) * 100:.1f}%",
            "平均极线距离": f"{mean_distance:.3f} px",
            "最大极线距离": f"{float(np.max(inlier_distance)):.3f} px",
            "RANSAC 阈值": f"{threshold:.2f} px",
        }
        metrics.update(_matrix_metrics("F", fundamental))
        steps = [
            {"title": "① ORB / SIFT 特征匹配",
             "formula": "d(des_i, des_j) < ratio · d_second",
             "description": f"{data['method']} 检测关键点并做 Lowe 比值筛选，得到 {len(p1)} 对初始匹配。",
             "image": to_data_url(match_image)},
            {"title": "② RANSAC 估计基础矩阵",
             "formula": "x'^T F x = 0",
             "description": f"以 τ={threshold:.2f}px 重投影阈值迭代采样，保留 {int(np.sum(inlier_mask))} 个内点。",
             "image": to_data_url(match_image)},
            {"title": "③ 极线约束校验",
             "formula": "l' = F x,  d = |x'^T F x| / ‖l'‖",
             "description": f"真实图像没有真值，仅报告几何残差；内点平均极线距离 {mean_distance:.3f}px。",
             "image": to_data_url(epipolar_image)},
        ]
        return CaseOutput(
            images=[
                image_item("真实图像匹配连线", match_image,
                           "绿色为 RANSAC 内点，红色为被剔除的匹配。"),
                image_item("真实图像极线与极点", epipolar_image,
                           "极线由 F 计算，真实输入仅用于几何一致性检查。"),
            ],
            steps=steps,
            metrics=metrics,
            message="真实图像对未标定且无真值，F 与极线距离只反映几何一致性，"
                    "不能解释为重建精度；可继续在三角化案例中查看相对尺度的稀疏点云。",
        )


# ---------------------------------------------------------------------------
# 2. 本质矩阵与相对位姿
# ---------------------------------------------------------------------------
class EssentialPoseCase(BaseCase):
    """findEssentialMat + SVD 四解 + 手性检验恢复相对位姿。"""

    supported_inputs = ("left", "right")

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        noise = param_float(params, "noise", 0.8, 0.0, 2.8)
        matches = param_int(params, "matches", 40, 12, 90)

        k, rot_truth, trans_truth, _, p1, p2, _ = _sample_correspondences(
            matches, seed=52,
            rot_angles=(1.5, -6.0, 2.0),
            translation=(0.8, 0.02, 0.0),
            noise=noise, outlier_ratio=0.0,
            depth_range=(2.4, 4.0), x_span=0.9, y_span=0.65)
        p1f = p1.astype(np.float64)
        p2f = p2.astype(np.float64)

        ransac_threshold = max(0.5, 2.0 * noise)
        essential, mask = cv2.findEssentialMat(
            p1f, p2f, k, method=cv2.RANSAC, prob=0.999,
            threshold=ransac_threshold, maxIters=3000)
        if essential is None or essential.size == 0:
            raise RuntimeError("本质矩阵估计失败")
        essential = np.asarray(essential, dtype=np.float64)
        if essential.shape == (9, 3):
            essential = essential[:3]
        inlier_mask = np.asarray(mask).reshape(-1) > 0

        # 用 RANSAC 内点做一次八点法重估，抑制五点最小解的随机误差。
        if int(np.sum(inlier_mask)) >= 8:
            refined, _ = cv2.findFundamentalMat(
                p1f[inlier_mask], p2f[inlier_mask], cv2.FM_8POINT)
            if refined is not None and refined.shape == (3, 3):
                essential = k.T @ refined @ k
                essential = essential / max(float(np.linalg.norm(essential)), 1e-12)
        if essential.shape != (3, 3):
            raise RuntimeError("本质矩阵形状异常")

        _, rot_recovered, trans_recovered, pose_mask = cv2.recoverPose(
            essential, p1f, p2f, k)
        trans_recovered = trans_recovered.reshape(3)

        # SVD 分解 E 得到四组候选位姿。
        u, _, vh = np.linalg.svd(essential)
        if np.linalg.det(u) < 0:
            u = -u
        if np.linalg.det(vh) < 0:
            vh = -vh
        w = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        rot_a = u @ w @ vh
        rot_b = u @ w.T @ vh
        translation = u[:, 2].reshape(3)
        candidates: List[Tuple[np.ndarray, np.ndarray]] = [
            (rot_a, translation),
            (rot_a, -translation),
            (rot_b, translation),
            (rot_b, -translation),
        ]
        counts = [_cheirality_count(k, rot, trans, p1f, p2f)
                  for rot, trans in candidates]
        correct_index = int(np.argmax(counts))

        # 与 recoverPose 返回的解对照，确认手性检验的一致性。
        def pose_gap(rot: np.ndarray, trans: np.ndarray) -> float:
            return (_rotation_error_deg(rot, rot_recovered) +
                    float(np.linalg.norm(trans - trans_recovered)))

        recover_index = int(np.argmin([pose_gap(rot, trans)
                                       for rot, trans in candidates]))
        agree = recover_index == correct_index

        rot_best, trans_best = candidates[correct_index]
        points_estimated, valid = _triangulate(k, rot_best, trans_best, p1f, p2f)
        finite = valid & np.isfinite(points_estimated).all(axis=1)
        if not np.any(finite):
            raise RuntimeError("三角化失败，无法评估重投影残差")
        uv1, _ = _project(k, np.eye(3), np.zeros(3), points_estimated[finite])
        uv2, _ = _project(k, rot_recovered, trans_recovered, points_estimated[finite])
        reprojection = 0.5 * (
            np.linalg.norm(uv1 - p1f[finite], axis=1) +
            np.linalg.norm(uv2 - p2f[finite], axis=1))

        fundamental = np.linalg.inv(k).T @ essential @ np.linalg.inv(k)
        dist1, dist2 = _epipolar_distances(fundamental, p1f, p2f)
        epipolar_distance = 0.5 * (dist1 + dist2)
        epipolar_mean = float(np.mean(epipolar_distance[finite]))

        rot_error = _rotation_error_deg(rot_recovered, rot_truth)
        direction_error = _direction_error_deg(trans_recovered, trans_truth)

        left, right = _view_backgrounds()
        match_image = _draw_matches(left, right, p1, p2,
                                    np.ones(len(p1), dtype=bool))
        panel = _cheirality_panel(k, candidates, counts, p1f, p2f)

        labels = ["C1 (R₁, +t)", "C2 (R₁, −t)", "C3 (R₂, +t)", "C4 (R₂, −t)"]
        bar_colors = ["#dc2626" if index != correct_index else "#16a34a"
                      for index in range(4)]
        charts = [
            {
                "title": "四组候选位姿的手性内点数",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 42},
                    "xAxis": {"type": "category", "data": labels,
                              "axisLabel": {"interval": 0, "fontSize": 10}},
                    "yAxis": {"type": "value", "name": "双正深度点数"},
                    "series": [{
                        "type": "bar",
                        "data": [
                            {"value": counts[index],
                             "itemStyle": {"color": bar_colors[index]}}
                            for index in range(4)
                        ],
                        "label": {"show": True, "position": "top"},
                    }],
                },
            },
            {
                "title": "逐点极线残差（像素）",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 52, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category",
                              "data": [str(index + 1) for index in range(matches)],
                              "name": "匹配序号"},
                    "yAxis": {"type": "value", "name": "极线距离（px）", "min": 0},
                    "series": [{
                        "type": "line",
                        "showSymbol": False,
                        "data": [round(float(value), 3) for value in epipolar_distance],
                        "lineStyle": {"color": "#7c3aed", "width": 1.5},
                        "areaStyle": {"opacity": 0.12},
                    }],
                },
            },
        ]

        candidate_metrics: Dict[str, Any] = {}
        for index, (rot, trans) in enumerate(candidates):
            tag = "✓ " if index == correct_index else ""
            candidate_metrics[f"候选 {index + 1}"] = (
                f"{tag}内点 {counts[index]}；"
                f"t=({trans[0]:.2f}, {trans[1]:.2f}, {trans[2]:.2f})；"
                f"R 偏 {_rotation_error_deg(rot, rot_truth):.1f}°")

        metrics: Dict[str, Any] = {
            "匹配点数": matches,
            "噪声 σ": f"{noise:.2f} px",
            "RANSAC 内点": int(np.sum(np.asarray(mask).reshape(-1) > 0)),
            "recoverPose 手性内点": int(np.sum(np.asarray(pose_mask).reshape(-1) > 0)),
            "选中解": f"候选 {correct_index + 1}"
                      + ("（与 recoverPose 一致）" if agree else "（与 recoverPose 不一致）"),
            "旋转误差": f"{rot_error:.2f}°",
            "平移方向误差": f"{direction_error:.2f}°",
            "平均重投影残差": f"{float(np.mean(reprojection)):.3f} px",
            "平均极线残差": f"{epipolar_mean:.3f} px",
        }
        metrics.update(candidate_metrics)
        metrics.update(_matrix_metrics("E", essential))

        steps = [
            {"title": "① 本质矩阵的定义",
             "formula": "x'^T E x = 0,  E = [t]_× R",
             "description": "归一化相机坐标下，本质矩阵把一点映射到另一视图的极线。",
             "image": to_data_url(match_image)},
            {"title": "② 五点 / 八点估计",
             "formula": "E₀ = RANSAC(findEssentialMat),  E = 8pt(内点)",
             "description": f"用 {matches} 组像素匹配与内参 K 真实调用 findEssentialMat，"
                            f"RANSAC 阈值取 {ransac_threshold:.2f}px，再用内点做八点法重估。",
             "image": to_data_url(match_image)},
            {"title": "③ SVD 分解四组解",
             "formula": "E = U diag(1,1,0) V^T → R₁,R₂ = U W V^T,  t = ±U₃",
             "description": "E 的符号与尺度不确定，因此组合出四组 (R, t) 候选。",
             "image": to_data_url(panel)},
            {"title": "④ 手性检验",
             "formula": "z₁ > 0 且 z₂ > 0",
             "description": "对每组候选三角化，只有同时位于两相机前方的点才计入一致集。",
             "image": to_data_url(panel)},
            {"title": "⑤ 选出唯一解",
             "formula": "k* = argmax_k  #{ z₁>0 ∧ z₂>0 }",
             "description": f"候选 {correct_index + 1} 以 {counts[correct_index]} 个正深度点胜出，"
                            f"与 recoverPose 结果{'一致' if agree else '不一致'}。",
             "image": to_data_url(panel)},
            {"title": "⑥ 残差评估",
             "formula": "e = ‖π(X) − p‖,  d = |p'^T F p| / ‖l‖",
             "description": f"相对真值旋转误差 {rot_error:.2f}°、平移方向误差 {direction_error:.2f}°，"
                            f"平均重投影残差 {float(np.mean(reprojection)):.3f}px。",
             "image": to_data_url(match_image)},
        ]

        return CaseOutput(
            images=[
                image_item("双视图对应点", match_image,
                           f"{matches} 组匹配，噪声 σ={noise:.2f}px。"),
                image_item("四组位姿的手性检验", panel,
                           "绿色为两视图均正深度的点，灰色为违反手性约束的点。"),
            ],
            charts=charts,
            steps=steps,
            metrics=metrics,
            message=f"本质矩阵位姿：四候选中第 {correct_index + 1} 组通过手性检验，"
                    f"与真值旋转误差 {rot_error:.2f}°、平移方向误差 {direction_error:.2f}°；"
                    f"平均重投影残差 {float(np.mean(reprojection)):.3f}px。",
        )

    def execute_extended(self, params: Dict[str, Any], image: Any = None,
                         inputs: Optional[DecodedCaseInputs] = None) -> CaseOutput:
        if inputs is None or not inputs.provided():
            return self.execute(params, image)
        data = _real_pair_reconstruction(params, inputs)
        essential = data["essential"]
        k = data["k"]
        p1, p2 = data["p1"], data["p2"]
        rot1, rot2, trans = cv2.decomposeEssentialMat(essential)
        trans = trans.reshape(3)
        candidates = [(rot1, trans), (rot1, -trans), (rot2, trans), (rot2, -trans)]
        counts = [_cheirality_count(k, rot, translation, p1.astype(np.float64),
                                    p2.astype(np.float64))
                  for rot, translation in candidates]
        correct_index = int(np.argmax(counts))
        recovered_rot, recovered_trans = candidates[correct_index]
        panel = _cheirality_panel(k, candidates, counts, p1.astype(np.float64),
                                  p2.astype(np.float64))
        inlier_mask = data["inlier_mask"]
        match_image = _draw_matches(data["left"], data["right"], p1, p2, inlier_mask)
        labels = ["C1 (R₁, +t)", "C2 (R₁, −t)", "C3 (R₂, +t)", "C4 (R₂, −t)"]
        charts = [{
            "title": "真实图像：四组候选位姿的手性内点数",
            "option": {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 48, "right": 20, "top": 30, "bottom": 42},
                "xAxis": {"type": "category", "data": labels,
                          "axisLabel": {"interval": 0, "fontSize": 10}},
                "yAxis": {"type": "value", "name": "双正深度点数"},
                "series": [{
                    "type": "bar",
                    "data": [
                        {"value": counts[index],
                         "itemStyle": {"color": "#16a34a" if index == correct_index else "#dc2626"}}
                        for index in range(4)
                    ],
                    "label": {"show": True, "position": "top"},
                }],
            },
        }]
        euler = _rotation_error_deg(recovered_rot, np.eye(3))
        metrics: Dict[str, Any] = {
            "输入类型": "真实图像对（未标定，无真值）",
            "特征方法": data["method"],
            "匹配点数": len(p1),
            "本质矩阵内点": int(np.sum(inlier_mask)),
            "手性检验内点": int(counts[correct_index]),
            "选中解": f"候选 {correct_index + 1}",
            "相对旋转（相对单位阵）": f"{euler:.2f}°",
            "平移方向": f"({recovered_trans[0]:.3f}, {recovered_trans[1]:.3f}, "
                        f"{recovered_trans[2]:.3f})",
            "内参假设焦距": f"{int(round(data['focal']))} px",
            "旋转误差": "—（真实输入无真值）",
            "平移方向误差": "—（真实输入无真值）",
            "平均重投影残差": f"{float(np.mean(data['reprojection'][data['valid']])):.3f} px"
                             if np.any(data["valid"]) else "—",
            "平均极线残差": f"{float(np.mean(data['epipolar'])):.3f} px",
        }
        metrics.update(_matrix_metrics("E", essential))
        steps = [
            {"title": "① ORB / SIFT 匹配",
             "formula": "d(des_i, des_j) < ratio · d_second",
             "description": f"{data['method']} 得到 {len(p1)} 对匹配，内参按显示焦距假设。",
             "image": to_data_url(match_image)},
            {"title": "② 本质矩阵估计",
             "formula": "x'^T E x = 0,  E = Kᵀ F K",
             "description": f"RANSAC 保留 {int(np.sum(inlier_mask))} 个内点；"
                            "真实图像无真值，E 仅由匹配几何决定。",
             "image": to_data_url(match_image)},
            {"title": "③ 四组候选位姿",
             "formula": "E = U diag(1,1,0) V^T → R₁,R₂, ±t",
             "description": "分解得到四组 (R, t) 候选，逐一三角化统计正深度。",
             "image": to_data_url(panel)},
            {"title": "④ 手性检验与选解",
             "formula": "k* = argmax_k #{ z₁>0 ∧ z₂>0 }",
             "description": f"候选 {correct_index + 1} 以 {counts[correct_index]} 个双正深度点胜出；"
                            "没有真值可对照，因此不报告旋转/平移误差。",
             "image": to_data_url(panel)},
        ]
        return CaseOutput(
            images=[
                image_item("真实图像匹配连线", match_image,
                           "绿色为本质矩阵内点，红色为外点。"),
                image_item("真实图像四组位姿的手性检验", panel,
                           "绿色为两视图均正深度的点。"),
            ],
            charts=charts,
            steps=steps,
            metrics=metrics,
            message="真实图像对未标定且无真值：位姿只具有相对尺度，"
                    "旋转/平移误差不可计算；可继续在三角化案例中查看相对尺度点云。",
        )


# ---------------------------------------------------------------------------
# 3. 三角化
# ---------------------------------------------------------------------------
class TriangulationCase(BaseCase):
    """DLT 三角化恢复 3D 点，并评估重投影与深度误差。"""

    supported_inputs = ("left", "right")

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        matches = param_int(params, "matches", 24, 8, 72)
        baseline = param_float(params, "baseline", 0.3, 0.12, 0.9)
        noise = param_float(params, "noise", 1.0, 0.0, 3.5)
        views = param_int(params, "views", 2, 2, 4)

        k, rot, trans, world, p1, p2, _ = _sample_correspondences(
            matches, seed=313,
            rot_angles=(0.0, -3.0, 0.0),
            translation=(baseline, 0.02, 0.0),
            noise=noise, outlier_ratio=0.0)

        cameras: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (k, np.eye(3), np.zeros(3)),
            (k, rot, trans),
        ]
        pixels: List[np.ndarray] = [p1, p2]
        extra_rng = np.random.default_rng(808)
        for extra in range(2, views):
            rot_extra = _rotation(0.6, -3.0 - 2.6 * extra, 0.4)
            trans_extra = np.array(
                [baseline * (1.0 + 0.75 * (extra - 1)), 0.02 + 0.01 * extra, 0.0],
                dtype=np.float64)
            uv_extra, _ = _project(k, rot_extra, trans_extra, world)
            if noise > 0:
                uv_extra = uv_extra + extra_rng.normal(0.0, noise, uv_extra.shape)
            cameras.append((k, rot_extra, trans_extra))
            pixels.append(uv_extra)

        if views == 2:
            points_estimated, valid = _triangulate(k, rot, trans, p1, p2)
        else:
            points_estimated, valid = _triangulate_multi(cameras, pixels)
        finite = valid & np.isfinite(points_estimated).all(axis=1)
        good = finite.copy()
        for cam_rot, cam_trans in [(cam[1], cam[2]) for cam in cameras[1:]]:
            depth = (points_estimated @ cam_rot.T + cam_trans.reshape(3))[:, 2]
            good &= depth > 0
        good &= points_estimated[:, 2] > 0
        if not np.any(good):
            raise RuntimeError("三角化没有产生有效点")

        estimated = points_estimated[good]
        truth = world[good]
        reprojection_error = np.zeros(len(estimated), dtype=np.float64)
        for index, (cam_k, cam_rot, cam_trans) in enumerate(cameras):
            uv_estimated, _ = _project(cam_k, cam_rot, cam_trans, estimated)
            reprojection_error += np.linalg.norm(uv_estimated - pixels[index][good], axis=1)
        reprojection_error /= len(cameras)

        depth_error = np.abs(estimated[:, 2] - truth[:, 2])
        relative_error = depth_error / np.maximum(np.abs(truth[:, 2]), 1e-9)

        # 基线扫描：同一批世界点与同一噪声实现，仅改变基线，观察深度误差。
        shared_rng = np.random.default_rng(555)
        shared_noise = (shared_rng.normal(0.0, noise, p2.shape)
                        if noise > 0 else np.zeros_like(p2))
        baseline_values = np.linspace(0.12, 0.9, 7)
        baseline_errors: List[float] = []
        for value in baseline_values:
            trans_scan = np.array([float(value), 0.02, 0.0], dtype=np.float64)
            uv_scan, _ = _project(k, rot, trans_scan, world)
            p2_scan = uv_scan + shared_noise
            scan_points, scan_valid = _triangulate(k, rot, trans_scan, p1, p2_scan)
            scan_finite = scan_valid & np.isfinite(scan_points).all(axis=1)
            scan_depth = scan_points[:, 2]
            scan_ok = scan_finite & (np.abs(scan_depth) < 1e4)
            if np.any(scan_ok):
                baseline_errors.append(float(np.sqrt(np.mean(
                    (scan_depth[scan_ok] - world[scan_ok, 2]) ** 2))))
            else:
                baseline_errors.append(float("nan"))

        left, right = _view_backgrounds()
        match_image = _draw_matches(left, right, p1, p2,
                                    np.ones(len(p1), dtype=bool))
        scene_image = _draw_cloud_scene(truth, estimated, depth_error, rot, trans)

        top_series = [
            [round(float(point[0]), 3), round(float(point[2]), 3)] for point in truth
        ]
        top_estimated = [
            [round(float(point[0]), 3), round(float(point[2]), 3)] for point in estimated
        ]
        side_series = [
            [round(float(point[1]), 3), round(float(point[2]), 3)] for point in truth
        ]
        side_estimated = [
            [round(float(point[1]), 3), round(float(point[2]), 3)] for point in estimated
        ]

        counts, edges = np.histogram(depth_error, bins=10)

        charts = [
            {
                "title": "俯视点云 X-Z",
                "option": {
                    "tooltip": {"trigger": "item"},
                    "legend": {"data": ["真值", "三角化"], "top": 0},
                    "grid": {"left": 54, "right": 20, "top": 34, "bottom": 34},
                    "xAxis": {"type": "value", "name": "X（米）", "scale": True},
                    "yAxis": {"type": "value", "name": "Z（米）", "scale": True},
                    "series": [
                        {"name": "真值", "type": "scatter", "symbolSize": 7,
                         "data": top_series,
                         "itemStyle": {"color": "#f59e0b", "opacity": 0.75}},
                        {"name": "三角化", "type": "scatter", "symbolSize": 7,
                         "data": top_estimated,
                         "itemStyle": {"color": "#2563eb", "opacity": 0.75}},
                    ],
                },
            },
            {
                "title": "侧视点云 Y-Z",
                "option": {
                    "tooltip": {"trigger": "item"},
                    "legend": {"data": ["真值", "三角化"], "top": 0},
                    "grid": {"left": 54, "right": 20, "top": 34, "bottom": 34},
                    "xAxis": {"type": "value", "name": "Y（米）", "scale": True},
                    "yAxis": {"type": "value", "name": "Z（米）", "scale": True},
                    "series": [
                        {"name": "真值", "type": "scatter", "symbolSize": 7,
                         "data": side_series,
                         "itemStyle": {"color": "#f59e0b", "opacity": 0.75}},
                        {"name": "三角化", "type": "scatter", "symbolSize": 7,
                         "data": side_estimated,
                         "itemStyle": {"color": "#2563eb", "opacity": 0.75}},
                    ],
                },
            },
            {
                "title": "深度误差直方图",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 48, "right": 20, "top": 30, "bottom": 34},
                    "xAxis": {"type": "category",
                              "data": [f"{edges[i]:.2f}" for i in range(len(counts))],
                              "name": "深度误差（米）"},
                    "yAxis": {"type": "value", "name": "点数"},
                    "series": [{"type": "bar", "data": counts.tolist(),
                                "itemStyle": {"color": "#10b981"}}],
                },
            },
            {
                "title": "逐点深度误差",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 54, "right": 20, "top": 30, "bottom": 30},
                    "xAxis": {"type": "category",
                              "data": [str(index + 1) for index in range(len(depth_error))],
                              "name": "点序号"},
                    "yAxis": {"type": "value", "name": "|Z_est − Z_gt|（米）", "min": 0},
                    "series": [{
                        "type": "line",
                        "data": [round(float(value), 4) for value in depth_error],
                        "symbolSize": 5,
                        "lineStyle": {"color": "#dc2626", "width": 1.6},
                        "itemStyle": {"color": "#dc2626"},
                    }],
                },
            },
            {
                "title": "基线对三角化深度误差的影响",
                "option": {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 56, "right": 20, "top": 30, "bottom": 34},
                    "xAxis": {"type": "category",
                              "data": [f"{value:.2f}" for value in baseline_values],
                              "name": "基线 B（米）"},
                    "yAxis": {"type": "value", "name": "RMS 深度误差（米）", "min": 0},
                    "series": [{
                        "type": "line",
                        "smooth": True,
                        "data": [None if not math.isfinite(value) else round(value, 5)
                                 for value in baseline_errors],
                        "lineStyle": {"color": "#7c3aed", "width": 2},
                        "areaStyle": {"opacity": 0.12},
                    }],
                },
            },
        ]

        steps = [
            {"title": "① 投影方程",
             "formula": "p = K [R | t] X,  x ~ P X",
             "description": "两个已标定相机在同一世界坐标系下观测同一批 3D 点。",
             "image": to_data_url(match_image)},
            {"title": "② DLT 构造",
             "formula": "u (P³ X) − P¹ X = 0,  v (P³ X) − P² X = 0",
             "description": (f"{views} 个视图各提供两条独立线性方程，联立组成 AX = 0。"
                             if views > 2 else
                             "每个视图提供两条独立线性方程，双视图共四条组成 AX = 0。"),
             "image": to_data_url(match_image)},
            {"title": "③ SVD 求齐次解",
             "formula": "A = U Σ V^T,  X = v_last",
             "description": "最小奇异值对应的右奇异向量即齐次方程的最小二乘解。",
             "image": to_data_url(scene_image)},
            {"title": "④ 齐次坐标归一化",
             "formula": "X = (X, Y, Z, W)^T → (X/W, Y/W, Z/W)",
             "description": "除以齐次分量 W 得到欧氏坐标，并检查深度为正。",
             "image": to_data_url(scene_image)},
            {"title": "⑤ 重投影误差与基线影响",
             "formula": "e = ‖π(X̂) − p‖,  σ_Z ∝ Z² / (f B)",
             "description": f"{views} 视图平均重投影误差 {float(np.mean(reprojection_error)):.3f}px；"
                            f"基线从 0.12m 增至 0.9m，深度误差随之下降。",
             "image": to_data_url(scene_image)},
        ]

        metrics: Dict[str, Any] = {
            "视图数": views,
            "重建方法": "多视图 DLT" if views > 2 else "双视图 DLT",
            "匹配点数": matches,
            "基线 B": f"{baseline:.2f} m",
            "噪声 σ": f"{noise:.2f} px",
            "有效三角化点数": int(np.sum(good)),
            "平均重投影误差": f"{float(np.mean(reprojection_error)):.3f} px",
            "RMS 深度误差": f"{float(np.sqrt(np.mean(depth_error ** 2))):.4f} m",
            "平均深度误差": f"{float(np.mean(depth_error)):.4f} m",
            "最大深度误差": f"{float(np.max(depth_error)):.4f} m",
            "平均相对深度误差": f"{float(np.mean(relative_error) * 100):.2f}%",
            "退化点数": f"{matches - int(np.sum(good))}",
        }

        overlay = {
            "type": "points3d",
            "version": 1,
            "points": [[round(float(value), 6) for value in point] for point in estimated],
            "meta": {
                "source": "synthetic",
                "calibrated": True,
                "views": views,
                "truthAvailable": True,
            },
        }

        return CaseOutput(
            images=[
                image_item("双视图对应点", match_image,
                           f"{matches} 组对应点，基线 {baseline:.2f}m、噪声 {noise:.2f}px。"),
                image_item("三角化点云与相机位姿", scene_image,
                           "左：俯视 X-Z；右：侧视 Y-Z；颜色越暖表示深度误差越大。"),
            ],
            charts=charts,
            steps=steps,
            metrics=metrics,
            overlay=overlay,
            message=f"三角化：{int(np.sum(good))}/{matches} 个点有效，"
                    f"平均重投影误差 {float(np.mean(reprojection_error)):.3f}px，"
                    f"RMS 深度误差 {float(np.sqrt(np.mean(depth_error ** 2))):.4f}m；"
                    f"{views} 视图 DLT 在相同噪声下通常比双视图更稳定。",
        )

    def execute_extended(self, params: Dict[str, Any], image: Any = None,
                         inputs: Optional[DecodedCaseInputs] = None) -> CaseOutput:
        if inputs is None or not inputs.provided():
            return self.execute(params, image)
        data = _real_pair_reconstruction(params, inputs)
        valid = data["valid"]
        points = data["points"][valid]
        if len(points) == 0:
            raise ValueError("真实图像对三角化未产生有效点，可固定相机并延长基线后重试")
        reprojection = data["reprojection"][valid]
        left, right = data["left"], data["right"]
        inlier_mask = data["pose_inliers"]
        match_image = _draw_matches(left, right, data["p1"], data["p2"], inlier_mask)
        cloud_image = _draw_cloud_estimated(points, data["rot"], data["trans"])
        errors = np.sort(reprojection)
        error_chart = {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 58, "right": 22, "top": 44, "bottom": 40},
            "xAxis": {"type": "category", "name": "点序号（按误差排序）"},
            "yAxis": {"type": "value", "name": "重投影误差 (px)"},
            "series": [{
                "type": "line",
                "smooth": False,
                "showSymbol": False,
                "data": [round(float(value), 4) for value in errors],
                "lineStyle": {"color": "#0d9488", "width": 2},
                "areaStyle": {"opacity": 0.15},
            }],
        }
        metrics: Dict[str, Any] = {
            "输入类型": "真实图像对（未标定，无真值）",
            "重建方法": "双视图 DLT + 本质矩阵位姿",
            "特征方法": data["method"],
            "匹配点数": len(data["p1"]),
            "本质矩阵内点": int(np.sum(data["inlier_mask"])),
            "手性检验内点": int(np.sum(inlier_mask)),
            "有效三角化点数": int(len(points)),
            "内参假设焦距": f"{int(round(data['focal']))} px",
            "平均重投影误差": f"{float(np.mean(reprojection)):.3f} px",
            "中位重投影误差": f"{float(np.median(reprojection)):.3f} px",
            "最大重投影误差": f"{float(np.max(reprojection)):.3f} px",
            "平均极线残差": f"{float(np.mean(data['epipolar'][valid])):.3f} px",
            "真值深度误差": "—（真实输入无真值）",
        }
        steps = [
            {"title": "① ORB / SIFT 匹配",
             "formula": "d(des_i, des_j) < ratio · d_second",
             "description": f"{data['method']} 得到 {len(data['p1'])} 对匹配；未标定图像使用显式内参假设。",
             "image": to_data_url(match_image)},
            {"title": "② F / E 与相对位姿",
             "formula": "E = Kᵀ F K,  E = [t]× R",
             "description": f"RANSAC 得到 {int(np.sum(data['inlier_mask']))} 个本质矩阵内点，"
                            "recoverPose 输出四组候选并保留手性一致解。",
             "image": to_data_url(match_image)},
            {"title": "③ 手性检验",
             "formula": "Z₁ > 0 且 Z₂ > 0",
             "description": f"{int(np.sum(inlier_mask))} 对匹配在两个相机中的深度均为正。",
             "image": to_data_url(cloud_image)},
            {"title": "④ 三角化与相对尺度点云",
             "formula": "X = DLT(P₁, P₂, x₁, x₂)",
             "description": f"重建 {len(points)} 个点，平均重投影误差 {float(np.mean(reprojection)):.3f}px；"
                            "真实输入没有真值，深度尺度取决于内参假设，不能作为精度结论。",
             "image": to_data_url(cloud_image)},
        ]
        overlay = {
            "type": "points3d",
            "version": 1,
            "points": [[round(float(value), 6) for value in point] for point in points],
            "meta": {
                "source": "real",
                "calibrated": False,
                "views": 2,
                "truthAvailable": False,
                "method": data["method"],
                "matches": int(len(data["p1"])),
            },
        }
        return CaseOutput(
            images=[
                image_item("真实图像匹配连线", match_image,
                           "绿色为通过手性检验的匹配，红色为被剔除的匹配。"),
                image_item("真实图像相对尺度点云", cloud_image,
                           "未标定重建，坐标仅具有相对尺度；不提供真值误差。"),
            ],
            charts=[{"title": "重投影误差分布", "option": error_chart}],
            steps=steps,
            metrics=metrics,
            overlay=overlay,
            message="真实图像对未标定：焦距为显式假设，点云只有相对尺度，"
                    "重投影误差反映几何一致性而非重建精度；不提供任何真值误差或 EPE。",
        )
