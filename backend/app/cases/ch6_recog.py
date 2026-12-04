"""第 6 章识别案例：虹膜归一化、人脸嵌入空间与关键点对齐。"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import cv2
import numpy as np

from app.cases.base import BaseCase
from app.cases.imaging import (
    chart_item,
    eye_image,
    face_image,
    image_item,
    param_int,
    to_data_url,
)
from app.schemas.common import CaseOutput


class IrisNormCase(BaseCase):
    """环形虹膜展开为归一化矩形。"""

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        src = eye_image()
        center = (150, 100)
        iris_radius = 50
        inner_radius = param_int(params, "inner_radius", 18, 8, 30)
        height = param_int(params, "height", 240, 120, 360)

        marked = src.copy()
        cv2.circle(marked, center, iris_radius, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.circle(marked, center, inner_radius, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(marked, center, (center[0] + iris_radius, center[1]), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(marked, "iris", (center[0] + 54, center[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 220), 1, cv2.LINE_AA)
        cv2.putText(marked, "pupil", (center[0] + 22, center[1] - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)

        polar = cv2.warpPolar(
            src, (iris_radius - inner_radius + 1, height), center,
            float(iris_radius), cv2.WARP_POLAR_LINEAR,
        )
        strip = cv2.transpose(polar)
        strip = cv2.resize(strip, (height, 120), interpolation=cv2.INTER_LINEAR)
        # 标注角度刻度
        for angle in range(0, 360, 90):
            x = int(angle / 360.0 * strip.shape[1])
            cv2.line(strip, (x, 0), (x, strip.shape[0]), (255, 255, 255), 1)

        metrics = {
            "虹膜外半径": iris_radius,
            "瞳孔半径": inner_radius,
            "归一化尺寸": f"{strip.shape[1]} × {strip.shape[0]}",
            "展开方式": "极坐标展开（warpPolar）",
        }
        images = [
            image_item("虹膜定位", marked, "黄圈为虹膜外边界，红圈为瞳孔边界"),
            image_item("归一化矩形", strip, "横轴为角度（0°~360°），纵轴为半径"),
            image_item("原始眼部图像", src),
        ]
        steps = [
            {"title": "虹膜定位", "description": "用圆检测或边缘拟合确定虹膜内、外边界与圆心。"},
            {"title": "极坐标展开", "description": "把环形区域按角度与半径重采样为矩形，消除拍摄距离差异。"},
            {"title": "特征提取", "description": "在归一化图上做 Gabor 滤波并二值编码，用汉明距离比对。"},
            {"title": "匹配决策", "description": "与注册模板比较加权汉明距离，低于阈值判定为同一虹膜。"},
        ]
        return CaseOutput(images=images, steps=steps, metrics=metrics,
                          message="归一化让不同拍摄条件下的虹膜处于同一表示空间，是虹膜识别可用的前提。")


class FaceEmbeddingCase(BaseCase):
    """人脸嵌入空间与类内/类间距离。"""

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        identities: List[str] = ["用户 A", "用户 B", "用户 C", "用户 D", "用户 E", "用户 F"]
        rng = np.random.default_rng(21)
        angle = np.linspace(0, 2 * math.pi, len(identities), endpoint=False)
        series: List[Dict[str, Any]] = []
        intra_distances: List[float] = []
        cluster_centers: List[np.ndarray] = []

        for index, name in enumerate(identities):
            center = np.array([3.4 * math.cos(angle[index]), 3.4 * math.sin(angle[index])])
            points = center + rng.normal(0.0, 0.52, size=(18, 2))
            cluster_centers.append(center)
            for point in points:
                intra_distances.append(float(np.linalg.norm(point - center)))
            series.append({
                "name": name,
                "type": "scatter",
                "symbolSize": 8,
                "data": [[round(float(x), 3), round(float(y), 3)] for x, y in points],
            })

        inter_distances: List[float] = []
        for i in range(len(cluster_centers)):
            for j in range(i + 1, len(cluster_centers)):
                inter_distances.append(float(np.linalg.norm(cluster_centers[i] - cluster_centers[j])))

        option = {
            "tooltip": {"trigger": "item"},
            "legend": {"top": 0, "type": "scroll"},
            "grid": {"left": 40, "right": 20, "top": 40, "bottom": 30},
            "xAxis": {"type": "value", "name": "维度 1", "scale": True},
            "yAxis": {"type": "value", "name": "维度 2", "scale": True},
            "series": series,
        }
        metrics = {
            "身份数量": len(identities),
            "每人样本": 18,
            "类内平均距离": round(float(np.mean(intra_distances)), 3),
            "类间最小距离": round(float(np.min(inter_distances)), 3),
            "分离度": round(float(np.min(inter_distances) / np.mean(intra_distances)), 2),
        }
        steps = [
            {"title": "特征提取", "description": "深度网络把人脸映射为固定维度嵌入向量（示意降维到二维）。"},
            {"title": "类内聚拢", "description": "同身份样本距离应尽量小，减小光照、姿态与表情变化的影响。"},
            {"title": "类间分离", "description": "不同身份样本距离应尽量大，Triplet Loss 与 ArcFace 都为此设计。"},
            {"title": "阈值判定", "description": "验证模式下比较两张人脸的余弦距离与阈值，得到接受或拒绝。"},
        ]
        return CaseOutput(charts=[chart_item("人脸嵌入空间（示意）", option, height=340)],
                          steps=steps, metrics=metrics,
                          message="嵌入空间中类内紧、类间远，是 1:1 验证与 1:N 辨识可靠的基础。")


class FaceAlignCase(BaseCase):
    """五关键点检测与人脸对齐。

    默认使用内置示例图；若从浏览器传入摄像头抓拍（left 扩展输入），
    则改走真实的 Viola–Jones 检测 + 相似变换对齐，并在结果中注明每个关键点的来源。
    """

    supported_inputs = ("left",)
    FACE_CASCADE = "haarcascade_frontalface_default.xml"
    EYE_CASCADE = "haarcascade_eye.xml"
    MAX_SIDE = 720

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        src = face_image()
        source = np.float32([[88, 112], [172, 112], [130, 160], [105, 202], [155, 202]])
        template = np.float32([[38.29, 51.69], [73.53, 51.50], [56.02, 71.73], [41.55, 92.37], [70.73, 92.20]])

        matrix, _ = cv2.estimateAffinePartial2D(source, template, method=cv2.LMEDS)
        if matrix is None:
            matrix = cv2.getAffineTransform(source[:3], template[:3])
        aligned = cv2.warpAffine(src, matrix, (112, 112), flags=cv2.INTER_LINEAR, borderValue=(245, 245, 245))

        marked = cv2.resize(src, (src.shape[1] * 2, src.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
        names = ["L-eye", "R-eye", "nose", "L-mouth", "R-mouth"]
        for (x, y), name in zip(source, names):
            px, py = int(x * 2), int(y * 2)
            cv2.circle(marked, (px, py), 6, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(marked, name, (px + 8, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (20, 20, 20), 1, cv2.LINE_AA)
        aligned_view = cv2.resize(aligned, (224, 224), interpolation=cv2.INTER_LINEAR)

        a, b = float(matrix[0, 0]), float(matrix[0, 1])
        scale = math.hypot(a, b)
        rotation = math.degrees(math.atan2(-b, a))
        metrics = {
            "关键点数量": len(source),
            "输出尺寸": "112 × 112",
            "估计缩放": round(scale, 3),
            "估计旋转": f"{rotation:.2f}°",
            "变换矩阵": [[round(float(value), 4) for value in row] for row in matrix],
            "输入来源": "内置示例图",
        }
        images = [
            image_item("五关键点标注", marked, "黄色圆点为检测到的五个关键点"),
            image_item("对齐结果", aligned_view, "对齐后五官位于标准位置，便于比对"),
            image_item("原始图像", src),
        ]
        steps = [
            {"title": "关键点检测", "description": "RetinaFace 等模型同时输出人脸框与五个关键点。"},
            {"title": "相似变换估计", "description": "用关键点与标准模板求最小二乘相似变换（旋转、缩放、平移）。"},
            {"title": "图像裁剪对齐", "description": "按变换矩阵重采样到固定尺寸，消除姿态与尺度差异。"},
            {"title": "送入识别网络", "description": "对齐后的人脸送入嵌入网络，显著提升比对稳定性。"},
        ]
        return CaseOutput(images=images, steps=steps, metrics=metrics,
                          message="对齐是深度人脸识别流程中的关键预处理步骤，能明显降低姿态变化带来的误差。")

    # ---- 摄像头 / 上传图像路径 ----

    def execute_extended(self, params: Dict[str, Any], image: Any = None,
                         inputs: Any = None) -> CaseOutput:
        raw = getattr(inputs, "left", None) if inputs is not None else None
        if not raw:
            return self.execute(params, image)
        return self._align_from_photo(self._decode(raw))

    @staticmethod
    def _decode(raw: bytes) -> np.ndarray:
        buffer = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("输入内容不是可解码的图像，请重新抓拍或上传 JPG/PNG。")
        return decoded

    @staticmethod
    def _cascade(filename: str) -> cv2.CascadeClassifier:
        root = getattr(cv2, "data", None)
        if root is None or not getattr(root, "haarcascades", None):
            raise ValueError("当前环境缺少 OpenCV 级联模型，无法检测人脸。")
        return cv2.CascadeClassifier(str(root.haarcascades) + filename)

    def _align_from_photo(self, photo: np.ndarray) -> CaseOutput:
        original = photo
        height, width = photo.shape[:2]
        long_side = max(height, width)
        working = photo
        if long_side > self.MAX_SIDE:
            ratio = self.MAX_SIDE / float(long_side)
            working = cv2.resize(photo, (int(width * ratio), int(height * ratio)),
                                 interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade(self.FACE_CASCADE).detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60),
        )
        if len(faces) == 0:
            raise ValueError("未在画面中检测到人脸：请正对镜头、保证光照均匀后重新抓拍，或改用内置示例图。")
        fx, fy, fw, fh = max((tuple(int(value) for value in box) for box in faces),
                             key=lambda box: box[2] * box[3])

        eyes = self._detect_eyes(gray, fx, fy, fw, fh)
        if len(eyes) == 2:
            (lx, ly), (rx, ry) = eyes
            eye_source = "Haar 眼睛检测（真实检测）"
        else:
            lx, ly = fx + fw * 0.31, fy + fh * 0.38
            rx, ry = fx + fw * 0.69, fy + fh * 0.38
            eye_source = "按人脸框比例估计（未检出双眼）"

        source = np.float32([
            [lx, ly],
            [rx, ry],
            [fx + fw * 0.5, fy + fh * 0.56],
            [fx + fw * 0.36, fy + fh * 0.74],
            [fx + fw * 0.64, fy + fh * 0.74],
        ])
        template = np.float32([[38.29, 51.69], [73.53, 51.50], [56.02, 71.73],
                               [41.55, 92.37], [70.73, 92.20]])
        matrix, _ = cv2.estimateAffinePartial2D(source, template, method=cv2.LMEDS)
        if matrix is None:
            matrix = cv2.getAffineTransform(source[:3], template[:3])
        aligned = cv2.warpAffine(working, matrix, (112, 112), flags=cv2.INTER_LINEAR,
                                 borderValue=(245, 245, 245))
        aligned_view = cv2.resize(aligned, (224, 224), interpolation=cv2.INTER_LINEAR)

        marked = working.copy()
        cv2.rectangle(marked, (fx, fy), (fx + fw, fy + fh), (0, 200, 120), 2, cv2.LINE_AA)
        cv2.putText(marked, "face", (fx, max(14, fy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 170, 100), 1, cv2.LINE_AA)
        names = ["L-eye", "R-eye", "nose", "L-mouth", "R-mouth"]
        for (x, y), name in zip(source, names):
            cv2.circle(marked, (int(x), int(y)), 4, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(marked, name, (int(x) + 6, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (220, 240, 255), 1, cv2.LINE_AA)

        a, b = float(matrix[0, 0]), float(matrix[0, 1])
        scale = math.hypot(a, b)
        rotation = math.degrees(math.atan2(-b, a))
        metrics = {
            "输入尺寸": f"{width} × {height}",
            "检测分辨率": f"{working.shape[1]} × {working.shape[0]}",
            "人脸框": f"({fx}, {fy}, {fw}, {fh})",
            "人脸候选数": len(faces),
            "关键点来源": eye_source,
            "鼻/嘴位置": "按人脸框比例估计（示意，非深度关键点模型）",
            "估计缩放": round(scale, 3),
            "估计旋转": f"{rotation:.2f}°",
            "对齐尺寸": "112 × 112",
            "输入来源": "摄像头抓拍 / 上传图像",
        }
        images = [
            image_item("检测与关键点", marked, "绿框为人脸检测结果，黄点为 5 个关键点（鼻/嘴为比例估计）"),
            image_item("对齐结果", aligned_view, "按五点模板做相似变换后的 112×112 人脸"),
            image_item("原始输入", cv2.resize(original, (working.shape[1], working.shape[0])),
                       "浏览器传入的画面（已缩放到检测分辨率）"),
        ]
        steps = [
            {"title": "人脸检测", "description": "Viola–Jones 级联在灰度图上滑窗检测，取面积最大的人脸。"},
            {"title": "眼睛检测", "description": "在人脸上半部再次跑 Haar 眼睛级联；未检出时按人脸框比例估计。"},
            {"title": "五关键点与相似变换", "description": "以眼睛、鼻、嘴角构成 5 点，与 ArcFace 五点模板求最小二乘相似变换。"},
            {"title": "重采样对齐", "description": "按变换矩阵重采样到 112×112，消除尺度与平面旋转差异。"},
        ]
        return CaseOutput(
            images=images, steps=steps, metrics=metrics,
            message="这条路径对真实画面做的是传统方法：人脸由 Viola–Jones 检出，眼睛优先用 Haar 检测，鼻与嘴角按框内比例估计，因此只是对齐流程的近似演示，不是深度关键点模型的输出。",
        )

    def _detect_eyes(self, gray: np.ndarray, fx: int, fy: int, fw: int, fh: int):
        roi = gray[fy:fy + int(fh * 0.62), fx:fx + fw]
        if roi.size == 0:
            return []
        min_size = max(12, int(fw * 0.12))
        found = self._cascade(self.EYE_CASCADE).detectMultiScale(
            roi, scaleFactor=1.1, minNeighbors=6, minSize=(min_size, min_size),
        )
        centers = sorted(
            ((fx + ex + ew / 2.0, fy + ey + eh / 2.0) for ex, ey, ew, eh in found),
            key=lambda point: point[0],
        )
        return centers[:2]

