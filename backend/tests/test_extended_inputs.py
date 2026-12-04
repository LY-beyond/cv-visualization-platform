"""阶段四：可选扩展输入的兼容性、路由校验与图像解码测试。"""

import base64
import unittest
from typing import Any, Dict
from unittest.mock import patch

import cv2
import numpy as np

from app.api.cases import execute_case
from app.cases.base import BaseCase, DecodedCaseInputs
from app.cases.imaging import decode_extended_image, decode_seed_mask, stitch_pair
from app.cases.registry import case_registry
from app.core.exceptions import AppError
from app.schemas.case import CaseInputs, CaseMeta, CaseRequest
from app.schemas.common import CaseOutput


def encoded(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise AssertionError("测试图像编码失败")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


class LegacyCase(BaseCase):
    def __init__(self) -> None:
        super().__init__(CaseMeta(
            id="legacy-test", name="旧接口", chapter="test",
            description="test", implemented=True,
        ))
        self.calls = []

    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        self.calls.append((params, image))
        return CaseOutput(message="legacy")


class PairCase(LegacyCase):
    supported_inputs = ("left", "right")

    def __init__(self) -> None:
        super().__init__()
        self.extended = None

    def execute_extended(self, params, image=None, inputs=None) -> CaseOutput:
        self.extended = inputs
        return CaseOutput(message="extended")


class FaceAlignCameraInputTest(unittest.TestCase):
    """face_align 接入摄像头抓拍后的输入契约与失败路径。"""

    def setUp(self) -> None:
        self.case = case_registry.get("face_align")

    def test_meta_declares_single_image_input(self) -> None:
        self.assertEqual(list(self.case.meta.supported_inputs), ["left"])

    def test_without_inputs_keeps_builtin_example(self) -> None:
        output = self.case.execute_extended({}, None, DecodedCaseInputs())
        self.assertEqual(output.metrics["输入来源"], "内置示例图")
        self.assertEqual(output.metrics["关键点数量"], 5)

    def test_undecodable_payload_raises_value_error(self) -> None:
        with self.assertRaises(ValueError) as context:
            self.case.execute_extended({}, None, DecodedCaseInputs(left=b"not-an-image"))
        self.assertIn("不是可解码的图像", str(context.exception))

    def test_blank_frame_reports_no_face_instead_of_fabricating(self) -> None:
        blank = np.full((240, 320, 3), 180, dtype=np.uint8)
        buffer = cv2.imencode(".png", blank)[1].tobytes()
        with self.assertRaises(ValueError) as context:
            self.case.execute_extended({}, None, DecodedCaseInputs(left=buffer))
        self.assertIn("未在画面中检测到人脸", str(context.exception))


class ExtendedInputContractTest(unittest.TestCase):
    def test_metadata_defaults_to_no_extended_inputs(self) -> None:
        meta = CaseMeta(id="x", name="x", chapter="x", description="x")
        self.assertEqual(meta.supported_inputs, [])

    def test_default_extended_method_delegates_without_inputs(self) -> None:
        case = LegacyCase()
        output = case.execute_extended({"a": 1}, b"image", DecodedCaseInputs())
        self.assertEqual(output.message, "legacy")
        self.assertEqual(case.calls, [({"a": 1}, b"image")])

    def test_route_preserves_legacy_execution(self) -> None:
        case = LegacyCase()
        with patch.object(case_registry, "get", return_value=case):
            execute_case(case.meta.id, CaseRequest(params={"a": 1}))
        self.assertEqual(case.calls, [({"a": 1}, None)])

    def test_route_decodes_data_url_for_declared_pair(self) -> None:
        case = PairCase()
        image = np.zeros((4, 6, 3), dtype=np.uint8)
        payload = CaseRequest(
            params={},
            inputs=CaseInputs(
                left="data:image/png;base64," + encoded(image),
                right=encoded(image),
            ),
        )
        with patch.object(case_registry, "get", return_value=case):
            execute_case(case.meta.id, payload)
        self.assertEqual(case.extended.provided(), ("left", "right"))
        self.assertGreater(len(case.extended.left), 0)

    def test_route_rejects_undeclared_input(self) -> None:
        case = LegacyCase()
        payload = CaseRequest(params={}, inputs=CaseInputs(mask=encoded(np.zeros((2, 2), np.uint8))))
        with patch.object(case_registry, "get", return_value=case):
            with self.assertRaisesRegex(AppError, "不支持扩展输入"):
                execute_case(case.meta.id, payload)

    def test_route_rejects_invalid_base64(self) -> None:
        case = PairCase()
        payload = CaseRequest(params={}, inputs=CaseInputs(left="not base64!"))
        with patch.object(case_registry, "get", return_value=case):
            with self.assertRaisesRegex(AppError, "base64"):
                execute_case(case.meta.id, payload)


class ExtendedImageValidationTest(unittest.TestCase):
    def test_color_and_gray_images_decode_to_bgr(self) -> None:
        gray = np.full((3, 5), 127, dtype=np.uint8)
        decoded = decode_extended_image(base64.b64decode(encoded(gray)), "左图")
        self.assertEqual(decoded.shape, (3, 5, 3))
        self.assertEqual(decoded.dtype, np.uint8)

    def test_invalid_image_does_not_fall_back(self) -> None:
        with self.assertRaisesRegex(ValueError, "有效的图像"):
            decode_extended_image(b"not an image", "右图")

    def test_mask_shape_channel_and_classes_are_validated(self) -> None:
        mask = np.zeros((4, 5), dtype=np.uint8)
        mask[1, 1] = 1
        mask[2, 2] = 2
        data = base64.b64decode(encoded(mask))
        np.testing.assert_array_equal(decode_seed_mask(data, (4, 5)), mask)

        with self.assertRaisesRegex(ValueError, "尺寸"):
            decode_seed_mask(data, (5, 4))
        color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        color[0, 0, 0] = 3
        with self.assertRaisesRegex(ValueError, "单通道"):
            decode_seed_mask(base64.b64decode(encoded(color)), (4, 5))
        gray_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        np.testing.assert_array_equal(
            decode_seed_mask(base64.b64decode(encoded(gray_color)), (4, 5)), mask)
        mask[0, 0] = 9
        with self.assertRaisesRegex(ValueError, "0（未知）"):
            decode_seed_mask(base64.b64decode(encoded(mask)), (4, 5))

    def test_mask_requires_both_seed_classes(self) -> None:
        mask = np.ones((3, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "前景种子和 1 个背景种子"):
            decode_seed_mask(base64.b64decode(encoded(mask)), (3, 3))


class FeaturePairInputTest(unittest.TestCase):
    def setUp(self) -> None:
        from app.cases.imaging import stitch_pair

        self.left, self.right = stitch_pair()
        self.bytes_left = base64.b64decode(encoded(self.left))
        self.bytes_right = base64.b64decode(encoded(self.right))

    def test_backend_orb_runs_on_custom_pair(self) -> None:
        case = case_registry.get("feature_matching")
        output = case.execute_extended(
            {"method": "orb", "max_matches": 30},
            None,
            DecodedCaseInputs(left=self.bytes_left, right=self.bytes_right),
        )
        self.assertEqual(output.metrics["匹配方法"], "ORB")
        self.assertGreater(output.metrics["候选匹配"], 0)

    def test_pair_requires_both_images(self) -> None:
        case = case_registry.get("stitch_preview")
        with self.assertRaisesRegex(ValueError, "left 与 right"):
            case.execute_extended({}, None, DecodedCaseInputs(left=self.bytes_left))

    def test_stitch_preview_accepts_custom_pair(self) -> None:
        case = case_registry.get("stitch_preview")
        output = case.execute_extended(
            {"method": "sift", "ratio": 0.75},
            None,
            DecodedCaseInputs(left=self.bytes_left, right=self.bytes_right),
        )
        width, height = (int(value) for value in str(output.metrics["全景尺寸"]).split(" × "))
        self.assertGreater(width, self.left.shape[1])
        self.assertGreater(height, 0)

    def test_unreliable_matches_are_rejected_by_canvas_guard(self) -> None:
        case = case_registry.get("stitch_preview")
        with self.assertRaisesRegex(ValueError, "全景画布"):
            case.execute_extended(
                {"method": "sift", "ratio": 0.9},
                None,
                DecodedCaseInputs(left=self.bytes_left, right=self.bytes_right),
            )


class GraphCutAlgorithmTest(unittest.TestCase):
    @staticmethod
    def _square_scene() -> np.ndarray:
        image = np.full((120, 160, 3), 40, dtype=np.uint8)
        cv2.rectangle(image, (44, 30), (116, 92), (225, 220, 205), -1)
        return image

    def test_brush_mask_reaches_real_grabcut(self) -> None:
        image = self._square_scene()
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[55:70, 75:90] = 1
        mask[0:8, 0:8] = 2
        output = case_registry.get("graph_cut").execute_extended(
            {"iterations": 3},
            None,
            DecodedCaseInputs(left=base64.b64decode(encoded(image)),
                              mask=base64.b64decode(encoded(mask))),
        )
        self.assertEqual(output.metrics["种子来源"], "画笔种子掩码")
        self.assertGreater(output.metrics["前景种子像素"], 0)
        self.assertIn("前景像素占比", output.metrics)

    def test_mask_size_must_match_image(self) -> None:
        image = self._square_scene()
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[10:20, 10:20] = 1
        mask[0:4, 0:4] = 2
        with self.assertRaisesRegex(ValueError, "尺寸"):
            case_registry.get("graph_cut").execute_extended(
                {},
                None,
                DecodedCaseInputs(left=base64.b64decode(encoded(image)),
                                  mask=base64.b64decode(encoded(mask))),
            )

    def test_ncut_returns_spectral_bipartition(self) -> None:
        output = case_registry.get("graph_cut").execute({"method": "ncut"})
        self.assertIn("Normalized Cut", output.metrics["实现方式"])
        self.assertGreater(output.metrics["图节点数"], 100)
        self.assertGreater(output.metrics["Ncut 值"], 0.0)
        self.assertLess(output.metrics["Ncut 值"], 2.0)
        mask_image = output.images[2]
        self.assertIn("分割 Mask", str(mask_image.get("title", "")))

    def test_approx_remains_explicitly_labelled(self) -> None:
        output = case_registry.get("graph_cut").execute({"method": "approx"})
        self.assertIn("近似", output.metrics["实现方式"])


class GeometryInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        left, right = stitch_pair()
        cls.inputs = DecodedCaseInputs(
            left=base64.b64decode(encoded(left)),
            right=base64.b64decode(encoded(right)),
        )

    def test_block_matching_real_inputs_report_no_ground_truth(self) -> None:
        output = case_registry.get("block_matching").execute_extended(
            {"window": 5}, None, self.inputs)
        self.assertEqual(output.metrics["输入类型"], "真实双目图像")
        self.assertIn("无真值", output.metrics["视差平均绝对误差"])
        self.assertGreater(float(str(output.metrics["有效像素占比"]).rstrip("%")), 0)

    def test_multiview_dlt_uses_requested_views(self) -> None:
        output = case_registry.get("triangulation").execute({"views": "4", "noise": 0.4})
        self.assertEqual(output.metrics["视图数"], 4)
        self.assertEqual(output.metrics["重建方法"], "多视图 DLT")
        self.assertEqual(output.overlay["type"], "points3d")
        self.assertEqual(len(output.overlay["points"]),
                         output.metrics["有效三角化点数"])

    def test_real_triangulation_overlay_has_no_truth(self) -> None:
        output = case_registry.get("triangulation").execute_extended(
            {"method": "orb", "focal": 352}, None, self.inputs)
        self.assertEqual(output.overlay["meta"]["source"], "real")
        self.assertFalse(output.overlay["meta"]["truthAvailable"])
        self.assertIn("无真值", output.metrics["真值深度误差"])
        self.assertNotIn("RMS 深度误差", output.metrics)
        self.assertGreater(len(output.overlay["points"]), 0)

    def test_real_epipolar_and_pose_are_marked_uncalibrated(self) -> None:
        for case_id in ("epipolar_geometry", "essential_pose"):
            output = case_registry.get(case_id).execute_extended(
                {"method": "orb", "focal": 352}, None, self.inputs)
            self.assertIn("未标定", output.metrics["输入类型"])
            self.assertGreater(output.metrics["匹配点数"], 7)


class BlockMatchingVariantTest(unittest.TestCase):
    def test_sgbm_returns_disparity_histogram_and_uniqueness(self) -> None:
        output = case_registry.get("block_matching").execute(
            {"method": "sgbm", "window": 5, "disparity_range": 48, "uniqueness": 15},
            None,
        )
        self.assertEqual(output.metrics["匹配方法"], "SGBM")
        self.assertEqual(output.metrics["唯一性阈值"], "15%")
        self.assertEqual(output.metrics["视差范围"], "1 ~ 48 px")
        self.assertEqual(output.charts[0]["option"]["series"][0]["type"], "bar")
        self.assertEqual(len(output.steps), 4)

    def test_sgbm_rounds_disparity_range_to_multiple_of_16(self) -> None:
        output = case_registry.get("block_matching").execute(
            {"method": "sgbm", "disparity_range": 40}, None)
        self.assertEqual(output.metrics["视差范围"], "1 ~ 48 px")

    def test_vertical_shift_marks_unrectified_and_degrades(self) -> None:
        rectified = case_registry.get("block_matching").execute(
            {"method": "block", "v_shift": 0, "disparity_range": 48}, None)
        shifted = case_registry.get("block_matching").execute(
            {"method": "block", "v_shift": 4, "disparity_range": 48}, None)
        self.assertEqual(rectified.metrics["校正状态"], "已校正")
        self.assertEqual(shifted.metrics["校正状态"], "未校正（垂直错位 4 px）")
        self.assertIn("垂直错位", shifted.message)
        self.assertLess(
            float(str(shifted.metrics["有效像素占比"]).rstrip("%")),
            float(str(rectified.metrics["有效像素占比"]).rstrip("%")),
        )

    def test_block_mode_keeps_probe_cost_curve(self) -> None:
        output = case_registry.get("block_matching").execute(
            {"method": "block", "cost": "SSD", "disparity_range": 32}, None)
        self.assertEqual(output.metrics["匹配方法"], "块匹配 SSD")
        self.assertEqual(output.charts[0]["option"]["series"][0]["type"], "line")


if __name__ == "__main__":
    unittest.main()
