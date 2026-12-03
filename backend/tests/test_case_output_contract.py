"""案例输出键契约与扩展输入回归。

覆盖两件事：
1. 所有已实现案例的输出键、图像/图表/步骤结构稳定且可 JSON 序列化（端点契约）；
2. 声明了扩展输入的案例只能出现在 left/right/mask 之内，并且真实左右图不会改变输出契约。
"""

import base64
import json
import unittest
from typing import Any, Dict

import cv2
import numpy as np

import app.cases.builtin  # noqa: F401  导入即完成内置案例注册
from app.api.cases import execute_case
from app.cases.base import DecodedCaseInputs
from app.cases.imaging import stitch_pair
from app.cases.registry import case_registry
from app.schemas.case import CaseInputs, CaseMeta, CaseRequest

ALLOWED_TOP_KEYS = {"images", "overlay", "charts", "steps", "metrics", "message"}
ALLOWED_INPUT_NAMES = {"left", "right", "mask"}


def default_params(meta: CaseMeta) -> Dict[str, Any]:
    return {spec.name: spec.default for spec in meta.params if spec.default is not None}


def encoded(image: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise AssertionError("测试图像编码失败")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def jsonable(value: Any) -> Any:
    """把 numpy 标量等常见类型归一化，仅用于检查可序列化性。"""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


class CaseOutputKeyContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metas = [meta for meta in case_registry.list_meta() if meta.implemented]

    def test_top_level_keys_are_bounded(self) -> None:
        self.assertGreaterEqual(len(self.metas), 20)
        for meta in self.metas:
            with self.subTest(case=meta.id):
                output = case_registry.get(meta.id).execute(default_params(meta), None)
                payload = output.model_dump()
                self.assertLessEqual(set(payload), ALLOWED_TOP_KEYS)
                self.assertEqual(
                    set(payload),
                    {"images", "overlay", "charts", "steps", "metrics", "message"},
                    "CaseOutput 的键集合应与 schema 完全一致",
                )
                self.assertIsInstance(payload["message"], str)
                json.dumps(jsonable(payload), ensure_ascii=False)

    def test_images_charts_and_steps_keep_required_fields(self) -> None:
        for meta in self.metas:
            with self.subTest(case=meta.id):
                output = case_registry.get(meta.id).execute(default_params(meta), None)
                for image in output.images:
                    self.assertIn("src", image, f"{meta.id} 的图像缺少 src")
                    self.assertIn("title", image, f"{meta.id} 的图像缺少 title")
                    self.assertTrue(str(image["src"]).startswith("data:image/"))
                    self.assertIsInstance(image["title"], str)
                for chart in output.charts:
                    self.assertIn("option", chart, f"{meta.id} 的图表缺少 option")
                    self.assertIsInstance(chart["option"], dict)
                    self.assertIsInstance(chart.get("height", 260), int)
                for step in output.steps:
                    self.assertIsInstance(step, dict)
                    self.assertTrue(
                        isinstance(step.get("title"), str) and step["title"],
                        f"{meta.id} 的步骤缺少非空 title",
                    )
                    json.dumps(jsonable(step), ensure_ascii=False)

    def test_metrics_keys_are_strings_and_values_serializable(self) -> None:
        for meta in self.metas:
            with self.subTest(case=meta.id):
                output = case_registry.get(meta.id).execute(default_params(meta), None)
                for key, value in output.metrics.items():
                    self.assertIsInstance(key, str)
                    self.assertNotEqual(key.strip(), "", f"{meta.id} 出现空指标名")
                    json.dumps(jsonable(value), ensure_ascii=False)

    def test_output_keys_are_stable_across_runs(self) -> None:
        for meta in self.metas:
            with self.subTest(case=meta.id):
                case = case_registry.get(meta.id)
                first = case.execute(default_params(meta), None)
                second = case.execute(default_params(meta), None)
                self.assertEqual(set(first.model_dump()), set(second.model_dump()))
                self.assertEqual(set(first.metrics), set(second.metrics))
                self.assertEqual(len(first.images), len(second.images))


class ExtendedInputDeclarationTest(unittest.TestCase):
    def test_declared_inputs_stay_within_allowed_names(self) -> None:
        for meta in case_registry.list_meta():
            with self.subTest(case=meta.id):
                self.assertLessEqual(set(meta.supported_inputs), ALLOWED_INPUT_NAMES)

    def test_only_registered_cases_declare_inputs(self) -> None:
        for meta in case_registry.list_meta():
            if not meta.supported_inputs:
                continue
            with self.subTest(case=meta.id):
                self.assertTrue(meta.implemented, f"{meta.id} 声明了扩展输入但没有实现")

    def test_pair_cases_accept_custom_pair_and_keep_contract(self) -> None:
        left, right = stitch_pair()
        inputs = DecodedCaseInputs(
            left=base64.b64decode(encoded(left)),
            right=base64.b64decode(encoded(right)),
        )
        pair_cases = [
            meta for meta in case_registry.list_meta()
            if meta.implemented and {"left", "right"}.issubset(set(meta.supported_inputs))
        ]
        self.assertGreaterEqual(len(pair_cases), 4)
        for meta in pair_cases:
            with self.subTest(case=meta.id):
                case = case_registry.get(meta.id)
                output = case.execute_extended(default_params(meta), None, inputs)
                payload = output.model_dump()
                self.assertLessEqual(set(payload), ALLOWED_TOP_KEYS)
                for image in output.images:
                    self.assertTrue(str(image.get("src", "")).startswith("data:image/"))
                # 输出图像允许回显上传内容（重新编码后的 data URI），但不得出现裸 base64 或文件路径
                for image in output.images:
                    src = str(image.get("src", ""))
                    self.assertNotIn("\\\\", src)
                    self.assertNotIn("file://", src)

    def test_route_accepts_pair_and_returns_case_output(self) -> None:
        left, right = stitch_pair()
        payload = CaseRequest(
            params={"method": "orb", "max_matches": 20},
            inputs=CaseInputs(left=encoded(left), right=encoded(right)),
        )
        envelope = execute_case("feature_matching", payload)
        self.assertEqual(envelope.code, 0)
        data = envelope.data
        self.assertIsNotNone(data)
        self.assertLessEqual(set(data.model_dump()), ALLOWED_TOP_KEYS)
        self.assertIn("匹配方法", data.metrics)
        for image in data.images:
            self.assertTrue(str(image.get("src", "")).startswith("data:image/"))


if __name__ == "__main__":
    unittest.main()
