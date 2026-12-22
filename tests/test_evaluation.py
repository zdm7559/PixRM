"""用合成数据检查验证子集与分差统计，无需模型、网络或 GPU。"""

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PixRM.evaluate.calc_accuracy import calc_accuracy_without_ties
from scripts import eval_bench_and_valid as evaluation
from scripts.prepare_pairs import ensure_valid_subset


class EvaluationTest(unittest.TestCase):
    def test_subset_is_ordered_and_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = list(range(1200))
            (root / "valid.json").write_text(json.dumps(rows))
            ensure_valid_subset(root)
            ensure_valid_subset(root)
            path = root / "valid_1000.json"
            self.assertEqual(json.loads(path.read_text()), random.Random(42).sample(rows, 1000))
            path.write_text("[]")
            with self.assertRaises(ValueError):
                ensure_valid_subset(root)
            self.assertEqual(path.read_text(), "[]")

    def test_gap_selection_uses_absolute_value(self):
        # 最高分差的两对一错一对。若仅按有符号差值排序会错误地得到满分。
        rows = [dict(path_src="s", path1=str(i), path2="z", prompt="p") for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.json"
            path.write_text(json.dumps(rows))
            with patch.object(evaluation, "score_items_batched", return_value=[3, 0, -4, 2, 1]):
                result = evaluation.evaluate_valid_json(
                    None, None, SimpleNamespace(use_special_tokens=True), None, path, path, 2, "cpu"
                )
        metrics = result["valid_1000_crosscheck"]
        self.assertEqual(metrics["acc"], 0.75)
        self.assertEqual(metrics["top_half_by_gap"], {"pairs": 2, "acc": 0.5})

    def test_human_ties_excluded_from_ood_denominator(self):
        self.assertEqual(calc_accuracy_without_ties([1, 0, -1], [0.4, 4, 0.1]), 0.5)
