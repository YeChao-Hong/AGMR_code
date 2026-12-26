"""Offline checks. Run with python -m unittest agmr_experiments.test_workflow."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from .build_supervision import annotate, pairs, write
from .diagnose_logs import diagnosis
from .group import masks
from .statistics import analyze, diagnosis_summary


class WorkflowTests(unittest.TestCase):
    def test_train_pair_and_support(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            env = "alfworld/train/game/trial1/game.tw-pddl"
            for use in (False, True):
                task = "Now, here is the task.\nLook at book 2."
                if use:
                    task = (
                        "Here is a relevant example from memory\nThought: Get it.\n"
                        "Action: take book 1 from desk 1 </s><s>\n\n---\n\n" + task
                    )
                turns = [
                    {"from": "human", "value": task},
                    {"from": "gpt", "value": "Thought: Get book 2.\nAction: take book 2"},
                ]
                record = dict(
                    meta=dict(error=env, finished=True, success=use, memory_used=use),
                    conversations=turns,
                )
                write(root / ("traj/8.json" if use else "react/5.json"), record)
            found = pairs(root / "react", root / "traj", "qwen")
            self.assertEqual(len(found), 1)
            for family in ("qwen", "llama"):
                args = SimpleNamespace(out=root, backbone=family, analyzer="mock")
                with patch(
                    "agmr_experiments.build_supervision.request",
                    side_effect=[{"successful_step_index": 0}, {"segment_id": 0}],
                ):
                    data = annotate(found[0], args, None)
                self.assertIn(data["key_context"], data["formatted_prompt"])
                self.assertNotIn(data["key_step"], data["formatted_prompt"])
                self.assertEqual(data["task_id"], "8")
            with self.assertRaises(ValueError):
                annotate(found[0], args, {"8": {"successful_step_index": 0, "segment_id": -1}})
            record["meta"]["error"] = env.replace("/train/", "/valid_unseen/")
            write(root / "traj/8.json", record)
            with self.assertRaises(ValueError):
                pairs(root / "react", root / "traj", "llama")

    def test_circuits_and_diagnoses(self):
        for name, width, k in [("qwen", 28, 10), ("llama", 32, 5)]:
            ranking = [
                dict(layer=i, head=j, score=1 / (1 + i * width + j))
                for i in range(width)
                for j in range(width)
            ]
            selected, random = masks(ranking, name, 42)
            self.assertEqual(len(set(selected) | set(random)), 2 * k)
        self.assertEqual(diagnosis(0, {0: 6, 1: 1}, 3, 10), "accessed_ineffective")
        self.assertEqual(diagnosis(0, {0: 5, 1: 1}, 3, 10), "missed")
        self.assertEqual(diagnosis(0, {0: 6, 1: 7}, 3, 10), "distracted")

    def test_measurements(self):
        folder = Path(__file__).with_name("measurements")
        trace = pd.read_csv(folder / "trace.csv.gz")
        all_tasks = analyze(trace, draws=32)
        ids = sorted(trace.task_id.unique())[45:]
        heldout = analyze(trace[trace.task_id.isin(ids)], draws=32)
        t = all_tasks["temporal"]["retrieval"]
        self.assertEqual((t["tasks"], t["segments"]), (89, 1018))
        self.assertAlmostEqual(t["ratio"], 3.25, places=2)
        self.assertAlmostEqual(t["raw_spearman"], 0.379, places=3)
        self.assertAlmostEqual(heldout["temporal"]["retrieval"]["raw_spearman"], 0.406, places=3)
        self.assertAlmostEqual(heldout["fixed"]["retrieval"]["gap"], 0.00869, places=5)
        with self.assertRaises(ValueError):
            analyze(trace.iloc[1:], draws=32)
        result = diagnosis_summary(pd.read_csv(folder / "diagnosis.csv"))
        self.assertEqual(result["accessed_ineffective"]["both_down"], 13)
        self.assertAlmostEqual(
            result["missed"]["mean_delta_margin"]["target_boost"], 0.0307, places=4
        )
        self.assertAlmostEqual(
            result["distracted"]["mean_delta_margin"]["distractor_mask_target_boost"],
            0.1161,
            places=4,
        )


if __name__ == "__main__":
    unittest.main()
