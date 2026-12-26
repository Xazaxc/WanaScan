"""Validate exported model artifacts before deploy (stdlib only)."""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class ModelArtifactsTest(unittest.TestCase):
    def test_metrics_schema(self):
        metrics = json.loads((ROOT / "ml/model_metrics.json").read_text(encoding="utf-8"))
        for key in ("arch", "best_model", "cv_accuracy_7", "cv_accuracy_4grp", "active_classes"):
            self.assertIn(key, metrics)
        for key in ("cv_accuracy_7", "cv_accuracy_4grp"):
            self.assertGreaterEqual(metrics[key], 0.0)
            self.assertLessEqual(metrics[key], 1.0)
        self.assertEqual(len(metrics["active_classes"]), 7)

    def test_web_model_present_and_valid_json(self):
        model_path = ROOT / "web/wanascan_local_model.json"
        self.assertTrue(model_path.is_file())
        self.assertGreater(model_path.stat().st_size, 10_000)
        model = json.loads(model_path.read_text(encoding="utf-8"))
        self.assertIsInstance(model, dict)
        self.assertTrue(model)


if __name__ == "__main__":
    unittest.main()
