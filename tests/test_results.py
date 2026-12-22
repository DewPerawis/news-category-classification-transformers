"""Tests for scripts/verify_results.py and the published result files."""

import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import verify_results as vr  # noqa: E402

# Joined at runtime so this file does not itself contain the strings it bans.
STUDENT_ID_PREFIX = "".join(["66", "88"])
OLD_REPO_NAME = "-".join(["NLP", "PJ2", "News", "Category", "Classification"])
OLD_REPORT_NAME = "-".join(["pj2", "report.pdf"])
STUDENT_EMAIL_DOMAIN = "@".join(["", "student"])


class SavedResultsTest(unittest.TestCase):
    def test_notebook_structure(self):
        self.assertEqual(vr.check_notebook(), vr.EXPECTED_CODE_CELLS)

    def test_all_ten_figures_exist(self):
        self.assertEqual(vr.check_figures(), 10)

    def test_metrics_match_saved_tables(self):
        metrics = vr.verify_metrics()
        self.assertEqual(set(metrics), set(vr.MODELS.values()))
        self.assertAlmostEqual(metrics["BERT"]["accuracy"], 0.921875)
        self.assertAlmostEqual(metrics["BERT"]["macro_f1"], 0.9221, delta=vr.TOLERANCE)

    def test_dataset_split_counts(self):
        stats = pd.read_csv(vr.RESULTS_DIR / "dataset_stats.csv").set_index("split")
        self.assertEqual(stats.loc["train", "total"], 8000)
        self.assertEqual(stats.loc["test", "total"], 1600)
        self.assertEqual(stats.loc["train", vr.CLASSES].tolist(), [2000] * 4)
        self.assertEqual(stats.loc["test", vr.CLASSES].tolist(), [400] * 4)

    def test_saved_labels_are_balanced(self):
        labels, _ = vr.load_arrays()
        self.assertEqual(np.bincount(labels).tolist(), [400] * 4)


class MetricFunctionsTest(unittest.TestCase):
    def test_compute_metrics_on_known_values(self):
        labels = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        preds = np.array([0, 1, 1, 1, 2, 2, 3, 3])
        metrics = vr.compute_metrics(labels, preds)
        self.assertAlmostEqual(metrics["accuracy"], 7 / 8)
        self.assertAlmostEqual(metrics["macro_f1"], (2 / 3 + 4 / 5 + 1 + 1) / 4)
        self.assertAlmostEqual(metrics["per_class"]["World"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["Sports"]["precision"], 2 / 3)
        self.assertEqual(metrics["confusion_matrix"][0].tolist(), [1, 1, 0, 0])

    def test_count_all_wrong(self):
        labels = np.array([0, 1, 2])
        preds = {"a": np.array([1, 1, 0]), "b": np.array([2, 0, 2])}
        self.assertEqual(vr.count_all_wrong(labels, preds), 1)


class TamperingIsDetectedTest(unittest.TestCase):
    """The checks must fail when a saved file no longer matches the others."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results = Path(tmp.name) / "results"
        shutil.copytree(vr.RESULTS_DIR, self.results)

    def edit_csv(self, name, column):
        table = pd.read_csv(self.results / name)
        table.loc[0, column] += 0.001
        table.to_csv(self.results / name, index=False)

    def assert_rejected(self, pattern):
        with self.assertRaisesRegex(vr.VerificationError, pattern):
            vr.verify_metrics(self.results)

    def test_untouched_copy_passes(self):
        vr.verify_metrics(self.results)

    def test_changed_prediction(self):
        path = self.results / "bert_preds.npy"
        preds = np.load(path)
        preds[0] = (preds[0] + 1) % 4
        np.save(path, preds)
        self.assert_rejected("BERT")

    def test_changed_accuracy(self):
        self.edit_csv("metrics_table.csv", "Accuracy")
        self.assert_rejected("DistilBERT accuracy")

    def test_changed_per_class_score(self):
        self.edit_csv("per_class_metrics.csv", "recall")
        self.assert_rejected("DistilBERT / World recall")

    def test_changed_confusion_matrix(self):
        path = self.results / "electra_cm.npy"
        matrix = np.load(path)
        matrix[0, 0] += 1
        np.save(path, matrix)
        self.assert_rejected("ELECTRA: confusion matrix")

    def test_missing_or_empty_figure(self):
        (self.results / "bar_chart.png").write_bytes(b"")
        with self.assertRaisesRegex(vr.VerificationError, "empty figure"):
            vr.check_figures(self.results)
        (self.results / "bar_chart.png").unlink()
        with self.assertRaisesRegex(vr.VerificationError, "missing figure"):
            vr.check_figures(self.results)


class ReadmeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_no_student_ids_or_old_repository(self):
        for banned in (
            STUDENT_ID_PREFIX,
            OLD_REPO_NAME,
            OLD_REPORT_NAME,
            STUDENT_EMAIL_DOMAIN,
        ):
            self.assertNotIn(banned.lower(), self.readme.lower())

    def test_embedded_images_exist(self):
        images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", self.readme)
        local = [i for i in images if not i.startswith("http")]
        self.assertGreaterEqual(len(local), 4)
        for image in local:
            self.assertTrue((ROOT / image).is_file(), image)

    def test_results_table_matches_csv(self):
        table = pd.read_csv(vr.RESULTS_DIR / "metrics_table.csv")
        for _, row in table.iterrows():
            line = next(
                l for l in self.readme.splitlines() if l.startswith(f"| {row['Model']}-")
            )
            self.assertIn(f"{row['Accuracy'] * 100:.2f}%", line)
            self.assertIn(f"{row['F1(macro)']:.4f}", line)
            self.assertIn(f"{row['Time(min)']:.2f} min", line)
            self.assertIn(f"~{row['Params(M)']}M", line)


if __name__ == "__main__":
    unittest.main()
