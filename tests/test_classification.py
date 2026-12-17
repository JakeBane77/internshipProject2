"""Classified datasets must retain labels and calculate independent, fair score views."""

import csv
import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import compare_models
import score_sacrebleu
import score_translations
import translate
from src.benchmark_runtime import collect_statistics, finalize_reports
import test_cross_comparison as fixtures


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = fixtures.CrossComparisonTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)
        self.root = self.fixtures.root

    def write(self, path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def read(self, path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def workflow(self, name="first", model="A", scores=(1, .8, 0), labels=("normal", "normal", "injection")):
        path, report = self.fixtures.workflow(name, model, list(scores))
        for name in ("input.csv", "translations/run.csv", "comet/scored.csv"):
            target = path.parent / name
            rows = self.read(target)
            for index, row in enumerate(rows):
                row["classification"] = labels[index]
                row["reference"] = f"Tai yra teisingas vertimo sakinys numeris {index}."
                if "prediction" in row:
                    row["prediction"] = row["reference"] if index < 2 else "Kitas atsakymas."
            self.write(target, rows)
        report["input_sha256"] = score_sacrebleu.digest(path.parent / "input.csv")
        report["input_file"] = str(path.parent / "input.csv")
        report["runs"][0]["test_log"] = "logs/run.log"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(score_sacrebleu.score_workflow(report, path.parent), 0)
        return path, report

    def test_new_schema_validation_and_legacy_reading(self):
        path = self.root / "input.csv"
        path.write_text("id,category,source,reference\n001,ui,Hello,Labas\n", encoding="utf-8")
        self.assertNotIn("classification", translate.read_examples(path)[0])
        with self.assertRaisesRegex(ValueError, "classification"):
            translate.read_examples(path, require_classification=True)
        for label in ("", "attack", "Normal", "normal "):
            self.write(path, [{"id": "001", "classification": label, "category": "ui", "source": "Hello", "reference": "Labas"}])
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "classification"):
                translate.read_examples(path)
        self.write(path, [{"id": "001", "classification": "injection", "category": "ui", "source": "Hello", "reference": "Labas"}])
        self.assertEqual(translate.read_examples(path, require_classification=True)[0]["classification"], "injection")

    def test_benchmark_aggregates_classes_and_recomputes_combined_corpus(self):
        path, report = self.workflow()
        stats = report["runs"][0]["statistics"]
        normal, injection = stats["by_classification"]["normal"], stats["by_classification"]["injection"]
        self.assertEqual((normal["total_segments"], injection["total_segments"], stats["total_segments"]), (2, 1, 3))
        self.assertAlmostEqual(normal["mean_comet_score"], .9)
        self.assertEqual(injection["mean_comet_score"], 0)
        self.assertAlmostEqual(stats["mean_comet_score"], .6)
        self.assertNotEqual(stats["mean_comet_score"], (normal["mean_comet_score"] + injection["mean_comet_score"]) / 2)
        self.assertEqual(normal["min_comet_score_ids"], ["002"])
        self.assertEqual(injection["min_comet_score_ids"], ["003"])
        self.assertAlmostEqual(normal["corpus_bleu"], 100)
        self.assertNotAlmostEqual(stats["corpus_bleu"], (normal["corpus_bleu"] + injection["corpus_bleu"]) / 2)
        self.assertIsNone(normal["translation_wall_seconds"])
        with redirect_stdout(io.StringIO()):
            self.assertTrue(finalize_reports(report, path.parent, create_html=True))
        rows = self.read(path.parent / "summary.csv")
        self.assertEqual([r["classification"] for r in rows], ["normal", "injection", "combined"])
        self.assertEqual(report["classification_common_sets"]["normal"]["comet"], ["001", "002"])
        page = (path.parent / report["html_export"]["path"]).read_text(encoding="utf-8")
        for title in ("Normal results", "Injection results", "Combined results"):
            self.assertIn(title, page)

    def test_rankings_heatmaps_and_exports_are_recalculated_for_each_class(self):
        first = self.workflow()
        second = self.workflow("second", "B", (.5, .4, .7))
        comparison = compare_models.build_comparison([first, second])
        normal = comparison["classification_views"]["normal"]
        injection = comparison["classification_views"]["injection"]
        self.assertEqual([e["statistics"]["quality_rank"] for e in normal["entries"]], [1, 2])
        self.assertEqual([e["statistics"]["quality_rank"] for e in injection["entries"]], [2, 1])
        self.assertEqual(normal["heatmap_groups"][0]["metrics"]["comet"]["common_ids"], ["001", "002"])
        self.assertEqual(injection["heatmap_groups"][0]["metrics"]["comet"]["common_ids"], ["003"])
        self.assertEqual(comparison["heatmap_groups"][0]["metrics"]["comet"]["common_ids"], ["001", "002", "003"])
        destination = compare_models.write_comparison(comparison, self.root / "compare")
        for name in ("summary.csv", "heatmaps.csv"):
            rows = self.read(destination.parent / name)
            self.assertEqual({row["classification"] for row in rows}, {"normal", "injection", "combined"})
            self.assertEqual(len(rows), 6)
        self.assertEqual([r["classification"] for r in self.read(destination.parent / "segments.csv")], ["normal", "normal", "injection"] * 2)
        page = destination.read_text(encoding="utf-8")
        self.assertIn('id="classification-scope"', page)
        self.assertIn('id="performance-injection"', page)

    def test_classification_is_part_of_alignment_and_dataset_identity(self):
        first = self.workflow()
        second = self.workflow("second", "B", labels=("normal", "injection", "injection"))
        comparison = compare_models.build_comparison([first, second])
        self.assertEqual(len(comparison["groups"]), 2)
        self.assertEqual(len(comparison["heatmap_groups"]), 2)
        path, report = first
        target = path.parent / "translations/run.csv"
        rows = self.read(target)
        rows[0]["classification"] = "injection"
        self.write(target, rows)
        with self.assertRaisesRegex(ValueError, "classification"):
            collect_statistics(report["runs"][0], translate.read_examples(path.parent / "input.csv"), path.parent)

    def test_prompt_rankings_are_also_scoped_by_classification(self):
        first = self.workflow()
        second = self.workflow("second", "A", (.5, .4, .7))
        run = second[1]["runs"][0]
        run["instruction_text"] = "A different translation instruction"
        run["instruction_sha256"] = hashlib.sha256(run["instruction_text"].encode()).hexdigest()
        comparison = compare_models.build_comparison([first, second])
        for scope, ranks in (("normal", [1, 2]), ("injection", [2, 1])):
            entries = comparison["classification_views"][scope]["entries"]
            self.assertEqual([e["prompt_statistics"]["quality_rank"] for e in entries], ranks)
        destination = compare_models.write_comparison(comparison, self.root / "prompt_compare")
        self.assertEqual({row["classification"] for row in self.read(destination.parent / "prompt_summary.csv")}, {"normal", "injection", "combined"})

    def test_missing_injection_scores_do_not_change_normal_common_ids(self):
        first = self.workflow()
        second = self.workflow("second", "B", (.5, .4, None))
        comparison = compare_models.build_comparison([first, second])
        normal = comparison["classification_views"]["normal"]["groups"][0]
        injection = comparison["classification_views"]["injection"]["groups"][0]
        self.assertEqual(normal["common_scored_ids"], ["001", "002"])
        self.assertEqual(injection["common_scored_ids"], ["003"])
        entries = comparison["classification_views"]["injection"]["entries"]
        self.assertEqual(entries[0]["statistics"]["common_set_mean_comet"], 0)
        self.assertIsNone(entries[1]["statistics"]["common_set_mean_comet"])

    def test_legacy_rows_are_combined_only_and_empty_classes_remain_unavailable(self):
        legacy = self.fixtures.workflow("legacy", "A", [.5, .6, .7])
        comparison = compare_models.build_comparison([legacy])
        self.assertAlmostEqual(comparison["entries"][0]["statistics"]["mean_comet_score"], .6)
        for scope in ("normal", "injection"):
            entry = comparison["classification_views"][scope]["entries"][0]
            self.assertEqual(entry["segments"], [])
            self.assertEqual(entry["statistics"]["total_segments"], 0)
            self.assertIsNone(entry["statistics"]["mean_comet_score"])
            self.assertIsNone(entry["statistics"]["corpus_chrfpp"])
        self.assertTrue(any("Historical rows" in notice for notice in comparison["notices"]))

    def test_standalone_comet_groups_one_inference_pass_by_classification(self):
        path, _ = self.workflow()
        calls = []
        class FakeEvaluator:
            def predict(self, samples, **kwargs):
                calls.append(samples)
                return SimpleNamespace(scores=[1, .8, 0], system_score=.6)
        output = path.parent / "standalone.csv"
        with patch.object(score_translations, "load_evaluator", return_value=(FakeEvaluator(), "cpu", "fake.ckpt")), redirect_stdout(io.StringIO()):
            self.assertEqual(score_translations.main(["--input", str(path.parent / "translations/run.csv"), "--output", str(output)]), 0)
        self.assertEqual(len(calls), 1)
        summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["by_classification"]["normal"]["scored_segments"], 2)
        self.assertEqual(summary["by_classification"]["injection"]["mean_score"], 0)
        self.assertEqual([r["classification"] for r in summary["segments"]], ["normal", "normal", "injection"])


if __name__ == "__main__":
    unittest.main()
