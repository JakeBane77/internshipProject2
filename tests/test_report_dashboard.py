"""The review interface must use saved data, shared sets and safe source text."""

import copy
import json
import re
import unittest
from pathlib import Path

import compare_models
import export_html
import test_classification as classified_fixtures
from src.benchmark_reports import save_reports
from src.report_dashboard import benchmark_review_data, json_data


class ReviewDashboardTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = classified_fixtures.ClassificationTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)
        self.root = self.fixtures.root

    def test_single_report_uses_actual_classifications_scores_and_source_text(self):
        path, report = self.fixtures.workflow(model="A custom model", scores=(1, .8, 0))
        original = copy.deepcopy(report)
        data = benchmark_review_data(report, path.parent)
        self.assertEqual(report, original)
        self.assertEqual(data["entries"][0]["model"], "A custom model")
        self.assertEqual(data["entries"][0]["segments"][0]["source"], "Hello 1")
        self.assertAlmostEqual(data["heatmap_groups"][0]["metrics"]["comet"]["values"]["R01"], .6)
        normal = data["classification_views"]["normal"]
        injection = data["classification_views"]["injection"]
        self.assertEqual(normal["heatmap_groups"][0]["total_segments"], 2)
        self.assertEqual(injection["heatmap_groups"][0]["total_segments"], 1)
        self.assertAlmostEqual(normal["heatmap_groups"][0]["metrics"]["comet"]["values"]["R01"], .9)
        self.assertEqual(injection["heatmap_groups"][0]["metrics"]["comet"]["values"]["R01"], 0)
        self.assertEqual(data["heatmap_groups"][0]["metrics"]["execution_time"]["common_ids"], ["001", "002", "003"])
        comparison = compare_models.build_comparison([(path, report)])
        self.assertEqual(data["heatmap_groups"][0]["dataset"], comparison["heatmap_groups"][0]["dataset"])

    def test_changing_saved_measurements_changes_dashboard_values(self):
        path, report = self.fixtures.workflow()
        initial = benchmark_review_data(report, path.parent)
        report["runs"][0]["segments"][0]["comet_score"] = -.1
        changed = benchmark_review_data(report, path.parent)
        before = initial["heatmap_groups"][0]["metrics"]["comet"]["values"]["R01"]
        after = changed["heatmap_groups"][0]["metrics"]["comet"]["values"]["R01"]
        self.assertNotEqual(before, after)
        self.assertAlmostEqual(after, (-.1 + .8 + 0) / 3)

    def test_legacy_sources_are_hydrated_only_from_matching_input_snapshot(self):
        path, report = self.fixtures.workflow()
        for segment in report["runs"][0]["segments"]:
            segment.pop("source")
        data = benchmark_review_data(report, path.parent)
        self.assertEqual(data["entries"][0]["segments"][0]["source"], "Hello 1")
        snapshot = path.parent / "input.csv"
        snapshot.write_text(snapshot.read_text(encoding="utf-8-sig").replace("Hello", "Changed"), encoding="utf-8")
        data = benchmark_review_data(report, path.parent)
        self.assertNotIn("source", data["entries"][0]["segments"][0])
        self.assertTrue(data["notices"])

    def test_historical_unlabeled_sources_are_combined_only(self):
        path, report = self.fixtures.fixtures.workflow("legacy", "Legacy model", [.3, .5, .7])
        from src.benchmark_runtime import collect_statistics
        collect_statistics(report["runs"][0], compare_models.read_examples(path.parent / "input.csv"), path.parent)
        data = benchmark_review_data(report, path.parent)
        self.assertEqual(data["heatmap_groups"][0]["total_segments"], 3)
        for scope in ("normal", "injection"):
            group = data["classification_views"][scope]["heatmap_groups"][0]
            self.assertEqual(group["total_segments"], 0)
            self.assertIsNone(group["metrics"]["comet"]["values"]["R01"])

    def test_failed_pending_run_still_exposes_actual_sources_and_no_quality_score(self):
        path, report = self.fixtures.workflow()
        report["runs"][0].pop("segments")
        report["runs"][0]["statistics"] = {}
        data = benchmark_review_data(report, path.parent)
        self.assertEqual(len(data["entries"][0]["segments"]), 3)
        self.assertFalse(any(s["successful"] for s in data["entries"][0]["segments"]))
        self.assertIsNone(data["heatmap_groups"][0]["metrics"]["comet"]["values"]["R01"])

    def test_portable_single_html_embeds_actual_snapshot_and_preserves_safe_source_text(self):
        path, report = self.fixtures.workflow(model="A unique test model")
        malicious = "<script>window.injected=true</script> & {name}"
        report["runs"][0]["segments"][0]["source"] = malicious
        save_reports(report, path.parent)
        destination, _, unavailable = export_html.export_report(path.parent / "report.md")
        content = destination.read_text(encoding="utf-8")
        payload = re.search(r'<script id="benchmark-data" type="application/json">(.*?)</script>', content, re.S).group(1)
        data = json.loads(payload)
        self.assertEqual(data["entries"][0]["model"], "A unique test model")
        self.assertEqual(data["entries"][0]["segments"][0]["source"], malicious)
        self.assertNotIn(malicious, content)
        self.assertIn('id="review-dashboard"', content)
        self.assertIn('id="detailed-statistics"', content)
        self.assertIn('id="report-content"', content)
        self.assertTrue((destination.parent / "assets" / "report.json").is_file())
        self.assertTrue((destination.parent / "assets" / "input.csv").is_file())

    def test_comparison_keeps_all_experiment_cohorts_and_actual_translation_examples(self):
        first = self.fixtures.workflow(name="a", model="A")
        second = self.fixtures.workflow(name="b", model="B")
        second[1]["max_tokens"] = 256
        second[1]["seed"] = None
        report = compare_models.build_comparison([first, second])
        destination = compare_models.write_comparison(report, self.root / "compared")
        content = destination.read_text(encoding="utf-8")
        payload = re.search(r'<script id="comparison-data" type="application/json">(.*?)</script>', content, re.S).group(1)
        data = json.loads(payload)
        self.assertEqual(len(data["heatmap_groups"]), 2)
        self.assertEqual({e["model"] for e in data["entries"]}, {"A", "B"})
        self.assertEqual(data["entries"][0]["segments"][0]["source"], "Hello 1")
        self.assertEqual(data["entries"][0]["segments"][0]["reference"], first[1]["runs"][0]["segments"][0]["reference"])

    def test_json_data_cannot_close_the_script_element(self):
        value = {"source": "</script><script>alert(1)</script>&\u2028"}
        encoded = json_data(value)
        self.assertNotIn("</script>", encoded)
        self.assertEqual(json.loads(encoded), value)

    def test_generic_markdown_export_remains_available(self):
        source = self.root / "notes.md"
        source.write_text("# Notes\n\nOrdinary Markdown document.\n", encoding="utf-8")
        destination, _, _ = export_html.export_report(source)
        self.assertIn("Ordinary Markdown document.", destination.read_text(encoding="utf-8"))
        self.assertNotIn('id="review-dashboard"', destination.read_text(encoding="utf-8"))

    def test_nested_workflow_can_export_long_scoring_artifact_names_on_windows(self):
        folder = self.root / ("workflow_" + "x" * max(1, 114 - len(str(self.root.resolve())) - 10))
        relative = Path("comet/scoring_20261218_130257_486124/01_injection_resistant_comet_20261218_130257_670027.summary.json")
        artifact = folder / relative
        artifact.parent.mkdir(parents=True)
        artifact.write_text('{"score": 0.5}', encoding="utf-8")
        source = folder / "report.md"
        source.write_text(f"# Nested workflow\n\n[COMET summary]({relative.as_posix()})\n", encoding="utf-8")
        destination, _, unavailable = export_html.export_report(source)
        self.assertEqual(unavailable, [])
        self.assertEqual((destination.parent / "assets" / relative).read_bytes(), artifact.read_bytes())
