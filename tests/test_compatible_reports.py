"""Sparse and nullable metadata must survive benchmark and comparison exports."""

import json
import re
import unittest
from html.parser import HTMLParser

import compare_models
import export_html
import test_classification as fixtures
from src.benchmark_reports import save_reports
from src.comparison_report import model_settings_catalog
from src.model_settings import settings_rows


class OverviewParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = self.cell = False
        self.rows, self.row = [], []

    def handle_starttag(self, tag, attrs):
        if tag == "table" and dict(attrs).get("id") == "model-settings-overview":
            self.active = True
        if self.active and tag == "tr":
            self.row = []
        if self.active and tag == "td":
            self.cell = True
            self.row.append("")

    def handle_endtag(self, tag):
        if tag == "td":
            self.cell = False
        if self.active and tag == "tr" and self.row:
            self.rows.append(self.row)
        if tag == "table":
            self.active = False

    def handle_data(self, data):
        if self.active and self.cell:
            self.row[-1] += data


class CompatibleReportTests(unittest.TestCase):
    def setUp(self):
        self.fixtures = fixtures.ClassificationTests()
        self.fixtures.setUp()
        self.addCleanup(self.fixtures.doCleanups)
        self.root = self.fixtures.root

    def entry(self, history):
        return {"id": "S01R01", "model": "sparse-model", "workflow": "workflow", "instruction_variant": "basic",
                "comparison_settings": {"max_tokens": 512, "temperature": 0, "seed": 42}, "model_settings": history}

    def overview(self, history):
        parser = OverviewParser()
        parser.feed(model_settings_catalog({"entries": [self.entry(history)]}))
        return parser.rows[0]

    def test_null_optional_snapshot_containers_do_not_crash_settings_tables(self):
        snapshots = [{}, {"server": None, "request": None},
                     {"server": {"model": None, "load_settings": None, "warnings": None},
                      "request": {"parameters": None}},
                     {"server": {"model": {"id": "sparse-model", "quantization": None, "max_context_length": None},
                                 "selected_instance": None}, "request": {"parameters": {}}}]
        for snapshot in snapshots:
            with self.subTest(snapshot=snapshot):
                self.assertTrue(settings_rows(snapshot))
                cells = self.overview({"snapshots": [snapshot]})
                self.assertEqual(cells[3:5], ["Unavailable / not reported"] * 2)

    def test_overview_uses_actual_completion_budget_and_does_not_invent_omitted_parameters(self):
        history = {"snapshots": [{"provider": "openai", "request": {"parameters": {"max_completion_tokens": 2048}},
                                   "server": {"model": {"id": "sparse-model"}, "status": "partial"}}]}
        cells = self.overview(history)
        self.assertEqual(cells[5:9], ["2048", "Not supplied", "Not supplied", "partial"])

    def test_missing_request_capture_uses_historical_settings_and_zero_values_survive(self):
        self.assertEqual(self.overview(None)[5:8], ["512", "0", "42"])
        self.assertEqual(self.overview({"snapshots": [{}]})[5:8], ["512", "0", "42"])
        history = {"snapshots": [{"request": {"parameters": {"temperature": 0, "seed": 0, "max_tokens": 256}}}]}
        self.assertEqual(self.overview(history)[5:8], ["256", "0", "0"])

    def test_null_histories_export_all_benchmark_and_comparison_formats(self):
        histories = [None, {"snapshots": None}, {"snapshots": []},
                     {"snapshots": [{"server": None, "request": None}]}]
        for index, history in enumerate(histories):
            with self.subTest(history=history):
                path, report = self.fixtures.workflow(name=f"workflow-{index}", model=f"Model-{index}")
                log = path.parent / report["runs"][0]["test_log"]
                log.parent.mkdir()
                log.write_text("Fixture translation log\n", encoding="utf-8")
                report["runs"][0]["model_settings"] = history
                save_reports(report, path.parent)
                destination, _, unavailable = export_html.export_report(path.parent / "report.md")
                self.assertEqual(unavailable, [])
                document = destination.read_text(encoding="utf-8")
                data = json.loads(re.search(r'<script id="benchmark-data" type="application/json">(.*?)</script>', document, re.S).group(1))
                self.assertEqual(data["entries"][0]["model_settings"], history)
                self.assertTrue((path.parent / "summary.csv").is_file())
                comparison = compare_models.build_comparison([(path, report)])
                output = compare_models.write_comparison(comparison, self.root / "comparisons")
                self.assertTrue(output.is_file())
                self.assertTrue(output.with_name("comparison.json").is_file())
                self.assertTrue(output.with_name("summary.csv").is_file())
                self.assertTrue(output.with_name("segments.csv").is_file())


if __name__ == "__main__":
    unittest.main()
