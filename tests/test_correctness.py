"""Regression checks that need neither a running LM Studio server nor COMET weights."""

import argparse
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

import score_translations
import translate as translation
import run_benchmark
from src.html_preservation import html_tag_sequence


class CsvValidationTests(unittest.TestCase):
    def test_all_readers_reject_structurally_invalid_csv(self):
        invalid = {
            "duplicate": "id,model,source,source,prediction,reference\n1,m,first,second,mt,ref\n",
            "extra": "id,model,source,prediction,reference\n1,m,source,mt,ref,extra\n",
            "missing": "id,model,source,prediction,reference\n1,m,source,mt\n",
            "unclosed_quote": 'id,model,source,prediction,reference\n1,m,"source,mt,ref\n',
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            for label, content in invalid.items():
                path.write_text(content, encoding="utf-8")
                for reader in (translation.read_examples, run_benchmark.read_csv, score_translations.read_results):
                    with self.subTest(case=label, reader=reader.__module__):
                        with self.assertRaises(ValueError):
                            reader(path)

    def test_dataset_keeps_leading_zeros_and_rejects_ambiguous_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text('id,source,reference\n001,"Hello, world",\n', encoding="utf-8-sig")
            rows = translation.read_examples(path)
            self.assertEqual(rows[0]["id"], "001")
            self.assertEqual(rows[0]["reference"], "")
            for identifiers in ("1,hello,ref\n1,world,ref\n", " 1,hello,ref\n"):
                path.write_text("id,source,reference\n" + identifiers, encoding="utf-8")
                with self.assertRaises(ValueError):
                    translation.read_examples(path)


class NetworkRecoveryTests(unittest.TestCase):
    def setUp(self):
        metadata = patch("src.model_settings._get_json", side_effect=OSError("No metadata server in this test"))
        metadata.start()
        self.addCleanup(metadata.stop)

    def test_connection_reset_records_error_and_continues_to_next_id(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "input.csv"
            output = folder / "output.csv"
            source.write_text("id,classification,category,source,reference\n001,normal,ui,Hello,Labas\n002,injection,ui,Thanks,Aciu\n", encoding="utf-8")
            args = argparse.Namespace(input=source, output=output, base_url="http://localhost:1234", max_tokens=256, timeout=1)
            response = io.BytesIO(json.dumps({
                "model": "model", "choices": [{"message": {"content": "Aciu"}, "finish_reason": "stop"}],
            }).encode())
            with patch.object(translation, "urlopen", side_effect=[ConnectionResetError("reset"), response]), redirect_stdout(io.StringIO()):
                code = translation.run_translations(args, "model", "chat", translation.build_request)
            with output.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(code, 1)
            self.assertEqual([row["id"] for row in rows], ["001", "002"])
            self.assertIn("reset", rows[0]["error"])
            self.assertEqual(rows[1]["error"], "")
            self.assertEqual(rows[1]["prediction"], "Aciu")

    def test_incomplete_response_is_a_recoverable_request_error(self):
        with patch.object(translation, "urlopen", side_effect=IncompleteRead(b"partial")):
            with self.assertRaises(RuntimeError):
                translation.request_json("http://localhost:1234")


class ResponseDiagnosticTests(unittest.TestCase):
    def setUp(self):
        metadata = patch("src.model_settings._get_json", side_effect=OSError("No metadata server in this test"))
        metadata.start()
        self.addCleanup(metadata.stop)

    def test_failed_responses_preserve_finish_reason_model_and_partial_output(self):
        cases = [
            ("chat", {"message": {"content": "", "reasoning_content": "Private test reasoning"}, "finish_reason": "length"}, "", "length"),
            ("chat", {"message": {"content": None}, "finish_reason": "stop"}, "", "stop"),
            ("chat", {"message": {"content": "Partial translation"}, "finish_reason": "length"}, "Partial translation", "length"),
            ("completion", {"text": "", "finish_reason": "length"}, "", "length"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "input.csv"
            source.write_text("id,classification,category,source,reference\n001,normal,ui,Hello,Labas\n", encoding="utf-8")
            for index, (prompt_format, choice, prediction, finish_reason) in enumerate(cases):
                with self.subTest(case=index, prompt_format=prompt_format):
                    output = folder / f"output_{index}.csv"
                    args = argparse.Namespace(input=source, output=output, base_url="http://localhost:1234", max_tokens=256, timeout=1)
                    response = {"model": "actual-server-model", "choices": [choice]}
                    with patch.object(translation, "request_json", return_value=response), redirect_stdout(io.StringIO()):
                        code = translation.run_translations(args, "requested-model", prompt_format, translation.build_request)
                    with output.open(encoding="utf-8-sig", newline="") as stream:
                        row = next(csv.DictReader(stream))
                    self.assertEqual(code, 1)
                    self.assertEqual(row["model"], "actual-server-model")
                    self.assertEqual(row["finish_reason"], finish_reason)
                    self.assertEqual(row["prediction"], prediction)
                    self.assertIn(repr(finish_reason), row["error"])
                    if not prediction and finish_reason == "length":
                        self.assertIn("max_tokens=256", row["error"])
                    if prompt_format == "chat" and choice["message"].get("reasoning_content"):
                        self.assertIn("Reasoning was returned without a final translation", row["error"])
                        self.assertNotIn("Private test reasoning", row["error"])


class HtmlPreservationTests(unittest.TestCase):
    def test_complete_attributes_are_compared(self):
        source = '<a title="x > y" href="/safe">Open</a>'
        translated = '<a title="x > y" href="/safe">Atverti</a>'
        modified = '<a title="x > z" href="/changed">Atverti</a>'
        self.assertEqual(html_tag_sequence(source), html_tag_sequence(translated))
        self.assertNotEqual(html_tag_sequence(source), html_tag_sequence(modified))

    def test_multiline_self_closing_and_exact_closing_tags(self):
        source = 'Text\r\n<A\n title="a > b">Open</A ><br />'
        self.assertEqual(html_tag_sequence(source), ['<A\n title="a > b">', '</A >', '<br />'])
        self.assertEqual(html_tag_sequence('<!-- <b>comment</b> --> Plain text'), [])


class ReportFinalizationTests(unittest.TestCase):
    def test_asset_copy_failure_is_recorded_and_reports_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            report = {"status": "completed", "model": "model", "input_file": "input.csv", "input_segments": 1, "runs": []}
            destination = folder / "html" / "report.html"
            with patch("export_html.export_report", return_value=(destination, 0, [])), patch("src.benchmark_runtime.shutil.copy2", side_effect=PermissionError("copy blocked")), redirect_stderr(io.StringIO()):
                successful = run_benchmark.finalize_reports(report, folder)
            self.assertFalse(successful)
            saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "partial")
            self.assertEqual(saved["html_export"]["status"], "failed")
            self.assertIn("copy blocked", saved["html_export"]["error"])
            self.assertTrue((folder / "summary.csv").is_file())
            self.assertIn("HTML export error", (folder / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
