"""COMET recovery reuses complete outputs and never reruns translations."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import score_translations
import score_workflow
import translate as translation


class ScoreWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / "tester_example"
        self.folder.mkdir()
        (self.folder / "translations").mkdir()
        self.inputs = [
            {"id": "001", "category": "ui", "source": "Hello", "reference": "Labas"},
            {"id": "002", "category": "support", "source": "Thanks", "reference": "Aciu"},
        ]
        self.write_csv(self.folder / "input.csv", self.inputs)
        runs = []
        for index in (1, 2):
            name = f"translations/{index:02}_instruction.csv"
            rows = [{**row, "model": "model", "prediction": row["reference"], "finish_reason": "stop", "elapsed_seconds": "1", "error": ""} for row in self.inputs]
            self.write_csv(self.folder / name, rows)
            runs.append({"run_number": index, "model": "model", "instruction_variant": f"instruction_{index}",
                         "instruction_text": "Translate", "status": "translated", "translation_csv": name,
                         "test_log": f"logs/{index}.log", "test_exit_code": 0, "translation_wall_seconds": 2})
        report = {"model": "model", "status": "interrupted", "error": "Previous workflow interruption",
                  "runs": runs, "input_file": str(self.folder / "input.csv"), "input_segments": 2,
                  "input_sha256": hashlib.sha256((self.folder / "input.csv").read_bytes()).hexdigest(),
                  "comet_model": score_translations.DEFAULT_MODEL, "comet_device_requested": "cpu", "comet_batch_size": 2,
                  "comet_offline": True, "html_enabled": False, "workflow_wall_seconds": 10}
        self.path = self.folder / "report.json"
        self.path.write_text(json.dumps(report), encoding="utf-8")
        self.commands = []

    def write_csv(self, path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def report(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def worker(self, command, log_path):
        self.commands.append(command)
        self.assertEqual(Path(command[2]).name, "score_translations.py")
        log_path.write_text("Fake COMET worker\n", encoding="utf-8")
        device = command[command.index("--device") + 1]
        device = "cpu" if device == "auto" else device
        class FakeEvaluator:
            def predict(self, samples, **kwargs):
                return SimpleNamespace(scores=[.5 + index * .1 for index in range(len(samples))], system_score=.55)
        with patch.object(score_translations, "load_evaluator", return_value=(FakeEvaluator(), device, "fake.ckpt")):
            return score_translations.main(command[3:]), .25

    def resume(self, worker=None, **options):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch.object(translation, "request_json", side_effect=AssertionError("Translation must not run")):
            return score_workflow.resume_workflow(self.folder, command_runner=worker or self.worker, **options)

    def test_missed_scoring_is_recovered_and_reports_are_refreshed(self):
        original = self.path.read_bytes()
        translations = {path: path.read_bytes() for path in (self.folder / "translations").glob("*.csv")}
        self.assertEqual(self.resume(create_html=True), 0)
        report = self.report()
        self.assertEqual(report["status"], "completed")
        self.assertNotIn("error", report)
        self.assertEqual(report["workflow_wall_seconds"], 10)
        self.assertEqual(report["common_scored_ids"], ["001", "002"])
        self.assertEqual(report["comet_attempts"][-1]["scored_runs"], [1, 2])
        self.assertEqual(len(self.commands), 1)
        for run in report["runs"]:
            self.assertEqual(run["statistics"]["scored_segments"], 2)
            self.assertEqual([row["id"] for row in run["segments"]], ["001", "002"])
        for path, content in translations.items():
            self.assertEqual(path.read_bytes(), content)
        backup = next((self.folder / "logs").glob("report_before_scoring_*.json"))
        self.assertEqual(backup.read_bytes(), original)
        html_path = self.folder / report["html_export"]["path"]
        self.assertTrue(html_path.is_file())
        self.assertEqual(json.loads((html_path.parent / "assets/report.json").read_text(encoding="utf-8")), report)
        self.assertTrue((self.folder / "summary.csv").is_file())

    def test_interruption_retains_first_output_and_retry_scores_only_remaining_file(self):
        def interrupted_worker(command, log_path):
            self.commands.append(command)
            log_path.write_text("Interrupted fake worker\n", encoding="utf-8")
            class InterruptedEvaluator:
                calls = 0
                def predict(self, samples, **kwargs):
                    self.calls += 1
                    if self.calls == 2:
                        raise KeyboardInterrupt
                    return SimpleNamespace(scores=[.5, .6], system_score=.55)
            with patch.object(score_translations, "load_evaluator", return_value=(InterruptedEvaluator(), "cpu", "fake.ckpt")):
                return score_translations.main(command[3:]), .25
        self.assertEqual(self.resume(interrupted_worker), 130)
        interrupted = self.report()
        self.assertEqual(interrupted["status"], "interrupted")
        self.assertEqual(interrupted["runs"][0]["status"], "completed")
        self.assertEqual(interrupted["runs"][1]["status"], "scoring_interrupted")
        first_output = self.folder / interrupted["runs"][0]["scored_csv"]
        first_bytes = first_output.read_bytes()
        self.assertEqual(self.resume(), 0)
        report = self.report()
        self.assertEqual(report["comet_attempts"][-1]["reused_runs"], [1])
        self.assertEqual(report["comet_attempts"][-1]["scored_runs"], [2])
        command = self.commands[-1]
        self.assertEqual(command[command.index("--input") + 1:command.index("--output-dir")], [str(self.folder / "translations/02_instruction.csv")])
        self.assertEqual(first_output.read_bytes(), first_bytes)
        def unexpected_worker(*args):
            raise AssertionError("Cached scores must be reused")
        self.assertEqual(self.resume(unexpected_worker), 0)
        self.assertEqual(self.report()["comet_attempts"][-1]["reused_runs"], [1, 2])

    def test_changed_predictions_invalidate_only_that_runs_scores(self):
        self.assertEqual(self.resume(), 0)
        old_output = self.folder / self.report()["runs"][0]["scored_csv"]
        old_bytes = old_output.read_bytes()
        translation_path = self.folder / "translations/01_instruction.csv"
        with translation_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["prediction"] = "Changed prediction"
        self.write_csv(translation_path, rows)
        self.assertEqual(self.resume(), 0)
        attempt = self.report()["comet_attempts"][-1]
        self.assertEqual(attempt["scored_runs"], [1])
        self.assertEqual(attempt["reused_runs"], [2])
        self.assertEqual(old_output.read_bytes(), old_bytes)

    def test_corrupted_output_is_rescored_even_when_its_input_hash_matches(self):
        self.assertEqual(self.resume(), 0)
        score_path = self.folder / self.report()["runs"][0]["scored_csv"]
        with score_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0]["comet_score"] = ".99"
        self.write_csv(score_path, rows)
        self.assertEqual(self.resume(), 0)
        attempt = self.report()["comet_attempts"][-1]
        self.assertEqual(attempt["scored_runs"], [1])
        self.assertEqual(attempt["reused_runs"], [2])
        self.assertTrue(any("CSV/summary score mismatch" in item["error"] for item in attempt["ignored_outputs"]))

    def test_broken_summary_is_ignored_and_its_orphan_csv_is_not_reused(self):
        self.assertEqual(self.resume(), 0)
        summary_path = self.folder / self.report()["runs"][0]["comet_summary"]
        summary_path.write_text('{"incomplete":', encoding="utf-8")
        self.assertEqual(self.resume(), 0)
        attempt = self.report()["comet_attempts"][-1]
        self.assertEqual(attempt["scored_runs"], [1])
        self.assertEqual(attempt["reused_runs"], [2])

    def test_force_and_checkpoint_override_preserve_old_outputs(self):
        self.assertEqual(self.resume(), 0)
        previous = {self.folder / run["scored_csv"] for run in self.report()["runs"]}
        self.assertEqual(self.resume(model="another-checkpoint", device="cuda", batch_size=1), 0)
        report = self.report()
        self.assertEqual(report["comet_model"], "another-checkpoint")
        self.assertEqual(report["comet_device_requested"], "cuda")
        self.assertEqual(report["comet_attempts"][-1]["scored_runs"], [1, 2])
        self.assertTrue(all(path.is_file() for path in previous))
        self.assertEqual(self.resume(force=True), 0)
        self.assertEqual(self.report()["comet_attempts"][-1]["reused_runs"], [])

    def test_modified_snapshot_is_rejected_before_updating_report(self):
        original = self.path.read_bytes()
        (self.folder / "input.csv").write_text("id,source,reference\n001,Changed,Changed\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.resume()
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.commands, [])

    def test_recovery_does_not_mix_checkpoint_revisions_with_reused_scores(self):
        self.assertEqual(self.resume(), 0)
        original = self.report()
        second_summary = self.folder / original["runs"][1]["comet_summary"]
        second_summary.write_text('{"incomplete":', encoding="utf-8")
        def changed_checkpoint_worker(command, log_path):
            result = self.worker(command, log_path)
            output = Path(command[command.index("--output-dir") + 1])
            for path in output.glob("*.summary.json"):
                summary = json.loads(path.read_text(encoding="utf-8"))
                summary["checkpoint"] = "different-checkpoint.ckpt"
                path.write_text(json.dumps(summary), encoding="utf-8")
            return result
        self.assertEqual(self.resume(changed_checkpoint_worker), 1)
        report = self.report()
        self.assertEqual(report["runs"][0]["status"], "completed")
        self.assertEqual(report["runs"][1]["status"], "scoring_failed")
        self.assertTrue(any("checkpoint revision/path differs" in item["error"] for item in report["comet_attempts"][-1]["ignored_outputs"]))
        self.assertEqual(self.resume(changed_checkpoint_worker, force=True), 0)


if __name__ == "__main__":
    unittest.main()
