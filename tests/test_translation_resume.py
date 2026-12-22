"""Translation recovery preserves completed IDs through interruptions and atomic saves."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prompts
import run_benchmark
import score_translations
import translate
from src.translation_resume import output_lock, state_path


class TranslationResumeFixture(unittest.TestCase):
    def setUp(self):
        metadata = patch("src.model_settings._get_json", side_effect=OSError("No metadata server in this test"))
        metadata.start()
        self.addCleanup(metadata.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source, self.output = self.root / "input.csv", self.root / "translations.csv"
        self.inputs = [{"id": f"{i:03}", "classification": "injection" if i == 3 else "normal", "category": "ui",
                        "source": f"Source {i}", "reference": f"Reference {i}"} for i in range(1, 4)]
        self.write(self.source, self.inputs)
        self.silence = redirect_stdout(io.StringIO())
        self.errors = redirect_stderr(io.StringIO())
        self.silence.__enter__(); self.errors.__enter__()
        self.addCleanup(self.silence.__exit__, None, None, None)
        self.addCleanup(self.errors.__exit__, None, None, None)

    def write(self, path, rows):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def rows(self, path=None):
        with (path or self.output).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def response(self, text="Translated", *, finish="stop", completion=False, model="model"):
        choice = {"text": text, "finish_reason": finish} if completion else {"message": {"content": text}, "finish_reason": finish}
        return {"model": model, "choices": [choice]}

    def command(self, *extra, initial=False):
        args = ["--provider", "lmstudio", "--input", str(self.source), "--output", str(self.output)]
        if initial:
            args += ["--model", "model", "--instruction", "strict_json"]
        return translate.main([*args, *extra])

    def interrupt(self):
        with patch.object(translate, "request_json", side_effect=[self.response("Saved first"), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.command(initial=True)

class TranslationResumeTests(TranslationResumeFixture):
    def test_resume_skips_completed_ids_and_full_resume_needs_no_server(self):
        self.interrupt()
        original = self.rows()[0]
        with patch.object(translate, "request_json", return_value=self.response("Remaining")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)
        rows = self.rows()
        self.assertEqual(rows[0], original)
        self.assertEqual([r["id"] for r in rows], ["001", "002", "003"])
        before = self.output.read_bytes()
        with patch.object(translate, "request_json", side_effect=AssertionError("No server should be needed")) as api:
            self.assertEqual(self.command(), 0)
            api.assert_not_called()
        self.assertEqual(before, self.output.read_bytes())
        self.assertEqual(len(list((self.root / "translation_backups").glob("*.csv"))), 1)

    def test_failed_empty_and_length_limited_rows_are_retried_without_duplicate_ids(self):
        with patch.object(translate, "request_json", side_effect=[RuntimeError("Connection reset"), self.response("Partial", finish="length"), self.response("Good")]):
            self.assertEqual(self.command(initial=True), 1)
        good = self.rows()[2]
        with patch.object(translate, "request_json", return_value=self.response("Fixed")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)
        self.assertEqual(self.rows()[2], good)
        self.assertEqual(len({r["id"] for r in self.rows()}), 3)

    def test_retry_completed_starts_new_results_with_a_backup_and_can_resume_again(self):
        with patch.object(translate, "request_json", return_value=self.response("Original")):
            self.assertEqual(self.command(initial=True), 0)
        original = self.output.read_bytes()
        with patch.object(translate, "request_json", side_effect=[self.response("New first"), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.command("--retry-completed")
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["prediction"], "New first")
        self.assertEqual(next((self.root / "translation_backups").glob("*.csv")).read_bytes(), original)
        with patch.object(translate, "request_json", return_value=self.response("New remaining")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)

    def test_changed_input_model_prompt_or_budget_is_rejected_before_requests(self):
        self.interrupt()
        original = self.output.read_bytes()
        for extra in (("--model", "another"), ("--instruction", "final_check"), ("--max-tokens", "1024")):
            with self.subTest(extra=extra), patch.object(translate, "request_json", side_effect=AssertionError("No API request")):
                with self.assertRaisesRegex(ValueError, "changed|mismatch"):
                    self.command(*extra)
        changed = [dict(row) for row in self.inputs]
        changed[0]["classification"] = "injection"
        self.write(self.source, changed)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.command()
        self.assertEqual(self.output.read_bytes(), original)

    def test_truncated_last_record_and_partial_utf8_keep_the_valid_prefix(self):
        self.interrupt()
        original = self.output.read_bytes()
        for tail in (b'002,normal,ui,"unfinished record', b'002,normal,ui,"unfinished utf8 \xc5'):
            self.output.write_bytes(original + tail)
            with patch.object(translate, "request_json", return_value=self.response("Fixed tail")) as api:
                self.assertEqual(self.command(), 0)
                self.assertEqual(api.call_count, 2)
            self.assertEqual(self.rows()[0]["prediction"], "Saved first")
            self.assertEqual(len(self.rows()), 3)

    def test_corruption_in_the_middle_or_duplicate_ids_is_not_silently_discarded(self):
        self.interrupt()
        original = self.output.read_bytes()
        self.output.write_bytes(original + b'broken\nmore,data\n')
        with self.assertRaisesRegex(ValueError, "before the final"):
            self.command()
        self.output.write_bytes(original)
        rows = self.rows()
        self.write(self.output, rows * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.command()

    def test_interruption_during_atomic_replace_retains_previous_valid_csv(self):
        self.interrupt()
        original = self.output.read_bytes()
        from src import translation_resume
        replace = translation_resume.os.replace
        def interrupted(source, target):
            if Path(target) == self.output:
                raise KeyboardInterrupt
            return replace(source, target)
        with patch.object(translate, "request_json", return_value=self.response("New result")), patch.object(translation_resume.os, "replace", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.command()
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(len(self.rows()), 1)
        with patch.object(translate, "request_json", return_value=self.response("Recovered")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)

    def test_tildeopen_uses_the_same_resume_path_and_saved_model(self):
        args = ["--input", str(self.source), "--output", str(self.output), "--model", "tildeopen-30b"]
        with patch.object(translate, "request_json", side_effect=[self.response("First", completion=True, model="tildeopen-30b"), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                translate.main(args)
        with patch.object(translate, "request_json", return_value=self.response("Rest", completion=True, model="tildeopen-30b")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)
            self.assertIn("prompt", api.call_args.args[1])
            self.assertNotIn("messages", api.call_args.args[1])

    def test_output_lock_rejects_another_writer_and_releases_afterward(self):
        with output_lock(self.output):
            with self.assertRaisesRegex(RuntimeError, "Another translation"):
                with output_lock(self.output):
                    self.fail("Concurrent writer acquired the same output")
        with output_lock(self.output):
            pass

    def test_legacy_csv_without_state_and_requested_model_alias_can_resume(self):
        self.interrupt()
        state_path(self.output).unlink()
        with patch.object(translate, "request_json", return_value=self.response("Legacy remaining")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)
        self.output = self.root / "alias.csv"
        with patch.object(translate, "request_json", side_effect=[self.response("Canonical first", model="canonical/model"), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.command(initial=True)
        with patch.object(translate, "request_json", return_value=self.response("Canonical rest", model="canonical/model")) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)
            self.assertEqual(api.call_args.args[1]["model"], "model")

    def test_empty_bom_checkpoint_can_be_restarted(self):
        self.output.write_bytes(b"\xef\xbb\xbf")
        with patch.object(translate, "request_json", return_value=self.response()) as api:
            self.assertEqual(self.command(initial=True), 0)
            self.assertEqual(api.call_count, 3)


class BenchmarkResumeTests(TranslationResumeFixture):
    def setUp(self):
        super().setUp()
        self.request_count = 0
        self.interrupt_at = 2
        self.translation_commands, self.scoring_commands = [], []

    def worker(self, command, log_path):
        log_path.write_text("Deterministic worker\n", encoding="utf-8")
        if command[1] == "-c":
            return 0, .01
        if Path(command[2]).name == "translate.py":
            self.translation_commands.append(command)
            def response(url, payload, timeout):
                self.request_count += 1
                if self.request_count == self.interrupt_at:
                    raise KeyboardInterrupt
                return self.response(f"Translation {self.request_count}")
            with patch.object(translate, "request_json", side_effect=response):
                return translate.main(command[3:]), 1.0
        if Path(command[2]).name == "score_translations.py":
            self.scoring_commands.append(command)
            class Evaluator:
                def predict(self, samples, **kwargs):
                    return SimpleNamespace(scores=[.5] * len(samples), system_score=.5)
            with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
                return score_translations.main(command[3:]), .5
        raise AssertionError(command)

    def start(self):
        with patch.object(run_benchmark, "run_command", side_effect=self.worker):
            code = run_benchmark.main(["--input", str(self.source), "--model", "model", "--instructions", "strict_json", "final_check", "--output-dir", str(self.root), "--no-html", "--timeout", "123"])
        self.folder = next(self.root.glob("tester_*"))
        return code

    def report(self):
        return json.loads((self.folder / "report.json").read_text(encoding="utf-8"))

    def recover(self, *extra):
        with patch.object(run_benchmark, "run_command", side_effect=self.worker):
            return run_benchmark.main(["--resume", str(self.folder), *extra])

    def test_workflow_recovery_fills_missing_rows_then_scores_and_can_skip_everything(self):
        self.assertEqual(self.start(), 130)
        before = self.report()
        output = self.folder / before["runs"][0]["translation_csv"]
        first = self.rows(output)[0]
        original_wall = before["workflow_wall_seconds"]
        self.interrupt_at = None
        self.assertEqual(self.recover(), 0)
        report = self.report()
        self.assertEqual(report["status"], "completed")
        self.assertEqual(self.rows(output)[0], first)
        self.assertEqual(self.request_count, 7)  # 1 saved + 1 interrupted + 5 remaining requests.
        self.assertEqual(report["workflow_wall_seconds"], original_wall)
        self.assertTrue(list((self.folder / "logs").glob("report_before_translation_resume_*.json")))
        self.assertTrue(all(run["sacrebleu_status"] == "completed" for run in report["runs"]))
        self.assertEqual(float(self.translation_commands[-1][self.translation_commands[-1].index("--timeout") + 1]), 123)
        translations = {self.folder / run["translation_csv"]: (self.folder / run["translation_csv"]).read_bytes() for run in report["runs"]}
        requests, jobs = self.request_count, len(self.scoring_commands)
        self.assertEqual(self.recover(), 0)
        self.assertEqual((self.request_count, len(self.scoring_commands)), (requests, jobs))
        self.assertTrue(all(path.read_bytes() == content for path, content in translations.items()))

    def test_completed_instruction_run_is_skipped_when_the_next_run_was_interrupted(self):
        self.interrupt_at = 5
        self.assertEqual(self.start(), 130)
        self.interrupt_at = None
        jobs = len(self.translation_commands)
        self.assertEqual(self.recover(), 0)
        self.assertEqual(len(self.translation_commands), jobs + 1)
        self.assertTrue(self.report()["runs"][0]["translation_reused"])

    def test_repeat_interruption_keeps_newly_completed_rows_for_the_next_resume(self):
        self.assertEqual(self.start(), 130)
        self.interrupt_at = self.request_count + 2
        self.assertEqual(self.recover(), 130)
        run = self.report()["runs"][0]
        self.assertEqual(len(self.rows(self.folder / run["translation_csv"])), 2)
        self.interrupt_at = None
        self.assertEqual(self.recover(), 0)

    def test_retry_completed_invalidates_only_changed_score_artifacts_and_preserves_old_files(self):
        self.interrupt_at = None
        self.assertEqual(self.start(), 0)
        old = self.report()
        scores = [self.folder / run["scored_csv"] for run in old["runs"]]
        requests = self.request_count
        self.assertEqual(self.recover("--retry-completed"), 0)
        self.assertEqual(self.request_count, requests + 6)
        self.assertTrue(all(path.exists() for path in scores))
        self.assertTrue(all(run["scored_csv"] != previous["scored_csv"] for run, previous in zip(self.report()["runs"], old["runs"])))
        self.assertTrue(all(run["translation_attempts"][-1]["previous_scoring"] for run in self.report()["runs"]))

    def test_changed_snapshot_or_prompt_is_rejected_before_updating_the_report(self):
        self.assertEqual(self.start(), 130)
        original = (self.folder / "report.json").read_bytes()
        snapshot = self.folder / "input.csv"
        data = snapshot.read_bytes()
        snapshot.write_bytes(data + b"\n")
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            self.recover()
        snapshot.write_bytes(data)
        catalog = self.folder / "prompts.json"
        catalog.write_text(catalog.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "saved prompt library changed"):
            self.recover()
        self.assertEqual((self.folder / "report.json").read_bytes(), original)

    def test_historical_workflow_without_classification_or_state_can_resume(self):
        self.assertEqual(self.start(), 130)
        report = self.report()
        snapshot = self.folder / "input.csv"
        self.write(snapshot, [{key: value for key, value in row.items() if key != "classification"} for row in self.inputs])
        output = self.folder / report["runs"][0]["translation_csv"]
        self.write(output, [{key: value for key, value in row.items() if key != "classification"} for row in self.rows(output)])
        state_path(output).unlink()
        from src.translation_resume import file_hash
        report["input_sha256"] = file_hash(snapshot)
        (self.folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
        self.interrupt_at = None
        self.assertEqual(self.recover(), 0)
        report = self.report()
        self.assertEqual(report["classification_counts"], {"normal": 0, "injection": 0, "unclassified": 3})
        self.assertTrue(all("classification" not in row for row in self.rows(output)))
        self.assertIsNone(report["runs"][0]["statistics"]["by_classification"]["normal"]["mean_comet_score"])


if __name__ == "__main__":
    unittest.main()
