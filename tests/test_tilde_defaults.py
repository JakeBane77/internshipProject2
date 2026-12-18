"""Default benchmark instruction selection must follow the loaded translation model."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_benchmark
import score_translations
import translate
import test_translation_resume as fixtures


class TildeDefaultTests(fixtures.TranslationResumeFixture):
    def worker(self, command, log_path):
        log_path.write_text("Default instruction test\n", encoding="utf-8")
        if command[1] == "-c":
            return 0, .01
        if Path(command[2]).name == "translate.py":
            def response(url, payload, timeout):
                if translate.is_tildeopen_model(self.model):
                    self.assertTrue(url.endswith("/v1/completions"))
                    self.assertNotIn("messages", payload)
                    self.assertEqual(payload["seed"], 42)
                    self.assertEqual(payload["max_tokens"], 512)
                    self.assertEqual(payload["stop"], ["\n"])
                    return self.response("Translation", model=self.model, completion=True)
                self.assertTrue(url.endswith("/v1/chat/completions"))
                return self.response("Translation", model=self.model)
            with patch.object(translate, "request_json", side_effect=response):
                return translate.main(command[3:]), 1.0
        class Evaluator:
            def predict(self, samples, **kwargs):
                return SimpleNamespace(scores=[.5]*len(samples), system_score=.5)
        with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
            return score_translations.main(command[3:]), .5

    def test_loaded_tilde_automatically_uses_reference_template_without_instruction_option(self):
        self.model = "tildeai_tildeopen-30b"
        with patch.object(translate, "loaded_model", return_value=self.model), patch.object(run_benchmark, "run_command", side_effect=self.worker):
            self.assertEqual(run_benchmark.main(["--input", str(self.source), "--output-dir", str(self.root), "--no-html"]), 0)
        folder = next(self.root.glob("tester_*"))
        report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "completed")
        self.assertEqual(len(report["runs"]), 1)
        self.assertEqual(report["runs"][0]["requested_instruction"], "TILDEOPEN_PROMPT_TEMPLATE")
        self.assertEqual(report["runs"][0]["instruction_variant"], "tildeopen_reference")
        self.assertEqual(report["prompt_format"], "completion")

    def test_other_loaded_models_keep_the_configured_default_instruction_sequence(self):
        self.model = "qwen/qwen3-4b"
        with patch.object(translate, "loaded_model", return_value=self.model), patch.object(run_benchmark, "run_command", side_effect=self.worker):
            self.assertEqual(run_benchmark.main(["--input", str(self.source), "--output-dir", str(self.root), "--no-html"]), 0)
        folder = next(self.root.glob("tester_*"))
        report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
        self.assertEqual([run["requested_instruction"] for run in report["runs"]], list(run_benchmark.DEFAULT_INSTRUCTIONS))
        self.assertEqual(report["prompt_format"], "chat")

    def test_explicit_chat_instructions_for_tilde_are_still_rejected(self):
        with patch.object(run_benchmark, "run_command") as worker:
            with self.assertRaises(SystemExit) as error:
                run_benchmark.main(["--input", str(self.source), "--model", "tildeopen-30b", "--instructions", "strict_json", "--output-dir", str(self.root)])
            self.assertEqual(error.exception.code, 2)
            worker.assert_not_called()
        self.assertFalse(list(self.root.glob("tester_*")))
