"""JSON prompt validation, CLI interoperability, and frozen-prompt recovery."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import prompts
import run_benchmark
import translate
import test_translation_resume as resume_fixtures
from src.prompt_catalog import load_catalog, save_catalog, validate_catalog


class CatalogTests(unittest.TestCase):
    def test_roundtrip_preserves_text_formats_defaults_and_legacy_constants(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            original = deepcopy(prompts.CATALOG)
            save_catalog(path, original)
            self.assertEqual(load_catalog(path), original)
            with prompts.use_catalog(path):
                for alias, item in original["presets"].items():
                    self.assertEqual(prompts.INSTRUCTION_PRESETS[alias].text, item["text"])
                    if item.get("constant"):
                        self.assertEqual(run_benchmark.resolve_instruction(item["constant"])[1], item["text"])
                self.assertEqual(prompts.DEFAULT_INSTRUCTIONS, tuple(original["default_instructions"]))

    def test_invalid_changes_leave_existing_file_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            save_catalog(path, prompts.CATALOG)
            before = path.read_bytes()
            mutations = [lambda doc: doc.update(default_instructions=[]),
                         lambda doc: doc.update(default_instruction="absent"),
                         lambda doc: doc.update(tildeopen_template="Missing source"),
                         lambda doc: doc["presets"]["basic"].update(text=""),
                         lambda doc: doc["presets"]["basic"].update(source_format="invalid"),
                         lambda doc: doc["presets"].update({"bad id": deepcopy(doc["presets"]["basic"])})]
            for mutate in mutations:
                doc = deepcopy(prompts.CATALOG)
                mutate(doc)
                with self.assertRaises(ValueError):
                    save_catalog(path, doc)
                self.assertEqual(path.read_bytes(), before)
            path.write_text('{"version":1,"version":1}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_catalog(path)

    def test_new_aliases_and_duplicate_text_are_listed_and_resolved_by_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.json"
            doc = deepcopy(prompts.CATALOG)
            doc["presets"]["local_copy"] = {**doc["presets"]["basic"], "title": "Local copy"}
            doc["presets"]["local_copy"].pop("constant")
            save_catalog(path, doc)
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(run_benchmark.main(["--prompts-file", str(path), "--list-instructions"]), 0)
            self.assertIn("local_copy", output.getvalue())
            with prompts.use_catalog(path):
                self.assertEqual(run_benchmark.resolve_instruction("local_copy"), ("local_copy", doc["presets"]["basic"]["text"]))
            doc["presets"]["local_copy"]["source_format"] = "json"
            with self.assertRaisesRegex(ValueError, "Identical instruction"):
                validate_catalog(doc)


class PromptRecoveryTests(resume_fixtures.TranslationResumeFixture):
    def test_editing_or_removing_live_prompt_does_not_change_frozen_recovery(self):
        doc = deepcopy(prompts.CATALOG)
        text = "Translate using the saved experimental prompt. Preserve {name}."
        doc["presets"]["local_prompt"] = {"title": "Local prompt", "description": "Custom", "text": text, "source_format": "json"}
        doc["default_instructions"] = ["local_prompt"]
        doc["default_instruction"] = "local_prompt"
        catalog = self.root / "library.json"
        save_catalog(catalog, doc)
        requests = []
        interrupt = [True]

        def worker(command, log_path):
            log_path.write_text("Local worker", encoding="utf-8")
            if command[1] == "-c":
                return 0, 0.01
            self.assertEqual(Path(command[2]).name, "translate.py")

            def response(url, payload, timeout):
                requests.append(payload)
                if interrupt[0] and len(requests) == 2:
                    raise KeyboardInterrupt
                return self.response("Translated")

            with patch.object(translate, "request_json", side_effect=response):
                return translate.main(command[3:]), 0.1

        with patch.object(run_benchmark, "run_command", side_effect=worker):
            self.assertEqual(run_benchmark.main(["--prompts-file", str(catalog), "--input", str(self.source),
                "--model", "model", "--output-dir", str(self.root), "--translate-only", "--no-html"]), 130)
            folder = next(self.root.glob("tester_*"))
            saved = (folder / "prompts.json").read_bytes()
            save_catalog(catalog, prompts.CATALOG)  # The custom prompt is removed from the live library.
            interrupt[0] = False
            self.assertEqual(run_benchmark.main(["--resume", str(folder), "--translate-only"]), 0)
            self.assertEqual((folder / "prompts.json").read_bytes(), saved)
            self.assertTrue(all(payload["messages"][0]["content"] == text for payload in requests))
            self.assertTrue(all("source_text" in json.loads(payload["messages"][1]["content"]) for payload in requests))
            before = (folder / "report.json").read_bytes()
            (folder / "prompts.json").write_bytes(saved + b"\n")
            with self.assertRaisesRegex(ValueError, "saved prompt library changed"):
                run_benchmark.main(["--resume", str(folder), "--translate-only"])
            self.assertEqual((folder / "report.json").read_bytes(), before)
