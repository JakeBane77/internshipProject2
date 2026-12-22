"""Sequential jobs must release LM Studio before scoring and resume saved work."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import automated_benchmark as automation
import model_manager
import run_benchmark
import score_translations
import translate
import prompts
from src.prompt_catalog import save_catalog
import test_model_manager as manager_fixtures
import test_translation_resume as fixtures


class AutomatedBenchmarkTests(fixtures.TranslationResumeFixture):
    def test_session_keeps_saved_library_when_live_prompts_are_edited_or_removed(self):
        self.interrupt_at = 2
        self.assertEqual(self.start(), 130)
        session = self.manifest()
        self.assertTrue((self.folder / session["prompt_catalog"]).is_file())
        document = deepcopy(prompts.CATALOG)
        document["presets"]["strict_json"]["text"] = "A different live instruction."
        document["presets"].pop("final_check")
        document["default_instructions"].remove("final_check")
        live = self.root / "edited-library.json"
        save_catalog(live, document)
        self.interrupt_at = None
        with prompts.use_catalog(live):
            self.assertEqual(self.resume(), 0)
        for job in self.manifest()["jobs"]:
            report_path = self.folder / job["workflow"]
            report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            self.assertTrue((report_path.parent / report["prompt_catalog"]).is_file())
            self.assertEqual(report["runs"][0]["instruction_text"], prompts.STRICT_JSON_INSTRUCTION)
            self.assertEqual(report["runs"][1]["instruction_text"], prompts.FINAL_CHECK_INSTRUCTION)

    def setUp(self):
        super().setUp()
        self.api = manager_fixtures.FakeModelAPI()
        for target in ("model_manager.request_json", "src.model_settings._get_json"):
            patched = patch(target, side_effect=self.api.request)
            patched.start(); self.addCleanup(patched.stop)
        self.requests = 0
        self.interrupt_at = None
        self.fail_scoring_once = False
        self.score_attempts = 0
        worker = patch.object(run_benchmark, "run_command", side_effect=self.worker)
        worker.start(); self.addCleanup(worker.stop)

    def worker(self, command, log_path):
        log_path.write_text("Automation integration worker\n", encoding="utf-8")
        if command[1] == "-c":
            return 0, .01
        if Path(command[2]).name == "translate.py":
            def response(url, payload, timeout):
                self.assertEqual([i["id"] for i in self.api.loaded()], [payload["model"]])
                self.requests += 1
                self.api.trace.append(("translation", payload["model"]))
                if self.requests == self.interrupt_at:
                    raise KeyboardInterrupt
                return self.response("Translated", model=payload["model"])
            with patch.object(translate, "request_json", side_effect=response):
                return translate.main(command[3:]), 1.0
        self.assertEqual(Path(command[2]).name, "score_translations.py")
        self.assertEqual(self.api.loaded(), [], "Translation model must be unloaded before COMET loads")
        self.api.trace.append(("score", "comet"))
        self.score_attempts += 1
        if self.fail_scoring_once:
            self.fail_scoring_once = False
            return 1, .01
        class Evaluator:
            def predict(self, samples, **kwargs):
                return SimpleNamespace(scores=[.5]*len(samples), system_score=.5)
        with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
            return score_translations.main(command[3:]), .5

    def start(self, *extra):
        result = automation.main(["--config", str(automation.ROOT / "benchmark_config_lmstudio.json"), "--datasets", str(self.source), "--instructions", "strict_json", "final_check",
                                  "--output-dir", str(self.root / "results"),
                                  "--no-html", *extra])
        self.folder = next((self.root / "results").glob("automated_*"))
        return result

    def manifest(self):
        return json.loads((self.folder / "automation.json").read_text(encoding="utf-8-sig"))

    def resume(self):
        return automation.main(["--resume", str(self.folder)])

    def test_two_models_two_datasets_and_multiple_prompts_complete_before_session_comparison(self):
        second = self.root / "other.csv"
        self.write(second, [{**row, "source": "Other " + row["source"]} for row in self.inputs])
        self.assertEqual(self.start("--datasets", str(self.source), str(second)), 0)
        manifest = self.manifest()
        self.assertEqual(len(manifest["jobs"]), 4)
        self.assertEqual([event[1] for event in self.api.trace if event[0] == "load"], ["qwen/qwen3-4b-2507", "eurollm-9b-instruct@q5_k_m"])
        self.assertEqual(self.api.loaded(), [])
        self.assertEqual(self.requests, 24)
        self.assertTrue(Path(manifest["comparison_report"]).is_file())
        self.assertEqual(Path(manifest["comparison_report"]).parent.parent, self.folder)
        self.assertEqual(Path(manifest["comparison_dir"]), self.folder)
        compared = json.loads(Path(manifest["comparison_report"]).with_name("comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(len(compared["sources"]), 4)
        self.assertEqual(len(compared["heatmap_groups"]), 2)
        from src.benchmark_runtime import discover_workflows
        self.assertEqual(len(discover_workflows(self.root / "results")), 4)
        self.assertEqual(len(automation.compare_models.select_reports(self.root / "results")), 2)
        for job in manifest["jobs"]:
            report = json.loads((self.folder / job["workflow"]).read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "completed")
            self.assertEqual(len(report["runs"]), 2)
            self.assertEqual(report["automation_attempts"][0]["unloaded_before_scoring"][0]["status"], "unloaded")
            self.assertEqual(report["runs"][0]["model_settings"]["snapshots"][0]["server"]["load_settings"]["context_length"], 2048)

    def test_completed_session_can_be_resumed_without_model_server_or_new_translations(self):
        self.assertEqual(self.start(), 0)
        requests, scores = self.requests, self.score_attempts
        with patch.object(model_manager.ModelManager, "list_models", side_effect=AssertionError("Completed jobs need no server")):
            self.assertEqual(self.resume(), 0)
        self.assertEqual((self.requests, self.score_attempts), (requests, scores))

    def test_resuming_old_session_keeps_new_comparison_inside_its_output_folder(self):
        self.assertEqual(self.start(), 0)
        manifest = self.manifest()
        outside = self.root / "old_external_comparisons"
        manifest["comparison_dir"] = str(outside)
        model_manager.save_json(self.folder / "automation.json", manifest)
        with patch.object(model_manager.ModelManager, "list_models", side_effect=AssertionError("Completed jobs need no server")):
            self.assertEqual(self.resume(), 0)
        self.assertEqual(Path(self.manifest()["comparison_report"]).parent.parent, self.folder)
        self.assertFalse(outside.exists())

    def test_interruption_unloads_model_and_resumes_original_workflow_skipping_finished_ids(self):
        self.interrupt_at = 2
        self.assertEqual(self.start(), 130)
        before = self.manifest()
        self.assertEqual(before["status"], "interrupted")
        workflow = self.folder / before["jobs"][0]["workflow"]
        first_csv = workflow.parent / "translations/01_strict_json.csv"
        first = self.rows(first_csv)[0]
        self.assertEqual(self.api.loaded(), [])
        self.interrupt_at = None
        self.assertEqual(self.resume(), 0)
        self.assertEqual(self.manifest()["jobs"][0]["workflow"], before["jobs"][0]["workflow"])
        self.assertEqual(self.rows(first_csv)[0], first)
        self.assertEqual(self.requests, 13)

    def test_scoring_recovery_reuses_translations_without_loading_models_or_contacting_server(self):
        self.fail_scoring_once = True
        self.assertEqual(self.start(), 1)
        before = self.requests
        with patch.object(model_manager.ModelManager, "list_models", side_effect=AssertionError("Scoring recovery needs no model server")):
            self.assertEqual(self.resume(), 0)
        self.assertEqual(self.requests, before)
        self.assertEqual(self.manifest()["status"], "completed")

    def test_failed_unload_prevents_scoring_and_loading_next_model(self):
        self.api.fail_unload = True
        self.assertEqual(self.start(), 1)
        self.assertEqual(self.score_attempts, 0)
        self.assertEqual(sum(event[0] == "load" for event in self.api.trace), 1)
        self.assertIn("cleanup_error", self.manifest()["jobs"][0])

    def test_unavailable_second_model_is_rejected_before_first_model_is_loaded(self):
        self.api.records = [record for record in self.api.records if record["key"] != "eurollm-9b-instruct@q5_k_m"]
        self.assertEqual(self.start(), 1)
        self.assertEqual(self.api.trace, [])
        self.assertEqual(self.manifest()["status"], "failed")

    def test_modified_input_snapshot_is_rejected_without_loading_any_model(self):
        self.interrupt_at = 2
        self.assertEqual(self.start(), 130)
        snapshot = self.folder / self.manifest()["datasets"][0]["snapshot"]
        snapshot.write_bytes(snapshot.read_bytes() + b"\n")
        before = len(self.api.trace)
        self.assertEqual(self.resume(), 1)
        self.assertEqual(len(self.api.trace), before)
        self.assertIn("snapshot changed", self.manifest()["error"])

    def test_dry_run_creates_no_files_and_needs_no_server(self):
        with patch.object(model_manager.ModelManager, "list_models", side_effect=AssertionError("No server in dry run")):
            self.assertEqual(automation.main(["--dry-run", "--datasets", str(self.source), "--output-dir", str(self.root / "dry")]), 0)
        self.assertFalse((self.root / "dry").exists())

    def config_file(self, **overrides):
        document = json.loads((automation.ROOT / "benchmark_config_lmstudio.json").read_text(encoding="utf-8"))
        document.update({"datasets": [self.source.name], **overrides})
        path = self.root / "experiment.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_json_paths_overrides_and_frozen_source_config(self):
        config = self.config_file(models=["qwen/qwen3-4b-2507"], instructions=["strict_json"],
                                  load_settings={"context_length": 1024}, generation_settings={"top_p": .7})
        self.assertEqual(self.start("--config", str(config), "--instructions", "final_check"), 0)
        manifest = self.manifest()
        job = manifest["jobs"][0]
        self.assertEqual(len(manifest["jobs"]), 1)
        self.assertEqual(job["instructions"], ["final_check"])
        self.assertEqual(job["load_settings"]["context_length"], 1024)
        self.assertEqual(job["generation_settings"]["top_p"], .7)
        self.assertEqual((self.folder / "experiment_config.json").read_bytes(), config.read_bytes())
        config.unlink()
        with patch.object(model_manager.ModelManager, "list_models", side_effect=AssertionError("No model server")):
            self.assertEqual(self.resume(), 0)

    def test_config_relative_dataset_and_cli_precedence_without_loading(self):
        config = self.config_file(instructions=["strict_json"])
        with patch.object(model_manager.ModelManager, "list_models", side_effect=AssertionError("No server in dry run")):
            self.assertEqual(automation.main(["--config", str(config), "--dry-run"]), 0)
        config.write_text('{"models":[],"datasets":[],"unknown":1}', encoding="utf-8")
        with self.assertRaises(ValueError):
            automation.main(["--config", str(config), "--dry-run"])

    def test_interrupted_multi_dataset_batch_reloads_once_and_skips_saved_rows(self):
        second = self.root / "second.csv"
        self.write(second, [{**row, "source": "Second " + row["source"]} for row in self.inputs])
        self.interrupt_at = 8  # First dataset has 6 translations; second saves one before interruption.
        self.assertEqual(self.start("--datasets", str(self.source), str(second)), 130)
        before = self.manifest()
        self.assertEqual(sum(event[0] == "load" for event in self.api.trace), 1)
        first_workflow = self.folder / before["jobs"][0]["workflow"]
        first_csv = first_workflow.parent / "translations/01_strict_json.csv"
        saved = self.rows(first_csv)
        self.interrupt_at = None
        self.assertEqual(self.resume(), 0)
        self.assertEqual(self.rows(first_csv), saved)
        self.assertEqual(self.requests, 25)  # 24 retained outputs plus the interrupted request.
        self.assertEqual(sum(event[0] == "load" for event in self.api.trace), 3)  # Initial, resumed A, then B.

    def test_invalid_json_server_address_is_rejected_before_creating_session(self):
        for value in (None, 1234, "localhost:1234", "http://localhost:bad", "http://localhost:1234/?debug=1"):
            with self.subTest(value=value):
                config = self.config_file(base_url=value)
                with self.assertRaises(ValueError):
                    automation.main(["--config", str(config), "--output-dir", str(self.root / "invalid")])
                self.assertFalse((self.root / "invalid").exists())
