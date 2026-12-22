"""Capture real request settings before generation and retain them in portable reports."""

import copy
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_models
import run_benchmark
import score_translations
import translate
import test_translation_resume as fixtures
from src import model_settings


def native_model(model="model", context=2048):
    return {"type": "llm", "key": model, "architecture": "llama", "format": "gguf",
            "quantization": {"name": "Q3_K_S", "bits_per_weight": 3}, "max_context_length": 65536,
            "loaded_instances": [{"id": model, "engine": "llama.cpp", "config": {
                "context_length": context, "eval_batch_size": 512, "physical_batch_size": 128,
                "flash_attention": True, "offload_kv_cache_to_gpu": False}}]}


class MetadataTests(unittest.TestCase):
    def setUp(self):
        from src.api_connection import api_connection
        self.enterContext(api_connection("lmstudio"))

    def test_native_model_and_loaded_configuration_are_selected_by_exact_instance(self):
        record = native_model("model", 4096)
        record["loaded_instances"].append({"id": "second-instance", "config": {"context_length": 8192}})
        with patch.object(model_settings, "_get_json", return_value={"models": [native_model("other"), record]}) as api:
            data = model_settings.fetch_metadata("http://localhost:1234/", "model", 300)
        self.assertEqual(api.call_args.args, ("http://localhost:1234/api/v1/models", 5))
        self.assertEqual(data["status"], "captured")
        self.assertEqual(data["selected_instance"]["id"], "model")
        self.assertEqual(data["load_settings"]["context_length"], 4096)
        self.assertFalse(data["load_settings"]["offload_kv_cache_to_gpu"])
        self.assertEqual(data["model"]["max_context_length"], 65536)
        self.assertNotIn("gpu_layers", data["load_settings"])

    def test_instance_alias_and_selected_quantization_variant_are_supported(self):
        record = native_model("publisher/model")
        record["selected_variant"] = "publisher/model@q4_k_m"
        record["loaded_instances"][0]["id"] = "custom-alias"
        with patch.object(model_settings, "_get_json", return_value={"models": [record]}):
            for name in ("custom-alias", "publisher/model@q4_k_m"):
                with self.subTest(name=name):
                    result = model_settings.fetch_metadata("http://localhost", name, 1)
                    self.assertEqual(result["status"], "captured")
                    self.assertEqual(result["selected_instance"]["id"], "custom-alias")

    def test_older_server_uses_v0_without_inventing_unreported_load_settings(self):
        legacy = {"id": "model", "state": "loaded", "quantization": "Q5_K_M",
                  "arch": "llama", "loaded_context_length": 2048, "max_context_length": 65536}
        with patch.object(model_settings, "_get_json", side_effect=[OSError("HTTP 404"), {"data": [legacy]}]) as api:
            result = model_settings.fetch_metadata("http://localhost", "model", 3)
        self.assertEqual(api.call_count, 2)
        self.assertEqual(result["endpoint"], "/api/v0/models")
        self.assertEqual(result["load_settings"], {"context_length": 2048})
        self.assertEqual(result["model"]["quantization"], "Q5_K_M")
        self.assertIn("HTTP 404", result["warnings"][0])

    def test_wrong_model_is_never_used_as_a_metadata_fallback(self):
        with patch.object(model_settings, "_get_json", side_effect=[{"models": [native_model("other")]}, {"data": [{"id": "other"}]}]):
            result = model_settings.fetch_metadata("http://localhost", "missing", 2)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["model"], {})
        self.assertEqual(len(result["warnings"]), 2)

    def test_ambiguous_instances_and_unloaded_models_have_no_guessed_configuration(self):
        record = native_model("model")
        record["loaded_instances"] = [{"id": "a", "config": {"context_length": 1}}, {"id": "b", "config": {"context_length": 2}}]
        for instances in (record["loaded_instances"], []):
            record["loaded_instances"] = instances
            with patch.object(model_settings, "_get_json", return_value={"models": [record]}):
                result = model_settings.fetch_metadata("http://localhost", "model", 2)
            self.assertEqual(result["status"], "partial")
            self.assertIsNone(result["selected_instance"])
            self.assertEqual(result["load_settings"], {})


class ModelSettingsTranslationTests(fixtures.TranslationResumeFixture):
    def test_resume_freezes_generation_profile_when_project_defaults_change(self):
        self.interrupt()
        from src.translation_resume import state_path
        saved = json.loads(state_path(self.output).read_text(encoding="utf-8-sig"))
        self.assertEqual(saved["generation_settings"]["top_p"], .85)
        def response(url, payload, timeout):
            self.assertEqual(payload["top_p"], .85)
            self.assertEqual(payload["top_k"], 20)
            self.assertEqual(payload["max_tokens"], 512)
            return self.response()
        with patch.dict(model_settings.DEFAULT_GENERATION_SETTINGS, {"top_p": .1}), patch.object(translate, "request_json", side_effect=response):
            self.assertEqual(self.command(), 0)
        self.assertEqual(json.loads(state_path(self.output).read_text(encoding="utf-8-sig"))["request_sha256"], saved["request_sha256"])

    def test_legacy_tilde_resume_retains_original_256_limit_and_omitted_seed(self):
        model = "tildeai_tildeopen-30b"
        with patch.object(translate, "request_json", side_effect=[self.response(completion=True, model=model), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                translate.main(["--input", str(self.source), "--output", str(self.output), "--model", model,
                                "--max-tokens", "256", "--generation-settings", "{}"])
        def response(url, payload, timeout):
            self.assertEqual(payload["max_tokens"], 256)
            self.assertNotIn("seed", payload)
            self.assertNotIn("top_p", payload)
            return self.response(completion=True, model=model)
        with patch.object(translate, "request_json", side_effect=response):
            self.assertEqual(self.command(), 0)

    def test_invalid_or_changed_generation_parameters_do_not_send_requests(self):
        with patch.object(translate, "request_json", return_value=self.response()):
            self.assertEqual(self.command(initial=True), 0)
        for profile in ('{"top_p": 2}', '{"model": "other"}', '{"top_p": 0.1}'):
            with self.subTest(profile=profile), patch.object(translate, "request_json") as api:
                with self.assertRaises(ValueError):
                    self.command("--generation-settings", profile)
                api.assert_not_called()

    def test_snapshot_is_saved_before_first_request_and_omits_source_and_reference(self):
        def response(url, payload, timeout):
            data = model_settings.read_settings(model_settings.settings_path(self.output))
            snapshot = data["snapshots"][0]
            self.assertEqual(snapshot["server"]["load_settings"]["context_length"], 2048)
            self.assertEqual(snapshot["request"]["endpoint"], "/v1/chat/completions")
            self.assertEqual(snapshot["request"]["parameters"], {"model": "model", **model_settings.DEFAULT_GENERATION_SETTINGS, "max_tokens": 512, "stream": False})
            self.assertEqual(snapshot["pending_ids"], ["001", "002", "003"])
            self.assertNotIn("Source 1", json.dumps(data))
            self.assertNotIn("Reference 1", json.dumps(data))
            return self.response()
        with patch.object(model_settings, "_get_json", return_value={"models": [native_model()]}), patch.object(translate, "request_json", side_effect=response):
            self.assertEqual(self.command(initial=True), 0)
        before = model_settings.settings_path(self.output).read_bytes()
        with patch.object(model_settings, "_get_json", side_effect=AssertionError("Completed translations need no server")), patch.object(translate, "request_json", side_effect=AssertionError("No translation request")):
            self.assertEqual(self.command(), 0)
        self.assertEqual(model_settings.settings_path(self.output).read_bytes(), before)

    def test_resume_retains_original_settings_and_records_changed_configuration(self):
        with patch.object(model_settings, "_get_json", return_value={"models": [native_model(context=2048)]}):
            self.interrupt()
        with patch.object(model_settings, "_get_json", return_value={"models": [native_model(context=4096)]}), patch.object(translate, "request_json", return_value=self.response("Resumed")):
            self.assertEqual(self.command(), 0)
        snapshots = model_settings.read_settings(model_settings.settings_path(self.output))["snapshots"]
        self.assertEqual([s["server"]["load_settings"]["context_length"] for s in snapshots], [2048, 4096])
        self.assertEqual(snapshots[1]["pending_ids"], ["002", "003"])
        self.assertEqual(self.rows()[0]["prediction"], "Saved first")

    def test_metadata_failure_is_recorded_and_does_not_prevent_translation(self):
        with patch.object(translate, "request_json", return_value=self.response()):
            self.assertEqual(self.command(initial=True), 0)
        snapshot = model_settings.read_settings(model_settings.settings_path(self.output))["snapshots"][0]
        self.assertEqual(snapshot["server"]["status"], "unavailable")
        self.assertEqual(snapshot["request"]["parameters"]["seed"], 42)
        self.assertEqual(len(snapshot["server"]["warnings"]), 2)

    def test_tilde_snapshot_records_stop_sequence_shared_seed_and_512_token_limit(self):
        model = "tildeai_tildeopen-30b"
        self.output = self.root / "tilde.csv"
        with patch.object(model_settings, "_get_json", return_value={"models": [native_model(model)]}), patch.object(translate, "request_json", return_value=self.response(completion=True, model=model)):
            self.assertEqual(translate.main(["--input", str(self.source), "--output", str(self.output), "--model", model]), 0)
        snapshot = model_settings.read_settings(model_settings.settings_path(self.output))["snapshots"][0]
        self.assertEqual(snapshot["request"]["endpoint"], "/v1/completions")
        self.assertEqual(snapshot["request"]["parameters"]["max_tokens"], 512)
        self.assertEqual(snapshot["request"]["parameters"]["stop"], ["\n"])
        self.assertEqual(snapshot["request"]["parameters"]["seed"], 42)

    def test_benchmark_and_comparison_include_settings_and_offline_artifacts(self):
        def worker(command, log_path):
            log_path.write_text("Model settings integration test\n", encoding="utf-8")
            if command[1] == "-c":
                return 0, .01
            if Path(command[2]).name == "translate.py":
                with patch.object(translate, "request_json", return_value=self.response()):
                    return translate.main(command[3:]), 1.0
            class Evaluator:
                def predict(self, samples, **kwargs):
                    return SimpleNamespace(scores=[.5] * len(samples), system_score=.5)
            with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
                return score_translations.main(command[3:]), .5
        with patch.object(model_settings, "_get_json", return_value={"models": [native_model()]}), patch.object(run_benchmark, "run_command", side_effect=worker):
            self.assertEqual(run_benchmark.main(["--provider", "lmstudio", "--input", str(self.source), "--model", "model", "--instructions", "strict_json", "final_check", "--output-dir", str(self.root)]), 0)
        report_path = next(self.root.glob("tester_*/report.json"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for run in report["runs"]:
            snapshot_file = report_path.parent / run["model_settings_file"]
            self.assertEqual(run["model_settings"], model_settings.read_settings(snapshot_file))
        markdown = (report_path.parent / "report.md").read_text(encoding="utf-8")
        self.assertIn("Model and request settings", markdown)
        self.assertIn("physical_batch_size", markdown)
        benchmark_html = report_path.parent / report["html_export"]["path"]
        self.assertIn("Q3_K_S", benchmark_html.read_text(encoding="utf-8"))
        self.assertEqual(len(list(benchmark_html.parent.rglob("*.model_settings.json"))), 2)
        comparison = compare_models.build_comparison([(report_path, report)])
        comparison_html = compare_models.write_comparison(comparison, self.root / "comparison")
        destination = comparison_html.parent
        html = comparison_html.read_text(encoding="utf-8")
        self.assertIn('id="model-settings-overview"', html)
        self.assertIn("Q3_K_S", html)
        self.assertIn("physical_batch_size", html)
        for entry in comparison["entries"]:
            self.assertTrue((destination / entry["artifact_links"]["Model settings"]).is_file())
            self.assertEqual(entry["model_settings"]["snapshots"][0]["server"]["load_settings"]["context_length"], 2048)
        malicious = copy.deepcopy(comparison)
        malicious["entries"][0]["model_settings"]["snapshots"][0]["server"]["load_settings"]["extra"] = "<script>alert(1)</script>"
        rendered = compare_models.render_comparison(malicious)
        self.assertNotIn("<script>alert(1)</script>", rendered)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)


class MetadataHttpTests(unittest.TestCase):
    def test_real_get_is_followed_by_translation_only_after_snapshot_is_on_disk(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "input.csv", root / "out.csv"
            source.write_text("id,classification,category,source,reference\n001,normal,ui,Hello,Reference\n", encoding="utf-8")
            events, persisted = [], []
            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass
                def send_json(self, body):
                    data = json.dumps(body).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers(); self.wfile.write(data)
                def do_GET(self):
                    events.append(("GET", self.path))
                    self.send_json({"models": [native_model()]})
                def do_POST(self):
                    events.append(("POST", self.path))
                    persisted.append(model_settings.read_settings(model_settings.settings_path(output)))
                    self.rfile.read(int(self.headers["Content-Length"]))
                    self.send_json({"model": "model", "choices": [{"message": {"content": "Translation"}, "finish_reason": "stop"}]})
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(translate.main(["--provider", "lmstudio", "--input", str(source), "--output", str(output), "--model", "model", "--base-url", f"http://127.0.0.1:{server.server_port}"]), 0)
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=3)
            self.assertEqual(events, [("GET", "/api/v1/models"), ("POST", "/v1/chat/completions")])
            self.assertEqual(persisted[0]["snapshots"][0]["server"]["status"], "captured")
