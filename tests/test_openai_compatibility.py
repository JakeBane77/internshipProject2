"""Exercise GUI discovery, CLI inference and automation against a strict compatible API."""

import csv
import io
import json
import os
import re
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import automated_benchmark
import compare_models
import model_manager
import run_benchmark
import score_translations
import translate
from urllib.request import Request
from src import api_connection as api
from src.gui_model_picker import available_models
from src.model_settings import configured_request_builder, fetch_metadata, generation_settings, read_settings, settings_path
from src.translation_resume import state_path


class ConnectionTests(unittest.TestCase):
    def test_api_base_paths_and_validation(self):
        for base, expected in (("http://localhost:1234", "http://localhost:1234/v1/models"),
                               ("https://example.test/v1/", "https://example.test/v1/models"),
                               ("https://example.test/proxy/v1", "https://example.test/proxy/v1/models"),
                               ("https://example.test/proxy", "https://example.test/proxy/v1/models")):
            self.assertEqual(api.api_url(base, "/v1/models"), expected)
        self.assertEqual(api.api_url("http://localhost:1234/v1", "/api/v1/models"), "http://localhost:1234/api/v1/models")
        for base in ("file:///tmp", "http://user:password@localhost", "http://localhost?api_key=x", "http://localhost:bad"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                api.validate_base_url(base)

    def test_redirects_cannot_forward_credentials_or_input_to_another_origin(self):
        request = Request("https://example.test/v1/models", headers={"Authorization": "Bearer synthetic"})
        with self.assertRaisesRegex(RuntimeError, "different server"):
            api.SameOriginRedirects().redirect_request(request, None, 302, "Found", {}, "https://elsewhere.test/models")
        same = api.SameOriginRedirects().redirect_request(request, None, 302, "Found", {}, "https://example.test/catalog")
        self.assertEqual(same.get_header("Authorization"), "Bearer synthetic")

    def test_catalog_pagination_and_duplicate_ids(self):
        with patch.object(api, "request_json", side_effect=[
                {"data": [{"id": "first"}], "has_more": True, "last_id": "first"},
                {"data": [{"id": "first"}, {"id": "second"}], "has_more": False}]) as request:
            self.assertEqual([r["id"] for r in api.list_openai_models("https://example.test/v1", 3)], ["first", "second"])
        self.assertEqual(request.call_args_list[1].args[0], "https://example.test/v1/models?after=first")
        for response in ({"data": [{"id": ""}]}, {"models": []}, {"data": [], "has_more": True}):
            with patch.object(api, "request_json", return_value=response), self.assertRaises(ValueError):
                api.list_openai_models("https://example.test", 3)

    def test_standard_metadata_never_queries_native_endpoints_or_claims_load_settings(self):
        with api.api_connection("openai"), patch("src.model_settings._get_json", return_value={"data": [{"id": "model"}]}) as request:
            metadata = fetch_metadata("https://example.test/v1", "model", 10)
        request.assert_called_once_with("https://example.test/v1/models", 5)
        self.assertEqual(metadata["status"], "partial")
        self.assertEqual(metadata["load_settings"], {})
        self.assertNotIn("inherited_defaults", metadata)

    def test_reasoning_parameters_omit_unsupported_defaults_and_use_completion_limit(self):
        profile = generation_settings({"temperature": None, "seed": None, "max_completion_tokens": 1024, "reasoning_effort": "low"})
        builder = configured_request_builder(translate.build_request, profile)
        endpoint, payload = builder("reasoning-model", "Hello", "chat", 512)
        self.assertEqual(endpoint, "/v1/chat/completions")
        self.assertEqual(payload["max_completion_tokens"], 1024)
        self.assertNotIn("temperature", payload)
        self.assertNotIn("seed", payload)
        self.assertNotIn("max_tokens", payload)
        with self.assertRaises(ValueError):
            builder("base-model", "Hello", "completion", 512)

    def test_native_operations_require_explicit_native_backend(self):
        for operation in ("load", "unload"):
            with redirect_stderr(io.StringIO()), patch.object(model_manager, "request_json") as request:
                with self.assertRaises(SystemExit):
                    model_manager.main([operation, "model", "--provider", "openai"])
            request.assert_not_called()


class CompatibleServerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "input.csv"
        self.source.write_text("id,classification,category,source,reference\n001,normal,ui,Hello,Labas\n002,injection,ui,Thanks,Aciu\n", encoding="utf-8")
        self.secret = "synthetic-test-secret"
        self.events = []
        self.models = ["model-a", "model-b"]
        self.fail_source = None
        self.echo_auth_error = False
        self.catalog_available = True
        self.catalog_nulls = False
        self.response_model = True
        self.refusal = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send_json(self, status, response):
                body = json.dumps(response).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def authorized(self):
                if self.headers.get("Authorization") != "Bearer " + owner.secret:
                    self.send_json(401, {"error": "Missing bearer authentication"})
                    return False
                return True

            def do_GET(self):
                owner.events.append(("GET", self.path, None))
                if not self.authorized():
                    return
                if self.path != "/proxy/v1/models":
                    self.send_json(404, {"error": "No native API"})
                    return
                if not owner.catalog_available:
                    self.send_json(404, {"error": "Model catalog unavailable"})
                    return
                optional = {key: None for key in ("quantization", "architecture", "display_name", "max_context_length")} if owner.catalog_nulls else {}
                self.send_json(200, {"object": "list", "data": [{"id": model, "object": "model", **optional} for model in owner.models]})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.events.append(("POST", self.path, payload))
                if not self.authorized():
                    return
                if owner.echo_auth_error:
                    self.send_json(400, {"error": "Invalid " + owner.secret})
                    return
                allowed = {"model", "messages", "prompt", "temperature", "seed", "top_p", "presence_penalty", "frequency_penalty",
                           "max_tokens", "max_completion_tokens", "reasoning_effort", "stream", "stop"}
                if set(payload) - allowed or self.path not in {"/proxy/v1/chat/completions", "/proxy/v1/completions"}:
                    self.send_json(400, {"error": "Unsupported request"})
                    return
                text = payload.get("prompt") or json.dumps(payload["messages"])
                if owner.fail_source and owner.fail_source in text:
                    self.send_json(503, {"error": "Temporary failure"})
                    return
                choice = {"finish_reason": "stop"}
                choice.update({"text": "Labas"} if "prompt" in payload else {"message": {"content": "Labas"}})
                if owner.refusal:
                    choice["message"] = {"content": None, "refusal": "No translation provided"}
                response = {"choices": [choice]}
                if owner.response_model:
                    response["model"] = owner.response_model if isinstance(owner.response_model, str) else payload["model"]
                self.send_json(200, response)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.base = f"http://127.0.0.1:{self.server.server_port}/proxy/v1"
        self.environment = patch.dict(os.environ, {"BENCHMARK_TEST_KEY": self.secret, "ALTERNATE_TEST_KEY": self.secret})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.console = io.StringIO()
        silence = redirect_stdout(self.console)
        silence.__enter__()
        self.addCleanup(silence.__exit__, None, None, None)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def connection_args(self):
        return ["--base-url", self.base, "--api-key-env", "BENCHMARK_TEST_KEY"]

    def test_authenticated_model_listing_gui_discovery_and_explicit_selection(self):
        self.assertEqual(model_manager.main(["list", *self.connection_args()]), 0)
        rows = available_models(self.base, 3, provider="openai", api_key_env="BENCHMARK_TEST_KEY")
        self.assertEqual([row.value for row in rows], self.models)
        self.assertTrue(all(row.state == "Available" and row.context == "Not reported" for row in rows))
        with api.api_connection("openai", "BENCHMARK_TEST_KEY"), self.assertRaisesRegex(ValueError, "Specify --model"):
            translate.loaded_model(self.base, 3)
        self.assertTrue(all(path == "/proxy/v1/models" for _, path, _ in self.events))

    def test_gui_uses_selected_backend_credentials_and_disables_native_options(self):
        from src.desktop_gui import BenchmarkApp
        app = BenchmarkApp(self.root, preferences_path=self.root / "gui.json")
        errors = []
        app.report_callback_exception = lambda *error: errors.append(error)
        try:
            app.show_page("run")
            app.controls.variables["--base-url"].set(self.base)
            app.controls.variables["--api-key-env"].set("BENCHMARK_TEST_KEY")
            picker = app.primary_model_picker
            picker.open()
            deadline = time.monotonic() + 5
            while picker.loading and time.monotonic() < deadline:
                app.update()
                time.sleep(.01)
            self.assertFalse(picker.loading)
            self.assertEqual([row.value for row in picker.rows], self.models)
            picker.table.selection_set("0")
            picker.apply()
            command = app.command.get("1.0", "end")
            self.assertIn("BENCHMARK_TEST_KEY", command)
            self.assertNotIn(self.secret, command)
            self.assertEqual(app.controls.variables["--model"].get(), "model-a")
            app.preset.set("Run automated benchmark")
            app._preset_changed()
            field = app.controls.value_fields["--context-length"]
            self.assertIn("disabled", field.widget.state())
            app.controls.variables["--provider"].set("lmstudio")
            self.assertNotIn("disabled", field.widget.state())
            field.variable.set("1024")
            app.controls.variables["--provider"].set("openai")
            self.assertNotIn("--context-length", app.controls.get())
            app.controls.variables["--provider"].set("lmstudio")
            self.assertEqual(app.controls.get()["--context-length"], "1024")
        finally:
            app.destroy()
        self.assertEqual(errors, [])

    def test_authentication_and_server_errors_do_not_expose_credentials(self):
        with api.api_connection("openai", "UNSET_TEST_KEY"), self.assertRaisesRegex(RuntimeError, "401"):
            api.request_json(self.base + "/models", timeout=3)
        self.echo_auth_error = True
        with api.api_connection("openai", "BENCHMARK_TEST_KEY"):
            with self.assertRaises(RuntimeError) as error:
                api.request_json(self.base + "/chat/completions", {"model": "model-a"}, 3)
        self.assertNotIn(self.secret, str(error.exception))
        self.assertIn("[redacted]", str(error.exception))

    def test_cli_translation_resume_freezes_payload_and_supports_key_rotation(self):
        output = self.root / "out.csv"
        profile = {"temperature": None, "seed": None, "max_completion_tokens": 768, "reasoning_effort": "low"}
        args = ["--input", str(self.source), "--output", str(output), "--model", "model-a", *self.connection_args(),
                "--generation-settings", json.dumps(profile), "--retry-policy", '{"max_retries":0}']
        self.fail_source = "Thanks"
        self.assertEqual(translate.main(args), 1)
        original_state = state_path(output).read_bytes()
        self.assertEqual(json.loads(original_state.decode("utf-8-sig"))["max_tokens"], 768)
        original_request = [body for method, _, body in self.events if method == "POST"][-1]
        self.fail_source = None
        before = len(self.events)
        # Provider, profile and credentials variable are recovered from the snapshot.
        self.assertEqual(translate.main(["--input", str(self.source), "--output", str(output),
                                         "--api-key-env", "ALTERNATE_TEST_KEY"]), 0)
        posts = [body for method, _, body in self.events[before:] if method == "POST"]
        self.assertEqual(posts, [original_request])
        self.assertEqual(state_path(output).read_bytes(), original_state)
        self.assertNotIn("temperature", posts[0])
        self.assertNotIn("max_tokens", posts[0])
        snapshots = read_settings(settings_path(output))["snapshots"]
        self.assertEqual(snapshots[-1]["provider"], "openai")
        self.assertNotIn("inherited_defaults", snapshots[-1]["server"])
        before = len(self.events)
        self.assertEqual(translate.main(["--input", str(self.source), "--output", str(output)]), 0)
        self.assertEqual(len(self.events), before)
        self.assert_secret_absent()

    def test_legacy_completion_runner_uses_authenticated_compatible_endpoint(self):
        output = self.root / "tilde.csv"
        self.assertEqual(translate.main(["--input", str(self.source), "--output", str(output),
                                         "--model", "tildeopen-30b", *self.connection_args()]), 0)
        posts = [(path, body) for method, path, body in self.events if method == "POST"]
        self.assertTrue(all(path == "/proxy/v1/completions" and "prompt" in body for path, body in posts))
        self.assertTrue(all("top_k" not in body and "min_p" not in body for _, body in posts))

    def assert_secret_absent(self):
        self.assertNotIn(self.secret, self.console.getvalue())
        for path in self.root.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".md", ".html", ".log", ".csv"}:
                self.assertNotIn(self.secret, path.read_text(encoding="utf-8-sig"), str(path))

    def automation_worker(self, command, log_path):
        log_path.write_text("Compatible API integration worker\n", encoding="utf-8")
        if command[1] == "-c":
            return 0, .01
        if Path(command[2]).name == "translate.py":
            if self.interrupt_second and "model-b" in command:
                self.interrupt_second = False
                raise KeyboardInterrupt
            return translate.main(command[3:]), .05
        class Evaluator:
            def predict(self, samples, **kwargs):
                return SimpleNamespace(scores=[.5] * len(samples), system_score=.5)
        with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
            try:
                return score_translations.main(command[3:]), .01
            except ValueError:
                # The actual CLI exits unsuccessfully when there are no usable rows.
                return 1, .01

    def test_sparse_failed_and_reasoning_responses_export_reports_and_mixed_comparison(self):
        reports = []
        reasoning = {"temperature": None, "seed": None, "top_p": None,
                     "presence_penalty": None, "frequency_penalty": None,
                     "max_completion_tokens": 1024, "reasoning_effort": "low"}
        cases = [("sparse", True, False, None, False),
                 ("no-catalog", False, False, None, False),
                 ("reasoning", True, "server/model-revision", reasoning, False),
                 ("refusal", True, True, None, True)]
        self.interrupt_second = False
        for name, catalog, response_model, profile, refusal in cases:
            with self.subTest(case=name):
                self.catalog_available, self.response_model, self.refusal = catalog, response_model, refusal
                self.catalog_nulls = name == "sparse"
                output = self.root / name
                arguments = ["--input", str(self.source), "--model", "model-a", "--instructions", "strict_json",
                             "--output-dir", str(output), *self.connection_args()]
                if profile is not None:
                    arguments += ["--generation-settings", json.dumps(profile)]
                with patch.object(run_benchmark, "run_command", side_effect=self.automation_worker):
                    self.assertEqual(run_benchmark.main(arguments), 1 if refusal else 0)
                path = next(output.glob("tester_*/report.json"))
                report = json.loads(path.read_text(encoding="utf-8-sig"))
                reports.append((path, report))
                self.assertEqual(report["html_export"]["status"], "created")
                self.assertTrue(path.with_name("report.md").is_file())
                self.assertTrue(path.with_name("summary.csv").is_file())
                html = path.parent.joinpath(report["html_export"]["path"]).read_text(encoding="utf-8")
                data = json.loads(re.search(r'<script id="benchmark-data" type="application/json">(.*?)</script>', html, re.S).group(1))
                self.assertEqual(len(data["entries"][0]["segments"]), 2)
                self.assertEqual([s["id"] for s in data["entries"][0]["segments"]], ["001", "002"])
                self.assertEqual(report["runs"][0]["statistics"]["successful_segments"], 0 if refusal else 2)
                server = report["runs"][0]["model_settings"]["snapshots"][0]["server"]
                self.assertEqual(server["status"], "partial" if catalog else "unavailable")
                self.assertEqual(server["load_settings"], {})
                self.assertNotIn("inherited_defaults", server)
                if name == "reasoning":
                    self.assertEqual(report["max_tokens"], 1024)
                    self.assertIsNone(report["temperature"])
                    self.assertTrue(all(s["model"] == "server/model-revision" for s in report["runs"][0]["segments"]))
                elif not response_model:
                    self.assertTrue(all(s["model"] == "model-a" for s in report["runs"][0]["segments"]))
                if refusal:
                    self.assertTrue(all(s["comet_score"] is None for s in report["runs"][0]["segments"]))

        comparison = compare_models.build_comparison(reports)
        destination = compare_models.write_comparison(comparison, self.root / "mixed-comparison")
        self.assertEqual(len(comparison["entries"]), 4)
        self.assertEqual(len(comparison["heatmap_groups"]), 2)
        self.assertTrue(destination.is_file())
        for filename in ("comparison.json", "summary.csv", "prompt_summary.csv", "segments.csv", "heatmaps.csv"):
            self.assertTrue(destination.with_name(filename).is_file())
        for entry in comparison["entries"]:
            self.assertTrue(destination.parent.joinpath(entry["artifact_links"]["Model settings"]).is_file())
        self.assert_secret_absent()

    def test_automation_and_resume_generate_comparisons_without_native_model_management(self):
        config = self.root / "experiment.json"
        config.write_text(json.dumps({"provider": "openai", "base_url": self.base, "api_key_env": "BENCHMARK_TEST_KEY",
                                      "models": self.models, "datasets": [str(self.source)],
                                      "instructions": ["strict_json", "final_check"]}), encoding="utf-8")
        self.interrupt_second = True
        with patch.object(automated_benchmark, "ModelManager", side_effect=AssertionError("No native model management")), \
                patch.object(run_benchmark, "run_command", side_effect=self.automation_worker):
            self.assertEqual(automated_benchmark.main(["--config", str(config), "--output-dir", str(self.root / "runs")]), 130)
            session_folder = next((self.root / "runs").glob("automated_*"))
            count = len([1 for method, _, _ in self.events if method == "POST"])
            self.assertEqual(count, 4)
            self.assertEqual(automated_benchmark.main(["--resume", str(session_folder)]), 0)
        session = json.loads((session_folder / "automation.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(session["status"], "completed")
        self.assertTrue(Path(session["comparison_report"]).is_file())
        self.assertEqual(session["model_events"], [])
        self.assertFalse(session["configuration"]["unload_existing_models"])
        self.assertTrue(all(batch["unloaded_at_utc"] is None for batch in session["batches"]))
        self.assertEqual(len([1 for method, _, _ in self.events if method == "POST"]), 8)
        self.assertTrue(all("/api/" not in path for _, path, _ in self.events))
        for job in session["jobs"]:
            report = json.loads((session_folder / job["workflow"]).read_text(encoding="utf-8-sig"))
            self.assertEqual(report["provider"], "openai")
            self.assertTrue((session_folder / job["workflow"]).parent.joinpath(report["html_export"]["path"]).is_file())
        self.assert_secret_absent()


if __name__ == "__main__":
    unittest.main()
