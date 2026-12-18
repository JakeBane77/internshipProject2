"""Gemma must receive a rendered Jinja prompt over completions, including during resume."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prompts
import compare_models
import run_benchmark
import score_translations
import translate
import translate_gemma
import test_translation_resume as fixtures


MODEL = "translategemma-12b-it"
REGULAR_MODEL = "google/gemma-3-12b"


class GemmaTests(fixtures.TranslationResumeFixture):
    def args(self, *extra):
        return ["--input", str(self.source), "--output", str(self.output), "--model", MODEL, "--instruction", "strict_json", *extra]

    def test_auto_routing_identifies_gemma_without_matching_other_families(self):
        for model in (REGULAR_MODEL, "lmstudio-community/gemma-3-12b-it-GGUF@q8_0", "gemma3-4b", "google/gemma-2-9b-it"):
            self.assertEqual(translate.prompt_format_for(model, "auto"), "chat")
        for model in (MODEL, "google/translategemma-12b-it", "lmstudio-community/TranslateGemma-12B-IT-GGUF@q4_k_m", "translate_gemma-4b-it"):
            self.assertEqual(translate.prompt_format_for(model, "auto"), "completion")
        for model in ("qwen/qwen3-4b", "eurollm-9b-instruct", "embeddinggemma-300m", "paligemma-3b", "google/gemma-4-12b"):
            self.assertFalse(translate.is_gemma_model(model))
        self.assertEqual(translate.prompt_format_for(REGULAR_MODEL, "chat"), "chat")

    def test_translategemma_actual_model_name_uses_completions_in_standalone_and_benchmark(self):
        model = "translategemma-12b-it"
        sent = []
        def response(url, payload, timeout):
            sent.append((url, payload))
            return self.response("Translated", completion=True, model=model)
        with patch.object(translate, "request_json", side_effect=response):
            self.assertEqual(translate.main(["--input", str(self.source), "--output", str(self.output), "--model", model, "--instruction", "strict_json"]), 0)
        self.assertEqual(len(sent), 3)
        self.assertTrue(all(url.endswith("/v1/completions") and "messages" not in payload for url, payload in sent))
        self.assertTrue(all(row["prompt_format"] == "completion" for row in self.rows()))
        def worker(command, log_path):
            log_path.write_text("TranslateGemma test\n", encoding="utf-8")
            if command[1] == "-c":
                return 0, .01
            if Path(command[2]).name == "translate.py":
                self.assertEqual(command[command.index("--prompt-format") + 1], "completion")
                with patch.object(translate, "request_json", side_effect=response):
                    return translate.main(command[3:]), 1.0
            class Evaluator:
                def predict(self, samples, **kwargs):
                    return SimpleNamespace(scores=[.5]*len(samples), system_score=.5)
            with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
                return score_translations.main(command[3:]), .5
        with patch.object(run_benchmark, "run_command", side_effect=worker):
            self.assertEqual(run_benchmark.main(["--input", str(self.source), "--model", model, "--instructions", "strict_json", "--output-dir", str(self.root), "--no-html"]), 0)
        self.assertTrue(all(url.endswith("/v1/completions") for url, _ in sent))

    def test_translategemma_rejects_chat_and_does_not_resume_an_old_chat_workflow(self):
        model = "translategemma-12b-it"
        with self.assertRaisesRegex(ValueError, "TranslateGemma requires"):
            translate.prompt_format_for(model, "chat")
        with self.assertRaisesRegex(ValueError, "TranslateGemma requires"):
            translate.build_request(model, "Hello", "chat", 512)
        report = {"model": model, "max_tokens": 512, "prompt_format": "chat"}
        run = {"instruction_variant": "strict_json", "instruction_text": prompts.STRICT_JSON_INSTRUCTION}
        with patch.object(translate, "request_json", side_effect=AssertionError("No chat request may be sent")):
            with self.assertRaisesRegex(ValueError, "TranslateGemma requires"):
                run_benchmark.translation_context(report, run, self.inputs, self.root)

    def test_template_places_instruction_and_encoded_source_inside_gemma_turns(self):
        source = 'Keep <b>{name}</b>, {{ 7 * 7 }} and {% set x = 1 %} literal.\nSecond line.'
        for preset in prompts.INSTRUCTION_PRESETS.values():
            endpoint, payload = translate.build_request(MODEL, source, "completion", 512, preset.text)
            self.assertEqual(endpoint, "/v1/completions")
            self.assertNotIn("messages", payload)
            expected = "<bos><start_of_turn>user\n" + preset.text + "\n\n" + prompts.format_source_message(source, preset.text) + "<end_of_turn>\n<start_of_turn>model\n"
            self.assertEqual(payload["prompt"], expected)
            self.assertEqual(payload["prompt"].count("<bos>"), 1)
            self.assertEqual(payload["stop"], ["<end_of_turn>", "<eos>"])
            self.assertNotIn("\n", payload["stop"])

    def test_template_is_compiled_once_per_run_and_invalid_variables_fail(self):
        path = self.root / "custom.jinja"
        path.write_text("First {{ instruction }}\n{{ source_text }}", encoding="utf-8")
        builder = translate_gemma.create_request_builder("Instruction", path)
        path.write_text("Second {{ instruction }}\n{{ source_text }}", encoding="utf-8")
        self.assertTrue(builder(MODEL, "Source", "completion", 10)[1]["prompt"].startswith("First"))
        self.assertTrue(translate_gemma.create_request_builder("Instruction", path)(MODEL, "Source", "completion", 10)[1]["prompt"].startswith("Second"))
        path.write_text("{{ instruction }} {{ source_text }} {{ missing }}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "render"):
            translate_gemma.build_request(MODEL, "Source", "completion", 10, template_path=path)
        path.write_text("{{ source_text }}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "instruction"):
            translate_gemma.create_request_builder(template_path=path)

    def test_dedicated_cli_reads_text_choices_and_keeps_selected_instruction(self):
        with patch.object(translate, "request_json", return_value=self.response("Line one\nLine two", completion=True, model=MODEL)) as api:
            self.assertEqual(translate_gemma.main(self.args()), 0)
            self.assertEqual(api.call_count, 3)
            self.assertTrue(all(call.args[0].endswith("/v1/completions") for call in api.call_args_list))
        self.assertTrue(all(row["prompt_format"] == "completion" and row["instruction_variant"] == "strict_json" for row in self.rows()))
        self.assertEqual(self.rows()[0]["prediction"], "Line one\nLine two")
        with patch.object(translate, "request_json", side_effect=AssertionError("Completed output needs no server")):
            self.assertEqual(self.command(), 0)

    def test_standalone_resume_keeps_rendered_settings_and_allows_identical_template_to_move(self):
        template = self.root / "custom.jinja"
        template.write_bytes(translate_gemma.DEFAULT_TEMPLATE.read_bytes())
        with patch.object(translate, "request_json", side_effect=[self.response("Saved first", completion=True, model=MODEL), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                translate.main(self.args("--gemma-template", str(template)))
        first = self.rows()[0]
        moved = self.root / "moved.jinja"
        moved.write_bytes(template.read_bytes())
        template.unlink()
        with patch.object(translate, "request_json", return_value=self.response("Rest", completion=True, model=MODEL)) as api:
            self.assertEqual(self.command("--gemma-template", str(moved)), 0)
            self.assertEqual(api.call_count, 2)
        self.assertEqual(self.rows()[0], first)
        moved.write_text("Changed {{ instruction }} {{ source_text }}", encoding="utf-8")
        with patch.object(translate, "request_json", side_effect=AssertionError("No request on changed template")):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.command()

    def test_existing_chat_csv_retains_its_endpoint_when_resumed(self):
        with patch.object(translate, "request_json", side_effect=[self.response("Old chat", model=REGULAR_MODEL), KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                translate.main(self.args("--model", REGULAR_MODEL, "--prompt-format", "chat"))
        with patch.object(translate, "request_json", return_value=self.response("Remaining chat", model=REGULAR_MODEL)) as api:
            self.assertEqual(self.command(), 0)
            self.assertEqual(api.call_count, 2)
            self.assertTrue(all(call.args[0].endswith("/v1/chat/completions") for call in api.call_args_list))
        self.assertTrue(all(row["prompt_format"] == "chat" for row in self.rows()))

    def test_runner_rejects_non_gemma_models_without_api_calls(self):
        with patch.object(translate, "request_json", side_effect=AssertionError("No API request")):
            with self.assertRaises(SystemExit) as result:
                translate_gemma.main(["--input", str(self.source), "--output", str(self.output), "--model", "qwen/qwen3-4b"])
        self.assertEqual(result.exception.code, 2)

    def test_regular_gemma_benchmark_uses_chat_without_a_custom_template(self):
        sent = []
        def worker(command, log_path):
            log_path.write_text("Regular Gemma test\n", encoding="utf-8")
            if command[1] == "-c":
                return 0, .01
            if Path(command[2]).name == "translate.py":
                self.assertEqual(command[command.index("--prompt-format")+1], "chat")
                self.assertNotIn("--gemma-template", command)
                def response(url, payload, timeout):
                    sent.append((url, payload))
                    return self.response("Regular Gemma result", model=REGULAR_MODEL)
                with patch.object(translate, "request_json", side_effect=response):
                    return translate.main(command[3:]), 1.0
            class Evaluator:
                def predict(self, samples, **kwargs):
                    return SimpleNamespace(scores=[.5]*len(samples), system_score=.5)
            with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
                return score_translations.main(command[3:]), .5
        with patch.object(run_benchmark, "run_command", side_effect=worker):
            self.assertEqual(run_benchmark.main(["--input", str(self.source), "--model", REGULAR_MODEL, "--instructions", "strict_json", "--output-dir", str(self.root), "--no-html"]), 0)
        folder = next(self.root.glob("tester_*"))
        report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["prompt_format"], "chat")
        self.assertNotIn("prompt_template", report)
        self.assertFalse((folder/"templates").exists())
        self.assertTrue(all(url.endswith("/v1/chat/completions") and "messages" in payload and "prompt" not in payload for url, payload in sent))

    def test_regular_gemma_cannot_continue_the_previous_completion_configuration(self):
        with self.assertRaisesRegex(ValueError, "Regular Gemma"):
            translate.prompt_format_for(REGULAR_MODEL, "completion")
        with self.assertRaisesRegex(ValueError, "Regular Gemma"):
            translate.build_request(REGULAR_MODEL, "Hello", "completion", 512)
        with self.assertRaisesRegex(ValueError, "only for TranslateGemma"):
            translate_gemma.build_request(REGULAR_MODEL, "Hello", "completion", 512)
        report = {"model": REGULAR_MODEL, "max_tokens": 512, "prompt_format": "completion"}
        run = {"instruction_variant": "strict_json", "instruction_text": prompts.STRICT_JSON_INSTRUCTION}
        with self.assertRaisesRegex(ValueError, "Regular Gemma"):
            run_benchmark.translation_context(report, run, self.inputs, self.root)

    def test_real_http_payload_is_raw_completion_and_never_contains_reference_text(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, payload))
                choice = {"text": "Translation", "finish_reason": "stop"} if self.path == "/v1/completions" else {"message": {"content": "Translation"}, "finish_reason": "stop"}
                body = json.dumps({"model": payload["model"], "choices": [choice]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            for index, model in enumerate((REGULAR_MODEL, MODEL)):
                self.output = self.root / f"http_{index}.csv"
                self.assertEqual(translate.main(self.args("--model", model, "--base-url", f"http://127.0.0.1:{server.server_port}")), 0)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=3)
        self.assertEqual(len(received), 6)
        self.assertEqual({payload["model"] for _, payload in received}, {REGULAR_MODEL, MODEL})
        for endpoint, payload in received:
            if payload["model"] == REGULAR_MODEL:
                self.assertEqual(endpoint, "/v1/chat/completions")
                self.assertNotIn("prompt", payload)
                self.assertEqual(payload["messages"][0]["content"], prompts.STRICT_JSON_INSTRUCTION)
            else:
                self.assertEqual(endpoint, "/v1/completions")
                self.assertNotIn("messages", payload)
                self.assertTrue(payload["prompt"].endswith("<start_of_turn>model\n"))
                self.assertIn(prompts.STRICT_JSON_INSTRUCTION, payload["prompt"])
            self.assertNotIn("Reference", json.dumps(payload))

    def test_benchmark_snapshots_template_and_resumes_with_it_after_default_changes(self):
        requests, interrupt_at = [], [2]
        def worker(command, log_path):
            log_path.write_text("Test worker\n", encoding="utf-8")
            if command[1] == "-c":
                return 0, .01
            if Path(command[2]).name == "translate.py":
                def response(url, payload, timeout):
                    requests.append((url, payload))
                    if len(requests) == interrupt_at[0]:
                        raise KeyboardInterrupt
                    return self.response("Gemma result", completion=True, model=MODEL)
                with patch.object(translate, "request_json", side_effect=response):
                    return translate.main(command[3:]), 1.0
            class Evaluator:
                def predict(self, samples, **kwargs):
                    return SimpleNamespace(scores=[.5] * len(samples), system_score=.5)
            with patch.object(score_translations, "load_evaluator", return_value=(Evaluator(), "cpu", "fake.ckpt")):
                return score_translations.main(command[3:]), .5
        with patch.object(run_benchmark, "run_command", side_effect=worker):
            self.assertEqual(run_benchmark.main(["--input", str(self.source), "--model", MODEL, "--instructions", "strict_json", "--output-dir", str(self.root), "--no-html"]), 130)
            folder = next(self.root.glob("tester_*"))
            report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["prompt_format"], "completion")
            saved_template = folder / report["prompt_template"]
            original = saved_template.read_bytes()
            saved_template.write_bytes(original + b"\nchanged")
            with self.assertRaisesRegex(ValueError, "template changed"):
                run_benchmark.main(["--resume", str(folder)])
            saved_template.write_bytes(original)
            new_default = self.root / "new_default.jinja"
            new_default.write_text("New {{ instruction }} {{ source_text }}", encoding="utf-8")
            interrupt_at[0] = -1
            with patch.object(translate_gemma, "DEFAULT_TEMPLATE", new_default):
                self.assertEqual(run_benchmark.main(["--resume", str(folder)]), 0)
        self.assertEqual(len(requests), 4)
        self.assertTrue(all(url.endswith("/v1/completions") for url, _ in requests))
        self.assertTrue(all(payload["prompt"].startswith("<bos>") for _, payload in requests))
        final = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(final["status"], "completed")
        comparison = compare_models.build_comparison([(folder / "report.json", final)])
        destination = compare_models.write_comparison(comparison, self.root / "compare")
        self.assertTrue((destination.parent / "assets/source_01" / final["prompt_template"]).is_file())
        self.assertEqual(comparison["entries"][0]["prompt_format"], "completion")
        saved_template.write_bytes(original + b"\ntampered")
        with self.assertRaisesRegex(ValueError, "template hash mismatch"):
            compare_models.build_comparison([(folder / "report.json", final)])


if __name__ == "__main__":
    import unittest
    unittest.main()
