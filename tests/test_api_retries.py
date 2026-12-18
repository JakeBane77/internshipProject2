"""Retry only temporary transport failures, retaining attempt counts and durations."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import translate
import test_translation_resume as fixtures
from src import api_retries


class RetryTests(fixtures.TranslationResumeFixture):
    def test_temporary_server_failure_retries_identical_payload_and_keeps_csv_schema(self):
        bodies = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(payload)
                failing = len(bodies) == 1
                response = {"error": "temporarily unavailable"} if failing else {"model": "model", "choices": [{"message": {"content": "Translated"}, "finish_reason": "stop"}]}
                encoded = json.dumps(response).encode()
                self.send_response(503 if failing else 200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                if failing:
                    self.send_header("Retry-After", "100")
                self.end_headers(); self.wfile.write(encoded)
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        policy = {"max_retries": 2, "backoff_seconds": .01, "max_backoff_seconds": .01}
        try:
            self.assertEqual(self.command("--base-url", f"http://127.0.0.1:{server.server_port}", "--retry-policy", json.dumps(policy), initial=True), 0)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=3)
        self.assertEqual(len(bodies), 4)
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(len(self.rows()), 3)
        self.assertEqual(set(self.rows()[0]), set(translate.OUTPUT_FIELDS))
        metrics = api_retries.attempt_statistics(api_retries.attempts_path(self.output))
        self.assertEqual(metrics["001"]["api_attempts"], 2)
        self.assertEqual(metrics["001"]["automatic_retries"], 1)
        self.assertGreaterEqual(metrics["001"]["retry_wait_seconds"], .01)
        self.assertGreaterEqual(float(self.rows()[0]["elapsed_seconds"]), .01)
        self.assertEqual(metrics["002"]["api_attempts"], 1)

    def test_retry_limit_is_bounded_and_errors_remain_visible(self):
        failure = api_retries.APIRequestError("server error", status=500, retryable=True)
        with patch.object(translate, "request_json", side_effect=failure) as api:
            self.assertEqual(self.command("--retry-policy", '{"max_retries":2,"backoff_seconds":0}', initial=True), 1)
        self.assertEqual(api.call_count, 9)
        self.assertTrue(all("server error" in row["error"] for row in self.rows()))
        self.assertEqual(api_retries.attempt_statistics(api_retries.attempts_path(self.output))["001"]["automatic_retries"], 2)

    def test_bad_requests_and_model_output_failures_are_not_retried(self):
        for error in (api_retries.APIRequestError("bad request", status=400), self.response("Partial", finish="length")):
            self.output = self.root / ("bad.csv" if isinstance(error, Exception) else "length.csv")
            with patch.object(translate, "request_json", **({"side_effect": error} if isinstance(error, Exception) else {"return_value": error})) as api:
                self.assertEqual(self.command(initial=True), 1)
            self.assertEqual(api.call_count, 3)
            self.assertTrue(all(row["error"] for row in self.rows()))

    def test_resume_retains_previous_attempt_history_and_complete_run_uses_no_api(self):
        self.interrupt()
        before = api_retries.attempt_statistics(api_retries.attempts_path(self.output))
        self.assertEqual(before["001"]["api_attempts"], 1)
        with patch.object(translate, "request_json", return_value=self.response()):
            self.assertEqual(self.command(), 0)
        after = api_retries.attempt_statistics(api_retries.attempts_path(self.output))
        self.assertEqual(after["001"]["api_attempts"], 1)
        self.assertEqual(after["002"]["api_attempts"], 2)
        history = api_retries.attempts_path(self.output).read_bytes()
        with patch.object(translate, "request_json", side_effect=AssertionError("No API after completion")):
            self.assertEqual(self.command(), 0)
        self.assertEqual(api_retries.attempts_path(self.output).read_bytes(), history)

    def test_torn_final_journal_event_is_repaired_and_unfinished_start_is_counted(self):
        journal = api_retries.attempts_path(self.output)
        api_retries.append_event(journal, {"event": "started", "id": "001", "request_id": "old", "attempt": 1})
        with journal.open("ab") as stream:
            stream.write(b'{"event":"fin')
        with patch.object(translate, "request_json", return_value=self.response()):
            self.assertEqual(self.command(initial=True), 0)
        values = api_retries.attempt_statistics(journal)
        self.assertEqual(values["001"]["api_attempts"], 2)
        self.assertEqual(values["001"]["unfinished_api_attempts"], 1)

    def test_invalid_retry_policy_fails_before_network(self):
        for policy in ({"max_retries": -1}, {"max_retries": True}, {"backoff_seconds": -1}, {"max_backoff_seconds": 100}, {"typo": 1}):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                api_retries.retry_policy(policy)
