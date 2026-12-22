"""Read-only model discovery and asynchronous GUI selection."""

import copy
import shlex
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from src.desktop_gui import BenchmarkApp
from src.gui_model_picker import AvailableModel, available_models


RECORDS = [
    {"key": "vendor/model-a", "type": "llm", "display_name": "Model A", "quantization": {"name": "Q8_0"},
     "max_context_length": 4096, "loaded_instances": [{"id": "instance-a"}, {"id": "instance-a-2"}]},
    {"key": "vendor/model-b", "type": "vlm", "display_name": "Model B", "quantization": "Q4_K_M", "loaded_instances": []},
    {"key": "embedding", "type": "embedding", "loaded_instances": [{"id": "embedding-instance"}]},
]


class ModelDiscoveryTests(unittest.TestCase):
    def test_native_records_provide_workflow_appropriate_ids_and_exclude_embeddings(self):
        with patch("src.gui_model_picker.ModelManager.list_models", return_value=copy.deepcopy(RECORDS)):
            rows = available_models("http://localhost:1234", 5, provider="lmstudio")
            self.assertEqual([row.value for row in rows], ["instance-a", "instance-a-2", "vendor/model-b"])
            self.assertEqual(rows[0].quantization, "Q8_0")
            self.assertEqual(rows[0].context, "4,096")
            self.assertEqual(rows[-1].state, "Not loaded")
            self.assertEqual([row.value for row in available_models("http://localhost:1234", 5, "load", provider="lmstudio")],
                             ["vendor/model-a", "vendor/model-b"])
            self.assertEqual([row.value for row in available_models("http://localhost:1234", 5, "multiple", provider="lmstudio")],
                             ["vendor/model-a", "vendor/model-b"])
            self.assertEqual([row.value for row in available_models("http://localhost:1234", 5, "unload", provider="lmstudio")],
                             ["instance-a", "instance-a-2"])

    def test_invalid_server_does_not_make_a_request(self):
        with patch("src.gui_model_picker.ModelManager.list_models") as request:
            with self.assertRaises(ValueError):
                available_models("file:///local", 5, provider="lmstudio")
            request.assert_not_called()


class ModelPickerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.app = BenchmarkApp(root, preferences_path=root / "gui.json")
        self.errors = []
        self.app.report_callback_exception = lambda *error: self.errors.append(error)
        self.app.show_page("run")
        self.pump(0.15)

    def tearDown(self):
        try:
            if self.app is not None:
                self.app.destroy()
            self.assertEqual(self.errors, [])
        finally:
            self.temporary.cleanup()

    def pump(self, seconds=0.1):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.update()
            time.sleep(0.005)

    def wait_for(self, condition):
        deadline = time.monotonic() + 3
        while not condition() and time.monotonic() < deadline:
            self.pump(0.02)
        self.assertTrue(condition())

    def test_click_fetches_configured_server_and_selection_updates_command(self):
        app = self.app
        app.controls.variables["--base-url"].set("http://localhost:4321")
        app.controls.variables["--timeout"].set("17")
        picker = app.primary_model_picker
        rows = [AvailableModel("Model A", "instance-a", "Loaded", "Q8_0", "4,096")]
        with patch("src.gui_model_picker.available_models", return_value=rows) as fetch:
            self.assertFalse(app.awaiting_exit)
            app.primary_model.event_generate("<Button-1>")
            self.wait_for(lambda: picker.popup is not None and not picker.loading)
            fetch.assert_called_once_with("http://localhost:4321", 10, "benchmark", provider="openai", api_key_env="OPENAI_API_KEY")
            picker.table.selection_set("0")
            picker.apply()
            self.assertEqual(app.controls.variables["--model"].get(), "instance-a")
            self.assertIn("instance-a", app.command.get("1.0", "end"))
            self.assertIsNone(picker.popup)
            self.assertFalse(app.awaiting_exit)

    def test_automation_selects_multiple_downloaded_model_keys(self):
        app = self.app
        app.preset.set("Run automated benchmark")
        app._preset_changed()
        picker = app.primary_model_picker
        rows = [AvailableModel("Model A", "vendor/model-a", "Loaded", "Q8_0", "4,096"),
                AvailableModel("Model B", "vendor/model-b", "Not loaded", "Q4", "—")]
        with patch("src.gui_model_picker.available_models", return_value=rows) as fetch:
            picker.open()
            self.wait_for(lambda: not picker.loading)
            self.assertEqual(fetch.call_args.args[2], "multiple")
            picker.table.selection_set(("0", "1"))
            picker.apply()
        self.assertEqual(shlex.split(app.controls.variables["--models"].get()), ["vendor/model-a", "vendor/model-b"])
        self.assertIn("--models", app.command.get("1.0", "end"))
        self.assertFalse(app.awaiting_exit)

    def test_endpoint_toggle_closes_old_picker_and_queries_selected_backend(self):
        app = self.app
        picker = app.primary_model_picker
        rows = [AvailableModel("Model A", "model-a", "Available", "Not reported", "Not reported")]
        with patch("src.gui_model_picker.available_models", return_value=rows) as fetch:
            picker.open()
            self.wait_for(lambda: not picker.loading)
            self.assertEqual(fetch.call_args.kwargs["provider"], "openai")
            app.endpoint_buttons["lmstudio"].invoke()
            self.assertIsNone(picker.popup)
            self.assertIsNone(picker.timer)
            picker.open()
            self.wait_for(lambda: not picker.loading)
            self.assertEqual(fetch.call_args.kwargs["provider"], "lmstudio")

    def test_server_failure_and_empty_list_preserve_manual_value(self):
        app = self.app
        app.controls.variables["--model"].set("manual/model")
        picker = app.primary_model_picker
        with patch("src.gui_model_picker.available_models", side_effect=OSError("server offline")):
            picker.open()
            self.wait_for(lambda: not picker.loading)
            self.assertIn("server offline", picker.status.get())
            self.assertEqual(picker.table.get_children(), ())
            self.assertIn("disabled", picker.select_button.state())
            picker.query.set("model")
            picker.search.flush()
            self.assertIn("server offline", picker.status.get())
        with patch("src.gui_model_picker.available_models", return_value=[]):
            picker.refresh()
            self.wait_for(lambda: not picker.loading)
            self.assertIn("No available models", picker.status.get())
        self.assertEqual(app.controls.variables["--model"].get(), "manual/model")

    def test_closed_picker_ignores_late_response_after_reopening(self):
        picker = self.app.primary_model_picker
        started, release = threading.Event(), threading.Event()
        calls = []

        def fetch(*args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                started.set()
                release.wait(2)
                return [AvailableModel("Old", "old", "Loaded", "Q4", "1,024")]
            return [AvailableModel("New", "new", "Loaded", "Q8", "2,048")]

        try:
            with patch("src.gui_model_picker.available_models", side_effect=fetch):
                picker.open()
                self.wait_for(started.is_set)
                self.assertTrue(picker.loading)
                picker.close()
                self.assertIsNone(picker.timer)
                picker.open()
                self.wait_for(lambda: not picker.loading)
                release.set()
                self.pump(0.15)
                self.assertEqual([row.value for row in picker.rows], ["new"])
        finally:
            release.set()

    def test_advanced_model_picker_and_scoring_checkpoint_are_distinct(self):
        app = self.app
        field = app.controls.value_fields["--model"]
        self.assertEqual(field.model_chooser.mode, "benchmark")
        app.show_page("models")
        app.preset.set("Unload model")
        app._preset_changed()
        picker = app.primary_model_picker
        self.assertEqual(picker.mode, "unload")
        with patch("src.gui_model_picker.available_models", return_value=[AvailableModel("A", "exact-instance", "Loaded", "Q4", "2,048")]):
            picker.open()
            self.wait_for(lambda: not picker.loading)
            picker.table.selection_set("0")
            picker.apply()
        self.assertEqual(app.controls.variables["model"].get(), "exact-instance")
        app.show_page("run")
        app.preset.set("Score workflow")
        app._preset_changed()
        self.assertIsNone(app.primary_model_picker)
        self.assertFalse(hasattr(app.controls.value_fields["--model"], "model_chooser"))
