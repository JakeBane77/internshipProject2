"""Regression checks for workflow isolation, responsive controls, and saved layout."""

import json
import os
import shlex
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

from src.desktop_gui import BenchmarkApp
from src.gui_preferences import GuiPreferences, csv_column_key
from src.gui_records import discover_recent_comparisons, discover_recent_runs, display_cell


class PreferenceAndDisplayTests(unittest.TestCase):
    def test_bad_preferences_are_ignored_and_identifiers_keep_exact_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gui.json"
            path.write_text("invalid JSON", encoding="utf-8")
            preferences = GuiPreferences(path)
            self.assertEqual(preferences.window(), {})
            preferences.data = {"window": {"width": "bad", "height": -1, "maximized": True},
                                "columns": {"recent": {"dataset": 240, "status": -50}}}
            self.assertEqual(preferences.window(), {"maximized": True})
            self.assertEqual(preferences.column_widths("recent"), {"dataset": 240})
            self.assertTrue(preferences.save())
            self.assertEqual(GuiPreferences(path).column_widths("recent"), {"dataset": 240})
        for header in ("request_id", "requestId", "request id", "request-id", "comet_model_id", "request_uuid", "id"):
            self.assertEqual(display_cell(header, "000123"), "000123")
        self.assertEqual(display_cell("request_seconds", "1.23456"), "1.23")

    def test_comparison_status_uses_saved_source_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tester_one" / "report.json"
            source.parent.mkdir()
            source.write_text(json.dumps({"model": "eurollm-9b", "status": "completed", "input_file": "sample.csv"}), encoding="utf-8")
            comparison = root / "comparison_one" / "comparison.json"
            comparison.parent.mkdir()
            (comparison.parent / "report.html").write_text("Saved report", encoding="utf-8")
            for snapshot_status, live_status, expected in (("partial", "completed", "Needs attention"),
                                                            ("completed", "failed", "Completed")):
                source.write_text(json.dumps({"model": "eurollm-9b", "status": live_status}), encoding="utf-8")
                comparison.write_text(json.dumps({"sources": [{"path": str(source), "status": snapshot_status}]}), encoding="utf-8")
                runs, _ = discover_recent_runs(root)
                comparisons, ignored = discover_recent_comparisons(root, runs)
                self.assertEqual(ignored, 0)
                self.assertEqual(comparisons[0].status, expected)


class DesktopRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.preferences = self.root / "gui.json"
        self.errors = []
        self.app = self.create_app()

    def create_app(self):
        app = BenchmarkApp(self.root, preferences_path=self.preferences)
        app.report_callback_exception = lambda *error: self.errors.append(error)
        return app

    def pump(self, seconds=0.32):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.app.update()
            time.sleep(0.005)

    def tearDown(self):
        try:
            if self.app is not None:
                self.app.destroy()
            self.assertEqual(self.errors, [])
        finally:
            self.temporary.cleanup()

    def test_header_endpoint_updates_command_defaults_and_advanced_field(self):
        app = self.app
        app.show_page("run")
        app.geometry("1080x720+0+0")
        app.update()
        selector = app.endpoint_selector
        self.assertTrue(selector.winfo_ismapped())
        self.assertGreater(selector.winfo_rootx(), app.winfo_rootx() + app.winfo_width() / 2)
        self.assertLessEqual(selector.winfo_rootx() + selector.winfo_width(), app.winfo_rootx() + app.winfo_width())
        self.assertLess(selector.winfo_rooty(), app.content.winfo_rooty())
        self.assertEqual(app.endpoint_provider.get(), "openai")
        app.endpoint_buttons["lmstudio"].invoke()
        self.assertEqual(app.controls.variables["--provider"].get(), "lmstudio")
        arguments = shlex.split(app.command.get("1.0", "end-1c"))
        self.assertEqual(arguments[arguments.index("--provider") + 1], "lmstudio")
        self.assertIn("top_k", app.controls.value_fields["--generation-settings"].default)
        app.controls.variables["--provider"].set("openai")
        self.assertEqual(app.endpoint_provider.get(), "openai")
        self.assertNotIn("top_k", app.controls.value_fields["--generation-settings"].default)
        arguments = shlex.split(app.command.get("1.0", "end-1c"))
        self.assertEqual(arguments[arguments.index("--provider") + 1], "openai")
        app.show_page("models")
        app.preset.set("Load model")
        app._preset_changed()
        app.controls.variables["model"].set("vendor/model")
        self.assertEqual(app.endpoint_provider.get(), "lmstudio")
        arguments = shlex.split(app.command.get("1.0", "end-1c"))
        self.assertEqual(arguments[arguments.index("--provider") + 1], "lmstudio")
        app.endpoint_buttons["openai"].invoke()
        self.assertIn("do not support loading", app.validation.get())
        self.assertEqual(app.command.get("1.0", "end-1c"), "")

    def test_header_endpoint_follows_config_drafts_and_locks_saved_automation(self):
        app = self.app
        dataset = self.root / "input.csv"
        dataset.write_text("id,classification,category,source,reference\n001,normal,ui,Hello,Labas\n", encoding="utf-8")
        config = self.root / "native.json"
        document = {"provider": "lmstudio", "models": ["model"], "datasets": [dataset.name]}
        config.write_text(json.dumps(document), encoding="utf-8")
        app.show_page("run")
        app.preset.set("Run automated benchmark")
        app._preset_changed()
        app.controls.pickers["--config"].add([str(config)])
        self.assertEqual(app.endpoint_provider.get(), "lmstudio")
        self.assertTrue(app.controls.value_fields["--provider"].inherited)
        app.endpoint_buttons["openai"].invoke()
        self.assertEqual(app.endpoint_provider.get(), "openai")
        self.assertEqual(json.loads(config.read_text(encoding="utf-8")), document)
        app.show_page("models")
        app.show_page("run")
        self.assertEqual(app.preset.get(), "Run automated benchmark")
        self.assertEqual(app.endpoint_provider.get(), "openai")
        app.preset.set("Score workflow")
        app._preset_changed()
        self.assertEqual(app.endpoint_provider.get(), "")
        self.assertTrue(all("disabled" in button.state() for button in app.endpoint_buttons.values()))
        session = self.root / "session"
        session.mkdir()
        manifest = {"configuration": {"provider": "lmstudio", "base_url": "http://localhost:1234", "benchmark": {"timeout": 300}}}
        (session / "automation.json").write_text(json.dumps(manifest), encoding="utf-8")
        app.preset.set("Resume automated benchmark")
        app._preset_changed()
        app.controls.add_primary([str(session)])
        self.assertEqual(app.endpoint_provider.get(), "lmstudio")
        self.assertEqual(app.endpoint_label.cget("text"), "Saved endpoint")
        self.assertTrue(all("disabled" in button.state() for button in app.endpoint_buttons.values()))
        app.endpoint_provider.set("openai")
        app._endpoint_changed()
        self.assertEqual(app.endpoint_provider.get(), "lmstudio")
        self.assertNotIn("--provider", shlex.split(app.command.get("1.0", "end-1c")))
        self.assertEqual(json.loads((session / "automation.json").read_text(encoding="utf-8")), manifest)

    def test_header_endpoint_is_locked_while_a_command_runs(self):
        app = self.app
        original = app.command.get("1.0", "end-1c")
        app.awaiting_exit = True
        app._set_running(True)
        self.assertTrue(all("disabled" in button.state() for button in app.endpoint_buttons.values()))
        app.endpoint_buttons["lmstudio"].invoke()
        self.assertEqual(app.endpoint_provider.get(), "openai")
        self.assertEqual(app.command.get("1.0", "end-1c"), original)
        app.awaiting_exit = False
        app._set_running(False)
        self.assertTrue(all("disabled" not in button.state() for button in app.endpoint_buttons.values()))

    def test_custom_commands_do_not_replace_workflow_commands_or_drafts(self):
        app = self.app
        app.show_page("run")
        app.controls.variables["--timeout"].set("450")
        benchmark = app.command.get("1.0", "end-1c")
        app.custom_command.insert("1.0", "Write-Output 'custom command'")
        with patch.object(app.session, "start") as start:
            app.run_custom_command()
            self.assertEqual(start.call_args.args[0], "Write-Output 'custom command'")
            self.assertEqual(app.command.get("1.0", "end-1c"), benchmark)
            app.awaiting_exit = False
            app._set_running(False)
            app.show_page("run")
            app.run_button.invoke()
            self.assertEqual(start.call_args.args[0], benchmark)
        app.awaiting_exit = False
        app._set_running(False)
        app.show_page("compare")
        inputs = [str(self.root / "one"), str(self.root / "two")]
        app.controls.add_primary(inputs)
        app.show_page("models")
        app.show_page("run")
        self.assertEqual(app.controls.variables["--timeout"].get(), "450")
        self.assertEqual(app.command.get("1.0", "end-1c"), benchmark)
        app.show_page("compare")
        self.assertEqual(app.controls.pickers["--input"].get(), inputs)
        app.show_results()
        self.assertEqual(app.current_page, "results")

    def test_small_window_keeps_start_visible_and_translate_only_hides_evaluation(self):
        app = self.app
        app.show_page("run")
        app.geometry("1080x720+0+0")
        app.update()
        self.assertTrue(app.run_button.winfo_ismapped())
        self.assertLessEqual(app.run_button.winfo_rooty() + app.run_button.winfo_height(),
                             app.content.winfo_rooty() + app.content.winfo_height())
        app.controls.flag_variables["--translate-only"].set(True)
        app._update_configuration()
        app.update()
        self.assertIn("--translate-only", app.command.get("1.0", "end"))
        self.assertFalse(app.evaluation_tags.winfo_ismapped())
        app.controls.flag_variables["--translate-only"].set(False)
        app._update_configuration()
        app.update()
        self.assertTrue(app.evaluation_tags.winfo_ismapped())

    def test_prompt_chooser_matches_main_form_and_rejects_empty_selection(self):
        app = self.app
        app.show_page("run")
        window = app.controls.choose_prompts()
        selected = window.selected
        self.assertEqual(selected, {alias for alias, variable in app.prompt_variables.items() if variable.get()})
        before = app.command.get("1.0", "end-1c")
        window.clear_selection()
        window.use_button.invoke()
        self.assertTrue(window.winfo_exists())
        self.assertEqual(app.command.get("1.0", "end-1c"), before)
        window.toggle_selected("injection_resistant")
        window.use_button.invoke()
        app._update_configuration()
        self.assertEqual(app.controls.instruction_selection(), ["injection_resistant"])
        self.assertEqual(sum(variable.get() for variable in app.prompt_variables.values()), 1)
        app.controls.set_instruction_selection([])
        self.assertIn("Select at least one", app.validation.get())
        self.assertEqual(app.command.get("1.0", "end-1c"), "")

    def test_search_is_debounced_and_pending_callbacks_are_cancelled(self):
        app = self.app
        app.show_page("recent")
        with patch.object(app, "_populate_recent_table", wraps=app._populate_recent_table) as populate:
            for text in ("e", "eu", "euro"):
                app.recent_query.set(text)
            self.assertEqual(populate.call_count, 0)
            self.pump()
            self.assertEqual(populate.call_count, 1)
        csv = self.root / "translations.csv"
        csv.write_text("source,prediction\nHello,Labas\nGoodbye,Viso\n", encoding="utf-8")
        app.open_file(csv)
        tab = app.current_tab()
        tab.row_query.set("Hello")
        self.assertEqual(len(tab.table.get_children()), 2)
        self.pump()
        self.assertEqual(len(tab.table.get_children()), 1)
        tab.row_query.set("pending")
        app.close_tab()
        self.assertFalse(tab.row_search.pending)
        self.pump()

    def test_window_size_and_column_widths_survive_restart(self):
        app = self.app
        app.geometry("1180x780+0+0")
        app.update()
        expected_size = (app.winfo_width(), app.winfo_height())
        app.show_page("recent")
        app.update()
        app.recent_table.column("dataset", width=217)
        app.update()
        expected_recent = app.recent_table.column("dataset", "width")
        csv = self.root / "translations.csv"
        csv.write_text("source,prediction\nHello,Labas\n", encoding="utf-8")
        app.open_file(csv)
        app.update()
        app.current_tab().table.column("0", width=231)
        app.current_tab().table.column("1", width=347)
        app.close_tab()
        app.files.column("#0", width=302)
        app.destroy()
        self.app = self.create_app()
        self.app.update()
        self.assertEqual((self.app.winfo_width(), self.app.winfo_height()), expected_size)
        self.assertEqual(self.app.preferences.column_widths("recent")["dataset"], expected_recent)
        self.app.show_page("recent")
        self.app.update()
        self.assertEqual(self.app.recent_table.column("dataset", "width"), expected_recent)
        self.assertEqual(self.app.preferences.column_widths("project_files")["#0"], 302)
        self.app.open_file(csv)
        self.assertEqual(self.app.current_tab().table.column("0", "width"), 231)
        self.assertEqual(self.app.current_tab().table.column("1", "width"), 347)
        self.assertEqual(self.app.preferences.column_widths(csv_column_key(["source", "prediction"]))["0"], 231)

    @unittest.skipUnless(os.name == "nt", "Windows maximized state")
    def test_maximized_state_restores_with_normal_size_intact(self):
        app = self.app
        app.geometry("1180x780+0+0")
        app.update()
        normal = app.normal_window_size
        app.state("zoomed")
        app.update()
        app.destroy()
        saved = GuiPreferences(self.preferences).window()
        self.assertTrue(saved["maximized"])
        self.assertEqual((saved["width"], saved["height"]), normal)
        self.app = self.create_app()
        self.app.update()
        self.assertEqual(self.app.state(), "zoomed")
        self.app.state("normal")
        self.app.update()
        self.assertEqual((self.app.winfo_width(), self.app.winfo_height()), normal)


if __name__ == "__main__":
    unittest.main()
