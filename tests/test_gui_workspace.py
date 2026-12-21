"""Readable history, table presentation, and focused desktop navigation."""

import json
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.design_system import COLORS, report_css
from src.gui_records import (RecentAutomation, RecentComparison, RecentRun, RecentTranslation, default_columns, discover_recent_comparisons,
                             discover_recent_runs, display_cell, friendly_model)
from src.gui_table_filters import filter_matches


class WorkspaceDataTests(unittest.TestCase):
    def test_comparisons_link_runs_across_relocation_and_portable_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = root / "tester_original" / "report.json"
            report.parent.mkdir()
            report.write_text(json.dumps({"model": "eurollm-9b", "input_file": "sample.csv", "status": "completed",
                                          "created_at_utc": "2026-12-18T09:00:00Z"}), encoding="utf-8")
            runs, _ = discover_recent_runs(root)
            for name in ("comparison_first", "automated_session/comparison_second"):
                folder = root / name
                folder.mkdir(parents=True)
                (folder / "comparison.json").write_text(json.dumps({"created_at_utc": "2026-12-18T10:00:00Z",
                    "sources": [{"path": "C:/previous/workspace/results/tester_original/report.json", "source_index": 1},
                                {"path": "C:/previous/workspace/results/tester_deleted/report.json", "source_index": 2}],
                    "entries": ["x" * 500000]}), encoding="utf-8")
                (folder / "report.html").write_text("<html></html>", encoding="utf-8")
                snapshot = folder / "assets" / "source_02" / "report.json"
                snapshot.parent.mkdir(parents=True)
                snapshot.write_text(json.dumps({"model": "qwen3-4b", "input_file": "movies.csv", "status": "completed",
                                                "created_at_utc": "2026-12-18T09:05:00Z"}), encoding="utf-8")
            comparisons, ignored = discover_recent_comparisons(root, runs)
            self.assertEqual(ignored, 0)
            self.assertEqual(len(comparisons), 2)
            for comparison in comparisons:
                self.assertEqual(comparison.status, "Completed")
                self.assertIn("EuroLLM 9B vs Qwen3 4B", comparison.title)
                self.assertEqual(comparison.dataset, "sample.csv, movies.csv")
                self.assertEqual(comparison.runs[0].report, report.resolve())
                self.assertTrue(comparison.runs[0].resumable)
                self.assertFalse(comparison.runs[1].resumable)
                self.assertEqual(comparison.runs[1].report.parent.name, "source_02")
            snapshot.unlink()
            comparisons, ignored = discover_recent_comparisons(root, runs)
            self.assertEqual(ignored, 0)
            incomplete = next(item for item in comparisons if item.report.parent.name == "comparison_second")
            self.assertEqual(incomplete.runs[1].status, "Unavailable")
            self.assertEqual(incomplete.status, "Needs attention")

    def test_column_filter_text_and_numeric_semantics(self):
        self.assertTrue(filter_matches("EuroLLM 9B", "eurollm-9b", "Contains", "EURO"))
        self.assertTrue(filter_matches("0.835", "0.83456789", "Equals", "0.83456789"))
        self.assertFalse(filter_matches("0.835", "0.83456789", "At least", "0.835"))
        self.assertTrue(filter_matches("0.835", "0.83456789", "At most", "0.835"))
        self.assertFalse(filter_matches("", "", "At least", "0"))
        self.assertFalse(filter_matches("NaN", "NaN", "At least", "0"))
        self.assertTrue(filter_matches("", "", "Equals", ""))
        self.assertFalse(filter_matches("001", "001", "Equals", "1"))
        self.assertFalse(filter_matches("Completed", "Completed", "Not equal", "COMPLETED"))

    def test_recent_runs_include_nested_automation_and_resolve_original_dataset_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manual = root / "tester_20261218_113800" / "report.json"
            manual.parent.mkdir()
            manual.write_text(json.dumps({"model": "eurollm-9b-instruct@q5_k_m", "input_file": "C:\\data\\sample.csv",
                "status": "completed", "created_at_utc": "2026-12-18T09:38:00+00:00"}), encoding="utf-8")
            session = root / "automated_20261218_144319_027872"
            relative = "workflows/001/tester_20261218_144400/report.json"
            report = session / relative
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({"model": "qwen/qwen3-4b-2507", "input_file": "inputs/01_snapshot.csv",
                "status": "partial", "created_at_utc": "2026-12-18T12:44:00+00:00"}), encoding="utf-8")
            (session / "automation.json").write_text(json.dumps({"datasets": [{"snapshot": "inputs/01_snapshot.csv", "original": "C:\\data\\movies.csv"}],
                "jobs": [{"workflow": relative, "input": "inputs/01_snapshot.csv"}]}), encoding="utf-8")
            runs, ignored = discover_recent_runs(root)
            self.assertEqual(ignored, 0)
            self.assertEqual([run.dataset for run in runs], ["movies.csv", "sample.csv"])
            self.assertEqual([friendly_model(run.model) for run in runs], ["Qwen3 4B", "EuroLLM 9B"])
            self.assertEqual(runs[0].status, "Needs attention")
            self.assertNotIn("automated_", runs[0].title)
            self.assertNotIn("tester_", runs[0].title)
            self.assertEqual(runs[1].date_label, f"18 Dec, {datetime.fromisoformat('2026-12-18T09:38:00+00:00').astimezone():%H:%M}")

    def test_table_defaults_hide_technical_fields_and_format_display_only(self):
        columns = ["id", "model", "prompt_format", "instruction_variant", "source", "reference", "prediction", "finish_reason",
                   "elapsed_seconds", "error", "comet_score", "bleu_score", "chrfpp_score", "input_sha256", "signature", "run_id"]
        indices = default_columns(columns)
        self.assertEqual([columns[index] for index in indices], ["source", "prediction", "comet_score", "bleu_score", "chrfpp_score", "elapsed_seconds"])
        raw = "0.834567892345"
        self.assertEqual(display_cell("comet_score", raw), "0.835")
        self.assertEqual(raw, "0.834567892345")
        self.assertEqual(display_cell("elapsed_seconds", "1.23456789"), "1.23")
        self.assertEqual(display_cell("id", "001"), "001")
        self.assertIn(COLORS["accent"], report_css())


class WorkspaceNavigationTests(unittest.TestCase):
    def test_history_paginates_only_roots_and_preserves_complete_nested_output(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = []
            created = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
            for index in range(25):
                path = root / "results" / f"tester_{index}" / "report.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"model": f"model{index}", "input_file": "sample.csv", "status": "completed",
                                            "created_at_utc": created.isoformat()}), encoding="utf-8")
                reports.append(path)
            translations = reports[0].parent / "translations"
            translations.mkdir()
            for index in range(25):
                (translations / f"{index:02}_prompt.csv").write_text("source,prediction\nHello,Labas\n", encoding="utf-8")
            comparisons = []
            for index in range(21):
                path = root / "results" / f"comparison_{index}" / "comparison.json"
                path.parent.mkdir()
                path.write_text(json.dumps({"created_at_utc": (created - timedelta(minutes=index)).isoformat(),
                    "sources": [{"path": str(report)} for report in (reports if index == 0 else reports[:1])]}), encoding="utf-8")
                (path.parent / "report.html").write_text("<html></html>", encoding="utf-8")
                comparisons.append(path)
            app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            errors = []
            app.report_callback_exception = lambda *error: errors.append(error)
            try:
                app.show_page("recent")
                app.update()
                first = str(comparisons[0])
                self.assertEqual(len(app.recent_table.get_children()), 20)
                self.assertEqual(app.recent_page_label.get(), "Page 1 of 2")
                self.assertIn("1–20 of 21", app.recent_page_range.get())
                children = app.recent_table.get_children(first)
                self.assertEqual(len(children), 25)
                self.assertEqual(len(app.recent_table.get_children(children[0])), 25)
                app.recent_table.item(first, open=True)
                app.recent_table.item(children[0], open=True)
                app.recent_table.selection_set(first)
                self.assertEqual(len(app.selected_runs()), 25)
                app.recent_next_button.invoke()
                self.assertEqual(app.recent_page, 1)
                self.assertEqual(app.recent_table.get_children(), (str(comparisons[20]),))
                self.assertEqual(app.recent_page_label.get(), "Page 2 of 2")
                self.assertIn("disabled", app.recent_next_button.state())
                self.assertNotIn("disabled", app.recent_previous_button.state())
                self.assertEqual(app.selected_runs(), [])
                app.recent_previous_button.invoke()
                self.assertTrue(app.recent_table.item(first, "open"))
                self.assertTrue(app.recent_table.item(children[0], "open"))
                app.recent_next_button.invoke()
                app.recent_collapse_button.invoke()
                app.recent_previous_button.invoke()
                self.assertFalse(app.recent_table.item(first, "open"))
                self.assertFalse(app.recent_table.item(children[0], "open"))
                app.recent_next_button.invoke()
                app.recent_query.set("model24")
                app.recent_search.flush()
                self.assertEqual(app.recent_page, 0)
                self.assertEqual(app.recent_table.get_children(), (first,))
                self.assertEqual(app.recent_page_label.get(), "Page 1 of 1")
                app.recent_query.set("absent")
                app.recent_search.flush()
                self.assertEqual(app.recent_table.get_children(), ())
                self.assertEqual(app.recent_page_range.get(), "No matching items")
                self.assertIn("disabled", app.recent_previous_button.state())
                self.assertIn("disabled", app.recent_next_button.state())
                app.recent_query.set("")
                app.recent_search.flush()
                app.recent_next_button.invoke()
                app.recent_scope_buttons["translations"].invoke()
                self.assertEqual(app.recent_page, 0)
                self.assertEqual(len(app.recent_table.get_children()), 20)
                self.assertEqual(app.recent_page_count, 2)
                app.recent_scope_buttons["all"].invoke()
                app.recent_next_button.invoke()
                comparisons[-1].unlink()
                app.refresh_recent_runs()
                self.assertEqual(app.recent_page, 0)
                self.assertEqual(app.recent_page_count, 1)
                self.assertEqual(len(app.recent_table.get_children()), 20)
                self.assertIn("disabled", app.recent_next_button.state())
                app.update()
                self.assertEqual(errors, [])
            finally:
                app.destroy()

    def test_history_categories_nest_sessions_comparisons_runs_and_translation_files(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "results" / "automated_session"
            session.mkdir(parents=True)
            manifest = session / "automation.json"
            manifest.write_text(json.dumps({"status": "interrupted", "created_at_utc": "2026-12-18T08:00:00Z",
                "configuration": {"models": [{"model": "eurollm-9b"}, {"model": "qwen3-4b"}], "datasets": ["sample.csv"]}}), encoding="utf-8")
            reports = []
            for index, model in enumerate(("eurollm-9b", "qwen3-4b", "gemma-3-12b")):
                report = session / "workflows" / f"{index:03}" / f"tester_{index}" / "report.json"
                report.parent.mkdir(parents=True)
                report.write_text(json.dumps({"model": model, "input_file": "sample.csv", "status": "completed",
                                              "created_at_utc": "2026-12-18T09:00:00Z"}), encoding="utf-8")
                translations = report.parent / "translations"
                translations.mkdir()
                for name in ("01_injection_resistant.csv", "02_final_check.csv"):
                    (translations / name).write_text("source,prediction\nHello,Labas\n", encoding="utf-8")
                reports.append(report)
            comparison = session / "comparison_one" / "comparison.json"
            comparison.parent.mkdir()
            comparison.write_text(json.dumps({"created_at_utc": "2026-12-18T10:00:00Z",
                "sources": [{"path": str(report)} for report in reports[:2]]}), encoding="utf-8")
            (comparison.parent / "report.html").write_text("<html></html>", encoding="utf-8")
            empty = root / "results" / "automated_empty" / "automation.json"
            empty.parent.mkdir()
            empty.write_text(json.dumps({"status": "failed", "created_at_utc": "2026-12-18T11:00:00Z"}), encoding="utf-8")
            app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            errors = []
            app.report_callback_exception = lambda *error: errors.append(error)
            try:
                app.show_page("recent")
                app.update()
                session_id = str(manifest)
                comparison_id = f"{session_id}::{comparison}"
                run_id = f"{comparison_id}::{reports[0]}"
                leaf_id = app.recent_table.get_children(run_id)[0]
                self.assertEqual(app.recent_table.parent(comparison_id), session_id)
                self.assertEqual(app.recent_table.parent(run_id), comparison_id)
                self.assertEqual(app.recent_table.parent(leaf_id), run_id)
                self.assertIsInstance(app.recent_nodes[leaf_id], RecentTranslation)
                self.assertTrue(app.recent_table.exists(f"{session_id}::{reports[2]}"))
                self.assertEqual(len([record for record in app.recent_nodes.values() if isinstance(record, RecentRun)]), 3)
                app.recent_table.selection_set((session_id, run_id, leaf_id))
                self.assertEqual(len(app.selected_runs()), 3)
                app.recent_scope_buttons["automated"].invoke()
                self.assertIn("selected", app.recent_scope_buttons["automated"].state())
                self.assertNotIn("selected", app.recent_scope_buttons["all"].state())
                self.assertEqual(len(app.recent_table.get_children()), 2)
                self.assertTrue(all(isinstance(app.recent_nodes[item], RecentAutomation) for item in app.recent_table.get_children()))
                app.recent_scope_buttons["comparisons"].invoke()
                self.assertEqual(app.recent_table.get_children(), (str(comparison),))
                app.recent_scope_buttons["translations"].invoke()
                self.assertEqual(len(app.recent_table.get_children()), 3)
                self.assertTrue(all(isinstance(app.recent_nodes[item], RecentRun) for item in app.recent_table.get_children()))
                self.assertTrue(all(len(app.recent_table.get_children(item)) == 2 for item in app.recent_table.get_children()))
                app.recent_scope_buttons["all"].invoke()
                app.recent_query.set("final check")
                app.recent_search.flush()
                self.assertTrue(app.recent_table.exists(session_id))
                self.assertTrue(app.recent_table.exists(comparison_id))
                self.assertTrue(all(record.report.name == "02_final_check.csv" for record in app.recent_nodes.values()
                                    if isinstance(record, RecentTranslation)))
                self.assertTrue(app.recent_table.item(session_id, "open"))
                app.recent_collapse_button.invoke()
                app.refresh_recent_runs()
                self.assertFalse(any(app.recent_table.item(item, "open") for item in app.recent_nodes))
                app.recent_query.set("")
                app.recent_search.flush()
                app.recent_table.selection_set(leaf_id)
                with patch.object(app, "open_file") as open_file:
                    app.open_selected_run()
                    open_file.assert_called_once_with(reports[0].parent / "translations" / "01_injection_resistant.csv")
                app.recent_table.selection_set(session_id)
                app.update()
                self.assertEqual(app.recent_actions["resume"].cget("text"), "Resume session")
                app.resume_selected_run()
                self.assertEqual(app.preset.get(), "Resume automated benchmark")
                self.assertIn("--resume", app.command.get("1.0", "end"))
                self.assertEqual(errors, [])
            finally:
                app.destroy()

    def test_html_automatically_expands_new_reused_and_selected_tabs_in_both_views(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            html = root / "report.html"
            html.write_text("<html><body>Report</body></html>", encoding="utf-8")
            csv = root / "table.csv"
            csv.write_text("source,prediction\nHello,Labas\n", encoding="utf-8")
            app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            try:
                app.open_file(csv, page="files")
                with patch("src.gui_html_reader.create_native_view", side_effect=ImportError("missing renderer")):
                    app.open_file(html, page="files")
                app.update()
                self.assertEqual(app.current_page, "files")
                self.assertTrue(app.viewer_expanded)
                self.assertFalse(app.files.winfo_ismapped())
                self.assertFalse(app.pages["results"].heading.winfo_ismapped())
                app.toggle_viewer_layout()
                app.update()
                self.assertTrue(app.files.winfo_ismapped())
                app.open_file(html, page="files")
                self.assertTrue(app.viewer_expanded)
                app.show_page("files")
                app.viewer.select(app.tabs[csv])
                app.update()
                self.assertFalse(app.viewer_expanded)
                app.viewer.select(app.tabs[html])
                app.update()
                self.assertTrue(app.viewer_expanded)
                app.show_page("results")
                app.update()
                app.toggle_viewer_layout()
                app.open_file(html)
                app.update()
                self.assertEqual(app.current_page, "results")
                self.assertTrue(app.viewer_expanded)
                self.assertEqual(len(app.tabs), 2)
            finally:
                app.destroy()

    def test_startup_guide_brand_help_and_feature_links_preserve_work(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            app = BenchmarkApp(directory, preferences_path=Path(directory) / "gui-prefs.json")
            errors = []
            app.report_callback_exception = lambda *error: errors.append(error)
            try:
                app.update()
                self.assertEqual(app.current_page, "guide")
                self.assertTrue(app.pages["guide"].winfo_ismapped())
                self.assertTrue(app.sidebar.winfo_ismapped())
                self.assertFalse(app.configure_page.winfo_ismapped())
                self.assertEqual(tuple(app.guide_links), ("run", "compare", "monitor", "results", "recent", "files", "models"))
                self.assertEqual(tuple(app.nav_buttons), tuple(app.guide_links))
                with patch.object(app.session, "start") as start:
                    app.guide_start_button.invoke()
                    self.assertEqual(app.current_page, "run")
                    app.controls.variables["--timeout"].set("450")
                    command = app.command.get("1.0", "end-1c")
                    app.brand_button.invoke()
                    app.update()
                    self.assertEqual(app.current_page, "guide")
                    self.assertTrue(app.pages["guide"].winfo_ismapped())
                    app.guide_start_button.invoke()
                    self.assertEqual(app.controls.variables["--timeout"].get(), "450")
                    self.assertEqual(app.command.get("1.0", "end-1c"), command)
                    output = Path(directory) / "notes.txt"
                    output.write_text("Saved output", encoding="utf-8")
                    app.open_file(output)
                    tab = app.current_tab()
                    app.show_help()
                    self.assertEqual(app.current_page, "guide")
                    for target, button in app.guide_links.items():
                        button.invoke()
                        app.update()
                        self.assertEqual(app.current_page, target)
                        app.brand_button.invoke()
                    self.assertIn(output, app.tabs)
                    self.assertTrue(tab.winfo_exists())
                    start.assert_not_called()
                self.assertEqual(errors, [])
            finally:
                app.destroy()

    def test_comparison_history_nests_filters_and_routes_actions(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = []
            for index, model in enumerate(("eurollm-9b", "qwen3-4b", "gemma-3-12b")):
                path = root / "results" / f"tester_{index}" / "report.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"model": model, "input_file": "sample.csv", "status": "completed",
                                            "created_at_utc": "2026-12-18T09:00:00Z"}), encoding="utf-8")
                reports.append(path)
            comparisons = []
            for index in range(2):
                path = root / "results" / f"comparison_{index}" / "comparison.json"
                path.parent.mkdir()
                path.write_text(json.dumps({"created_at_utc": f"2026-12-18T1{index}:00:00Z",
                    "sources": [{"path": str(report)} for report in reports[:2]]}), encoding="utf-8")
                (path.parent / "report.html").write_text("<html></html>", encoding="utf-8")
                (path.parent / "segments.csv").write_text("model,source\nEuroLLM,Hello\n", encoding="utf-8")
                comparisons.append(path)
            app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            errors = []
            app.report_callback_exception = lambda *error: errors.append(error)
            try:
                app.show_page("recent")
                app.update()
                parents = app.recent_table.get_children()
                self.assertFalse(hasattr(app, "recent_filters"))
                self.assertEqual(parents, (str(comparisons[1]), str(comparisons[0]), str(reports[2])))
                parent = parents[0]
                children = app.recent_table.get_children(parent)
                self.assertEqual(len(children), 2)
                self.assertFalse(app.recent_table.item(parent, "open"))
                app.recent_table.item(parent, open=True)
                app.recent_table.selection_set(parent)
                app.update()
                self.assertIn("disabled", app.recent_actions["resume"].state())
                with patch.object(app, "open_file") as open_file:
                    app.open_selected_run()
                    open_file.assert_called_once_with(comparisons[1].parent / "report.html")
                with patch.object(app, "open_file") as open_file:
                    app.open_run_segments()
                    open_file.assert_called_once_with(comparisons[1].parent / "segments.csv")
                app.refresh_recent_runs()
                self.assertTrue(app.recent_table.item(parent, "open"))
                self.assertEqual(app.recent_table.selection(), (parent,))
                app.recent_table.selection_set((parent, parents[1], children[0]))
                self.assertEqual(len(app.selected_runs()), 2)
                app.recent_scope_buttons["comparisons"].invoke()
                self.assertEqual(app.recent_table.get_children(), parents[:2])
                app.recent_scope_buttons["translations"].invoke()
                self.assertEqual(len(app.recent_table.get_children()), 3)
                self.assertTrue(all(isinstance(app.recent_nodes[item], RecentRun) for item in app.recent_table.get_children()))
                app.recent_scope_buttons["automated"].invoke()
                self.assertEqual(app.recent_table.get_children(), ())
                app.recent_scope_buttons["all"].invoke()
                app.recent_query.set("absent")
                app.recent_search.flush()
                self.assertEqual(app.recent_table.get_children(), ())
                app.recent_query.set("")
                app.recent_search.flush()
                app.recent_table.item(parent, open=True)
                app.recent_collapse_button.invoke()
                self.assertFalse(any(app.recent_table.item(item, "open") for item in app.recent_nodes))
                app.refresh_recent_runs()
                self.assertFalse(app.recent_table.item(parent, "open"))
                child = app.recent_table.get_children(parent)[0]
                app.recent_table.selection_set(child)
                app.update()
                self.assertNotIn("disabled", app.recent_actions["resume"].state())
                app.recent_table.selection_set(parent)
                app.compare_selected_runs()
                self.assertEqual(app.current_page, "compare")
                self.assertEqual(len(app.controls.pickers["--input"].get()), 2)
                self.assertEqual(errors, [])
            finally:
                app.destroy()

    def test_pages_keep_navigation_permanent_and_history_populates_comparison(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, model in enumerate(("eurollm-9b-instruct@q5_k_m", "qwen/qwen3-4b-2507")):
                folder = root / "results" / f"tester_20261218_11380{index}"
                folder.mkdir(parents=True)
                (folder / "report.json").write_text(json.dumps({"model": model, "input_file": "data/sample.csv", "status": "completed",
                    "created_at_utc": f"2026-12-18T09:38:0{index}+00:00"}), encoding="utf-8")
            try:
                app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            except tk.TclError as error:
                self.skipTest(f"Tk display unavailable: {error}")
            errors = []
            app.report_callback_exception = lambda *error: errors.append(error)
            try:
                app.update()
                self.assertEqual(app.bootstrap_style.theme.name, "translation")
                self.assertEqual(app.current_page, "guide")
                app.guide_start_button.invoke()
                self.assertEqual(app.current_page, "run")
                self.assertIn("results", app.nav_buttons)
                self.assertNotIn("segments", app.nav_buttons)
                self.assertNotIn("reports", app.nav_buttons)
                self.assertTrue(app.sidebar.winfo_ismapped())
                self.assertFalse(app.terminal.winfo_ismapped())
                self.assertFalse(app.files.winfo_ismapped())
                self.assertFalse(app.command.winfo_ismapped())
                self.assertFalse(app.controls.winfo_ismapped())
                app.show_page("monitor")
                app.update()
                self.assertTrue(app.terminal.winfo_ismapped())
                self.assertFalse(app.configure_page.winfo_ismapped())
                app.show_page("recent")
                app.update()
                def run_ids():
                    return [identifier for identifier, record in app.recent_nodes.items() if isinstance(record, RecentRun)]

                self.assertEqual(len(app.recent_table.get_children()), 2)
                self.assertEqual(len(run_ids()), 2)
                app.recent_query.set("EUROLLM")
                app.recent_search.flush()
                self.assertEqual(len(run_ids()), 1)
                app.recent_query.set("Failed")
                app.recent_search.flush()
                self.assertEqual(app.recent_table.get_children(), ())
                app.recent_query.set("EUROLLM")
                app.recent_search.flush()
                app.refresh_recent_runs()
                self.assertEqual(len(run_ids()), 1)
                app.recent_query.set("Qwen")
                app.recent_search.flush()
                self.assertEqual(len(run_ids()), 1)
                app.recent_query.set("")
                app.recent_search.flush()
                app.recent_table.selection_set(app.recent_table.get_children())
                app.compare_selected_runs()
                app.update()
                self.assertEqual(app.current_page, "compare")
                self.assertEqual(len(app.controls.pickers["--input"].get()), 2)
                self.assertIn("--input", app.command.get("1.0", "end"))
                app.show_page("files")
                app.update()
                self.assertTrue(app.files.winfo_ismapped())
                self.assertFalse(app.terminal.winfo_ismapped())
                self.assertTrue(app.sidebar.winfo_ismapped())
                app.toggle_viewer_layout()
                app.show_page("files")
                app.update()
                self.assertTrue(app.files.winfo_ismapped())
                self.assertFalse(app.viewer_expanded)
                self.assertEqual(errors, [])
            finally:
                app.destroy()

    def test_csv_column_filters_combine_search_numeric_bounds_and_hidden_fields(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "translations.csv"
            source = ("id,model,source,reference,prediction,comet_score,elapsed_seconds,finish_reason,input_sha256\n"
                      "001,qwen,Hello,Labas,Labas,0.83456789,1.23456789,stop,hash-a\n"
                      "002,qwen,Goodbye,Viso,Viso,0.9,2,stop,hash-a\n"
                      "003,euro,Hello,Labas,Labas,0.95,3,length,hash-b\n")
            path.write_text(source, encoding="utf-8", newline="")
            app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            try:
                app.open_file(path)
                tab = app.current_tab()
                filters = tab.column_filters
                filters.select_column("5")
                filters.operator.set("At least")
                filters.value.set("0.835")
                filters.add()
                self.assertEqual(tab.table.get_children(), ("1", "2"))
                filters.select_column("8")  # The hash column remains hidden in the table.
                filters.operator.set("Equals")
                filters.value.set("hash-a")
                filters.add()
                self.assertEqual(tab.table.get_children(), ("1",))
                self.assertIn("1 of 3", tab.row_count.get())
                tab.row_query.set("Hello")
                tab.row_search.flush()
                self.assertEqual(tab.table.get_children(), ())
                filters.remove(filters.conditions[0])
                self.assertEqual(tab.table.get_children(), ("0",))
                filters.clear()
                self.assertEqual(tab.table.get_children(), ("0", "2"))
                tab.row_query.set("")
                tab.row_search.flush()
                self.assertEqual(tab.table.get_children(), ("0", "1", "2"))
                filters.select_column("5")
                filters.operator.set("At least")
                filters.value.set("invalid")
                filters.add()
                self.assertTrue(filters.error.get())
                self.assertEqual(filters.conditions, [])
                self.assertEqual(path.read_text(encoding="utf-8"), source)
            finally:
                app.destroy()

    def test_segment_view_keeps_exact_values_in_source_and_row_details(self):
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = "id,model,source,reference,prediction,comet_score,elapsed_seconds,finish_reason,input_sha256\n001,test/model,Hello,Labas,Labas,0.834567892345,1.23456789,stop,internal-hash\n"
            path = root / "segments.csv"
            path.write_text(source, encoding="utf-8", newline="")
            try:
                app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            except tk.TclError as error:
                self.skipTest(f"Tk display unavailable: {error}")
            try:
                app.open_file(path)
                app.update()
                tab = app.current_tab()
                self.assertEqual(app.current_page, "results")
                self.assertFalse(app.files.winfo_ismapped())
                self.assertLess(len(tab.table.cget("displaycolumns")), 9)
                self.assertEqual(tab.table.set("0", "5"), "0.835")
                self.assertEqual(tab.table.set("0", "6"), "1.23")
                self.assertEqual(path.read_text(encoding="utf-8"), source)
                tab.row_query.set("not present")
                tab.row_search.flush()
                self.assertEqual(tab.table.get_children(), ())
                tab.row_query.set("Hello")
                tab.row_search.flush()
                self.assertEqual(len(tab.table.get_children()), 1)
                report = root / "report.html"
                report.write_text("<html><body>Benchmark report</body></html>", encoding="utf-8")
                with patch("src.gui_html_reader.create_native_view", side_effect=ImportError("missing renderer")):
                    app.open_file(report)
                app.update()
                self.assertEqual(app.current_page, "results")
                self.assertEqual(app.current_tab().path, report)
                self.assertEqual(app.viewer.tab(tab, "state"), "normal")
                app.viewer.select(tab)
                app.update()
                self.assertEqual(app.current_page, "results")
                self.assertEqual(app.current_tab().path, path)
                app.show_page("files")
                app.update()
                self.assertTrue(app.files.winfo_ismapped())
                self.assertEqual(app.current_tab().path, path)
                app.show_page("results")
                app.update()
                self.assertFalse(app.files.winfo_ismapped())
                self.assertEqual(app.current_tab().path, path)
                for variable in app.prompt_variables.values():
                    variable.set(False)
                app._prompts_changed()
                self.assertEqual(app.command.get("1.0", "end-1c"), "")
                self.assertIn("Select at least one", app.validation.get())
                app.controls.variables["--timeout"].set("301")
                self.assertEqual(app.command.get("1.0", "end-1c"), "")
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
