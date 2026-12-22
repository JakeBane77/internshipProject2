"""Exercise desktop file previews and real local commands without LM Studio."""

import codecs
import ast
import io
import json
import os
import queue
import shlex
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.gui_runtime import CommandSession, ROOT, preset_command, python_executable, quote_command, read_preview
from src.gui_workflows import PRESETS, WORKFLOW_FORMS, workflow_arguments
from src.gui_defaults import DefaultHint, literal_default, workflow_defaults


class PreviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8-sig", newline="")
        return path

    def test_json_preserves_unicode_and_invalid_json_remains_readable(self):
        path = self.write("report.json", '{"translation":"Labas, pasauli! Ąžuolas"}')
        preview = read_preview(path)
        self.assertEqual(preview.kind, "json")
        self.assertEqual(json.loads(preview.source), json.loads(preview.text))
        self.assertIn("Ąžuolas", preview.text)
        path.write_text('{"incomplete":', encoding="utf-8")
        preview = read_preview(path)
        self.assertEqual(preview.kind, "text")
        self.assertIn("Invalid JSON", preview.note)
        self.assertEqual(preview.text, '{"incomplete":')

    def test_csv_quotes_newlines_delimiters_and_preview_limit(self):
        path = self.write("results.csv", 'id;translation\n1;"Labas; pasauli\nĄžuolas"\n2;Antras\n3;Trečias\n')
        preview = read_preview(path, max_rows=2)
        self.assertEqual(preview.kind, "csv")
        self.assertEqual(preview.columns, ["id", "translation"])
        self.assertEqual(preview.rows, [["1", "Labas; pasauli\nĄžuolas"], ["2", "Antras"]])
        self.assertIn("first 2 data rows", preview.note)
        self.assertIn("Trečias", preview.source)

    def test_empty_and_ragged_csv_remain_viewable(self):
        empty = read_preview(self.write("empty.csv", ""))
        self.assertEqual((empty.kind, empty.columns, empty.rows), ("csv", [], []))
        ragged = read_preview(self.write("ragged.csv", "a,b\n1,2,3\n4\n"))
        self.assertEqual(len(ragged.columns), 3)
        self.assertEqual(ragged.rows, [["1", "2", "3"], ["4"]])

    def test_html_preview_skips_scripts_styles_and_keeps_source(self):
        path = self.write("report.html", '<html><head><title>Hidden</title><style>body{}</style></head>'
                          '<body><h1>Results</h1><p>A &amp; B</p><script>alert("bad")</script>'
                          '<table><tr><td>Model</td><td>0.95</td></tr></table></body></html>')
        preview = read_preview(path)
        self.assertEqual(preview.kind, "html")
        self.assertIn("A & B", preview.text)
        self.assertIn("0.95", preview.text)
        self.assertNotIn("alert", preview.text)
        self.assertNotIn("body{}", preview.text)
        self.assertNotIn("Hidden", preview.text)
        self.assertIn("<script>", preview.source)

    def test_bounded_preview_does_not_change_file(self):
        path = self.write("large.json", '{"data": "' + "x" * 100 + '"}')
        original = path.read_bytes()
        preview = read_preview(path, max_bytes=32)
        self.assertIn("limited", preview.note)
        self.assertLessEqual(len(preview.source), 32)
        self.assertEqual(path.read_bytes(), original)

    def test_utf16_and_binary_files(self):
        path = self.root / "utf16.txt"
        path.write_bytes(codecs.BOM_UTF16_LE + "Ąžuolas".encode("utf-16-le"))
        self.assertEqual(read_preview(path).text, "Ąžuolas")
        path.write_bytes(b"not\x00text")
        with self.assertRaisesRegex(ValueError, "binary"):
            read_preview(path)

    def test_resume_requires_an_explicit_saved_path(self):
        with self.assertRaisesRegex(ValueError, "Select"):
            preset_command("Resume benchmark")
        command = preset_command("Validate experiment (dry run)", "data/my config's.json", windows=True)
        self.assertIn("'data/my config''s.json'", command)
        self.assertIn("'--dry-run'", command)
        self.assertIn("--list-instructions", preset_command("List instructions"))


class WorkflowArgumentTests(unittest.TestCase):
    def test_every_static_cli_option_has_a_gui_control_or_dedicated_workflow(self):
        for script in {preset[0] for preset in PRESETS.values()}:
            represented = set()
            for name, preset in PRESETS.items():
                if preset[0] != script:
                    continue
                form = WORKFLOW_FORMS[name]
                represented.update(control.option for control in (*form.paths, *form.values, *form.flags))
                represented.update(control.opposite for control in form.flags if control.opposite)
            if script == "run_benchmark.py":
                represented.add("--list-instructions")
            if script == "automated_benchmark.py":
                represented.add("--dry-run")
            tree = ast.parse((ROOT / script).read_text(encoding="utf-8-sig"))
            declared = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                        for arg in node.args if isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str) and arg.value.startswith("--")}
            self.assertFalse(declared - represented, f"GUI is missing options for {script}: {declared - represented}")

    def test_model_manager_cli_accepts_generated_load_options(self):
        import model_manager

        args = workflow_arguments("Load model", options={"model": "model/key", "--context-length": "4096",
            "--flash-attention": False, "--offload-kv-cache-to-gpu": True, "--context-checkpoints": "0"})
        with patch.object(model_manager, "ModelManager") as manager, redirect_stdout(io.StringIO()):
            manager.return_value.load.return_value = {"instance_id": "loaded-model"}
            self.assertEqual(model_manager.main(args[1:]), 0)
            call = manager.return_value.load.call_args
            self.assertEqual(call.args[0], "model/key")
            self.assertEqual(call.args[1]["context_length"], 4096)
            self.assertFalse(call.args[1]["flash_attention"])
            self.assertEqual(call.args[1]["context_checkpoints"], 0)

    def test_missing_cli_controls_cover_json_scoring_switches_and_model_loading(self):
        generation = {"temperature": 0.4, "seed": 7}
        args = workflow_arguments("Run benchmark", options={"--generation-settings": json.dumps(generation),
                                                          "--retry-policy": '{"max_retries": 1}'})
        self.assertEqual(json.loads(args[args.index("--generation-settings") + 1]), generation)
        with self.assertRaisesRegex(ValueError, "Generation settings"):
            workflow_arguments("Run benchmark", options={"--generation-settings": '{"unknown": 1}'})
        self.assertEqual(workflow_arguments("Score workflow", options={"--offline": False, "--html": True}),
                         ["score_workflow.py", "--no-offline", "--html"])
        self.assertIn("--no-html", workflow_arguments("Score workflow", options={"--no-html": True}))
        args = workflow_arguments("Load model", options={"model": "model/key", "--output": "receipt.json",
            "--context-length": "4096", "--flash-attention": False, "--offload-kv-cache-to-gpu": True,
            "--context-checkpoints": "0"})
        self.assertEqual(args[:3], ["model_manager.py", "load", "model/key"])
        self.assertIn("--no-flash-attention", args)
        self.assertIn("--offload-kv-cache-to-gpu", args)

    def test_comparison_keeps_mixed_paths_separate_and_quotes_each_one(self):
        paths = ["results/first model's run", "results/second model/report.json"]
        command = preset_command("Compare models", paths, options={"--output-dir": "results/comparison output", "--all-runs": True}, windows=False)
        arguments = shlex.split(command)[3:]
        self.assertEqual(arguments, ["--input", *paths, "--output-dir", "results/comparison output", "--all-runs"])
        windows = preset_command("Compare models", paths, windows=True)
        self.assertIn("'results/first model''s run' 'results/second model/report.json'", windows)

    def test_comparison_cli_receives_all_selected_inputs_and_output(self):
        import compare_models

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "model one's workflow", root / "model two" / "report.json"]
            report = dict(entries=[], groups=[], prompt_groups=[], heatmap_groups=[], notices=[])
            arguments = workflow_arguments("Compare models", paths, {"--output-dir": str(root), "--all-runs": True})[1:]
            with patch.object(compare_models, "select_reports", return_value=[({}, {})]) as selected, \
                    patch.object(compare_models, "build_comparison", return_value=report), \
                    patch.object(compare_models, "write_comparison", return_value=root / "report.html") as written, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(compare_models.main(arguments), 0)
            selected.assert_called_once_with(compare_models.ROOT / "results", paths, True)
            written.assert_called_once_with(report, root)

    def test_automation_dry_run_uses_multiple_datasets_models_and_prompts(self):
        import automated_benchmark

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            datasets = [root / "first dataset.csv", root / "second dataset's.csv"]
            for path in datasets:
                path.write_bytes((ROOT / "data" / "sample.csv").read_bytes())
            arguments = workflow_arguments("Validate experiment (dry run)", ROOT / "benchmark_config.json", {
                "--datasets": datasets, "--models": '"test/model-one" test/model-two',
                "--instructions": "strict_json final_check", "--limit-rows": "2", "--max-tokens": "64",
                "--offline": True, "--output-dir": str(root / "unused-output")})[1:]
            captured = io.StringIO()
            with redirect_stdout(captured):
                self.assertEqual(automated_benchmark.main(arguments), 0)
            config = json.loads(captured.getvalue())
            self.assertEqual(config["datasets"], [str(path.resolve()) for path in datasets])
            self.assertEqual([model["model"] for model in config["models"]], ["test/model-one", "test/model-two"])
            self.assertTrue(all(model["instructions"] == ["strict_json", "final_check"] for model in config["models"]))
            self.assertEqual(len(list(root.iterdir())), 2, "Dry run created output files")

    def test_single_input_workflows_reject_multiple_paths_and_unsupported_options(self):
        with self.assertRaisesRegex(ValueError, "only one path"):
            workflow_arguments("Run benchmark", ["first.csv", "second.csv"])
        with self.assertRaisesRegex(ValueError, "Unsupported options"):
            workflow_arguments("Resume automated benchmark", "saved-session", {"--offline": True})
        with self.assertRaisesRegex(ValueError, "positive integer"):
            workflow_arguments("Run benchmark", options={"--max-tokens": "0"})
        with self.assertRaisesRegex(ValueError, "positive number"):
            workflow_arguments("Run benchmark", options={"--timeout": "nan"})


class WorkflowDefaultTests(unittest.TestCase):
    def test_defaults_match_constants_without_inserting_inherited_cli_overrides(self):
        defaults = workflow_defaults("Run benchmark")
        self.assertEqual(defaults["--timeout"], 300)
        self.assertEqual(defaults["--max-tokens"], 512)
        self.assertEqual(defaults["--generation-settings"], literal_default("src/model_settings.py", "OPENAI_GENERATION_SETTINGS"))
        self.assertEqual(workflow_arguments("Run benchmark"), ["run_benchmark.py"])
        self.assertIsInstance(defaults["--model"], DefaultHint)

    def test_defaults_follow_experiment_paths_per_model_overrides_and_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "experiment.json"
            data = {"provider": "lmstudio", "models": [{"model": "a", "max_tokens": 640}, {"model": "b", "max_tokens": 256}],
                    "datasets": ["test data.csv"], "instructions": ["strict_json"],
                    "load_settings": {"context_length": 4096}, "benchmark": {"timeout": 77, "offline": True}}
            config.write_text(json.dumps(data), encoding="utf-8")
            defaults = workflow_defaults("Run automated benchmark", {"--config": str(config)})
            self.assertEqual(defaults["--datasets"], [str(root / "test data.csv")])
            self.assertEqual(defaults["--instructions"], ["strict_json"])
            self.assertEqual(defaults["--context-length"], 4096)
            self.assertEqual(defaults["--timeout"], 77)
            self.assertTrue(defaults["--offline"])
            self.assertIsInstance(defaults["--max-tokens"], DefaultHint)
            selected = workflow_defaults("Run automated benchmark", {"--config": str(config), "--models": "a"})
            self.assertEqual(selected["--max-tokens"], 640)
            data["benchmark"]["timeout"] = 1234
            config.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(workflow_defaults("Run automated benchmark", {"--config": str(config)})["--timeout"], 1234)

    def test_saved_workflow_defaults_are_reused_by_scoring_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = dict(base_url="http://localhost:6789", request_timeout_seconds=45, comet_model="saved.ckpt",
                          comet_device_requested="cuda", comet_batch_size=16, comet_offline=True, html_enabled=False)
            (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
            score = workflow_defaults("Score workflow", {"--workflow": str(root)})
            self.assertEqual(score["--model"], "saved.ckpt")
            self.assertEqual(score["--device"], "cuda")
            self.assertEqual(score["--batch-size"], 16)
            self.assertTrue(score["--offline"])
            self.assertFalse(score["--html"])
            resume = workflow_defaults("Resume benchmark", {"--resume": str(root)})
            self.assertEqual(resume["--base-url"], report["base_url"])
            self.assertEqual(resume["--timeout"], 45)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="gui commands '")
        self.root = Path(temporary.name)
        self.session = CommandSession()
        self.addCleanup(temporary.cleanup)
        self.addCleanup(self.cleanup_process)

    def cleanup_process(self):
        if self.session.running:
            self.session.kill()
            self.collect(timeout=10)
        if self.session.reader:
            self.session.reader.join(timeout=3)

    def script_command(self, source, *arguments):
        path = self.root / "test script's.py"
        path.write_text(source, encoding="utf-8")
        return quote_command([python_executable(), "-u", str(path), *arguments])

    def collect(self, *, timeout=15):
        output = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                kind, value = self.session.events.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "exit":
                self.session.reader.join(timeout=2)
                return "".join(output), value
            output.append(value)
        self.fail("Command did not exit within the test deadline")

    def test_streams_stdout_stderr_unicode_cwd_and_nonzero_exit(self):
        command = self.script_command("import os, sys\nprint(os.getcwd())\nprint(sys.argv[1])\n"
                                      "print('Ąžuolas', flush=True)\nprint('failure detail', file=sys.stderr)\nsys.exit(7)\n",
                                      "file's name; $HOME & more")
        self.session.start(command, self.root)
        output, code = self.collect()
        self.assertEqual(code, 7)
        for expected in (str(self.root), "file's name; $HOME & more", "Ąžuolas", "failure detail"):
            self.assertIn(expected, output)

    def test_json_arguments_keep_quotes_backslashes_and_unicode_through_the_shell(self):
        value = json.dumps({"temperature": 0.5, "text": 'Ąžuolas "quoted"', "path": "C:\\models\\test"}, ensure_ascii=False)
        self.session.start(self.script_command("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", value), self.root)
        output, code = self.collect()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.strip()), [value])

    def test_streams_a_prompt_before_newline_and_accepts_input(self):
        command = self.script_command("value = input('READY> ')\nprint('received: ' + value)\n")
        self.session.start(command, self.root)
        kind, prompt = self.session.events.get(timeout=10)
        self.assertEqual(kind, "output")
        self.assertIn("READY>", prompt)
        with self.assertRaisesRegex(RuntimeError, "already running"):
            self.session.start(command, self.root)
        self.session.send("Labas Ąžuolas")
        output, code = self.collect()
        self.assertEqual(code, 0)
        self.assertIn("received: Labas Ąžuolas", output)

    def test_force_stop_terminates_nested_process_and_session_can_restart(self):
        marker = self.root / "child.pid"
        command = self.script_command("import pathlib, subprocess, sys, time\n"
                                      "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
                                      "pathlib.Path('child.pid').write_text(str(child.pid))\n"
                                      "print('RUNNING', flush=True)\ntime.sleep(120)\n")
        self.session.start(command, self.root)
        self.assertIn("RUNNING", self.session.events.get(timeout=10)[1])
        self.session.kill()
        _, code = self.collect()
        self.assertNotEqual(code, 0)
        child_pid = int(marker.read_text())
        if os.name == "nt":
            import ctypes
            kernel = ctypes.windll.kernel32
            kernel.OpenProcess.restype = ctypes.c_void_p
            kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
            kernel.CloseHandle.argtypes = [ctypes.c_void_p]
            handle = kernel.OpenProcess(0x1000, False, child_pid)
            if handle:
                try:
                    status = ctypes.c_ulong()
                    self.assertTrue(kernel.GetExitCodeProcess(handle, ctypes.byref(status)))
                    self.assertNotEqual(status.value, 259, "Child process is still active")
                finally:
                    kernel.CloseHandle(handle)
        command = self.script_command("print('restarted')\n")
        self.session.start(command, self.root)
        output, code = self.collect()
        self.assertEqual(code, 0)
        self.assertIn("restarted", output)


class DesktopIntegrationTests(unittest.TestCase):
    def test_grey_defaults_overrides_config_refresh_and_boolean_negation(self):
        import tkinter as tk
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            try:
                app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            except tk.TclError as error:
                self.skipTest(f"Tk display unavailable: {error}")
            callbacks = []
            app.report_callback_exception = lambda *error: callbacks.append(error)
            try:
                controls = app.controls
                timeout = controls.value_fields["--timeout"]
                self.assertEqual(timeout.variable.get(), "300")
                self.assertEqual(timeout.widget.cget("style"), "Inherited.TEntry")
                self.assertNotIn("--timeout", app.command.get("1.0", "end"))
                dataset = controls.pickers["--input"]
                self.assertEqual(dataset.variable.get(), str(ROOT / "data" / "sample.csv"))
                self.assertEqual(dataset.get(), "")
                timeout.variable.set("450")
                self.assertEqual(timeout.widget.cget("style"), "Override.TEntry")
                self.assertIn("--timeout", app.command.get("1.0", "end"))
                timeout.variable.set("")
                timeout.widget.event_generate("<FocusOut>")
                self.assertEqual(timeout.variable.get(), "300")
                self.assertNotIn("--timeout", app.command.get("1.0", "end"))
                controls.edit_json("--generation-settings")
                window = next(widget for widget in controls.winfo_children() if isinstance(widget, tk.Toplevel))
                text = next(widget for widget in window.winfo_children()[0].winfo_children() if isinstance(widget, tk.Text))
                text.delete("1.0", "end")
                text.insert("1.0", '{"temperature": 0.4}')
                button = next(widget for widget in window.winfo_children()[0].winfo_children() if widget.winfo_class() == "TButton")
                button.invoke()
                self.assertIn("--generation-settings", app.command.get("1.0", "end"))
                controls.reset_overrides()
                self.assertNotIn("--generation-settings", app.command.get("1.0", "end"))

                configs = []
                for index, seconds in enumerate((91, 123)):
                    path = root / f"experiment{index}.json"
                    path.write_text(json.dumps({"models": ["test/model"], "datasets": ["data.csv"],
                        "instructions": ["strict_json"], "benchmark": {"timeout": seconds}}), encoding="utf-8")
                    configs.append(path)
                app.preset.set("Run automated benchmark")
                app._preset_changed()
                controls = app.controls
                controls.pickers["--config"].add([configs[0]])
                self.assertEqual(controls.variables["--timeout"].get(), "91")
                self.assertEqual(controls.pickers["--datasets"].get(), [])
                self.assertEqual(controls.pickers["--datasets"].listbox.get(0, "end"), (str(root / "data.csv"),))
                controls.variables["--timeout"].set("123")
                controls.pickers["--config"].add([configs[1]])
                self.assertEqual(controls.value_fields["--timeout"].widget.cget("style"), "Override.TEntry")
                controls.pickers["--config"].add([configs[0]])
                self.assertEqual(controls.variables["--timeout"].get(), "123")
                controls.reset_overrides()
                self.assertEqual(controls.variables["--timeout"].get(), "91")
                self.assertEqual(controls.value_fields["--timeout"].widget.cget("style"), "Inherited.TEntry")

                report = root / "report.json"
                report.write_text(json.dumps({"comet_model": "test.ckpt", "comet_device_requested": "cuda",
                    "comet_batch_size": 8, "comet_offline": True, "html_enabled": False}), encoding="utf-8")
                app.preset.set("Score workflow")
                app._preset_changed()
                app.controls.add_primary([report])
                self.assertEqual(app.controls.variables["--batch-size"].get(), "8")
                app.controls.flag_widgets["--offline"].invoke()
                self.assertIn("--no-offline", app.command.get("1.0", "end"))
                app.controls.flag_widgets["--html"].invoke()
                self.assertIn("--html", app.command.get("1.0", "end"))
                app.update()
                self.assertEqual(callbacks, [])
            finally:
                app.destroy()

    def test_workflow_buttons_accumulate_remove_and_clear_multiple_inputs(self):
        import tkinter as tk
        from src.desktop_gui import BenchmarkApp

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            try:
                app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            except tk.TclError as error:
                self.skipTest(f"Tk display unavailable: {error}")
            callbacks = []
            app.report_callback_exception = lambda *error: callbacks.append(error)
            try:
                app.preset.set("Compare models")
                app._preset_changed()
                picker = app.controls.pickers["--input"]
                folders = [str(root / "first model's run"), str(root / "second model")]
                reports = [str(root / "third model" / "report.json"), str(root / "fourth model" / "report.json")]
                with patch("src.gui_workflow_controls.filedialog.askdirectory", side_effect=folders):
                    picker.choose_folder()
                    picker.choose_folder()
                with patch("src.gui_workflow_controls.filedialog.askopenfilenames", return_value=reports):
                    picker.choose_files()
                picker.add(folders[:1])
                self.assertEqual(picker.get(), folders + reports)
                self.assertIn("4 inputs selected", picker.count.get())
                command = app.command.get("1.0", "end")
                self.assertIn("first model''s run" if os.name == "nt" else "first model", command)
                for path in (folders[1], *reports):
                    self.assertIn(path, command)
                picker.listbox.selection_set(1, 2)
                picker.remove_selected()
                self.assertEqual(picker.get(), [folders[0], reports[1]])
                self.assertNotIn(folders[1], app.command.get("1.0", "end"))
                picker.clear()
                self.assertNotIn("--input", app.command.get("1.0", "end"))
                self.assertIn("Compare models", app.run_button.cget("text"))
                self.assertFalse(app.settings_visible)
                app.toggle_workflow_settings()
                self.assertTrue(app.settings_visible)
                app.preset.set("Run automated benchmark")
                app._preset_changed()
                self.assertTrue(app.settings_visible)
                self.assertIn("--datasets", app.controls.pickers)
                app.controls.pickers["--datasets"].add(["one.csv", "two.csv"])
                self.assertIn("'one.csv' 'two.csv'" if os.name == "nt" else "one.csv two.csv", app.command.get("1.0", "end"))
                app.preset.set("Resume automated benchmark")
                app._preset_changed()
                self.assertNotIn("--datasets", app.controls.pickers)
                self.assertNotIn("--offline", app.controls.flag_variables)
                self.assertEqual(app.command.get("1.0", "end-1c"), "")
                session = root / "saved session"
                session.mkdir()
                (session / "automation.json").write_text(json.dumps({"configuration": {"base_url": "http://localhost:1234", "benchmark": {"timeout": 300}}}), encoding="utf-8")
                app.controls.add_primary([str(root / "saved session")])
                self.assertIn("--resume", app.command.get("1.0", "end"))
                app.controls.variables["--timeout"].set("-1")
                self.assertIn("positive", app.validation.get())
                self.assertEqual(app.command.get("1.0", "end-1c"), "")
                app.controls.variables["--timeout"].set("30")
                self.assertEqual(app.validation.get(), "")
                app.preset.set("List instructions")
                app._preset_changed()
                app.update()
                self.assertEqual(set(app.controls.pickers), {"--prompts-file"})
                self.assertNotIn("--timeout", app.command.get("1.0", "end"))
                self.assertEqual(callbacks, [])
            finally:
                app.destroy()

    def test_file_tabs_reload_and_a_real_command_completes_in_the_window(self):
        import tkinter as tk
        from src.desktop_gui import BenchmarkApp, FileTab

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            try:
                app = BenchmarkApp(root, preferences_path=Path(root) / "gui-prefs.json")
            except tk.TclError as error:
                self.skipTest(f"Tk display unavailable: {error}")
            callbacks = []
            app.report_callback_exception = lambda *error: callbacks.append(error)
            try:
                for name, content in (("log.txt", "Original output"), ("table.csv", "id,value\n1,Labas\n"),
                                      ("data.json", '{"value":"Ąžuolas"}'), ("report.html", "<h1>Results</h1>")):
                    path = root / name
                    path.write_text(content, encoding="utf-8")
                    app.open_file(path)
                    app.update()
                    self.assertIsInstance(app.current_tab(), FileTab)
                self.assertEqual(len(app.tabs), 4)
                self.assertEqual(str(app.browser_button["state"]), "normal")
                app.open_file(root / "table.csv")
                app.update()

                def descendants(widget):
                    for child in widget.winfo_children():
                        yield child
                        yield from descendants(child)

                widgets = list(descendants(app.current_tab()))
                tree = next(widget for widget in widgets if widget.winfo_class() == "Treeview")
                tree.selection_set("0")
                details = next(widget for widget in widgets if widget.winfo_class() == "TButton"
                               and widget.cget("text") == "Row details…")
                details.invoke()
                app.update()
                window = next(widget for widget in descendants(app.current_tab()) if isinstance(widget, tk.Toplevel))
                detail_text = next(widget for widget in descendants(window) if isinstance(widget, tk.Text))
                self.assertIn("value:\nLabas", detail_text.get("1.0", "end"))
                window.destroy()
                log = root / "log.txt"
                app.open_file(log)
                app.update()
                self.assertEqual(str(app.browser_button["state"]), "disabled")
                log.write_text("Updated output", encoding="utf-8")
                app.reload_file()
                self.assertEqual(len(app.tabs), 4)
                app.close_tab()
                self.assertEqual(len(app.tabs), 3)
                app.command.delete("1.0", "end")
                app.command.insert("1.0", quote_command([python_executable(), "-u", "-c", "print(12345)"]))
                app.run_command()
                deadline = time.monotonic() + 15
                while app.awaiting_exit and time.monotonic() < deadline:
                    app.update()
                    time.sleep(0.01)
                self.assertFalse(app.awaiting_exit)
                self.assertIn("12345", app.terminal.get("1.0", "end"))
                self.assertEqual(app.status.get(), "Completed · exit code 0")
                self.assertEqual(callbacks, [])
            finally:
                if app.session.running:
                    app.session.kill()
                app.destroy()


if __name__ == "__main__":
    unittest.main()
