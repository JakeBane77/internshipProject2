"""Read HTML in a real embedded engine, plus graceful fallback without it."""

import importlib.util
import os
import queue
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from src.desktop_gui import BenchmarkApp, FileTab
from src.gui_runtime import PREVIEW_BYTES, ROOT, read_preview


class HTMLReaderFallbackTests(unittest.TestCase):
    def test_missing_renderer_preserves_html_text_and_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.html"
            source = "<h1>Results Ąžuolas</h1><script>window.test=4</script>"
            path.write_text(source, encoding="utf-8")
            try:
                app = BenchmarkApp(directory, preferences_path=Path(directory) / "gui-prefs.json")
            except tk.TclError as error:
                self.skipTest(f"Tk display unavailable: {error}")
            try:
                with patch("src.gui_html_reader.create_native_view", side_effect=ImportError("missing renderer")):
                    app.open_file(path)
                app.update()
                tab = app.current_tab()
                self.assertIsInstance(tab, FileTab)
                self.assertEqual([tab.views.tab(page, "text") for page in tab.views.tabs()], ["Rendered HTML", "Text", "Source"])
                self.assertIsNone(tab.html_reader.browser)
                self.assertIn("missing renderer", tab.html_reader.error)
                self.assertEqual(read_preview(path).source, source)
                self.assertEqual(str(app.browser_button["state"]), "normal")
            finally:
                app.destroy()


@unittest.skipUnless(os.name == "nt" and importlib.util.find_spec("tkwebview"), "Windows HTML renderer is optional")
class NativeHTMLInitializationTests(unittest.TestCase):
    def test_native_callbacks_and_repeated_cold_initialization_in_a_subprocess(self):
        # A thread-state regression is fatal to Python, so isolate this check.
        script = r'''
import ctypes, os, sys, time, tkinter as tk
from pathlib import Path
from src.desktop_gui import BenchmarkApp
from src.gui_html_reader import native_call

folder = Path(sys.argv[1])
os.environ['WEBVIEW2_USER_DATA_FOLDER'] = str(folder / 'browser-profile')
path = folder / 'report.html'
path.write_text('<meta charset="utf-8"><title>Cold reader</title><p>HTML</p>', encoding='utf-8')
app = BenchmarkApp(folder, preferences_path=Path(folder) / "gui-prefs.json")
ticks, callbacks = [], []
app.report_callback_exception = lambda *error: callbacks.append(error)
app.tk.createcommand('native_probe', lambda: ticks.append('probe'))
version = str(tk.TclVersion).replace('.', '')
try:
    library = ctypes.CDLL(f'tcl{version}t.dll')
except OSError:
    library = ctypes.CDLL(f'tcl{version}.dll')
evaluate = library.Tcl_EvalEx
evaluate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
evaluate.restype = ctypes.c_int
interpreter = app.tk.interpaddr()
assert native_call(app, lambda: evaluate(interpreter, b'native_probe', -1, 0)) == 0
assert ticks == ['probe']
app.tk.deletecommand('native_probe')

def tick():
    ticks.append('timer')
    app.status.set(f'Native callbacks {len(ticks)}')
    app.after(5, tick)

tick()
for index in range(3):
    app.open_file(path)
    reader = app.current_tab().html_reader
    assert reader.browser is not None, reader.error
    deadline = time.monotonic() + 20
    while not reader.loaded and time.monotonic() < deadline:
        app.update()
        time.sleep(0.01)
    assert reader.loaded
    app.close_tab()
assert len(ticks) > 1
assert not callbacks, callbacks
app.destroy()
print('NATIVE_CALLBACKS_OK', len(ticks))
'''
        temporary = tempfile.TemporaryDirectory(prefix="native HTML cold ")

        def cleanup_profile():
            self.assertEqual(Path(temporary.name).resolve().parent, Path(tempfile.gettempdir()).resolve())
            # The browser flushes its profile just after the host process exits.
            for attempt in range(100):
                try:
                    temporary.cleanup()
                    return
                except PermissionError:
                    if attempt == 99:
                        raise
                    time.sleep(0.1)

        self.addCleanup(cleanup_profile)
        result = subprocess.run([sys.executable, "-B", "-c", script, temporary.name], cwd=ROOT,
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("NATIVE_CALLBACKS_OK", result.stdout)


@unittest.skipUnless(os.name == "nt" and importlib.util.find_spec("tkwebview"), "Windows HTML renderer is optional")
class NativeHTMLReaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="HTML reader Ąžuolas '")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        try:
            self.app = BenchmarkApp(self.root, preferences_path=Path(self.root) / "gui-prefs.json")
        except tk.TclError as error:
            self.skipTest(f"Tk display unavailable: {error}")
        self.addCleanup(self.app.destroy)
        self.app.toggle_workflow_settings()
        self.callbacks = []
        self.app.report_callback_exception = lambda *error: self.callbacks.append(error)

    def wait_for(self, predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.update()
            if predicate():
                return
            time.sleep(0.01)
        self.fail("Embedded HTML reader did not finish within the test deadline")

    def open(self, path):
        self.app.open_file(path)
        tab = self.app.current_tab()
        reader = tab.html_reader
        if reader.browser is None:
            if any(message in reader.error for message in ("create webview failed", "webview library not loaded")):
                self.skipTest(f"WebView2 Runtime unavailable: {reader.error}")
            self.fail(f"HTML renderer could not initialize: {reader.error}")
        self.wait_for(lambda: reader.loaded)
        self.wait_for(lambda: reader.browser.winfo_height() > 60)
        return tab, reader

    def evaluate(self, reader, expression):
        result = queue.Queue()
        token = str(time.monotonic_ns())
        name = "__reader_test_probe"
        if not hasattr(reader, "_test_pending"):
            reader._test_pending = {}

            def receive(payload):
                pending = reader._test_pending.get(payload.get("token"))
                if pending is not None:
                    pending.put_nowait(payload.get("value"))

            reader.browser.bindjs(name, receive)
        reader._test_pending[token] = result
        # Binding installation and script execution are asynchronous in WebView2.
        reader.browser.eval("(() => { const send = () => { "
                            f"if (typeof window.{name} === 'function') window.{name}({{token:'{token}',value:({expression})}}); "
                            "else setTimeout(send, 10); }; send(); })();")
        self.wait_for(lambda: not result.empty())
        reader._test_pending.pop(token, None)
        return result.get_nowait()

    def test_full_html_javascript_assets_find_zoom_navigation_reload_and_artifacts(self):
        path = self.root / "large report.html"
        (self.root / "style.css").write_text("#message{color:rgb(23,85,121)}", encoding="utf-8")
        (self.root / "image.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="blue"/></svg>', encoding="utf-8")
        (self.root / "details.html").write_text('<title>Details</title><h1>Second page</h1>', encoding="utf-8")
        csv = self.root / "values Ąžuolas.csv"
        csv.write_text("id,value\n001,Labas\n", encoding="utf-8")
        source = ('<!doctype html><meta charset="utf-8"><title>Reader test</title><link rel="stylesheet" href="style.css">'
                  '<h1 id="message">Waiting</h1><img id="image" src="image.svg">'
                  '<button id="action" onclick="this.textContent=\'Clicked\'">Click</button>'
                  '<a id="details" href="details.html">Next page</a>'
                  f'<a id="artifact" href="{csv.name}">CSV output</a><!--' + 'x' * PREVIEW_BYTES + '-->'
                  '<script>document.getElementById("message").textContent="Ąžuolas runtime " + (2+2);</script>')
        path.write_text(source, encoding="utf-8")
        tab, reader = self.open(path)
        self.assertIn("limited", read_preview(path).note)
        state = self.evaluate(reader, "({text:document.getElementById('message').textContent,color:getComputedStyle(document.getElementById('message')).color,image:document.getElementById('image').naturalWidth})")
        self.assertEqual(state["text"], "Ąžuolas runtime 4")
        self.assertEqual(state["color"], "rgb(23, 85, 121)")
        self.assertEqual(state["image"], 20)
        previous_height = reader.browser.winfo_height()
        self.assertTrue(self.app.viewer_expanded)
        self.app.toggle_viewer_layout()
        self.app.update()
        restored_height = reader.browser.winfo_height()
        self.assertLess(restored_height, previous_height)
        self.app.toggle_viewer_layout()
        self.app.update()
        self.assertGreater(reader.browser.winfo_height(), restored_height)
        reader.browser.eval("document.getElementById('action').click();")
        self.assertEqual(self.evaluate(reader, "document.getElementById('action').textContent"), "Clicked")
        reader.zoom.set("125%")
        reader.set_zoom()
        self.assertEqual(self.evaluate(reader, "document.documentElement.style.zoom"), "1.25")
        reader.search.set("Ąžuolas runtime")
        reader.find()
        self.wait_for(lambda: reader.status.get() == "Match selected")

        reader.browser.eval("document.getElementById('details').click();")
        self.wait_for(lambda: reader.current_url.endswith("details.html"))
        reader.back()
        self.wait_for(lambda: reader.current_url == path.as_uri())
        reader.forward()
        self.wait_for(lambda: reader.current_url.endswith("details.html"))
        reader.home()
        self.wait_for(lambda: reader.loaded and reader.current_url == path.as_uri())
        path.write_text(source.replace("Ąžuolas runtime ", "Updated runtime "), encoding="utf-8")
        reader.reload()
        self.wait_for(lambda: reader.loaded)
        self.assertEqual(self.evaluate(reader, "document.getElementById('message').textContent"), "Updated runtime 4")

        tab.views.select(tab.views.tabs()[2])
        self.app.update()
        self.assertFalse(reader.winfo_ismapped())
        tab.views.select(tab.views.tabs()[0])
        self.app.update()
        reader.browser.eval("document.getElementById('artifact').click();")
        self.wait_for(lambda: self.app.current_tab().path == csv)
        self.assertIn(csv, self.app.tabs)
        self.app.viewer.select(tab)
        self.app.close_tab()
        self.assertIsNone(reader.browser.webview.pwebview)
        self.assertEqual(self.callbacks, [])

    def test_generated_benchmark_dashboard_renders_its_javascript_controls(self):
        from test_report_dashboard import ReviewDashboardTests
        from src.benchmark_reports import save_reports
        import export_html

        fixtures = ReviewDashboardTests()
        fixtures.setUp()
        self.addCleanup(fixtures.doCleanups)
        path, report = fixtures.fixtures.workflow(model="HTML reader model")
        save_reports(report, path.parent)
        destination, _, _ = export_html.export_report(path.parent / "report.md")
        _, reader = self.open(destination)
        state = self.evaluate(reader, "({dashboard:!!document.getElementById('review-dashboard'), controls:document.querySelectorAll('#review-models button').length, prompts:document.getElementById('review-prompt').options.length, text:document.getElementById('review-dashboard').innerText})")
        self.assertTrue(state["dashboard"])
        self.assertGreater(state["controls"], 0)
        self.assertGreater(state["prompts"], 0)
        self.assertIn("HTML reader model", state["text"])
        self.assertEqual(self.callbacks, [])

    def test_compatible_benchmark_and_comparison_render_nullable_settings_and_omitted_sampling(self):
        from test_report_dashboard import ReviewDashboardTests
        from src.benchmark_reports import save_reports
        import compare_models
        import export_html

        fixtures = ReviewDashboardTests()
        fixtures.setUp()
        self.addCleanup(fixtures.doCleanups)
        reports = []
        for index, name in enumerate(("Compatible model", "Unavailable metadata")):
            path, report = fixtures.fixtures.workflow(name=f"compatible-{index}", model=name)
            report.update(provider="openai", temperature=None, seed=None, max_tokens=1024,
                          generation_settings={"temperature": None, "seed": None, "max_completion_tokens": 1024})
            report["runs"][0]["model_settings"] = {"snapshots": [{
                "provider": "openai", "request": {"parameters": {"max_completion_tokens": 1024}},
                "server": {"status": "partial" if index == 0 else "unavailable", "load_settings": None,
                           "model": {"id": name, "quantization": None} if index == 0 else None}}]}
            save_reports(report, path.parent)
            reports.append((path, report))

        single, _, _ = export_html.export_report(reports[0][0].with_name("report.md"))
        comparison = compare_models.build_comparison(reports)
        combined = compare_models.write_comparison(comparison, fixtures.root / "compatible-comparison")
        for destination in (single, combined):
            with self.subTest(report=destination.name):
                _, reader = self.open(destination)
                state = self.evaluate(reader, "({controls:document.querySelectorAll('#review-models button').length, prompts:document.getElementById('review-prompt').options.length, sources:document.getElementById('review-case').options.length, text:document.getElementById('review-dashboard').innerText})")
                self.assertGreater(state["controls"], 0)
                self.assertGreater(state["prompts"], 0)
                self.assertEqual(state["sources"], 3)
                self.assertIn("Compatible model", state["text"])
                self.assertIn("temperature not supplied", state["text"])
                self.assertIn("max tokens 1024", state["text"])
                self.assertIn("Hello 3", state["text"])
                self.assertEqual(self.callbacks, [])


if __name__ == "__main__":
    unittest.main()
