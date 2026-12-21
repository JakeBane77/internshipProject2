"""Embedded Windows HTML reader using the system WebView2 runtime."""

import json
import os
import queue
import tempfile
import tkinter as tk
import ctypes
from uuid import uuid4
from functools import lru_cache
from pathlib import Path
from tkinter import ttk
from urllib.parse import urlsplit
from urllib.request import url2pathname
from src.design_system import report_css


STATUS_SCRIPT = r"""
(() => {
  const notify = data => window.__benchmark_reader_status(data).catch(() => {});
  window.addEventListener('DOMContentLoaded', () => {
    if (document.getElementById('review-dashboard')) {
      const style = document.createElement('style');
      style.textContent = __DESKTOP_DESIGN_CSS__;
      document.head.append(style);
    }
    notify({kind: 'loaded', title: document.title, url: location.href});
  }, {once: true});
  window.addEventListener('hashchange', () => notify({kind: 'location', url: location.href}));
  document.addEventListener('click', event => {
    const anchor = event.target instanceof Element ? event.target.closest('a[href]') : null;
    if (!anchor || event.ctrlKey || event.shiftKey || event.metaKey || event.altKey) return;
    const url = new URL(anchor.href, location.href);
    if (__OPEN_ARTIFACTS__ && url.protocol === 'file:' && /\.(txt|csv|json|md|log)$/i.test(url.pathname)) {
      event.preventDefault();
      notify({kind: 'artifact', url: url.href});
    }
  });
})();
"""


@lru_cache(maxsize=1)
def _tcl_command_api():
    version = str(tk.TclVersion).replace(".", "")
    library = None
    for name in (f"tcl{version}t.dll", f"tcl{version}.dll"):
        try:
            library = ctypes.CDLL(name)
            break
        except OSError:
            pass
    if library is None:
        raise RuntimeError("The loaded Tcl library could not be found for the HTML reader.")
    count_type = ctypes.c_ssize_t if tk.TclVersion >= 9 else ctypes.c_int
    callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, count_type, ctypes.c_void_p)
    create = library.Tcl_CreateObjCommand
    create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, callback_type, ctypes.c_void_p, ctypes.c_void_p]
    create.restype = ctypes.c_void_p
    return create, callback_type


def native_call(widget, function):
    """Keep Tk's thread state active while native WebView code pumps messages.

    Calling the DLL directly from Python can re-enter Tk callbacks with a null
    Tk thread state. Enter via a native Tcl command, not a Python Tcl command
    (which clears that state). The callback itself must not call Tk methods.
    """
    create, callback_type = _tcl_command_api()
    result, errors = [], []

    @callback_type
    def invoke(client, interpreter, count, objects):
        try:
            result.append(function())
        except BaseException as error:
            errors.append(error)
        return 0

    command = "::__native_html_" + uuid4().hex
    if not create(widget.tk.interpaddr(), command.encode("ascii"), invoke, None, None):
        raise RuntimeError("Could not register the HTML reader's native event bridge.")
    try:
        widget.tk.call(command)
    finally:
        widget.tk.call("rename", command, "")
    if errors:
        raise errors[0]
    return result[0]


class NativeProxy:
    def __init__(self, widget, engine):
        self.widget, self.engine = widget, engine

    def __getattr__(self, name):
        attribute = getattr(self.engine, name)
        if callable(attribute):
            return lambda *args, **kwargs: native_call(self.widget, lambda: attribute(*args, **kwargs))
        return attribute


def create_native_view(parent):
    if os.name != "nt":
        raise RuntimeError("The embedded HTML reader currently requires Windows. Text, Source, and Open in browser remain available.")
    from tkwebview import TkWebview
    from tkwebview.core import Webview

    cache = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "TranslationBenchmark" / "WebView2"
    os.environ.setdefault("WEBVIEW2_USER_DATA_FOLDER", str(cache))

    class ManagedWebview(TkWebview):
        def __init__(self, parent):
            tk.Frame.__init__(self, parent, bg="white", width=1, height=1)
            self.update()
            handle = self.winfo_id()
            engine = native_call(self, lambda: Webview(debug=False, window=handle))
            self.webview = NativeProxy(self, engine)
            self.mode = 0
            self.bind("<Configure>", self.on_configure)

        def destroy(self):
            engine = getattr(self, "webview", None)
            if engine is not None:
                engine.destroy()
            super().destroy()

    return ManagedWebview(parent)


class HTMLReader(ttk.Frame):
    def __init__(self, parent, path, *, on_open_file=None):
        super().__init__(parent)
        self.path = Path(path).resolve()
        self.current_url = self.path.as_uri()
        self.on_open_file = on_open_file
        self.events = queue.Queue(maxsize=64)
        self.browser = None
        self.poll_timer = None
        self.loaded = False
        self.error = ""
        self.address = tk.StringVar(value=self.current_url)
        self.search = tk.StringVar()
        self.zoom = tk.StringVar(value="100%")
        self.status = tk.StringVar(value="Loading HTML…")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        controls = ttk.Frame(self, padding=(5, 4))
        controls.grid(row=0, column=0, sticky="ew")
        for label, action in (("Back", self.back), ("Forward", self.forward), ("Home", self.home), ("Reload", self.reload)):
            ttk.Button(controls, text=label, width=7, command=action).pack(side="left", padx=(0, 3))
        ttk.Label(controls, text="Zoom").pack(side="left", padx=(8, 4))
        zoom = ttk.Combobox(controls, textvariable=self.zoom, state="readonly", width=6,
                            values=("50%", "75%", "100%", "125%", "150%", "175%", "200%"))
        zoom.pack(side="left")
        zoom.bind("<<ComboboxSelected>>", lambda event: self.set_zoom())
        searchbar = ttk.Frame(self, padding=(5, 0, 5, 4))
        searchbar.grid(row=1, column=0, sticky="ew")
        searchbar.columnconfigure(1, weight=1)
        ttk.Label(searchbar, text="Find").grid(row=0, column=0, padx=(0, 8))
        search = ttk.Entry(searchbar, textvariable=self.search, width=14)
        search.grid(row=0, column=1, sticky="ew")
        ttk.Button(searchbar, text="Previous", command=lambda: self.find(backwards=True)).grid(row=0, column=2, padx=(5, 3))
        ttk.Button(searchbar, text="Next", command=self.find).grid(row=0, column=3)
        search.bind("<Return>", lambda event: self.find())
        search.bind("<Shift-Return>", lambda event: self.find(backwards=True))
        ttk.Entry(self, textvariable=self.address, state="readonly").grid(row=2, column=0, sticky="ew", padx=5)
        self.host = ttk.Frame(self)
        self.host.grid(row=3, column=0, sticky="nsew", pady=(4, 0))
        self.host.columnconfigure(0, weight=1)
        self.host.rowconfigure(0, weight=1)
        ttk.Label(self, textvariable=self.status, padding=(6, 3), wraplength=900).grid(row=4, column=0, sticky="ew")
        try:
            self.browser = create_native_view(self.host)
            self.browser.grid(row=0, column=0, sticky="nsew")
            self.browser.bindjs("__benchmark_reader_status", self._receive)
            script = STATUS_SCRIPT.replace("__OPEN_ARTIFACTS__", "true" if on_open_file else "false")
            self.browser.init(script.replace("__DESKTOP_DESIGN_CSS__", json.dumps(report_css())))
            self._install_focus_fix()
            self.home()
            self.poll_timer = self.after(60, self._poll)
        except Exception as error:
            # Optional native renderer failures must leave text/source usable.
            self.error = str(error)
            for child in self.host.winfo_children():
                child.destroy()
            self.browser = None
            message = "Rendered HTML is unavailable. Text and Source are still available."
            if isinstance(error, ImportError):
                message += "\nInstall the project requirements to add the HTML reader."
            else:
                message += f"\n{error}\nOn Windows, check that Microsoft Edge WebView2 Runtime is installed."
            ttk.Label(self.host, text=message, padding=18, wraplength=750, justify="left").grid(row=0, column=0, sticky="nw")
            self.status.set("Use Open in browser to view this report externally.")

    def _install_focus_fix(self):
        root = self.winfo_toplevel()
        if getattr(root, "_html_focus_installed", False):
            return

        def restore_focus(event):
            try:
                event.widget.focus_force()
            except (tk.TclError, AttributeError):
                pass

        root.bind("<Button-1>", restore_focus, add="+")
        root._html_focus_installed = True

    def _receive(self, data):
        # Native callbacks only queue bounded metadata. Tk runs in _poll.
        if not isinstance(data, dict):
            return
        kind = data.get("kind")
        if kind not in {"loaded", "location", "artifact", "find"}:
            return
        event = {"kind": kind, "title": str(data.get("title", ""))[:200],
                 "url": str(data.get("url", ""))[:8192], "found": data.get("found") is True}
        try:
            self.events.put_nowait(event)
        except queue.Full:
            pass

    def _poll(self):
        for _ in range(32):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            kind = event["kind"]
            if kind in {"loaded", "location"}:
                self.current_url = event["url"] or self.current_url
                self.address.set(self.current_url)
                if kind == "loaded":
                    self.loaded = True
                    self.zoom.set("100%")
                    self.status.set(event["title"] or "HTML loaded")
            elif kind == "find":
                self.status.set("Match selected" if event["found"] else "No matching text found")
            elif kind == "artifact" and self.on_open_file:
                try:
                    url = urlsplit(event["url"])
                except ValueError:
                    continue
                if url.scheme == "file" and url.netloc in {"", "localhost"}:
                    path = Path(url2pathname(url.path))
                    if path.suffix.lower() in {".txt", ".csv", ".json", ".md", ".log"}:
                        self.on_open_file(path)
        self.poll_timer = self.after(60, self._poll)

    def home(self):
        if self.browser:
            self.loaded = False
            self.status.set("Loading HTML…")
            self.browser.navigate(self.path.as_uri())

    def back(self):
        if self.browser:
            self.browser.go_back()

    def forward(self):
        if self.browser:
            self.browser.go_forward()

    def reload(self):
        if self.browser:
            self.loaded = False
            self.status.set("Reloading HTML…")
            self.browser.reload()

    def set_zoom(self):
        if self.browser:
            percentage = int(self.zoom.get().rstrip("%"))
            self.browser.eval(f"document.documentElement.style.zoom = {max(50, min(200, percentage)) / 100};")

    def find(self, backwards=False):
        if self.browser and self.search.get():
            query = json.dumps(self.search.get(), ensure_ascii=False)
            backwards = "true" if backwards else "false"
            self.browser.eval("window.__benchmark_reader_status({kind:'find',found:"
                              f"window.find({query}, false, {backwards}, true, false, false, false)" + "});")

    def destroy(self):
        if self.poll_timer:
            self.after_cancel(self.poll_timer)
            self.poll_timer = None
        super().destroy()
