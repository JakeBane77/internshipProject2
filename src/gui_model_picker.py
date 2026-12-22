"""Asynchronous, read-only compatible/native model discovery for editable GUI fields."""

import math
import queue
import shlex
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

from model_manager import ModelManager
from src.api_connection import api_connection, list_openai_models, validate_base_url
from src.design_system import COLORS
from src.gui_defaults import DefaultHint
from src.gui_records import friendly_model
from src.gui_search import DebouncedCall


@dataclass(frozen=True)
class AvailableModel:
    name: str
    value: str
    state: str
    quantization: str
    context: str


def available_models(base_url, timeout, mode="benchmark", *, provider="openai", api_key_env="OPENAI_API_KEY"):
    base_url = validate_base_url(base_url)
    with api_connection(provider, api_key_env):
        if provider == "openai":
            if mode in {"load", "unload"}:
                raise ValueError("Loading and unloading require the lmstudio backend.")
            records = list_openai_models(base_url, timeout)
            return sorted([AvailableModel(record.get("name") or record["id"], record["id"],
                                         "Available", "Not reported", "Not reported") for record in records],
                          key=lambda row: (row.name.casefold(), row.value))
        records = ModelManager(base_url, timeout=timeout).list_models()
    rows = {}
    for record in records:
        if not isinstance(record, dict) or record.get("type") not in {"llm", "vlm"}:
            continue
        key = record.get("key")
        if not isinstance(key, str) or not key:
            continue
        instances = [item["id"] for item in (record.get("loaded_instances") or [])
                     if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]]
        quant = record.get("quantization", "—")
        quant = quant.get("name", "—") if isinstance(quant, dict) else str(quant or "—")
        quant = str(quant or "—")
        context = record.get("max_context_length")
        context = f"{context:,}" if type(context) is int and context > 0 else "—"
        name = record.get("display_name") or friendly_model(key)
        if mode in {"load", "multiple"}:
            choices = [(key, "Loaded" if instances else "Not loaded")]
        elif mode == "unload":
            choices = [(instance, "Loaded") for instance in instances]
        else:
            choices = [(instance, "Loaded") for instance in instances] or [(key, "Not loaded")]
        for value, state in choices:
            rows.setdefault(value, AvailableModel(str(name), value, state, quant, context))
    return sorted(rows.values(), key=lambda row: (row.state != "Loaded", row.name.casefold(), row.value))


class ModelChooser:
    """Attach a picker button to an entry, retaining its original variable and defaults."""

    def __init__(self, entry, field, server_settings, mode="benchmark"):
        self.entry, self.field = entry, field
        self.server_settings, self.mode = server_settings, mode
        self.popup = None
        self.timer = None
        self.generation = 0
        self.loading = False
        self.last_error = None
        self.rows = []
        self.events = queue.Queue()
        self.button = ttk.Button(entry.master, text="▾", width=3, command=self.open)
        self.button.grid(row=0, column=1, sticky="ns", padx=(4, 0))
        entry.bind("<Button-1>", lambda event: self.open(), add=True)
        entry.bind("<Alt-Down>", lambda event: (self.open(), "break")[-1], add=True)
        entry.bind("<Destroy>", self._entry_destroyed, add=True)

    def open(self):
        if self.popup is not None and self.popup.winfo_exists():
            self.popup.lift()
            if not self.loading:
                self.refresh()
            return self.popup
        popup = self.popup = tk.Toplevel(self.entry)
        popup.title("Available server models")
        popup.geometry("980x500")
        popup.minsize(720, 360)
        popup.transient(self.entry.winfo_toplevel())
        popup.columnconfigure(0, weight=1)
        popup.rowconfigure(2, weight=1)
        popup.protocol("WM_DELETE_WINDOW", self.close)
        popup.bind("<Escape>", lambda event: self.close())
        popup.bind("<Destroy>", self._popup_destroyed, add=True)
        header = ttk.Frame(popup, padding=(16, 12))
        header.grid(row=0, column=0, sticky="ew")
        self.server_note = tk.StringVar()
        ttk.Label(header, text="Choose a model", style="Section.TLabel").pack(anchor="w")
        ttk.Label(header, textvariable=self.server_note, style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        tools = ttk.Frame(popup, padding=(16, 0, 16, 10))
        tools.grid(row=1, column=0, sticky="ew")
        ttk.Label(tools, text="Search models").pack(side="left", padx=(0, 8))
        self.query = tk.StringVar()
        ttk.Entry(tools, textvariable=self.query, width=35).pack(side="left")
        self.search = DebouncedCall(self.entry, self.populate)
        self.query.trace_add("write", self.search.trigger)
        self.refresh_button = ttk.Button(tools, text="Refresh", command=self.refresh)
        self.refresh_button.pack(side="right")
        frame = ttk.Frame(popup, padding=(16, 0))
        frame.grid(row=2, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(frame, columns=("name", "state", "quant", "context", "id"), show="headings",
                                  selectmode="extended" if self.mode == "multiple" else "browse")
        for key, title, width in (("name", "Model", 220), ("state", "Status", 110), ("quant", "Quantization", 100),
                                   ("context", "Context", 95), ("id", "Model / instance ID", 290)):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=70)
        app = self.entry.winfo_toplevel()
        if hasattr(app, "remember_columns"):
            app.remember_columns(self.table, "models")
        self.table.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.table.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.table.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.table.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.table.tag_configure("loaded", foreground=COLORS["accent"])
        self.table.bind("<<TreeviewSelect>>", lambda event: self._selection_changed())
        self.table.bind("<Double-1>", self._double_click)
        self.table.bind("<Return>", lambda event: self.apply())
        footer = ttk.Frame(popup, padding=16)
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        self.status = tk.StringVar()
        ttk.Label(footer, textvariable=self.status, wraplength=650, style="Muted.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        ttk.Label(footer, text="Select a row to fill the model field. Use Model settings to load or unload models.",
                  wraplength=630, style="Muted.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 12))
        ttk.Button(footer, text="Reset field", command=self.reset).grid(row=2, column=0, sticky="w")
        self.select_button = ttk.Button(footer, text="Use selected models" if self.mode == "multiple" else "Use model",
                                        style="Run.TButton", command=self.apply, state="disabled")
        self.select_button.grid(row=2, column=1, padx=8)
        ttk.Button(footer, text="Cancel", command=self.close).grid(row=2, column=2)
        self.rows = []
        self.refresh()
        return popup

    def refresh(self):
        if self.loading or self.popup is None:
            return
        self.rows = []
        self.table.delete(*self.table.get_children())
        self.select_button.configure(state="disabled")
        self.last_error = None
        try:
            settings = self.server_settings()
            base_url, timeout = settings[:2]
            provider, key_env = settings[2:] if len(settings) > 2 else ("openai", "OPENAI_API_KEY")
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("Request timeout must be a positive number.")
            timeout = min(timeout, 10)
        except (ValueError, TypeError) as error:
            self.last_error = str(error)
            self.status.set(str(error))
            return
        self.generation += 1
        generation, events, mode = self.generation, self.events, self.mode
        self.loading = True
        self.refresh_button.configure(state="disabled")
        self.server_note.set(base_url)
        self.status.set("Fetching available models from the server…")

        def fetch():
            try:
                events.put((generation, available_models(base_url, timeout, mode, provider=provider, api_key_env=key_env), None))
            except Exception as error:
                events.put((generation, [], str(error)))

        threading.Thread(target=fetch, daemon=True).start()
        self._schedule_poll()

    def _schedule_poll(self):
        if self.timer is None and self.popup is not None:
            self.timer = self.entry.after(50, self._poll)

    def _poll(self):
        self.timer = None
        if self.popup is None:
            return
        while True:
            try:
                generation, rows, error = self.events.get_nowait()
            except queue.Empty:
                break
            if generation != self.generation:
                continue
            self.loading = False
            self.last_error = error
            self.rows = rows
            self.refresh_button.configure(state="normal")
            self.populate()
        if self.loading:
            self._schedule_poll()

    def populate(self):
        if self.popup is None:
            return
        query = self.query.get().strip().casefold()
        selected = {self.table.set(item, "id") for item in self.table.selection()}
        value = self.field.get()
        if not value:
            value = self.field.default if not isinstance(self.field.default, DefaultHint) else ""
        try:
            current = set(shlex.split(value)) if isinstance(value, str) and self.mode == "multiple" else set(value) if isinstance(value, (list, tuple)) else {str(value)}
        except ValueError:
            current = set()
        self.table.delete(*self.table.get_children())
        for index, row in enumerate(self.rows):
            if query not in " ".join((row.name, row.value, row.state, row.quantization)).casefold():
                continue
            key = str(index)
            self.table.insert("", "end", iid=key, values=(row.name, row.state, row.quantization, row.context, row.value),
                              tags=("loaded",) if row.state == "Loaded" else ())
            if row.value in (selected or current):
                self.table.selection_add(key)
        if self.loading:
            self.status.set("Fetching available models from the server…")
        elif self.last_error:
            self.status.set(f"Cannot list models: {self.last_error}. Check the server address, backend, and API key environment variable.")
        elif not self.rows:
            self.status.set("No loaded language-model instances available." if self.mode == "unload" else "No available models were returned by the server.")
        else:
            self.status.set(f"{len(self.table.get_children())} of {len(self.rows)} models · " +
                            ("Ctrl/Shift selects multiple models." if self.mode == "multiple" else "Server-advertised models; availability and details depend on the backend."))
        self._selection_changed()

    def _selection_changed(self):
        if self.popup is not None:
            self.select_button.configure(state="normal" if self.table.selection() and not self.loading else "disabled")

    def _double_click(self, event):
        row = self.table.identify_row(event.y)
        if row:
            self.table.selection_set(row)
            self.apply()
            return "break"

    def apply(self):
        if self.popup is None or self.loading:
            return
        values = [self.table.set(item, "id") for item in self.table.selection()]
        if values:
            self.field.variable.set(shlex.join(values) if self.mode == "multiple" else values[0])
            self.close()

    def reset(self):
        self.field.reset()
        self.close()

    def close(self):
        popup = self.popup
        if popup is not None:
            app = self.entry.winfo_toplevel()
            if hasattr(app, "capture_columns"):
                app.capture_columns(self.table)
        self._cancel()
        self.popup = None
        if popup is not None and popup.winfo_exists():
            popup.destroy()

    def _cancel(self):
        self.generation += 1
        self.loading = False
        if self.timer is not None:
            self.entry.after_cancel(self.timer)
            self.timer = None
        if hasattr(self, "search"):
            self.search.cancel()

    def _entry_destroyed(self, event):
        if event.widget is self.entry:
            self.close()

    def _popup_destroyed(self, event):
        if event.widget is self.popup:
            self._cancel()
            self.popup = None


def picker_mode(workflow, option):
    if workflow == "Score workflow" or option not in {"model", "--model", "--models"}:
        return None
    if option == "--models":
        return "multiple"
    return {"Load model": "load", "Unload model": "unload", "Model settings": "settings"}.get(workflow, "benchmark")
