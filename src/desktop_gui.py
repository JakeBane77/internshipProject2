"""Tkinter desktop workspace for the existing benchmark command-line tools."""

import os
import queue
import re
import tkinter as tk
import webbrowser
import prompts
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from src.gui_runtime import CommandSession, HIDDEN_FOLDERS, PRESETS, ROOT, preset_command, read_preview
from src.gui_workflow_controls import DefaultField, WorkflowControls
from src.gui_defaults import DefaultHint
from src.gui_workflows import WORKFLOW_FORMS
from src.gui_html_reader import HTMLReader
from src.gui_shell import MODEL_WORKFLOWS, RUN_WORKFLOWS, WorkspaceLayout
from src.gui_records import column_label, default_columns, display_cell, friendly_model
from src.design_system import COLORS
from src.gui_table_filters import ColumnFilters
from src.gui_preferences import GuiPreferences, csv_column_key
from src.gui_search import DebouncedCall


FILE_TYPES = [("Output and data files", "*.txt *.csv *.json *.html *.htm *.md *.log"), ("All files", "*.*")]
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def text_widget(parent, *, terminal=False):
    frame = ttk.Frame(parent)
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    widget = tk.Text(frame, wrap="none", width=1, height=8 if terminal else 10,
                     undo=False, borderwidth=0, padx=12, pady=10,
                     font=("Consolas", 10), state="disabled", selectbackground="#b7d9ed")
    if terminal:
        widget.configure(background=COLORS["navy"], foreground="#e5edf3", insertbackground="white",
                         selectbackground="#345268")
    vertical = ttk.Scrollbar(frame, orient="vertical", command=widget.yview)
    horizontal = ttk.Scrollbar(frame, orient="horizontal", command=widget.xview)
    widget.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    widget.grid(row=0, column=0, sticky="nsew")
    vertical.grid(row=0, column=1, sticky="ns")
    horizontal.grid(row=1, column=0, sticky="ew")
    # Read-only Text widgets retain native selection and Ctrl+C behavior.
    widget.bind("<Control-a>", lambda event: (widget.tag_add("sel", "1.0", "end-1c"), "break")[-1])
    return frame, widget


def replace_text(widget, content):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", content)
    widget.configure(state="disabled")


class FileTab(ttk.Frame):
    def __init__(self, parent, preview):
        super().__init__(parent)
        self.path = preview.path
        self.html_reader = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        heading = ttk.Frame(self, padding=(10, 7))
        heading.grid(row=0, column=0, sticky="ew")
        record = self.winfo_toplevel()._record_for_path(self.path)
        ttk.Label(heading, text=f"{record.title}  /  {self.path.name}" if record else self.path.name, style="Muted.TLabel").pack(side="left")
        ttk.Button(heading, text="Copy file path", command=lambda: self.winfo_toplevel().copy_path(str(self.path))).pack(side="right")
        views = self.views = ttk.Notebook(self)
        views.grid(row=1, column=0, sticky="nsew")
        if preview.kind == "html":
            self.html_reader = HTMLReader(views, self.path, on_open_file=getattr(self.winfo_toplevel(), "open_file", None))
            views.add(self.html_reader, text="Rendered HTML")
        if preview.kind == "csv":
            table = ttk.Frame(views)
            table.columnconfigure(0, weight=1)
            table.rowconfigure(2, weight=1)
            columns = [str(index) for index in range(len(preview.columns))]
            self.default_column_indices = default_columns(preview.columns)
            tree = self.table = ttk.Treeview(table, columns=columns, displaycolumns=[columns[index] for index in self.default_column_indices], show="headings", selectmode="browse", height=6)
            for key, title in zip(columns, preview.columns):
                tree.heading(key, text=column_label(title))
                index = int(key)
                sample_width = max([len(title)] + [len(row[index].split("\n")[0]) for row in preview.rows[:30] if index < len(row)])
                numeric = any(part in title.lower() for part in ("score", "comet", "bleu", "chrf", "seconds"))
                tree.column(key, width=100 if numeric else max(100, min(300, sample_width * 8 + 25)), stretch=False)
            self.winfo_toplevel().remember_columns(tree, csv_column_key(preview.columns))
            search_rows, display_rows = [], []
            for index, row in enumerate(preview.rows):
                values = [display_cell(preview.columns[position], value) for position, value in enumerate(row)]
                display_rows.append(values)
                search_rows.append(" ".join([*row, *values]).casefold())
                tree.insert("", "end", iid=str(index), values=values)
            vertical = ttk.Scrollbar(table, orient="vertical", command=tree.yview)
            horizontal = ttk.Scrollbar(table, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
            tree.grid(row=2, column=0, sticky="nsew")
            vertical.grid(row=2, column=1, sticky="ns")
            horizontal.grid(row=3, column=0, sticky="ew")
            tools = ttk.Frame(table, padding=(8, 6))
            tools.grid(row=0, column=0, columnspan=2, sticky="ew")
            self.row_query = tk.StringVar()
            ttk.Label(tools, text="Search rows").pack(side="left", padx=(0, 8))
            ttk.Entry(tools, textvariable=self.row_query, width=28).pack(side="left", fill="x", expand=True)

            def filter_rows(*args):
                self.row_search.cancel()
                query = self.row_query.get().casefold()
                matches = [str(index) for index, text in enumerate(search_rows) if query in text
                           and self.column_filters.matches(display_rows[index], preview.rows[index])]
                tree.set_children("", *matches)
                self.row_count.set(f"{len(matches):,} of {len(preview.rows):,} preview rows · Double-click a row for exact values.")

            labels = [column_label(title) for title in preview.columns]
            filter_columns = [(key, label if labels.count(label) == 1 else f"{label} (column {index + 1})")
                              for index, (key, label) in enumerate(zip(columns, labels))]
            self.column_filters = ColumnFilters(table, filter_columns, filter_rows)
            self.column_filters.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 6))
            self.column_filters.set_suggestions(display_rows)
            for key in columns:
                tree.heading(key, command=lambda column=key: self.column_filters.select_column(column))
            self.row_search = DebouncedCall(self, filter_rows)
            self.row_query.trace_add("write", self.row_search.trigger)
            footer = ttk.Frame(table, padding=(8, 3))
            footer.grid(row=4, column=0, columnspan=2, sticky="ew")
            self.row_count = tk.StringVar(value=f"{len(preview.rows):,} preview rows · Double-click a row for exact values.")
            ttk.Label(footer, textvariable=self.row_count).pack(side="left")
            self.technical_columns = tk.BooleanVar(value=False)
            ttk.Checkbutton(tools, text="Technical columns", variable=self.technical_columns,
                            command=lambda: tree.configure(displaycolumns=columns if self.technical_columns.get() else [columns[index] for index in self.default_column_indices])).pack(side="right", padx=8)

            def show_row(event=None):
                if tree.selection():
                    row = preview.rows[int(tree.selection()[0])]
                    window = tk.Toplevel(self)
                    window.title(f"Row {int(tree.selection()[0]) + 1} · {self.path.name}")
                    window.geometry("720x480")
                    window.transient(self.winfo_toplevel())
                    detail_frame, detail = text_widget(window)
                    detail.configure(wrap="word")
                    detail_frame.pack(fill="both", expand=True)
                    replace_text(detail, "\n\n".join(f"{header}:\n{row[index] if index < len(row) else ''}"
                                                   for index, header in enumerate(preview.columns)))

            ttk.Button(footer, text="Row details…", command=show_row).pack(side="right", padx=(10, 0))
            tree.bind("<Double-1>", show_row)
            views.add(table, text="Table")
        else:
            frame, widget = text_widget(views)
            replace_text(widget, preview.text)
            label = {"json": "Formatted JSON", "html": "Text"}.get(preview.kind, "Text")
            views.add(frame, text=label)
        if preview.kind in {"csv", "json", "html"}:
            frame, source = text_widget(views)
            replace_text(source, preview.source)
            views.add(frame, text="Source")
        if preview.note:
            note = ttk.Label(self, text=preview.note, padding=(10, 6), foreground="#7c560b", wraplength=800)
            note.grid(row=2, column=0, sticky="ew")
            self.bind("<Configure>", lambda event: note.configure(wraplength=max(200, event.width - 30)))

    def destroy(self):
        if hasattr(self, "row_search"):
            self.row_search.cancel()
        if hasattr(self, "table"):
            self.winfo_toplevel().capture_columns(self.table)
        super().destroy()


class BenchmarkApp(WorkspaceLayout, tk.Tk):
    def __init__(self, workspace=ROOT, *, preferences_path=None):
        if os.name == "nt":
            # Keep fonts and window dimensions sharp on scaled Windows displays.
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        super().__init__()
        self.preferences = GuiPreferences(preferences_path)
        self.column_tables = {}
        self.workflow_drafts = {}
        self.prompt_library_path = prompts.CATALOG_PATH
        self.page_workflows = {"run": "Run benchmark", "compare": "Compare models", "models": "List models"}
        self.switching_workflow = False
        self.last_built_command = ""
        self.title("Translation Benchmark · Workspace")
        saved_window = self.preferences.window()
        width = min(saved_window.get("width", 1500), self.winfo_screenwidth() - 80)
        height = min(saved_window.get("height", 1020), self.winfo_screenheight() - 100)
        width, height = max(min(1080, self.winfo_screenwidth() - 80), width), max(min(720, self.winfo_screenheight() - 100), height)
        self.normal_window_size = (width, height)
        self.window_maximized = bool(saved_window.get("maximized"))
        self.restore_maximized = self.window_maximized
        position_x = max(0, (self.winfo_screenwidth() - width) // 2)
        position_y = max(0, (self.winfo_screenheight() - height) // 2 - 25)
        self.geometry(f"{width}x{height}+{position_x}+{position_y}")
        self.minsize(min(1080, width), min(720, height))
        self.workspace = Path(workspace).resolve()
        self.session = CommandSession()
        self.tabs = {}
        self.history = []
        self.history_index = 0
        self.awaiting_exit = False
        self.closing = False
        self.directory_nodes = {}
        self.cwd = tk.StringVar(value=str(self.workspace))
        self.status = tk.StringVar(value="Ready")
        self.preset = tk.StringVar(value="Run benchmark")
        self.extra = tk.StringVar()
        self.validation = tk.StringVar()
        self.controls = None
        self.viewer_expanded = False
        self.filter = tk.StringVar()
        self.show_hidden = tk.BooleanVar(value=False)
        self.help_text = tk.StringVar()
        self._style()
        self._menu()
        self._layout()
        self.refresh_files()
        self._preset_changed()
        self._append_terminal("Translation benchmark workspace\nBuild a workflow command above, or enter a shell command.\n"
                              "Commands run in the working directory shown at the top.\n\n")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Control-o>", lambda event: self.choose_file())
        self.bind("<Control-Return>", lambda event: self.run_command())
        self.bind("<F5>", lambda event: self.refresh_files())
        self.poll_timer = self.after(60, self._poll)
        self.bind("<Configure>", self._window_configured, add=True)
        self.window_restore_timer = self.after_idle(self._restore_maximized)

    def _restore_maximized(self):
        self.window_restore_timer = None
        if self.restore_maximized:
            try:
                self.state("zoomed")
            except tk.TclError:
                try:
                    self.attributes("-zoomed", True)
                except tk.TclError:
                    pass

    def _window_configured(self, event):
        if event.widget is not self:
            return
        state = self.state()
        if self._is_maximized():
            self.window_maximized = True
        elif state == "normal":
            self.window_maximized = False
            self.normal_window_size = (event.width, event.height)

    def _is_maximized(self):
        if self.state() == "zoomed":
            return True
        if os.name != "nt":
            try:
                return self.tk.getboolean(self.attributes("-zoomed"))
            except tk.TclError:
                pass
        return False

    def remember_columns(self, tree, key):
        self.column_tables[tree] = key
        for column, width in self.preferences.column_widths(key).items():
            if column == "#0" or column in tree.cget("columns"):
                tree.column(column, width=width)
        tree.bind("<ButtonRelease-1>", lambda event: self.capture_columns(tree), add=True)
        tree.bind("<Destroy>", lambda event: self.column_tables.pop(tree, None) if event.widget is tree else None, add=True)

    def capture_columns(self, tree):
        key = self.column_tables.get(tree)
        if key and tree.winfo_exists():
            columns = ("#0", *tree.cget("columns"))
            self.preferences.set_columns(key, {column: int(tree.column(column, "width")) for column in columns})

    def _save_preferences(self):
        for tree in list(self.column_tables):
            self.capture_columns(tree)
        state = self.state()
        maximized = self._is_maximized()
        if state == "normal" and not maximized:
            self.normal_window_size = (self.winfo_width(), self.winfo_height())
        self.preferences.data["window"] = {"width": self.normal_window_size[0], "height": self.normal_window_size[1],
                                           "maximized": maximized or state == "iconic" and self.window_maximized}
        self.preferences.save()


    def _menu(self):
        menu = tk.Menu(self)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open file…", accelerator="Ctrl+O", command=self.choose_file)
        file_menu.add_command(label="Choose workspace…", command=self.choose_workspace)
        file_menu.add_command(label="Save terminal output…", command=self.save_terminal)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.close)
        menu.add_cascade(label="File", menu=file_menu)
        view_menu = tk.Menu(menu, tearoff=False)
        view_menu.add_command(label="Refresh files", accelerator="F5", command=self.refresh_files)
        view_menu.add_command(label="Show results", command=self.show_results)
        view_menu.add_command(label="Clear terminal", command=lambda: replace_text(self.terminal, ""))
        menu.add_cascade(label="View", menu=view_menu)
        menu.add_command(label="Help", command=self.show_help)
        self.configure(menu=menu)



    def _preset_changed(self, event=None):
        self.switching_workflow = True
        if self.controls is not None:
            self.workflow_drafts[self.controls.name] = {
                "controls": self.controls, "extra": self.extra_field.variable.get(),
                "manual": self.command.get("1.0", "end-1c") if self.command.get("1.0", "end-1c") != self.last_built_command else None}
            self.controls.grid_remove()
        name = self.preset.get()
        for page, choices in (("run", RUN_WORKFLOWS), ("compare", ("Compare models",)), ("models", MODEL_WORKFLOWS)):
            if name in choices:
                self.page_workflows[page] = name
        self.help_text.set(PRESETS[self.preset.get()][2])
        draft = self.workflow_drafts.get(name)
        self.controls = draft["controls"] if draft else WorkflowControls(
            self.workflow_host, name, self._initial_directory, lambda: self._workflow_settings_changed(name))
        self.extra_field.variable.set(draft["extra"] if draft else self.extra_field.default.text)
        self.controls.refresh_defaults()
        self._activate_prompt_library()
        if self.controls.tabs():
            self.controls.grid(row=0, column=0, sticky="ew")
        self.run_button.configure(text="Start benchmark" if self.preset.get() == "Run benchmark" else WORKFLOW_FORMS[self.preset.get()].run_label)
        self.settings_visible = self.advanced_disclosure.opened
        self.build_command(show_error=False)
        if draft and draft["manual"] is not None:
            self.command.delete("1.0", "end")
            self.command.insert("1.0", draft["manual"])
        self._workflow_ready()
        self.switching_workflow = False

    def _workflow_settings_changed(self, name):
        if self.controls is not None and self.controls.name == name:
            self._settings_changed()
        elif name in self.workflow_drafts:
            self.workflow_drafts[name]["manual"] = None





    def _settings_changed(self):
        if self.controls is not None and not self.switching_workflow:
            changed_library = self._activate_prompt_library()
            self.build_command(show_error=False)
            self._workflow_ready() if changed_library else self._schedule_configuration_update()

    def _activate_prompt_library(self):
        if self.controls is None or "--prompts-file" not in self.controls.pickers:
            return False
        from src.prompt_catalog import load_catalog
        try:
            path = self.controls.catalog_path()
            document = load_catalog(path)
            changed = path != prompts.CATALOG_PATH or document != prompts.CATALOG
            if changed:
                prompts.install_catalog(document, path)
            return changed
        except (OSError, ValueError):
            return False

    def build_command(self, *, show_error=True):
        self._sync_endpoint_selector()
        try:
            if self.controls.default_error:
                raise ValueError(self.controls.default_error)
            instructions = self.controls.value_fields.get("--instructions")
            if instructions is not None and instructions.empty_override:
                raise ValueError("Select at least one prompt or reset to automatic defaults.")
            options = self.controls.get()
            if "--provider" in self.controls.value_fields:
                options["--provider"] = self._effective_value("--provider")
            if "--prompts-file" in self.controls.pickers:
                options["--prompts-file"] = str(self.controls.catalog_path())
            command = preset_command(self.preset.get(), options=options)
            if self.extra_field.get().strip():
                command += " " + self.extra_field.get().strip()
            self.command.delete("1.0", "end")
            self.command.insert("1.0", command)
            self.last_built_command = command
            self.validation.set("")
            return True
        except ValueError as error:
            self.command.delete("1.0", "end")
            self.last_built_command = ""
            self.validation.set(str(error))
            if show_error:
                messagebox.showerror("Cannot build command", str(error), parent=self)
            return False

    def _initial_directory(self):
        path = Path(self.cwd.get()).expanduser()
        return str(path if path.is_dir() else self.workspace)

    def choose_cwd(self):
        path = filedialog.askdirectory(parent=self, initialdir=self._initial_directory(), title="Command working directory")
        if path:
            self.cwd.set(path)

    def choose_workspace(self):
        path = filedialog.askdirectory(parent=self, initialdir=str(self.workspace), title="File browser workspace")
        if path:
            self.workspace = Path(path).resolve()
            self.cwd.set(str(self.workspace))
            self.filter.set("")
            self.refresh_files()
            self.refresh_recent_runs()
            self.show_page(self.current_page, change_workflow=False)

    def _filter_changed(self, *args):
        if self.filter_timer:
            self.after_cancel(self.filter_timer)
        self.filter_timer = self.after(250, self.refresh_files)

    def refresh_files(self):
        if self.filter_timer:
            self.after_cancel(self.filter_timer)
        self.filter_timer = None
        expanded = {path for node, path in self.directory_nodes.items() if self.files.exists(node) and self.files.item(node, "open")}
        selected = self.selected_path()
        self.files.delete(*self.files.get_children())
        self.directory_nodes.clear()
        root = str(self.workspace)
        self.files.insert("", "end", iid=root, text=self.workspace.name or root, open=True)
        self.directory_nodes[root] = self.workspace
        self._populate(root)
        for path in sorted(expanded, key=lambda value: len(value.parts)):
            node = str(path)
            if self.files.exists(node):
                self._populate(node)
                self.files.item(node, open=True)
        if selected and self.files.exists(str(selected)):
            self.files.selection_set(str(selected))

    def _populate(self, node):
        path = self.directory_nodes[node]
        self.files.delete(*self.files.get_children(node))
        try:
            entries = sorted(path.iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.casefold()))
            for entry in entries:
                if not self.show_hidden.get() and (entry.name.startswith(".") or entry.name in HIDDEN_FOLDERS):
                    continue
                directory = entry.is_dir()
                if not directory and self.filter.get().casefold() not in entry.name.casefold():
                    continue
                child = str(entry)
                self.files.insert(node, "end", iid=child, text=entry.name + (" /" if directory else ""))
                if directory:
                    self.directory_nodes[child] = entry
                    self.files.insert(child, "end", text="…")
        except OSError as error:
            self.files.insert(node, "end", text=f"Cannot read folder: {error.strerror or error}")

    def _expand_folder(self, event):
        node = self.files.focus()
        if node in self.directory_nodes:
            children = self.files.get_children(node)
            if len(children) == 1 and self.files.item(children[0], "text") == "…":
                self._populate(node)

    def selected_path(self):
        selection = self.files.selection()
        return Path(selection[0]) if selection and Path(selection[0]).is_absolute() else None

    def _select_file(self, event):
        path = self.selected_path()
        if self.current_page == "files" and path and path.is_file():
            self.open_file(path, page="files")

    def _file_menu(self, event):
        node = self.files.identify_row(event.y)
        if not node or not Path(node).is_absolute():
            return
        self.files.selection_set(node)
        self.files.focus(node)
        menu = tk.Menu(self, tearoff=False)
        menu.add_command(label="Use as workflow input", command=lambda: self._use_target(node))
        menu.add_command(label="Copy path", command=lambda: self.copy_path(node))
        if Path(node).is_dir():
            menu.add_command(label="Set working directory", command=lambda: self.cwd.set(node))
        else:
            menu.add_command(label="Open file", command=lambda: self.open_file(Path(node)))
        menu.tk_popup(event.x_root, event.y_root)

    def _use_target(self, path):
        try:
            self.controls.add_primary([path])
        except ValueError as error:
            messagebox.showerror("Cannot use input", str(error), parent=self)

    def copy_path(self, path):
        self.clipboard_clear()
        self.clipboard_append(path)

    def show_results(self):
        self.show_page("results")

    def choose_file(self):
        path = filedialog.askopenfilename(parent=self, initialdir=self._initial_directory(), filetypes=FILE_TYPES)
        if path:
            self.open_file(Path(path))

    def open_file(self, path, *, reload=False, page=None):
        path = Path(path).resolve()
        destination = page or "results"
        self.show_page(destination, change_workflow=False)
        if path in self.tabs and not reload:
            self.viewer.select(self.tabs[path])
            self._expand_html_viewer(path)
            return
        try:
            preview = read_preview(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot preview file", str(error), parent=self)
            return
        if path in self.tabs:
            self.tabs.pop(path).destroy()
        if self.welcome.winfo_exists():
            self.viewer.hide(self.welcome)
        tab = FileTab(self.viewer, preview)
        self.tabs[path] = tab
        record = self._record_for_path(path)
        model = friendly_model(record.model) if record and hasattr(record, "model") else "Comparison"
        title = record.title if record and preview.kind == "html" else f"{model} · {path.stem}" if record else path.name
        self.viewer.add(tab, text=title)
        self.viewer.select(tab)
        self._expand_html_viewer(path)
        self._schedule_viewer_layout()

    def _expand_html_viewer(self, path):
        if self.current_page in {"results", "files"} and path.suffix.lower() in {".html", ".htm"} and not self.viewer_expanded:
            self.toggle_viewer_layout()

    def current_tab(self):
        selected = self.viewer.select()
        return self.nametowidget(selected) if selected else None

    def _tab_changed(self, event=None):
        tab = self.current_tab()
        is_html = isinstance(tab, FileTab) and tab.path.suffix.lower() in {".html", ".htm"}
        self.browser_button.configure(state="normal" if is_html else "disabled")
        if is_html:
            self._expand_html_viewer(tab.path)

    def close_tab(self):
        tab = self.current_tab()
        if isinstance(tab, FileTab):
            self.tabs.pop(tab.path, None)
            tab.destroy()
            if self.current_page in {"files", "results"}:
                self._sync_file_tabs()

    def reload_file(self):
        tab = self.current_tab()
        if isinstance(tab, FileTab):
            self.open_file(tab.path, reload=True, page=self.current_page)

    def open_in_browser(self):
        tab = self.current_tab()
        if isinstance(tab, FileTab) and tab.path.suffix.lower() in {".html", ".htm"}:
            try:
                if not webbrowser.open(tab.path.as_uri()):
                    raise OSError("No browser accepted this file. Copy its path and open it in your browser.")
            except OSError as error:
                messagebox.showerror("Cannot open browser", str(error), parent=self)

    def _set_running(self, running):
        self._sync_endpoint_selector(running=running)
        self.run_button.configure(state="disabled" if running else "normal")
        self.custom_run_button.configure(state="disabled" if running else "normal")
        for button in (self.interrupt_button, self.kill_button, self.send_button):
            button.configure(state="normal" if running else "disabled")
        if running:
            self.progress.start(12)
        else:
            self.progress.stop()

    def run_command(self):
        self._execute_command(self.command.get("1.0", "end-1c").strip())

    def _execute_command(self, command):
        if self.awaiting_exit or self.closing:
            return
        try:
            cwd = Path(self.cwd.get()).expanduser().resolve()
            self.session.start(command, cwd)
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror("Cannot run command", str(error), parent=self)
            return
        self.awaiting_exit = True
        self.history.append(command)
        self.history_index = len(self.history)
        self._set_running(True)
        self.status.set("Running…")
        self._append_terminal(f"\n[{datetime.now():%H:%M:%S}] {cwd}\n> {command}\n\n")
        self.show_page("monitor")

    def interrupt_command(self):
        try:
            self.session.interrupt()
            self.status.set("Interrupt requested; waiting for cleanup…")
            self._append_terminal("\n[Interrupt requested. Use Force stop if the command does not exit.]\n")
        except OSError as error:
            self._append_terminal(f"\n[Interrupt unavailable: {error}. Use Force stop.]\n")

    def kill_command(self):
        try:
            self.session.kill()
            self._append_terminal("\n[Force stop requested for the command and its child processes.]\n")
        except OSError as error:
            messagebox.showerror("Cannot stop command", str(error), parent=self)

    def send_input(self):
        value = self.stdin.get()
        try:
            self.session.send(value)
            self.stdin.delete(0, "end")
            self._append_terminal(value + "\n")
        except (OSError, RuntimeError) as error:
            self._append_terminal(f"\n[Input error: {error}]\n")

    def _history(self, direction):
        if self.history:
            self.history_index = max(0, min(len(self.history), self.history_index + direction))
            self.command.delete("1.0", "end")
            if self.history_index < len(self.history):
                self.command.insert("1.0", self.history[self.history_index])
        return "break"

    def _append_terminal(self, text):
        follow = self.terminal.yview()[1] >= 0.99
        self.terminal.configure(state="normal")
        self.terminal.insert("end", ANSI_ESCAPE.sub("", text).replace("\r\n", "\n").replace("\r", "\n"))
        # Bound both line and character counts, including programs emitting one long line.
        if int(self.terminal.index("end-1c").split(".")[0]) > 10000:
            self.terminal.delete("1.0", "end-10000l")
        if self.terminal.count("1.0", "end-1c", "chars")[0] > 1000000:
            self.terminal.delete("1.0", "end-800000c")
        self.terminal.configure(state="disabled")
        if follow:
            self.terminal.see("end")

    def _poll(self):
        output = []
        # Bound each UI tick so very chatty commands do not monopolize Tk.
        for _ in range(64):
            try:
                kind, value = self.session.events.get_nowait()
            except queue.Empty:
                break
            if kind == "output":
                output.append(value)
            elif kind == "exit":
                output.append(f"\n[Command finished with exit code {value}]\n")
                self.awaiting_exit = False
                self._set_running(False)
                self.status.set("Completed · exit code 0" if value == 0 else f"Exited · code {value}")
                if not self.closing:
                    self.refresh_files()
                    self.refresh_recent_runs()
        if output:
            self._append_terminal("".join(output))
        if self.closing and not self.awaiting_exit:
            self.destroy()
            return
        self.poll_timer = self.after(60, self._poll)

    def save_terminal(self):
        path = filedialog.asksaveasfilename(parent=self, initialdir=self._initial_directory(),
                                          initialfile="terminal.log", defaultextension=".log",
                                          filetypes=[("Text log", "*.log"), ("Text", "*.txt")])
        if path:
            try:
                Path(path).write_text(self.terminal.get("1.0", "end-1c"), encoding="utf-8")
            except OSError as error:
                messagebox.showerror("Cannot save log", str(error), parent=self)

    def show_help(self):
        self.show_page("guide", change_workflow=False)

    def close(self):
        controls = {draft["controls"] for draft in self.workflow_drafts.values()}
        if self.controls is not None:
            controls.add(self.controls)
        for control in controls:
            editor = getattr(control, "prompt_editor", None)
            if editor is not None and editor.winfo_exists() and not editor._finish_drafts():
                editor.lift()
                return
        if self.awaiting_exit:
            if not messagebox.askyesno("Command still running", "Stop the running command and its child processes, then close?", parent=self):
                return
            try:
                self.session.kill()
            except OSError as error:
                messagebox.showerror("Cannot close while running", str(error), parent=self)
                return
            self.closing = True
            self.status.set("Stopping command before closing…")
        else:
            self.destroy()

    def destroy(self):
        self._save_preferences()
        if hasattr(self, "recent_search"):
            self.recent_search.cancel()
        for attribute in ("poll_timer", "filter_timer", "layout_timer", "summary_timer", "window_restore_timer", "primary_layout_timer"):
            timer = getattr(self, attribute, None)
            if timer:
                self.after_cancel(timer)
        super().destroy()
        import ttkbootstrap
        from ttkbootstrap.utils.fonts import Fonts
        ttkbootstrap.Style.instance = None
        Fonts.reset()
