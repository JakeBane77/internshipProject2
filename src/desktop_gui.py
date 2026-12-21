"""Tkinter desktop workspace for the existing benchmark command-line tools."""

import os
import queue
import re
import tkinter as tk
import webbrowser
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from src.gui_runtime import CommandSession, HIDDEN_FOLDERS, PRESETS, ROOT, preset_command, read_preview
from src.gui_workflow_controls import DefaultField, WorkflowControls
from src.gui_defaults import DefaultHint
from src.gui_workflows import WORKFLOW_FORMS
from src.gui_html_reader import HTMLReader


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
        widget.configure(background="#152532", foreground="#e5edf3", insertbackground="white",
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
        ttk.Label(self, text=str(self.path), padding=(10, 7), foreground="#536879").grid(row=0, column=0, sticky="ew")
        views = self.views = ttk.Notebook(self)
        views.grid(row=1, column=0, sticky="nsew")
        if preview.kind == "html":
            self.html_reader = HTMLReader(views, self.path, on_open_file=getattr(self.winfo_toplevel(), "open_file", None))
            views.add(self.html_reader, text="Rendered HTML")
        if preview.kind == "csv":
            table = ttk.Frame(views)
            table.columnconfigure(0, weight=1)
            table.rowconfigure(0, weight=1)
            columns = [str(index) for index in range(len(preview.columns))]
            tree = ttk.Treeview(table, columns=columns, show="headings", selectmode="browse", height=6)
            for key, title in zip(columns, preview.columns):
                tree.heading(key, text=title)
                index = int(key)
                sample_width = max([len(title)] + [len(row[index].split("\n")[0]) for row in preview.rows[:30] if index < len(row)])
                tree.column(key, width=max(100, min(280, sample_width * 8 + 25)), stretch=False)
            for index, row in enumerate(preview.rows):
                tree.insert("", "end", iid=str(index), values=[value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ↵ ") for value in row])
            vertical = ttk.Scrollbar(table, orient="vertical", command=tree.yview)
            horizontal = ttk.Scrollbar(table, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
            tree.grid(row=0, column=0, sticky="nsew")
            vertical.grid(row=0, column=1, sticky="ns")
            horizontal.grid(row=1, column=0, sticky="ew")
            footer = ttk.Frame(table, padding=(8, 3))
            footer.grid(row=2, column=0, columnspan=2, sticky="ew")
            ttk.Label(footer, text=f"{len(preview.rows):,} preview rows · {len(preview.columns)} columns. Double-click a row for full values.").pack(side="left")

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


class BenchmarkApp(tk.Tk):
    def __init__(self, workspace=ROOT):
        if os.name == "nt":
            # Keep fonts and window dimensions sharp on scaled Windows displays.
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        super().__init__()
        self.title("Translation Benchmark · Workspace")
        width = min(1380, self.winfo_screenwidth() - 80)
        height = min(940, self.winfo_screenheight() - 100)
        self.geometry(f"{width}x{height}")
        self.minsize(min(1000, width), min(650, height))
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

    def _style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        self.configure(background="#edf2f5")
        style.configure(".", font=("Segoe UI", 10), background="#edf2f5", foreground="#203746")
        style.configure("TButton", padding=(10, 5))
        style.configure("TEntry", padding=4, fieldbackground="white")
        style.configure("TCombobox", padding=4)
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 18), foreground="#143b4f")
        style.configure("Section.TLabel", font=("Segoe UI Semibold", 11))
        style.configure("Run.TButton", background="#197a83", foreground="white")
        style.map("Run.TButton", background=[("active", "#14636b"), ("disabled", "#a4b7bc")])
        style.configure("Treeview", background="white", fieldbackground="white", rowheight=27, borderwidth=0)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), padding=5)
        style.map("Treeview", background=[("selected", "#d2e8ef")], foreground=[("selected", "#13384b")])
        style.configure("TNotebook.Tab", padding=(12, 6))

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

    def _layout(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        header = ttk.Frame(self, padding=(18, 12))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="Translation Benchmark", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, textvariable=self.status).grid(row=0, column=1, sticky="e", padx=12)
        self.progress = ttk.Progressbar(header, mode="indeterminate", length=100)
        self.progress.grid(row=0, column=2)
        working = ttk.Frame(header)
        working.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        working.columnconfigure(1, weight=1)
        ttk.Label(working, text="Working directory").grid(row=0, column=0, padx=(0, 10))
        ttk.Entry(working, textvariable=self.cwd).grid(row=0, column=1, sticky="ew")
        ttk.Button(working, text="Browse…", command=self.choose_cwd).grid(row=0, column=2, padx=(8, 0))
        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        browser = ttk.Frame(panes, padding=(5, 6, 10, 0), width=270)
        browser.columnconfigure(0, weight=1)
        browser.rowconfigure(3, weight=1)
        panes.add(browser, weight=0)
        toolbar = ttk.Frame(browser)
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Label(toolbar, text="FILES", style="Section.TLabel").pack(side="left")
        ttk.Button(toolbar, text="Folder…", command=self.choose_workspace).pack(side="right")
        filter_row = ttk.Frame(browser)
        filter_row.grid(row=1, column=0, sticky="ew", pady=8)
        ttk.Label(filter_row, text="Filter").pack(side="left", padx=(0, 6))
        entry = ttk.Entry(filter_row, textvariable=self.filter, width=18)
        entry.pack(side="left", fill="x", expand=True)
        self.filter_timer = None
        self.filter.trace_add("write", self._filter_changed)
        options = ttk.Frame(browser)
        options.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        ttk.Checkbutton(options, text="Show hidden folders", variable=self.show_hidden,
                        command=self.refresh_files).pack(side="left")
        tree_frame = ttk.Frame(browser)
        tree_frame.grid(row=3, column=0, sticky="nsew")
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        self.files = ttk.Treeview(tree_frame, show="tree", selectmode="browse")
        self.files.column("#0", width=250, minwidth=160)
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.files.yview)
        horizontal = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.files.xview)
        self.files.configure(yscrollcommand=scroll.set, xscrollcommand=horizontal.set)
        self.files.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.files.bind("<<TreeviewOpen>>", self._expand_folder)
        self.files.bind("<<TreeviewSelect>>", self._select_file)
        self.files.bind("<Button-3>", self._file_menu)
        file_actions = ttk.Frame(browser)
        file_actions.grid(row=4, column=0, sticky="ew", pady=8)
        ttk.Button(file_actions, text="Refresh", command=self.refresh_files).pack(side="left")
        ttk.Button(file_actions, text="Results", command=self.show_results).pack(side="left", padx=5)
        ttk.Button(file_actions, text="Open…", command=self.choose_file).pack(side="right")
        ttk.Label(browser, text="Select a file to preview it.\nRight-click to use a path in a command.", foreground="#536879").grid(row=5, column=0, sticky="w")
        content = ttk.Frame(panes)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(1, weight=1)
        panes.add(content, weight=1)
        self._command_panel(content)
        vertical = self.vertical_panes = ttk.Panedwindow(content, orient="vertical")
        vertical.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        viewer = ttk.Frame(vertical, height=350)
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(1, weight=1)
        vertical.add(viewer, weight=3)
        tools = ttk.Frame(viewer, padding=(3, 5))
        tools.grid(row=0, column=0, sticky="ew")
        ttk.Label(tools, text="FILE VIEWER", style="Section.TLabel").pack(side="left")
        ttk.Button(tools, text="Close tab", command=self.close_tab).pack(side="right")
        self.browser_button = ttk.Button(tools, text="Open in browser", command=self.open_in_browser, state="disabled")
        self.browser_button.pack(side="right", padx=5)
        ttk.Button(tools, text="Reload", command=self.reload_file).pack(side="right")
        self.expand_viewer_button = ttk.Button(tools, text="Expand viewer", command=self.toggle_viewer_layout)
        self.expand_viewer_button.pack(side="right", padx=5)
        self.viewer = ttk.Notebook(viewer)
        self.viewer.grid(row=1, column=0, sticky="nsew")
        self.viewer.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.welcome = ttk.Frame(self.viewer, padding=24)
        ttk.Label(self.welcome, text="Explore your experiment files", style="Title.TLabel").pack(anchor="w", pady=(12, 15))
        ttk.Label(self.welcome, text="Browse datasets, configuration, logs, and reports in the file panel.\n\n"
                  "TXT / logs     Read and copy text\nCSV                Browse rows and inspect full cell values\n"
                  "JSON             Read formatted data and original source\nHTML             View rendered reports, readable text, and original source",
                  justify="left").pack(anchor="w")
        self.viewer.add(self.welcome, text="Welcome")
        terminal_frame = self.terminal_pane = ttk.Frame(vertical, height=240)
        terminal_frame.columnconfigure(0, weight=1)
        terminal_frame.rowconfigure(1, weight=1)
        vertical.add(terminal_frame, weight=2)
        terminal_tools = ttk.Frame(terminal_frame, padding=(3, 5))
        terminal_tools.grid(row=0, column=0, sticky="ew")
        ttk.Label(terminal_tools, text="TERMINAL", style="Section.TLabel").pack(side="left")
        shell_name = "PowerShell" if os.name == "nt" else "sh"
        ttk.Label(terminal_tools, text=f"  {shell_name} · live stdout + stderr", foreground="#536879").pack(side="left")
        ttk.Button(terminal_tools, text="Save log…", command=self.save_terminal).pack(side="right")
        ttk.Button(terminal_tools, text="Clear", command=lambda: replace_text(self.terminal, "")).pack(side="right", padx=5)
        frame, self.terminal = text_widget(terminal_frame, terminal=True)
        frame.grid(row=1, column=0, sticky="nsew")
        input_row = ttk.Frame(terminal_frame)
        input_row.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        input_row.columnconfigure(1, weight=1)
        ttk.Label(input_row, text="Process input").grid(row=0, column=0, padx=(0, 8))
        self.stdin = ttk.Entry(input_row)
        self.stdin.grid(row=0, column=1, sticky="ew")
        self.stdin.bind("<Return>", lambda event: self.send_input())
        self.send_button = ttk.Button(input_row, text="Send", command=self.send_input, state="disabled")
        self.send_button.grid(row=0, column=2, padx=(8, 0))
        self.layout_timer = self.after_idle(self._fit_viewer)

    def _command_panel(self, parent):
        panel = self.command_panel = ttk.LabelFrame(parent, text="Run a workflow or command", padding=10)
        panel.grid(row=0, column=0, sticky="ew")
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="Workflow").grid(row=0, column=0, sticky="w", padx=(0, 10))
        preset = ttk.Combobox(panel, textvariable=self.preset, values=list(PRESETS), state="readonly", width=31)
        preset.grid(row=0, column=1, sticky="ew")
        preset.bind("<<ComboboxSelected>>", self._preset_changed)
        self.settings_button = ttk.Button(panel, text="Hide settings", command=self.toggle_workflow_settings)
        self.settings_button.grid(row=0, column=2, padx=(8, 0))
        self.settings_visible = True
        ttk.Button(panel, text="Build command", command=self.build_command).grid(row=0, column=3, padx=(8, 0), sticky="ew")
        self.workflow_host = ttk.Frame(panel)
        self.workflow_host.columnconfigure(0, weight=1)
        self.workflow_host.grid(row=1, column=0, columnspan=4, sticky="ew", pady=5)
        self.workflow_help = ttk.Label(panel, textvariable=self.help_text, foreground="#536879", wraplength=800)
        self.workflow_help.grid(row=2, column=0, columnspan=4, sticky="w")
        advanced = self.advanced = ttk.Frame(panel)
        advanced.grid(row=3, column=0, columnspan=4, sticky="ew", pady=4)
        advanced.columnconfigure(1, weight=1)
        ttk.Label(advanced, text="Additional CLI arguments").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.extra_field = DefaultField(advanced, DefaultHint("No additional arguments"), self._settings_changed)
        self.extra_field.grid(row=0, column=1, sticky="ew")
        self.extra = self.extra_field.variable
        ttk.Label(panel, text="Shell command").grid(row=4, column=0, sticky="nw", pady=3)
        command_frame = ttk.Frame(panel)
        command_frame.columnconfigure(0, weight=1)
        command_frame.grid(row=4, column=1, sticky="ew")
        self.command = tk.Text(command_frame, width=1, height=3, wrap="word", font=("Consolas", 10), borderwidth=1, relief="solid", padx=7, pady=5)
        command_scroll = ttk.Scrollbar(command_frame, orient="vertical", command=self.command.yview)
        self.command.configure(yscrollcommand=command_scroll.set)
        self.command.grid(row=0, column=0, sticky="ew")
        command_scroll.grid(row=0, column=1, sticky="ns")
        self.command.bind("<Control-Return>", lambda event: (self.run_command(), "break")[-1])
        self.command.bind("<Alt-Up>", lambda event: self._history(-1))
        self.command.bind("<Alt-Down>", lambda event: self._history(1))
        buttons = ttk.Frame(panel)
        buttons.grid(row=4, column=2, columnspan=2, sticky="nsew", padx=(8, 0))
        self.run_button = ttk.Button(buttons, text="Run  Ctrl+Enter", style="Run.TButton", command=self.run_command)
        self.run_button.pack(fill="x")
        stop_buttons = ttk.Frame(buttons)
        stop_buttons.pack(fill="x", pady=(4, 0))
        self.interrupt_button = ttk.Button(stop_buttons, text="Interrupt", width=8, command=self.interrupt_command, state="disabled")
        self.interrupt_button.pack(side="left")
        self.kill_button = ttk.Button(stop_buttons, text="Force stop", width=8, command=self.kill_command, state="disabled")
        self.kill_button.pack(side="left", padx=(4, 0))
        ttk.Label(panel, textvariable=self.validation, foreground="#a33b2c", wraplength=800).grid(
            row=5, column=1, columnspan=3, sticky="w")

    def _preset_changed(self, event=None):
        self.help_text.set(PRESETS[self.preset.get()][2])
        if self.controls is not None:
            self.controls.destroy()
            self.controls = None
        self.extra_field.reset()
        self.controls = WorkflowControls(self.workflow_host, self.preset.get(), self._initial_directory, self._settings_changed)
        if self.controls.tabs():
            self.controls.grid(row=0, column=0, sticky="ew")
        self.run_button.configure(text=WORKFLOW_FORMS[self.preset.get()].run_label)
        if not self.settings_visible:
            self.toggle_workflow_settings()
        self.build_command(show_error=False)

    def toggle_workflow_settings(self):
        self.settings_visible = not self.settings_visible
        for widget in (self.workflow_host, self.workflow_help, self.advanced):
            widget.grid() if self.settings_visible else widget.grid_remove()
        self.settings_button.configure(text="Hide settings" if self.settings_visible else "Show settings")
        self._schedule_viewer_layout()

    def _schedule_viewer_layout(self):
        if self.layout_timer:
            self.after_cancel(self.layout_timer)
        self.layout_timer = self.after_idle(self._fit_viewer)

    def _fit_viewer(self):
        self.layout_timer = None
        if not self.viewer_expanded and len(self.vertical_panes.panes()) > 1:
            available = self.vertical_panes.winfo_height()
            self.vertical_panes.sashpos(0, max(0, min(int(available * 0.74), available - 130)))

    def toggle_viewer_layout(self):
        self.viewer_expanded = not self.viewer_expanded
        if self.viewer_expanded:
            self.command_panel.grid_remove()
            self.vertical_panes.forget(self.terminal_pane)
            self.expand_viewer_button.configure(text="Restore layout")
        else:
            self.command_panel.grid()
            self.vertical_panes.add(self.terminal_pane, weight=2)
            self.expand_viewer_button.configure(text="Expand viewer")
            self._schedule_viewer_layout()

    def _settings_changed(self):
        if self.controls is not None:
            self.build_command(show_error=False)

    def build_command(self, *, show_error=True):
        try:
            if self.controls.default_error:
                raise ValueError(self.controls.default_error)
            command = preset_command(self.preset.get(), options=self.controls.get())
            if self.extra_field.get().strip():
                command += " " + self.extra_field.get().strip()
            self.command.delete("1.0", "end")
            self.command.insert("1.0", command)
            self.validation.set("")
            return True
        except ValueError as error:
            self.command.delete("1.0", "end")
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
        if path and path.is_file():
            self.open_file(path)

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
        self.filter.set("")
        self.refresh_files()
        path = self.workspace / "results"
        node = str(path)
        if self.files.exists(node):
            self._populate(node)
            self.files.item(node, open=True)
            self.files.selection_set(node)
            self.files.see(node)
        else:
            self.status.set("No results folder in this workspace")

    def choose_file(self):
        path = filedialog.askopenfilename(parent=self, initialdir=self._initial_directory(), filetypes=FILE_TYPES)
        if path:
            self.open_file(Path(path))

    def open_file(self, path, *, reload=False):
        path = Path(path).resolve()
        if path in self.tabs and not reload:
            self.viewer.select(self.tabs[path])
            return
        try:
            preview = read_preview(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot preview file", str(error), parent=self)
            return
        if path in self.tabs:
            self.tabs.pop(path).destroy()
        if self.welcome.winfo_exists():
            self.welcome.destroy()
        tab = FileTab(self.viewer, preview)
        self.tabs[path] = tab
        self.viewer.add(tab, text=path.name)
        self.viewer.select(tab)
        self._schedule_viewer_layout()

    def current_tab(self):
        selected = self.viewer.select()
        return self.nametowidget(selected) if selected else None

    def _tab_changed(self, event=None):
        tab = self.current_tab()
        is_html = isinstance(tab, FileTab) and tab.path.suffix.lower() in {".html", ".htm"}
        self.browser_button.configure(state="normal" if is_html else "disabled")

    def close_tab(self):
        tab = self.current_tab()
        if isinstance(tab, FileTab):
            self.tabs.pop(tab.path, None)
            tab.destroy()

    def reload_file(self):
        tab = self.current_tab()
        if isinstance(tab, FileTab):
            self.open_file(tab.path, reload=True)

    def open_in_browser(self):
        tab = self.current_tab()
        if isinstance(tab, FileTab) and tab.path.suffix.lower() in {".html", ".htm"}:
            try:
                if not webbrowser.open(tab.path.as_uri()):
                    raise OSError("No browser accepted this file. Copy its path and open it in your browser.")
            except OSError as error:
                messagebox.showerror("Cannot open browser", str(error), parent=self)

    def _set_running(self, running):
        self.run_button.configure(state="disabled" if running else "normal")
        for button in (self.interrupt_button, self.kill_button, self.send_button):
            button.configure(state="normal" if running else "disabled")
        if running:
            self.progress.start(12)
        else:
            self.progress.stop()

    def run_command(self):
        if self.awaiting_exit or self.closing:
            return
        command = self.command.get("1.0", "end-1c").strip()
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
        messagebox.showinfo("Workspace help", "1. Select a workflow and use its input buttons and Options and output tab.\n"
                            "2. Settings update the command automatically. Review it, then run (Ctrl+Enter).\n"
                            "3. Watch output in Terminal. Send ordinary line input below it.\n"
                            "4. Browse results and select files to preview. Reload to see changes.\n\n"
                            "HTML files have Rendered HTML, Text, and Source tabs. The reader supports navigation, "
                            "search, zoom, and interactive reports. Expand viewer gives reports more room; Restore layout "
                            "brings back the command panel and terminal.\n\n"
                            "Comparison accepts multiple workflow folders and report files. Add folders repeatedly, "
                            "or select several report files together. Remove selected inputs or clear the list. "
                            "Automation also accepts multiple dataset overrides. Hide settings to expand the viewer.\n\n"
                            "The command field also accepts custom shell commands. Each run starts a fresh shell; "
                            "set Working directory to change folders between commands. This is a process console; "
                            "full-screen terminal apps are not supported.\n\n"
                            "Interrupt requests graceful cancellation. Force stop terminates the process tree.\n"
                            "Alt+Up / Alt+Down in the command field recalls previous commands.\n"
                            "F5 refreshes files; Ctrl+O opens a file. Previews never edit files.\n\n"
                            "Translation and model management require the LM Studio server. "
                            "Validate experiment and List instructions work without it.", parent=self)

    def close(self):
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
        for attribute in ("poll_timer", "filter_timer", "layout_timer"):
            timer = getattr(self, attribute, None)
            if timer:
                self.after_cancel(timer)
        super().destroy()
