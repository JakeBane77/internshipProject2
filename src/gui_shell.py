"""Focused desktop pages, permanent navigation, and human-readable run history."""

import shlex
import prompts
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from src.design_system import COLORS, FONT, install_desktop_theme
from src.gui_defaults import DefaultHint
from src.gui_records import (RecentAutomation, RecentComparison, RecentRun, RecentTranslation, basename,
                             discover_recent_automations, discover_recent_comparisons, discover_recent_runs, friendly_model)
from src.gui_history import HISTORY_PAGE_SIZE, build_history, history_values, search_history
from src.gui_search import DebouncedCall
from src.gui_model_picker import ModelChooser, picker_mode
from src.gui_runtime import PRESETS, read_preview
from src.gui_workflow_controls import DefaultField


PAGES = {
    "guide": ("Welcome to Translation Benchmark", "A quick start and guide to the workspace. Click the title in the sidebar to return here."),
    "run": ("Run benchmark", "Configure a translation run for English → Lithuanian."),
    "monitor": ("Run monitor", "Live output and controls for the current command."),
    "recent": ("Recent runs", "Browse automated sessions, comparisons, and translation runs. Expand an item to see its saved outputs."),
    "compare": ("Compare models", "Choose saved workflows to compare their quality and request time."),
    "results": ("Results", "Review translations, metrics, and interactive reports in one place."),
    "files": ("Project files", "Browse the underlying files and folders when you need them."),
    "models": ("Model settings", "Inspect server models; optional LM Studio load/unload controls."),
}
RUN_WORKFLOWS = ("Run benchmark", "Run automated benchmark", "Validate experiment (dry run)",
                 "Resume benchmark", "Resume automated benchmark", "Score workflow", "Export HTML", "List instructions")
MODEL_WORKFLOWS = ("List models", "Model settings", "Load model", "Unload model")


class Disclosure(ttk.Frame):
    def __init__(self, parent, title, *, opened=False):
        super().__init__(parent, style="Card.TFrame", padding=12)
        self.title, self.opened = title, opened
        self.columnconfigure(0, weight=1)
        self.button = ttk.Button(self, text=("▾ " if opened else "▸ ") + title, command=self.toggle)
        self.button.grid(row=0, column=0, sticky="ew")
        self.body = ttk.Frame(self, style="CardBody.TFrame", padding=(4, 12, 4, 2))
        self.body.columnconfigure(0, weight=1)
        if opened:
            self.body.grid(row=1, column=0, sticky="ew")

    def toggle(self):
        self.opened = not self.opened
        self.button.configure(text=("▾ " if self.opened else "▸ ") + self.title)
        self.body.grid(row=1, column=0, sticky="ew") if self.opened else self.body.grid_remove()


class ScrollArea(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="Page.TFrame")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=COLORS["background"])
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.body = ttk.Frame(self.canvas, style="Page.TFrame", padding=(0, 0, 12, 16))
        self.body.columnconfigure(0, weight=1)
        self.window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", lambda event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(self.window, width=event.width))
        self.canvas.bind("<MouseWheel>", self.scroll)
        self.body.bind("<MouseWheel>", self.scroll)

    def scroll(self, event):
        self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"


class WorkspaceLayout:
    def _style(self):
        self.bootstrap_style = install_desktop_theme(self)

    def _layout(self):
        from src.desktop_gui import text_widget

        self.current_page = "guide"
        self.recent_runs = []
        self.recent_comparisons, self.recent_nodes = [], {}
        self.recent_automations, self.recent_expansion = [], {}
        self.recent_page, self.recent_page_count = 0, 1
        self.summary_timer = None
        self.primary_layout_timer = None
        self.primary_compact = False
        self.layout_timer = None
        self.filter_timer = None
        self.settings_visible = False
        self.pages, self.nav_buttons = {}, {}
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)
        self.sidebar = tk.Frame(self, bg=COLORS["navy"], width=238)
        self.sidebar.grid(row=0, column=0, rowspan=3, sticky="ns")
        self.sidebar.grid_propagate(False)
        brand = tk.Frame(self.sidebar, bg=COLORS["navy"])
        brand.pack(fill="x", padx=20, pady=(28, 26))
        self.brand_button = tk.Button(brand, text="Translation\nBenchmark", justify="left", anchor="w",
                                      bg=COLORS["navy"], fg="white", activebackground=COLORS["navy"],
                                      activeforeground=COLORS["accent_bright"], relief="flat", bd=0, padx=0, pady=0,
                                      cursor="hand2", font=(FONT, 14, "bold"), command=self.show_help)
        self.brand_button.pack(side="left")
        self.brand_button.bind("<Return>", lambda event: (self.show_help(), "break")[-1])
        for caption, names in (("WORKSPACE", ("run", "compare", "monitor")),
                               ("ANALYSIS", ("results", "recent")),
                               ("PROJECT", ("files", "models"))):
            tk.Label(self.sidebar, text=caption, bg=COLORS["navy"], fg=COLORS["muted"], anchor="w", font=(FONT, 9, "bold")).pack(fill="x", padx=25, pady=(16, 8))
            for name in names:
                button = tk.Button(self.sidebar, text=PAGES[name][0], anchor="w", relief="flat", bd=0,
                                   bg=COLORS["navy"], fg=COLORS["nav_muted"], activebackground=COLORS["nav_active"],
                                   activeforeground="white", font=(FONT, 11), padx=16, pady=11,
                                   command=lambda page=name: self.show_page(page))
                button.pack(fill="x", padx=12, pady=1)
                self.nav_buttons[name] = button

        header = ttk.Frame(self, style="CardBody.TFrame", padding=(24, 12))
        header.grid(row=0, column=1, sticky="ew")
        header.columnconfigure(0, weight=1)
        self.breadcrumb = tk.StringVar(value=f"{self.workspace.name}  /  Run benchmark")
        ttk.Label(header, textvariable=self.breadcrumb, style="Card.TLabel", width=1).grid(row=0, column=0, sticky="ew")
        ttk.Button(header, text="Workspace…", command=self.choose_workspace).grid(row=0, column=1, padx=(12, 16))
        self.endpoint_selector = ttk.Frame(header, style="CardBody.TFrame")
        self.endpoint_selector.grid(row=0, column=2, sticky="e")
        self.endpoint_label = ttk.Label(self.endpoint_selector, text="Endpoint", style="CardMuted.TLabel")
        self.endpoint_label.pack(side="left", padx=(0, 8))
        self.endpoint_provider = tk.StringVar(value="openai")
        self.endpoint_buttons = {}
        for value, label in (("openai", "OpenAI"), ("lmstudio", "LM Studio")):
            button = ttk.Radiobutton(self.endpoint_selector, text=label, value=value,
                                     variable=self.endpoint_provider, command=self._endpoint_changed,
                                     style="History.TRadiobutton")
            button.pack(side="left", padx=(0, 4))
            self.endpoint_buttons[value] = button
        self.content = ttk.Frame(self, style="Page.TFrame", padding=(24, 20, 24, 12))
        self.content.grid(row=1, column=1, sticky="nsew")
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)
        self.page_title, self.page_description = tk.StringVar(), tk.StringVar()

        self.configure_page = self._page("run")
        self.pages["compare"] = self.configure_page
        self.pages["models"] = self.configure_page
        form_layout = ttk.Frame(self.configure_page, style="Page.TFrame")
        form_layout.grid(row=1, column=0, sticky="nsew")
        form_layout.columnconfigure(0, weight=1)
        form_layout.rowconfigure(0, weight=1)
        scroll = self.form_scroll = ScrollArea(form_layout)
        scroll.grid(row=0, column=0, sticky="nsew")
        scroll.canvas.bind("<Configure>", self._primary_layout_changed, add=True)
        form = scroll.body
        selector = ttk.Frame(form, style="Page.TFrame")
        selector.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        selector.columnconfigure(1, weight=1)
        ttk.Label(selector, text="Workflow", style="Muted.TLabel").grid(row=0, column=0, padx=(0, 12))
        self.workflow_choice = ttk.Combobox(selector, textvariable=self.preset, values=RUN_WORKFLOWS, state="readonly", width=30)
        self.workflow_choice.grid(row=0, column=1, sticky="ew")
        self.workflow_choice.bind("<<ComboboxSelected>>", self._preset_changed)
        self.primary_card = ttk.Frame(form, style="Card.TFrame", padding=20)
        self.primary_card.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        self.primary_card.columnconfigure(0, weight=1)
        self.primary_host = ttk.Frame(self.primary_card, style="CardBody.TFrame")
        self.primary_host.grid(row=0, column=0, sticky="ew")
        self.prompt_card = ttk.Frame(form, style="Card.TFrame", padding=20)
        self.prompt_card.grid(row=2, column=0, sticky="ew", pady=(0, 14))
        self.prompt_card.columnconfigure(0, weight=1)
        self.prompt_host = ttk.Frame(self.prompt_card, style="CardBody.TFrame")
        self.prompt_host.grid(row=0, column=0, sticky="ew")
        self.prompt_host.bind("<Configure>", self._wrap_prompt_explanations)
        self.advanced_disclosure = Disclosure(form, "Generation, evaluation, and advanced options")
        self.advanced_disclosure.grid(row=3, column=0, sticky="ew", pady=(0, 14))
        self.workflow_host = ttk.Frame(self.advanced_disclosure.body, style="CardBody.TFrame")
        self.workflow_host.grid(row=0, column=0, sticky="ew")
        self.workflow_host.columnconfigure(0, weight=1)
        self.settings_button = self.advanced_disclosure.button
        self.settings_button.configure(command=self.toggle_workflow_settings)
        self.workflow_help = ttk.Label(self.advanced_disclosure.body, textvariable=self.help_text, wraplength=650, style="CardMuted.TLabel")
        self.workflow_help.grid(row=1, column=0, sticky="w", pady=8)
        self.command_disclosure = Disclosure(form, "Output and command preview")
        self.command_disclosure.grid(row=4, column=0, sticky="ew", pady=(0, 14))
        preview = self.command_disclosure.body
        self.output_caption = tk.StringVar(value="Results")
        ttk.Label(preview, textvariable=self.output_caption, style="CardMuted.TLabel").grid(row=0, column=0, sticky="w")
        command_frame = ttk.Frame(preview, style="CardBody.TFrame")
        command_frame.grid(row=1, column=0, sticky="ew", pady=8)
        command_frame.columnconfigure(0, weight=1)
        self.command = tk.Text(command_frame, width=1, height=5, wrap="word", font=("Consolas", 10), relief="solid", bd=1, padx=10, pady=8)
        self.command.grid(row=0, column=0, sticky="ew")
        scrollbar = ttk.Scrollbar(command_frame, orient="vertical", command=self.command.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.command.configure(yscrollcommand=scrollbar.set)
        self.command.bind("<Control-Return>", lambda event: (self.run_command(), "break")[-1])
        self.command.bind("<Alt-Up>", lambda event: self._history(-1))
        self.command.bind("<Alt-Down>", lambda event: self._history(1))
        self.advanced = ttk.Frame(preview, style="CardBody.TFrame")
        self.advanced.columnconfigure(1, weight=1)
        self.advanced.grid(row=2, column=0, sticky="ew")
        ttk.Label(self.advanced, text="Extra arguments", style="Card.TLabel").grid(row=0, column=0, padx=(0, 10))
        self.extra_field = DefaultField(self.advanced, DefaultHint("No additional arguments"), self._settings_changed)
        self.extra_field.grid(row=0, column=1, sticky="ew")
        self.extra = self.extra_field.variable
        ttk.Button(preview, text="Rebuild command", command=self.build_command).grid(row=3, column=0, sticky="e", pady=(10, 0))
        self.command_panel = form

        summary_column = ttk.Frame(form_layout, style="Page.TFrame")
        summary_column.grid(row=0, column=1, sticky="nsew", padx=(18, 0))
        summary_column.columnconfigure(0, weight=1)
        summary_column.rowconfigure(0, weight=1)
        self.summary_scroll = ScrollArea(summary_column)
        self.summary_scroll.canvas.configure(width=300)
        self.summary_scroll.grid(row=0, column=0, sticky="nsew")
        summary = self.summary_card = ttk.Frame(self.summary_scroll.body, style="Card.TFrame", padding=22, width=300)
        summary.grid(row=0, column=0, sticky="new")
        summary.columnconfigure(0, weight=1)
        self.summary_title = ttk.Label(summary, text="Run summary", style="CardTitle.TLabel")
        self.summary_title.grid(row=0, column=0, sticky="w")
        self.request_count, self.request_caption = tk.StringVar(value="—"), tk.StringVar(value="translation requests")
        ttk.Label(summary, textvariable=self.request_count, style="Metric.TLabel").grid(row=1, column=0, sticky="w", pady=(22, 0))
        ttk.Label(summary, textvariable=self.request_caption, style="CardMuted.TLabel").grid(row=2, column=0, sticky="w")
        self.segment_summary = tk.StringVar(value="Choose a dataset to see the run plan.")
        ttk.Label(summary, textvariable=self.segment_summary, wraplength=265, style="CardMuted.TLabel").grid(row=3, column=0, sticky="w", pady=(12, 18))
        ttk.Separator(summary).grid(row=4, column=0, sticky="ew", pady=(0, 16))
        self.summary_lines = tk.StringVar()
        ttk.Label(summary, textvariable=self.summary_lines, justify="left", wraplength=265, style="Card.TLabel").grid(row=5, column=0, sticky="w")
        self.evaluation_title = ttk.Label(summary, text="Evaluation", style="CardTitle.TLabel")
        self.evaluation_title.grid(row=6, column=0, sticky="w", pady=(20, 8))
        self.evaluation_tags = ttk.Label(summary, text="COMET    chrF++    BLEU", style="CardMuted.TLabel")
        self.evaluation_tags.grid(row=7, column=0, sticky="w")
        action_bar = ttk.Frame(summary_column, style="Card.TFrame", padding=12)
        action_bar.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        action_bar.columnconfigure(0, weight=1)
        ttk.Label(action_bar, textvariable=self.validation, foreground=COLORS["danger"], wraplength=265,
                  style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.run_button = ttk.Button(action_bar, text="Start benchmark", style="Run.TButton", command=self.run_command)
        self.run_button.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(summary, textvariable=self.status, style="CardMuted.TLabel", wraplength=265).grid(row=10, column=0, sticky="w", pady=(8, 0))
        self.summary_hint = tk.StringVar(value="Uses your configured inference server.")
        ttk.Label(summary, textvariable=self.summary_hint, wraplength=265, style="CardMuted.TLabel").grid(row=11, column=0, sticky="w", pady=(12, 0))
        def bind_summary_scroll(widget):
            widget.bind("<MouseWheel>", self.summary_scroll.scroll)
            for child in widget.winfo_children():
                bind_summary_scroll(child)
        bind_summary_scroll(summary)
        def wrap_summary(event):
            for child in summary.winfo_children():
                if isinstance(child, ttk.Label) and child.cget("wraplength") not in ("", 0, "0"):
                    child.configure(wraplength=max(140, event.width - 48))
        summary.bind("<Configure>", wrap_summary)

        monitor = self._page("monitor")
        tools = ttk.Frame(monitor)
        tools.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        self.interrupt_button = ttk.Button(tools, text="Interrupt", command=self.interrupt_command, state="disabled")
        self.interrupt_button.pack(side="left")
        self.kill_button = ttk.Button(tools, text="Force stop", command=self.kill_command, state="disabled")
        self.kill_button.pack(side="left", padx=8)
        ttk.Button(tools, text="Save log…", command=self.save_terminal).pack(side="right")
        ttk.Button(tools, text="Clear log", command=lambda: self._clear_terminal()).pack(side="right", padx=8)
        terminal_frame, self.terminal = text_widget(monitor, terminal=True)
        terminal_frame.grid(row=2, column=0, sticky="nsew")
        monitor.rowconfigure(1, weight=0)
        monitor.rowconfigure(2, weight=1)
        input_row = ttk.Frame(monitor, padding=(0, 8))
        input_row.columnconfigure(1, weight=1)
        input_row.grid(row=3, column=0, sticky="ew")
        ttk.Label(input_row, text="Process input").grid(row=0, column=0, padx=(0, 10))
        self.stdin = ttk.Entry(input_row)
        self.stdin.grid(row=0, column=1, sticky="ew")
        self.stdin.bind("<Return>", lambda event: self.send_input())
        self.send_button = ttk.Button(input_row, text="Send", command=self.send_input, state="disabled")
        self.send_button.grid(row=0, column=2, padx=(8, 0))
        raw = Disclosure(monitor, "Run a custom shell command")
        raw.grid(row=4, column=0, sticky="ew", pady=8)
        self.custom_command = tk.Text(raw.body, height=3, width=1, font=("Consolas", 10), wrap="word")
        self.custom_command.grid(row=0, column=0, sticky="ew")
        self.custom_command.bind("<Control-Return>", lambda event: (self.run_custom_command(), "break")[-1])
        self.custom_run_button = ttk.Button(raw.body, text="Run command", command=self.run_custom_command)
        self.custom_run_button.grid(row=1, column=0, sticky="e", pady=8)

        self._build_recent_page()
        self._build_files_page()
        self._build_guide_page()
        footer = ttk.Frame(self, style="CardBody.TFrame", padding=(18, 7))
        footer.grid(row=2, column=1, sticky="ew")
        ttk.Button(footer, text="›_  Run log", command=lambda: self.show_page("monitor")).pack(side="left")
        ttk.Label(footer, textvariable=self.status, style="CardMuted.TLabel").pack(side="left", padx=18)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=90)
        self.progress.pack(side="left")
        ttk.Label(footer, text="English → Lithuanian  ·  UTF-8", style="CardMuted.TLabel").pack(side="right")
        self.refresh_recent_runs()
        self.show_page("guide", change_workflow=False)

    def _page(self, name):
        page = ttk.Frame(self.content, style="Page.TFrame")
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        heading = ttk.Frame(page, style="Page.TFrame", padding=(0, 0, 0, 20))
        heading.grid(row=0, column=0, sticky="ew")
        ttk.Label(heading, text=PAGES[name][0], style="Title.TLabel").pack(anchor="w")
        ttk.Label(heading, text=PAGES[name][1], style="Muted.TLabel", wraplength=900).pack(anchor="w", pady=(5, 0))
        page.heading = heading
        self.pages[name] = page
        return page

    def _build_guide_page(self):
        page = self._page("guide")
        area = self.guide_scroll = ScrollArea(page)
        area.grid(row=1, column=0, sticky="nsew")
        body = area.body
        body.columnconfigure(1, weight=1)
        quick_start = ttk.Frame(body, style="Card.TFrame", padding=22)
        quick_start.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        quick_start.columnconfigure(0, weight=1)
        ttk.Label(quick_start, text="Your first benchmark", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        steps = (
            "1. Prepare a model — choose OpenAI or LM Studio with the top-right Endpoint toggle, configure the server URL in advanced options, and choose a model.",
            "2. Configure a run — open Run benchmark, select a dataset and prompt variants, then review the summary and advanced settings.",
            "3. Start and monitor — choose Start benchmark. Run monitor shows live output and lets you interrupt or stop the command.",
            "4. Review and compare — open saved output in Results or Recent runs. Compare models combines saved workflows into a comparison report.",
        )
        for index, text in enumerate(steps, 1):
            ttk.Label(quick_start, text=text, style="Card.TLabel", wraplength=950, justify="left").grid(
                row=index, column=0, sticky="ew", pady=(12, 0))
        self.guide_start_button = ttk.Button(quick_start, text="Run benchmark", style="Run.TButton",
                                            command=lambda: self.show_page("run"))
        self.guide_start_button.grid(row=5, column=0, sticky="w", pady=(18, 0))

        def resize_text(event):
            for child in event.widget.winfo_children():
                if isinstance(child, ttk.Label):
                    child.configure(wraplength=max(180, event.width - 48))

        quick_start.bind("<Configure>", resize_text)
        features = (
            ("run", "Choose a single benchmark, automation, validation, recovery, or export workflow. "
             "Grey fields show inherited defaults; editing a field creates an override. "
             "Manage prompts opens the JSON-backed library: add, edit, duplicate, or remove prompts, set defaults, and choose which ones to run. "
             "Expand advanced options for generation and evaluation settings, or the command preview to review the command."),
            ("compare", "Add multiple workflow folders or report JSON files and generate quality and timing comparisons from saved results. "
             "Add folders repeatedly, select several files together, or use Compare selected in Recent runs."),
            ("monitor", "Watch live output, send process input, and save the log. Interrupt requests a graceful stop; Force stop ends the process tree. "
             "The custom command panel executes shell commands. Each command uses a fresh shell in the selected working folder."),
            ("results", "Read CSV, JSON, text, and interactive HTML reports in tabs. Click a table heading or Column filters to narrow rows; "
             "filters combine with search. Scores are rounded for display; Source and row details retain exact values. "
             "HTML expands the viewer automatically and supports search, zoom, reload, and opening in your browser. Restore layout brings back surrounding controls."),
            ("recent", "Use Show all, Automated, Comparisons, or Translations to choose what to browse. "
             "Expand sessions, comparisons, and runs to see their translation CSVs, or choose Collapse all. "
             "Previous and Next browse 20 top-level items per page; nested outputs remain together. "
             "Search the history, open saved output, compare several selections, or resume a session or original run. "
             "Dates use local time; comparison source copies can be viewed when originals are unavailable."),
            ("files", "Browse the underlying workspace folders and artifacts. Open a file, filter names, or right-click to copy a path or use a file as workflow input. "
             "Use Working folder to change where commands run and Workspace to switch projects."),
            ("models", "List server models and inspect reported metadata. The lmstudio backend additionally supports loading and unloading. "
             "Click a model field or its dropdown to fetch the server's available models; search the list and choose a model. "
             "Select the relevant workflow and review the server address, model, and available load options before running it."),
        )
        self.guide_links = {}
        for index, (name, description) in enumerate(features):
            card = ttk.Frame(body, style="Card.TFrame", padding=20)
            card.grid(row=1 + index // 2, column=index % 2, sticky="nsew",
                      padx=(0, 8) if index % 2 == 0 else (8, 0), pady=(0, 16))
            card.columnconfigure(0, weight=1)
            card.rowconfigure(1, weight=1)
            ttk.Label(card, text=PAGES[name][0], style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(card, text=description, style="CardMuted.TLabel", wraplength=450, justify="left").grid(
                row=1, column=0, sticky="new", pady=(10, 14))
            button = ttk.Button(card, text=f"Open {PAGES[name][0]}", command=lambda target=name: self.show_page(target))
            button.grid(row=2, column=0, sticky="w")
            self.guide_links[name] = button
            card.bind("<Configure>", resize_text)
        tips = ttk.Frame(body, style="Card.TFrame", padding=20)
        tips.grid(row=5, column=0, columnspan=2, sticky="ew")
        tips.columnconfigure(0, weight=1)
        ttk.Label(tips, text="Useful details", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(tips, text="Translation uses your configured OpenAI-compatible server. Native model management is optional for LM Studio. Validate experiment checks configuration without inference. "
                  "The first COMET evaluation may download scoring model files. CSV tables display a bounded preview; its limit is shown when reached.\n\n"
                  "Ctrl+O opens a file · F5 refreshes project files · Ctrl+Enter runs the prepared command. "
                  "Click Translation Benchmark or Help to reopen this guide.", style="CardMuted.TLabel", wraplength=950,
                  justify="left").grid(row=1, column=0, sticky="ew", pady=(10, 0))
        tips.bind("<Configure>", resize_text)

        def bind_scroll(widget):
            widget.bind("<MouseWheel>", area.scroll)
            for child in widget.winfo_children():
                bind_scroll(child)

        bind_scroll(body)

    def _build_recent_page(self):
        page = self._page("recent")
        card = ttk.Frame(page, style="Card.TFrame", padding=18)
        card.grid(row=1, column=0, sticky="nsew")
        card.columnconfigure(0, weight=1)
        card.rowconfigure(2, weight=1)
        toolbar = ttk.Frame(card, style="CardBody.TFrame")
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self.recent_query = tk.StringVar()
        ttk.Label(toolbar, text="Search history", style="Card.TLabel").pack(side="left", padx=(0, 8))
        ttk.Entry(toolbar, textvariable=self.recent_query, width=28).pack(side="left")
        self.recent_search = DebouncedCall(self, lambda: self._populate_recent_table(expand_matches=True, reset_page=True))
        self.recent_query.trace_add("write", self.recent_search.trigger)
        ttk.Button(toolbar, text="Refresh", command=self.refresh_recent_runs).pack(side="right")
        self.recent_collapse_button = ttk.Button(toolbar, text="Collapse all", command=self.collapse_recent_runs)
        self.recent_collapse_button.pack(side="right", padx=8)
        categories = ttk.Frame(card, style="CardBody.TFrame")
        categories.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        self.recent_scope = tk.StringVar(value="all")
        self.recent_scope_buttons = {}
        for value, label in (("all", "Show all"), ("automated", "Automated"),
                              ("comparisons", "Comparisons"), ("translations", "Translations")):
            button = ttk.Radiobutton(categories, text=label, variable=self.recent_scope, value=value, style="History.TRadiobutton")
            button.pack(side="left", padx=(0, 6))
            self.recent_scope_buttons[value] = button
        self.recent_scope.trace_add("write", lambda *args: self._recent_scope_changed())
        self.recent_table = ttk.Treeview(card, columns=("model", "dataset", "status", "date"),
                                        displaycolumns=("dataset", "status", "date"), show="tree headings", selectmode="extended")
        self.recent_table.heading("#0", text="Session / comparison / translation")
        self.recent_table.column("#0", width=420, minwidth=220)
        for key, title, width in (("model", "Model", 250), ("dataset", "Dataset", 220), ("status", "Status", 160), ("date", "Date", 170)):
            self.recent_table.heading(key, text=title)
            self.recent_table.column(key, width=width, minwidth=100)
        self.recent_table.grid(row=2, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(card, orient="vertical", command=self.recent_table.yview)
        scroll.grid(row=2, column=1, sticky="ns")
        self.recent_table.configure(yscrollcommand=scroll.set)
        self.remember_columns(self.recent_table, "recent")
        self.recent_table.tag_configure("Completed", foreground=COLORS["accent"])
        self.recent_table.tag_configure("Failed", foreground=COLORS["danger"])
        self.recent_table.tag_configure("Needs attention", foreground=COLORS["warning"])
        self.recent_table.tag_configure("comparison", font=(FONT, 10, "bold"))
        self.recent_table.bind("<Double-1>", self._recent_double_click)
        self.recent_table.bind("<<TreeviewSelect>>", lambda event: self._update_recent_actions())
        actions = ttk.Frame(card, style="CardBody.TFrame")
        actions.grid(row=3, column=0, sticky="ew", pady=(14, 0))
        self.recent_actions = {}
        for key, label, command in (("open", "Open results", self.open_selected_run),
                                    ("segments", "View segments", self.open_run_segments),
                                    ("compare", "Compare selected", self.compare_selected_runs),
                                    ("resume", "Resume run", self.resume_selected_run)):
            button = ttk.Button(actions, text=label, command=command, state="disabled")
            button.pack(side="left", padx=(0, 6))
            self.recent_actions[key] = button
        pager = ttk.Frame(card, style="CardBody.TFrame")
        pager.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(14, 0))
        pager.columnconfigure(0, weight=1)
        self.recent_page_range = tk.StringVar()
        self.recent_page_label = tk.StringVar()
        ttk.Label(pager, textvariable=self.recent_page_range, style="CardMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.recent_previous_button = ttk.Button(pager, text="Previous", command=lambda: self.change_recent_page(-1))
        self.recent_previous_button.grid(row=0, column=1)
        ttk.Label(pager, textvariable=self.recent_page_label, style="Card.TLabel").grid(row=0, column=2, padx=14)
        self.recent_next_button = ttk.Button(pager, text="Next", command=lambda: self.change_recent_page(1))
        self.recent_next_button.grid(row=0, column=3)
        self.recent_note = tk.StringVar()
        ttk.Label(card, textvariable=self.recent_note, style="CardMuted.TLabel").grid(row=5, column=0, sticky="w", pady=(10, 0))

    def _build_files_page(self):
        page = self._page("results")
        self.pages["files"] = page
        self.file_panes = ttk.Panedwindow(page, orient="horizontal")
        self.file_panes.grid(row=1, column=0, sticky="nsew")
        browser = self.browser_pane = ttk.Frame(self.file_panes, padding=(0, 0, 14, 0), width=290)
        browser.columnconfigure(0, weight=1)
        browser.rowconfigure(2, weight=1)
        toolbar = ttk.Frame(browser)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(toolbar, text="Project files", style="Section.TLabel").pack(side="left")
        ttk.Button(toolbar, text="Open…", command=self.choose_file).pack(side="right")
        ttk.Entry(browser, textvariable=self.filter, width=24).grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.filter.trace_add("write", self._filter_changed)
        tree_frame = ttk.Frame(browser)
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.grid(row=2, column=0, sticky="nsew")
        self.files = ttk.Treeview(tree_frame, show="tree", selectmode="browse")
        self.files.column("#0", width=270, minwidth=160)
        self.remember_columns(self.files, "project_files")
        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.files.yview)
        self.files.configure(yscrollcommand=scrollbar.set)
        self.files.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.files.bind("<<TreeviewOpen>>", self._expand_folder)
        self.files.bind("<<TreeviewSelect>>", self._select_file)
        self.files.bind("<Button-3>", self._file_menu)
        ttk.Checkbutton(browser, text="Show hidden folders", variable=self.show_hidden, command=self.refresh_files).grid(row=3, column=0, sticky="w", pady=8)
        actions = ttk.Frame(browser)
        actions.grid(row=4, column=0, sticky="ew")
        ttk.Button(actions, text="Refresh", command=self.refresh_files).pack(side="left")
        ttk.Button(actions, text="Working folder…", command=self.choose_cwd).pack(side="left", padx=5)
        viewer = ttk.Frame(self.file_panes)
        viewer.columnconfigure(0, weight=1)
        viewer.rowconfigure(1, weight=1)
        self.file_panes.add(viewer, weight=1)
        tools = ttk.Frame(viewer, padding=(0, 0, 0, 10))
        tools.grid(row=0, column=0, sticky="ew")
        ttk.Button(tools, text="Open file…", command=self.choose_file).pack(side="left")
        ttk.Button(tools, text="Close tab", command=self.close_tab).pack(side="right")
        self.browser_button = ttk.Button(tools, text="Open in browser", command=self.open_in_browser, state="disabled")
        self.browser_button.pack(side="right", padx=5)
        ttk.Button(tools, text="Reload", command=self.reload_file).pack(side="right")
        self.expand_viewer_button = ttk.Button(tools, text="Expand viewer", command=self.toggle_viewer_layout)
        self.expand_viewer_button.pack(side="right", padx=5)
        self.viewer = ttk.Notebook(viewer)
        self.viewer.grid(row=1, column=0, sticky="nsew")
        self.viewer.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.welcome = ttk.Frame(self.viewer, padding=32)
        ttk.Label(self.welcome, text="Choose a run or open a file", style="Title.TLabel").pack(anchor="w", pady=(10, 12))
        ttk.Label(self.welcome, text="Recent runs opens saved reports and translations.\nProject files keeps every underlying artifact accessible.", style="Muted.TLabel").pack(anchor="w")
        self.viewer.add(self.welcome, text="Results")

    def show_page(self, name, *, change_workflow=True):
        if name not in PAGES:
            return
        self.current_page = name
        for page in set(self.pages.values()):
            page.grid_remove()
        page = self.pages[name]
        page.grid(row=0, column=0, sticky="nsew")
        labels = page.heading.winfo_children()
        labels[0].configure(text=PAGES[name][0])
        labels[1].configure(text=PAGES[name][1])
        self.breadcrumb.set(f"{self.workspace.name}  /  {PAGES[name][0]}")
        self.brand_button.configure(fg=COLORS["accent_bright"] if name == "guide" else "white")
        for key, button in self.nav_buttons.items():
            button.configure(bg=COLORS["nav_active"] if key == name else COLORS["navy"],
                             fg=COLORS["accent_bright"] if key == name else COLORS["nav_muted"])
        if name in {"run", "compare", "models"}:
            choices = ("Compare models",) if name == "compare" else MODEL_WORKFLOWS if name == "models" else RUN_WORKFLOWS
            self.workflow_choice.configure(values=choices)
            if change_workflow and self.preset.get() not in choices:
                self.preset.set(self.page_workflows.get(name, choices[0]))
                self._preset_changed()
        if name in {"results", "files"}:
            if name == "files" and self.viewer_expanded:
                self.toggle_viewer_layout()
            present = str(self.browser_pane) in self.file_panes.panes()
            if name == "files" and not present and not self.viewer_expanded:
                self.file_panes.insert(0, self.browser_pane, weight=0)
            elif name != "files" and present:
                self.file_panes.forget(self.browser_pane)
            self._sync_file_tabs()
        if name == "recent":
            self.refresh_recent_runs()

    def _sync_file_tabs(self):
        if self.tabs:
            self.viewer.hide(self.welcome)
            if self.viewer.select() not in {str(tab) for tab in self.tabs.values()}:
                self.viewer.select(next(reversed(self.tabs.values())))
        else:
            self.viewer.add(self.welcome)
            self.viewer.select(self.welcome)

    def _workflow_ready(self):
        if self.primary_layout_timer:
            self.after_cancel(self.primary_layout_timer)
            self.primary_layout_timer = None
        if self.summary_timer:
            self.after_cancel(self.summary_timer)
            self.summary_timer = None
        for widget in self.primary_host.winfo_children():
            widget.destroy()
        for widget in self.prompt_host.winfo_children():
            widget.destroy()
        self.primary_host.columnconfigure(0, weight=1)
        compact = self.preset.get() == "Run benchmark" and self.form_scroll.canvas.winfo_width() >= 650
        self.primary_compact = compact
        self.primary_host.columnconfigure(1, weight=1 if compact else 0)
        self.primary_lists = {}
        self.primary_labels = {}
        values = self.controls.value_fields
        model_option = next((option for option in ("model", "--model", "--models") if option in values), None)
        row = 0
        if model_option:
            model_label = ttk.Label(self.primary_host, text="COMET checkpoint" if self.preset.get() == "Score workflow" else "Models" if model_option == "--models" else "Model", style="CardTitle.TLabel")
            model_label.grid(row=row, column=0, sticky="w")
            canonical = values[model_option]
            model_box = ttk.Frame(self.primary_host, style="CardBody.TFrame")
            model_box.grid(row=row + 1, column=0, sticky="ew", pady=(8, 18), padx=(0, 20) if compact else 0)
            model_box.columnconfigure(0, weight=1)
            self.primary_model = ttk.Entry(model_box, textvariable=canonical.variable)
            self.primary_model.grid(row=0, column=0, sticky="ew")
            self.primary_model.bind("<FocusIn>", lambda event: self.primary_model.selection_range(0, "end") if canonical.inherited else None)
            self.primary_model.bind("<FocusOut>", lambda event: canonical.reset() if not canonical.variable.get().strip() else None)
            mode = picker_mode(self.preset.get(), model_option)
            self.primary_model_picker = ModelChooser(self.primary_model, canonical, self.controls.model_server_settings, mode) if mode else None
            if self.primary_model_picker:
                model_label.configure(cursor="hand2")
                model_label.bind("<Button-1>", lambda event: self.primary_model_picker.open())
            row += 0 if compact else 2
        else:
            self.primary_model = None
            self.primary_model_picker = None
        primary = PRESETS[self.preset.get()][1]
        paths = [control for control in self.controls.form.paths if control.option == primary or control.multiple]
        for control in paths:
            picker = self.controls.pickers[control.option]
            column = 1 if compact else 0
            ttk.Label(self.primary_host, text=control.label, style="CardTitle.TLabel").grid(row=row, column=column, sticky="w", pady=(0, 8))
            if control.multiple:
                listing = tk.Listbox(self.primary_host, height=4, selectmode="extended", exportselection=False,
                                     font=(FONT, 10), relief="solid", bd=1, selectbackground=COLORS["accent_soft"], selectforeground=COLORS["ink"])
                listing.grid(row=row + 1, column=column, sticky="ew")
                self.primary_lists[control.option] = listing
            else:
                variable = tk.StringVar()
                self.primary_labels[control.option] = variable
                ttk.Label(self.primary_host, textvariable=variable, style="CardMuted.TLabel").grid(row=row + 1, column=column, sticky="w")
            actions = ttk.Frame(self.primary_host, style="CardBody.TFrame")
            actions.grid(row=row + 2, column=column, sticky="w", pady=(10, 4) if compact else (10, 18))
            if control.file_button:
                ttk.Button(actions, text=control.file_button, command=picker.choose_files).pack(side="left")
            if control.folder_button:
                ttk.Button(actions, text=control.folder_button, command=picker.choose_folder).pack(side="left", padx=5)
            if control.multiple:
                ttk.Button(actions, text="Remove", command=lambda option=control.option: self._remove_primary_input(option)).pack(side="left", padx=5)
            ttk.Button(actions, text="Reset", command=picker.clear).pack(side="left", padx=5)
            if control.option == "--config":
                ttk.Button(actions, text="Edit experiment JSON…", command=picker.edit_config).pack(side="left", padx=5)
            row += 3
        if not paths and not model_option:
            ttk.Label(self.primary_host, text=PRESETS[self.preset.get()][2], wraplength=600, style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.prompt_variables = {}
        if "--instructions" in values:
            self.prompt_card.grid()
            self.prompt_host.columnconfigure(1, weight=1)
            ttk.Label(self.prompt_host, text="Prompt variants", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 14))
            ttk.Button(self.prompt_host, text="Manage prompts…", command=self.controls.choose_prompts).grid(row=0, column=1, sticky="e", pady=(0, 14))
            for index, (alias, item) in enumerate(prompts.CATALOG["presets"].items(), start=1):
                variable = tk.BooleanVar()
                self.prompt_variables[alias] = variable
                ttk.Checkbutton(self.prompt_host, text=item["title"], variable=variable, command=self._prompts_changed, style="Card.TCheckbutton").grid(row=index, column=0, sticky="w", pady=9)
                ttk.Label(self.prompt_host, text=item.get("description", ""), style="CardMuted.TLabel", wraplength=280).grid(row=index, column=1, sticky="e", padx=(15, 0))
        else:
            self.prompt_card.grid_remove()
        if self.controls.tabs():
            self.controls.select(self.controls.tabs()[-1])
        self._update_configuration()

    def _primary_layout_changed(self, event):
        compact = self.preset.get() == "Run benchmark" and event.width >= 650
        if self.primary_layout_timer:
            self.after_cancel(self.primary_layout_timer)
            self.primary_layout_timer = None
        if compact != self.primary_compact:
            self.primary_layout_timer = self.after(100, self._refresh_primary_layout)

    def _refresh_primary_layout(self):
        self.primary_layout_timer = None
        picker = getattr(self, "primary_model_picker", None)
        if picker is not None and picker.popup is not None:
            self.primary_layout_timer = self.after(100, self._refresh_primary_layout)
            return
        if self.controls is not None:
            self._workflow_ready()

    def _wrap_prompt_explanations(self, event):
        for child in self.prompt_host.winfo_children():
            if isinstance(child, ttk.Label) and child.grid_info().get("column") == 1:
                child.configure(wraplength=max(100, event.width - 225))

    def _remove_primary_input(self, option):
        listing, picker = self.primary_lists[option], self.controls.pickers[option]
        picker.listbox.selection_clear(0, "end")
        for index in listing.curselection():
            picker.listbox.selection_set(index)
        picker.remove_selected()

    def _prompts_changed(self):
        selected = [alias for alias, variable in self.prompt_variables.items() if variable.get()]
        self.controls.set_instruction_selection(selected)

    def prompt_catalog_changed(self):
        self._activate_prompt_library()
        controls = {draft["controls"] for draft in self.workflow_drafts.values()}
        if self.controls is not None:
            controls.add(self.controls)
        for control in controls:
            field = control.value_fields.get("--instructions")
            if field is not None and not field.inherited:
                from src.prompt_catalog import load_catalog
                try:
                    known = {*load_catalog(control.catalog_path())["presets"], "TILDEOPEN_PROMPT_TEMPLATE"}
                except (OSError, ValueError):
                    continue
                selected = control.instruction_selection()
                valid = [alias for alias in selected if alias in known]
                if valid != selected:
                    control.set_instruction_selection(valid)
            control.refresh_defaults()
        self.build_command(show_error=False)
        self._workflow_ready()

    def _effective_value(self, option):
        value = self.controls.get().get(option)
        return value if value not in (None, "", []) else self.controls.defaults.get(option)

    def _sync_endpoint_selector(self, *, running=None):
        controls = self.controls
        field = controls.value_fields.get("--provider") if controls is not None else None
        frozen = controls is not None and controls.name == "Resume automated benchmark"
        provider = ((field.get() or controls.defaults.get("--provider", "openai")) if field is not None
                    else controls.defaults.get("--provider") if frozen else None)
        context = (controls, provider)
        previous = getattr(self, "_endpoint_context", (None, None))
        if context != previous:
            # A picker result belongs to the backend it queried, even if it arrives later.
            pickers = {getattr(self, "primary_model_picker", None)}
            for owner in {previous[0], controls} - {None}:
                pickers.update(getattr(value, "model_chooser", None) for value in owner.value_fields.values())
            for picker in pickers - {None}:
                if picker.popup is not None:
                    picker.close()
            self._endpoint_context = context
        self.endpoint_provider.set(provider if provider in self.endpoint_buttons else "")
        self.endpoint_label.configure(text="Saved endpoint" if frozen else "Endpoint")
        busy = self.awaiting_exit if running is None else running
        enabled = field is not None and not busy
        for button in self.endpoint_buttons.values():
            button.state(["!disabled"] if enabled else ["disabled"])

    def _endpoint_changed(self):
        field = self.controls.value_fields.get("--provider") if self.controls is not None else None
        provider = self.endpoint_provider.get()
        if field is None or self.awaiting_exit or provider not in self.endpoint_buttons:
            self._sync_endpoint_selector()
            return
        field.variable.set(provider)

    def _update_configuration(self):
        if self.summary_timer:
            self.after_cancel(self.summary_timer)
        self.summary_timer = None
        if self.controls is None or not hasattr(self, "primary_labels"):
            return
        for option, variable in self.primary_labels.items():
            value = self._effective_value(option)
            variable.set(value.text if isinstance(value, DefaultHint) else basename(value))
        for option, listing in self.primary_lists.items():
            picker = self.controls.pickers[option]
            values = picker.get() or (picker.default if isinstance(picker.default, (list, tuple)) else [])
            listing.delete(0, "end")
            listing.configure(foreground=COLORS["ink"] if picker.overridden else COLORS["muted"])
            for path in values:
                record = self._record_for_path(path)
                listing.insert("end", f"{record.title} · {record.date_label}" if record else basename(path))
            if not values and isinstance(picker.default, DefaultHint):
                listing.insert("end", picker.default.text)
        if self.primary_model is not None:
            option = next(option for option in ("model", "--model", "--models") if option in self.controls.value_fields)
            self.primary_model.configure(style=self.controls.value_fields[option].widget.cget("style"))
        instructions = self._effective_value("--instructions")
        selected = self.controls.instruction_selection() if "--instructions" in self.controls.value_fields else []
        for alias, variable in self.prompt_variables.items():
            variable.set(alias in selected)
        count, normal, injection, limited = 0, 0, 0, False
        inputs = self._effective_value("--datasets") or self._effective_value("--input")
        if isinstance(inputs, (str, Path)):
            inputs = [inputs]
        if isinstance(inputs, (list, tuple)) and self.preset.get() in {"Run benchmark", "Run automated benchmark", "Validate experiment (dry run)"}:
            for path in inputs:
                try:
                    path = Path(path).expanduser()
                    if not path.is_absolute():
                        path = Path(self._initial_directory()) / path
                    preview = read_preview(path)
                    if preview.kind != "csv":
                        continue
                    rows = preview.rows
                    limit = self.controls.get().get("--limit-rows")
                    if limit:
                        rows = rows[:max(0, int(limit))]
                    count += len(rows)
                    if "classification" in preview.columns:
                        index = preview.columns.index("classification")
                        normal += sum(index < len(row) and row[index] == "normal" for row in rows)
                        injection += sum(index < len(row) and row[index] == "injection" for row in rows)
                    limited |= "limited" in preview.note.lower() and not (limit and int(limit) <= len(preview.rows))
                except (OSError, ValueError, TypeError):
                    continue
        models = self._effective_value("--models")
        try:
            models = shlex.split(models) if isinstance(models, str) else models
        except ValueError:
            models = []
        model_count = len(models) if isinstance(models, (list, tuple)) else 1
        planned = count * len(selected) * model_count
        self.request_count.set(("≥ " if limited else "") + f"{planned:,}" if count else "—")
        self.request_caption.set("translation requests" if count else "workflow ready" if not self.validation.get() else "choose required inputs")
        if count and isinstance(instructions, DefaultHint):
            if self.preset.get() in {"Run automated benchmark", "Validate experiment (dry run)"}:
                self.request_count.set("Varies")
                self.request_caption.set("per-model prompt settings")
            else:
                self.request_caption.set("requests with default prompts")
        self.segment_summary.set(f"{normal} normal  ·  {injection} injection sources" if normal or injection else "Uses the selected workflow's saved or default inputs.")
        output = self._effective_value("--output-dir")
        output_name = output.text if isinstance(output, DefaultHint) else basename(output) if output else "Saved workflow"
        self.summary_lines.set(f"Source segments     {count if count else '—'}\n\nPrompt variants      {len(selected) if self.prompt_variables else 'Saved / automatic'}\n\nOutput folder         {output_name}")
        self.output_caption.set(f"Output: {output_name}. Exact paths and all CLI settings remain available in advanced options.")
        self.summary_hint.set("Automatic model defaults are retained until you edit a field." if self.preset.get() == "Run benchmark" else PRESETS[self.preset.get()][2])
        manager = self.preset.get() in MODEL_WORKFLOWS
        self.summary_title.configure(text="Model action" if manager else "Run summary")
        translate_only = bool(self._effective_value("--translate-only"))
        validation_only = self.preset.get() == "Validate experiment (dry run)" or bool(self._effective_value("--dry-run"))
        for widget in (self.evaluation_title, self.evaluation_tags):
            widget.grid_remove() if manager or translate_only or validation_only or self.preset.get() in {"Export HTML", "List instructions"} else widget.grid()
        if translate_only:
            self.summary_hint.set("Translation only. Use Score workflow to evaluate the saved output later.")
        elif validation_only:
            self.summary_hint.set("Configuration validation only. No translation requests will be sent.")
        if manager:
            model = self._effective_value("model")
            label = model.text if isinstance(model, DefaultHint) else friendly_model(model) if model else "All downloaded / loaded models"
            saved = self._effective_value("--output")
            saved = "Terminal" if isinstance(saved, DefaultHint) or not saved else basename(saved)
            self.request_count.set("—" if self.validation.get() else "Ready")
            self.request_caption.set(self.controls.form.run_label)
            self.segment_summary.set("Uses OpenAI-compatible model listing; loaded configuration is not reported." if self._effective_value("--provider") == "openai" else "Uses the LM Studio model management API.")
            self.summary_lines.set(f"Model\n{label}\n\nResponse\n{saved}")

    def _schedule_configuration_update(self):
        if self.summary_timer:
            self.after_cancel(self.summary_timer)
        self.summary_timer = self.after(120, self._update_configuration)

    def refresh_recent_runs(self):
        pending_search = self.recent_search.pending
        self.recent_search.cancel()
        self.recent_runs, ignored = discover_recent_runs(self.workspace / "results")
        self.recent_comparisons, comparison_ignored = discover_recent_comparisons(self.workspace / "results", self.recent_runs)
        records = {run.identity: run for comparison in self.recent_comparisons for run in comparison.runs}
        records.update({run.identity: run for run in self.recent_runs})
        self.history_runs = list(records.values())
        self.recent_automations, automation_ignored = discover_recent_automations(
            self.workspace / "results", self.history_runs, self.recent_comparisons)
        self.recent_ignored = ignored + comparison_ignored + automation_ignored
        self.history_cache = {}
        self._populate_recent_table(reset_page=pending_search, expand_matches=pending_search)

    def _recent_scope_changed(self):
        self.recent_search.cancel()
        self._populate_recent_table(expand_matches=True, reset_page=True)

    def _populate_recent_table(self, *, expand_matches=False, reset_page=False):
        if not hasattr(self, "recent_table"):
            return
        selected = set(self.recent_table.selection())
        for identifier in self.recent_nodes:
            self.recent_expansion[identifier] = bool(self.recent_table.item(identifier, "open"))
        self.recent_table.delete(*self.recent_table.get_children())
        self.recent_nodes = {}
        query = self.recent_query.get().strip()
        scope = self.recent_scope.get()
        if scope not in self.history_cache:
            self.history_cache[scope] = build_history(scope, self.recent_automations, self.recent_comparisons, self.history_runs)
        roots = search_history(self.history_cache[scope], query)
        total = len(roots)
        self.recent_page_count = max(1, (total + HISTORY_PAGE_SIZE - 1) // HISTORY_PAGE_SIZE)
        self.recent_page = 0 if reset_page else max(0, min(self.recent_page, self.recent_page_count - 1))
        start = self.recent_page * HISTORY_PAGE_SIZE
        roots = roots[start:start + HISTORY_PAGE_SIZE]
        self.recent_page_label.set(f"Page {self.recent_page + 1} of {self.recent_page_count}")
        self.recent_page_range.set(f"{start + 1}–{start + len(roots)} of {total} top-level items" if total else "No matching items")
        self.recent_previous_button.configure(state="normal" if self.recent_page else "disabled")
        self.recent_next_button.configure(state="normal" if self.recent_page + 1 < self.recent_page_count else "disabled")
        shown_runs, shown_comparisons, shown_automations = set(), set(), set()

        def insert(node, parent=""):
            record = node.record
            if isinstance(record, RecentRun):
                shown_runs.add(record.identity)
                title = friendly_model(record.model)
            else:
                title = record.title
            if isinstance(record, RecentAutomation):
                shown_automations.add(record.report)
            if isinstance(record, RecentComparison):
                shown_comparisons.add(record.report)
            tags = ("comparison", record.status) if isinstance(record, (RecentAutomation, RecentComparison)) else (record.status,)
            self.recent_table.insert(parent, "end", iid=node.key, text=title, values=history_values(record), tags=tags,
                                     open=bool(query and expand_matches) or self.recent_expansion.get(node.key, False))
            self.recent_nodes[node.key] = record
            for child in node.children:
                insert(child, node.key)
            if node.key in selected:
                self.recent_table.selection_add(node.key)

        for node in roots:
            insert(node)
        note = (f"This page: {len(shown_automations)} automated sessions · {len(shown_comparisons)} comparisons · "
                f"{len(shown_runs)} translation runs · local time")
        ignored = getattr(self, "recent_ignored", 0)
        self.recent_note.set(note + (f" · {ignored} unreadable reports omitted" if ignored else ""))
        self._update_recent_actions()

    def change_recent_page(self, delta):
        self.recent_page = max(0, min(self.recent_page + delta, self.recent_page_count - 1))
        self._populate_recent_table()
        self.recent_table.yview_moveto(0)

    def collapse_recent_runs(self):
        self.recent_expansion.clear()
        for identifier in self.recent_nodes:
            self.recent_table.item(identifier, open=False)
            self.recent_expansion[identifier] = False

    def _record_for_path(self, path):
        path = Path(path).resolve()
        for run in self.recent_runs:
            if path == run.report or path == run.report.parent or run.report.parent in path.parents:
                return run
        for comparison in self.recent_comparisons:
            for run in comparison.runs:
                if path == run.report or run.report.parent in path.parents:
                    return run
            if path == comparison.report or comparison.report.parent in path.parents:
                return comparison
        for automation in self.recent_automations:
            if path == automation.report or automation.report.parent in path.parents:
                return automation
        return None

    def selected_runs(self):
        runs = {}

        def collect(identifier):
            record = self.recent_nodes.get(identifier)
            if isinstance(record, RecentTranslation):
                record = record.run
            if isinstance(record, RecentRun) and record.report.is_file():
                runs.setdefault(record.identity, record)
            for child in self.recent_table.get_children(identifier):
                collect(child)

        for identifier in self.recent_table.selection():
            collect(identifier)
        return list(runs.values())

    def _selected_record(self):
        selected = self.recent_table.selection()
        return self.recent_nodes.get(selected[0]) if selected else None

    def _selected_segments(self):
        record = self._selected_record()
        if isinstance(record, (RecentComparison, RecentAutomation)):
            return record.segments
        if isinstance(record, RecentTranslation):
            return record.report
        if isinstance(record, RecentRun) and record.translations:
            return record.translations[0]
        return None

    def _update_recent_actions(self):
        record = self._selected_record()
        states = {"open": record is not None and record.report.is_file(),
                  "segments": self._selected_segments() is not None,
                  "compare": bool(self.selected_runs()),
                  "resume": len(self.recent_table.selection()) == 1 and record is not None and record.report.is_file()
                            and (isinstance(record, RecentAutomation) or isinstance(record, RecentRun) and record.resumable)}
        for key, button in self.recent_actions.items():
            button.configure(state="normal" if states[key] else "disabled")
        self.recent_actions["resume"].configure(text="Resume session" if isinstance(record, RecentAutomation) else "Resume run")

    def _recent_double_click(self, event):
        identifier = self.recent_table.identify_row(event.y)
        record = self.recent_nodes.get(identifier)
        if isinstance(record, RecentTranslation) or isinstance(record, RecentRun) and not self.recent_table.get_children(identifier):
            self.recent_table.selection_set(identifier)
            self.open_selected_run()
            return "break"

    def open_recent_run(self, run):
        self.open_file(run.html or (run.translations[0] if run.translations else run.report))

    def open_selected_run(self):
        record = self._selected_record()
        if isinstance(record, (RecentComparison, RecentAutomation)):
            self.open_file(record.html or record.report)
        elif isinstance(record, RecentTranslation):
            self.open_file(record.report)
        elif isinstance(record, RecentRun) and record.report.is_file():
            self.open_recent_run(record)

    def open_run_segments(self):
        path = self._selected_segments()
        if path:
            self.open_file(path)

    def compare_selected_runs(self):
        runs = self.selected_runs()
        if not runs:
            return
        self.show_page("compare")
        self.controls.add_primary([run.report.parent for run in runs])

    def resume_selected_run(self):
        run = self._selected_record()
        resumable = isinstance(run, RecentAutomation) or isinstance(run, RecentRun) and run.resumable
        if len(self.recent_table.selection()) == 1 and resumable and run.report.is_file():
            self.show_page("run")
            self.preset.set("Resume automated benchmark" if isinstance(run, RecentAutomation) else "Resume benchmark")
            self._preset_changed()
            self.controls.add_primary([run.report])

    def toggle_workflow_settings(self):
        self.advanced_disclosure.toggle()
        self.settings_visible = self.advanced_disclosure.opened

    def _schedule_viewer_layout(self):
        if self.layout_timer:
            self.after_cancel(self.layout_timer)
        self.layout_timer = self.after_idle(self._fit_viewer)

    def _fit_viewer(self):
        self.layout_timer = None

    def toggle_viewer_layout(self):
        self.viewer_expanded = not self.viewer_expanded
        page = self.pages["results"]
        if self.viewer_expanded:
            page.heading.grid_remove()
            if str(self.browser_pane) in self.file_panes.panes():
                self.file_panes.forget(self.browser_pane)
            self.expand_viewer_button.configure(text="Restore layout")
        else:
            page.heading.grid()
            if self.current_page == "files" and str(self.browser_pane) not in self.file_panes.panes():
                self.file_panes.insert(0, self.browser_pane, weight=0)
            self.expand_viewer_button.configure(text="Expand viewer")

    def run_custom_command(self):
        if self.awaiting_exit:
            return
        self._execute_command(self.custom_command.get("1.0", "end-1c").strip())

    def _clear_terminal(self):
        from src.desktop_gui import replace_text
        replace_text(self.terminal, "")
