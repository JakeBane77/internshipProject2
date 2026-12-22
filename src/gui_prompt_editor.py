"""Prompt library editor and workflow selection, backed by validated JSON."""

import tkinter as tk
from copy import deepcopy
from tkinter import messagebox, ttk

import prompts
from src.design_system import COLORS, FONT
from src.prompt_catalog import ALIAS, load_catalog, save_catalog, validate_catalog
from src.gui_search import DebouncedCall


class PromptEditor(tk.Toplevel):
    def __init__(self, controls):
        super().__init__(controls)
        self.controls = controls
        self.path = controls.catalog_path()
        self.document = load_catalog(self.path)
        if self.document != prompts.CATALOG:
            prompts.reload_catalog(self.path)
            controls.winfo_toplevel().prompt_catalog_changed()
        self.selected = set(controls.instruction_selection()) & set(self.document["presets"])
        self.editing = None
        self.loading = False
        self.dirty = False
        self.template_dirty = False
        self.title("Prompt library")
        self.geometry("1100x860")
        self.minsize(850, 620)
        self.transient(controls.winfo_toplevel())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        heading = ttk.Frame(self, padding=(18, 14))
        heading.grid(row=0, column=0, sticky="ew")
        ttk.Label(heading, text="Prompt library", style="Title.TLabel").pack(anchor="w")
        ttk.Label(heading, text="Check prompts to run. Select a row to edit its definition. Saved changes apply to future runs.",
                  style="Muted.TLabel").pack(anchor="w", pady=(6, 0))
        ttk.Label(heading, text=str(self.path), style="Muted.TLabel").pack(anchor="w", pady=(4, 0))
        self.tabs = ttk.Notebook(self)
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=18)
        library = ttk.Frame(self.tabs, padding=12)
        library.columnconfigure(1, weight=1)
        library.rowconfigure(0, weight=1)
        self.tabs.add(library, text="Translation prompts")
        left = ttk.Frame(library)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)
        self.query = tk.StringVar()
        ttk.Label(left, text="Search prompts").grid(row=0, column=0, sticky="w")
        ttk.Entry(left, textvariable=self.query, width=32).grid(row=1, column=0, sticky="ew", pady=(6, 8))
        self.search = DebouncedCall(self, self.populate)
        self.query.trace_add("write", self.search.trigger)
        self.tree = ttk.Treeview(left, columns=("use", "title"), show="headings", selectmode="browse", height=12)
        self.tree.heading("use", text="Run")
        self.tree.column("use", width=64, stretch=False, anchor="center")
        self.tree.heading("title", text="Prompt")
        self.tree.column("title", width=210, minwidth=150)
        self.tree.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=2, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<Button-1>", self._click)
        self.tree.bind("<space>", lambda event: self.toggle_selected(self.tree.focus()))
        self.tree.bind("<<TreeviewSelect>>", self._select)
        actions = ttk.Frame(left)
        actions.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(actions, text="New", command=self.new_prompt).pack(side="left")
        ttk.Button(actions, text="Duplicate", command=self.duplicate_prompt).pack(side="left", padx=6)
        ttk.Button(actions, text="Remove", command=self.remove_prompt).pack(side="left")
        selection = ttk.Frame(left)
        selection.grid(row=4, column=0, sticky="ew", pady=8)
        ttk.Button(selection, text="Select all", command=self.select_all).pack(side="left")
        ttk.Button(selection, text="Clear selection", command=self.clear_selection).pack(side="left", padx=6)
        self.selection_note = tk.StringVar()
        ttk.Label(left, textvariable=self.selection_note, style="Muted.TLabel").grid(row=5, column=0, sticky="w")
        editor = ttk.Frame(library)
        editor.grid(row=0, column=1, sticky="nsew")
        editor.columnconfigure(1, weight=1)
        editor.rowconfigure(5, weight=1)
        self.alias, self.name, self.description = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.source_format = tk.StringVar(value="json")
        self.default = tk.BooleanVar()
        self.single_default = tk.BooleanVar()
        for row, (caption, variable) in enumerate((("ID", self.alias), ("Name", self.name), ("Description", self.description))):
            ttk.Label(editor, text=caption).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
            entry = ttk.Entry(editor, textvariable=variable)
            entry.grid(row=row, column=1, sticky="ew", pady=5)
            if row == 0:
                self.alias_entry = entry
        ttk.Label(editor, text="Source input").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Combobox(editor, textvariable=self.source_format, values=("raw", "json"), state="readonly", width=14).grid(row=3, column=1, sticky="w")
        ttk.Label(editor, text="json wraps the source in {\"source_text\": ...}; raw sends the source text directly.",
                  wraplength=500, style="Muted.TLabel").grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 10))
        text_frame = ttk.Frame(editor)
        text_frame.grid(row=5, column=0, columnspan=2, sticky="nsew")
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.text = tk.Text(text_frame, wrap="word", undo=True, font=(FONT, 10), height=12)
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)
        ttk.Checkbutton(editor, text="Include in default benchmarks", variable=self.default).grid(row=6, column=0, columnspan=2, sticky="w", pady=(10, 4))
        ttk.Checkbutton(editor, text="Default for standalone translation", variable=self.single_default).grid(row=7, column=0, columnspan=2, sticky="w")
        self.error = tk.StringVar()
        ttk.Label(editor, textvariable=self.error, foreground=COLORS["danger"], wraplength=520).grid(row=8, column=0, columnspan=2, sticky="w", pady=6)
        ttk.Button(editor, text="Save prompt", style="Run.TButton", command=self.save_prompt).grid(row=9, column=1, sticky="e")
        for variable in (self.alias, self.name, self.description, self.source_format, self.default, self.single_default):
            variable.trace_add("write", self._mark_dirty)
        self.text.bind("<<Modified>>", self._text_changed)
        self._build_template_tab()
        footer = ttk.Frame(self, padding=18)
        footer.grid(row=2, column=0, sticky="ew")
        ttk.Button(footer, text="Use automatic defaults", command=self.use_defaults).pack(side="left")
        ttk.Button(footer, text="Close", command=self.close).pack(side="right")
        self.use_button = ttk.Button(footer, text="Use selected prompts", style="Run.TButton", command=self.apply_selection)
        self.use_button.pack(side="right", padx=10)
        self.populate()
        first = next((alias for alias in self.document["presets"] if alias in self.selected), next(iter(self.document["presets"])))
        self.tree.selection_set(first)
        self.load_prompt(first)

    def _build_template_tab(self):
        frame = ttk.Frame(self.tabs, padding=16)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        self.tabs.add(frame, text="TildeOpen template")
        ttk.Label(frame, text="TildeOpen uses a completion template. Keep exactly one {source} placeholder; escape literal braces as {{ and }}.",
                  wraplength=850).grid(row=0, column=0, sticky="w", pady=(0, 12))
        self.template_text = tk.Text(frame, wrap="word", undo=True, font=(FONT, 11))
        self.template_text.grid(row=1, column=0, sticky="nsew")
        self.template_text.insert("1.0", self.document["tildeopen_template"])
        self.template_text.edit_modified(False)
        self.template_text.bind("<<Modified>>", self._template_changed)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.template_text.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.template_text.configure(yscrollcommand=scroll.set)
        self.template_error = tk.StringVar()
        ttk.Label(frame, textvariable=self.template_error, foreground=COLORS["danger"]).grid(row=2, column=0, sticky="w", pady=8)
        ttk.Button(frame, text="Save template", style="Run.TButton", command=self.save_template).grid(row=3, column=0, sticky="e")

    def _mark_dirty(self, *args):
        if not self.loading:
            self.dirty = True

    def _text_changed(self, event):
        if self.text.edit_modified():
            self._mark_dirty()
            self.text.edit_modified(False)

    def _template_changed(self, event):
        if self.template_text.edit_modified():
            self.template_dirty = True
            self.template_text.edit_modified(False)

    def populate(self):
        current = self.tree.focus()
        self.tree.delete(*self.tree.get_children())
        query = self.query.get().strip().casefold()
        for alias, item in self.document["presets"].items():
            if query not in " ".join((alias, item["title"], item.get("description", ""))).casefold():
                continue
            self.tree.insert("", "end", iid=alias, values=("✓" if alias in self.selected else "", item["title"]))
        if current and self.tree.exists(current):
            self.tree.focus(current)
        self.selection_note.set(f"{len(self.selected)} prompts selected")

    def _click(self, event):
        alias = self.tree.identify_row(event.y)
        if alias and self.tree.identify_column(event.x) == "#1":
            self.toggle_selected(alias)
            return "break"

    def toggle_selected(self, alias):
        if alias:
            self.selected.symmetric_difference_update({alias})
            self.tree.set(alias, "use", "✓" if alias in self.selected else "")
            self.selection_note.set(f"{len(self.selected)} prompts selected")
        return "break"

    def select_all(self):
        self.selected = set(self.document["presets"])
        self.populate()

    def clear_selection(self):
        self.selected.clear()
        self.populate()

    def _confirm_draft(self):
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel("Unsaved prompt", "Save this prompt before continuing?", parent=self)
        return self.save_prompt() if answer else answer is False

    def _select(self, event):
        selection = self.tree.selection()
        if selection and selection[0] != self.editing:
            target = selection[0]
            if self._confirm_draft():
                self.load_prompt(target)
            elif self.editing and self.tree.exists(self.editing):
                self.tree.selection_set(self.editing)

    def load_prompt(self, alias):
        item = self.document["presets"][alias]
        self.loading = True
        self.editing = alias
        self.alias.set(alias)
        self.alias_entry.configure(state="readonly")
        self.name.set(item["title"])
        self.description.set(item.get("description", ""))
        self.source_format.set(item["source_format"])
        self.default.set(alias in self.document["default_instructions"])
        self.single_default.set(alias == self.document["default_instruction"])
        self.text.delete("1.0", "end")
        self.text.insert("1.0", item["text"])
        self.text.edit_modified(False)
        self.loading = self.dirty = False
        self.error.set("")
        if self.tree.exists(alias):
            self.tree.selection_set(alias)
            self.tree.focus(alias)
            self.tree.see(alias)

    def new_prompt(self):
        if not self._confirm_draft():
            return
        self.loading = True
        self.editing = None
        self.tree.selection_remove(self.tree.selection())
        self.tree.focus("")
        self.alias.set("")
        self.alias_entry.configure(state="normal")
        self.name.set("")
        self.description.set("")
        self.source_format.set("json")
        self.default.set(False)
        self.single_default.set(False)
        self.text.delete("1.0", "end")
        self.text.edit_modified(False)
        self.loading = self.dirty = False
        self.error.set("Enter a unique ID, name, and instruction text, then Save prompt.")

    def duplicate_prompt(self):
        if not self._confirm_draft() or not self.editing:
            return
        item = deepcopy(self.document["presets"][self.editing])
        base, index = self.editing[:54] + "_copy", 1
        alias = base
        while alias in self.document["presets"]:
            index += 1
            alias = f"{base}_{index}"
        self.dirty = False
        self.new_prompt()
        self.alias.set(alias)
        self.name.set(item["title"] + " copy")
        self.description.set(item.get("description", ""))
        self.source_format.set(item["source_format"])
        self.text.insert("1.0", item["text"])
        self.dirty = True

    def _commit(self, document):
        # Refuse to overwrite edits made by another editor or a text editor.
        if load_catalog(self.path) != self.document:
            raise ValueError("The library changed outside this editor. Close and reopen it before saving.")
        self.document = save_catalog(self.path, document)
        prompts.reload_catalog(self.path)
        app = self.controls.winfo_toplevel()
        app.prompt_catalog_changed()

    def save_prompt(self):
        try:
            alias = self.alias.get().strip()
            if not ALIAS.fullmatch(alias):
                raise ValueError("Use a lowercase ID containing letters, digits, and underscores.")
            if alias != self.editing and alias in self.document["presets"]:
                raise ValueError("This prompt ID already exists.")
            document = deepcopy(self.document)
            old = document["presets"].get(self.editing, {})
            item = {"title": self.name.get().strip(), "description": self.description.get().strip(),
                    "text": self.text.get("1.0", "end-1c"), "source_format": self.source_format.get()}
            if old.get("constant"):
                item["constant"] = old["constant"]
            if self.editing:
                document["presets"] = {alias if key == self.editing else key: item if key == self.editing else value
                                       for key, value in document["presets"].items()}
            else:
                document["presets"][alias] = item
            document["default_instructions"] = [alias if value == self.editing else value for value in document["default_instructions"]]
            if self.default.get() and alias not in document["default_instructions"]:
                document["default_instructions"].append(alias)
            elif not self.default.get():
                document["default_instructions"] = [value for value in document["default_instructions"] if value != alias]
            if self.single_default.get() or document["default_instruction"] == self.editing:
                document["default_instruction"] = alias
            self._commit(validate_catalog(document))
            if self.editing in self.selected:
                self.selected.remove(self.editing)
                self.selected.add(alias)
            self.dirty = False
            self.populate()
            self.tree.selection_set(alias)
            self.load_prompt(alias)
            self.error.set("Prompt saved.")
            return True
        except (OSError, ValueError) as error:
            self.error.set(str(error))
            return False

    def remove_prompt(self):
        alias = self.editing
        if not alias:
            return
        if len(self.document["presets"]) == 1:
            self.error.set("Keep at least one prompt in the library.")
            return
        if not messagebox.askyesno("Remove prompt", f"Remove {self.document['presets'][alias]['title']} from the library? Saved run snapshots are retained.", parent=self):
            return
        try:
            document = deepcopy(self.document)
            document["presets"].pop(alias)
            document["default_instructions"] = [value for value in document["default_instructions"] if value != alias] or [next(iter(document["presets"]))]
            if document["default_instruction"] == alias:
                document["default_instruction"] = document["default_instructions"][0]
            self._commit(document)
            self.selected.discard(alias)
            self.dirty = False
            self.populate()
            target = next(iter(self.document["presets"]))
            self.load_prompt(target)
        except (OSError, ValueError) as error:
            self.error.set(str(error))

    def save_template(self):
        try:
            document = deepcopy(self.document)
            document["tildeopen_template"] = self.template_text.get("1.0", "end-1c")
            self._commit(document)
            self.template_dirty = False
            self.template_error.set("Template saved.")
            return True
        except (OSError, ValueError) as error:
            self.template_error.set(str(error))
            return False

    def _finish_drafts(self):
        if not self._confirm_draft():
            return False
        if self.template_dirty:
            answer = messagebox.askyesnocancel("Unsaved template", "Save the TildeOpen template before continuing?", parent=self)
            return self.save_template() if answer else answer is False
        return True

    def apply_selection(self):
        if not self.selected:
            self.error.set("Select at least one prompt or use automatic defaults.")
            self.tabs.select(0)
            return
        if self._finish_drafts():
            self.controls.set_instruction_selection([alias for alias in self.document["presets"] if alias in self.selected])
            self.destroy()

    def use_defaults(self):
        if self._finish_drafts():
            self.controls.value_fields["--instructions"].reset()
            self.destroy()

    def close(self):
        if self._finish_drafts():
            self.destroy()

    def destroy(self):
        if hasattr(self, "search"):
            self.search.cancel()
        super().destroy()
