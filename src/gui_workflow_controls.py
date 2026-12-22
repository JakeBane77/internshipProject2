"""Workflow-specific Tk controls; paths are kept as separate list entries."""

import shlex
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from src.gui_workflows import PRESETS, WORKFLOW_FORMS, LOAD_VALUES, LOAD_FLAGS, path_values
from src.gui_defaults import DefaultHint, default_text, workflow_defaults
from src.design_system import COLORS, FONT
from src.gui_model_picker import ModelChooser, picker_mode


def json_editor(parent, title, value, apply, button="Apply JSON"):
    window = tk.Toplevel(parent)
    window.title(title)
    window.geometry("800x560")
    window.transient(parent.winfo_toplevel())
    frame = ttk.Frame(window, padding=10)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    text = tk.Text(frame, wrap="none", font=("Consolas", 10), undo=True)
    scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    text.grid(row=0, column=0, sticky="nsew")
    scroll.grid(row=0, column=1, sticky="ns")
    text.insert("1.0", json.dumps(value, ensure_ascii=False, indent=2))

    def submit():
        try:
            data = json.loads(text.get("1.0", "end"))
            if not isinstance(data, dict):
                raise ValueError("Enter a JSON object.")
            if apply(data) is not False:
                window.destroy()
        except (ValueError, OSError) as error:
            messagebox.showerror("Cannot apply JSON", str(error), parent=window)

    ttk.Button(frame, text=button, command=submit).grid(row=1, column=0, sticky="e", pady=(10, 0))
    return window


class DefaultField(ttk.Frame):
    """Display an inherited value in grey while keeping it out of CLI overrides."""

    def __init__(self, parent, default, changed, *, kind="text", choices=()):
        super().__init__(parent)
        self.default, self.kind, self.choices = default, kind, choices
        self.changed, self.updating = changed, False
        self.overridden = False
        self.empty_override = False
        self.variable = tk.StringVar(value=default_text(default, kind))
        self.columnconfigure(0, weight=1)
        if choices:
            self.widget = ttk.Combobox(self, textvariable=self.variable, state="readonly", width=12)
        else:
            self.widget = ttk.Entry(self, textvariable=self.variable, width=14)
        self.widget.grid(row=0, column=0, sticky="ew")
        self.widget.bind("<FocusIn>", self._focus)
        self.widget.bind("<FocusOut>", lambda event: self.reset() if not self.variable.get().strip() else None)
        self.variable.trace_add("write", self._changed)
        self._style()

    @property
    def inherited(self):
        return not self.overridden

    def get(self):
        return "" if self.inherited else self.variable.get()

    def _focus(self, event):
        if self.inherited:
            self.widget.selection_range(0, "end")

    def _style(self):
        suffix = "TCombobox" if self.choices else "TEntry"
        self.widget.configure(style=("Inherited." if self.inherited else "Override.") + suffix)
        if self.choices:
            display = default_text(self.default, self.kind)
            self.widget.configure(values=(display, *[value for value in self.choices if value != display]))

    def _changed(self, *args):
        if not self.updating:
            if self.variable.get().strip():
                self.empty_override = False
            self.overridden = self.empty_override or (bool(self.variable.get().strip()) and self.variable.get() != default_text(self.default, self.kind))
        self._style()
        if not self.updating:
            self.changed()

    def set_default(self, value):
        inherited = self.inherited
        self.default = value
        self.updating = True
        try:
            if inherited:
                self.variable.set(default_text(value, self.kind))
            self._style()
        finally:
            self.updating = False

    def reset(self):
        self.empty_override = False
        self.variable.set(default_text(self.default, self.kind))


class PathPicker(ttk.Frame):
    def __init__(self, parent, control, initial_directory, changed, default=None):
        super().__init__(parent)
        self.control = control
        self.initial_directory = initial_directory
        self.changed = changed
        self.default = default if default is not None else DefaultHint("Not selected")
        self.overridden = False
        self.columnconfigure(0, weight=1)
        buttons = ttk.Frame(self)
        if control.multiple:
            self.listbox = tk.Listbox(self, height=3, selectmode="extended", exportselection=False,
                                      font=("Segoe UI", 9), relief="solid", borderwidth=1)
            self.listbox.grid(row=0, column=0, sticky="nsew")
            vertical = ttk.Scrollbar(self, orient="vertical", command=self.listbox.yview)
            vertical.grid(row=0, column=1, sticky="ns")
            horizontal = ttk.Scrollbar(self, orient="horizontal", command=self.listbox.xview)
            horizontal.grid(row=1, column=0, sticky="ew")
            self.listbox.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
            self.listbox.bind("<Delete>", lambda event: self.remove_selected())
            buttons.grid(row=0, column=2, rowspan=2, sticky="n", padx=(8, 0))
        else:
            self.field = DefaultField(self, self.default, changed)
            self.field.grid(row=0, column=0, sticky="ew")
            self.variable = self.field.variable
            buttons.grid(row=0, column=2, sticky="w", padx=(8, 0))
        if control.file_button:
            ttk.Button(buttons, text=control.file_button, command=self.choose_files).grid(row=0, column=0, sticky="ew")
        if control.folder_button:
            ttk.Button(buttons, text=control.folder_button, command=self.choose_folder).grid(
                row=1 if control.multiple and control.file_button else 0,
                column=0 if control.multiple or not control.file_button else 1, sticky="ew", padx=(3, 0))
        if control.multiple:
            actions = ttk.Frame(self)
            actions.grid(row=2, column=0, columnspan=3, sticky="w")
            self.count = tk.StringVar(value="No inputs selected")
            ttk.Label(actions, textvariable=self.count, foreground="#536879").pack(side="left", padx=(0, 10))
            ttk.Button(actions, text="Remove selected", command=self.remove_selected).pack(side="left")
            ttk.Button(actions, text="Clear inputs", command=self.clear).pack(side="left", padx=4)
        else:
            ttk.Button(buttons, text="Clear", width=5, command=self.clear).grid(row=0, column=2, padx=(4, 0))
        if control.option == "--config":
            ttk.Button(buttons, text="Edit experiment JSON…", command=self.edit_config).grid(row=1, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        self.set_default(self.default)

    def get(self):
        if self.control.multiple:
            return list(self.listbox.get(0, "end")) if self.overridden else []
        return self.field.get().strip()

    def set_default(self, value):
        self.default = value
        if self.control.multiple:
            if not self.overridden:
                values = value if isinstance(value, (list, tuple)) else [default_text(value)]
                self.listbox.delete(0, "end")
                if values:
                    self.listbox.insert("end", *values)
                self.listbox.configure(foreground="#7b858b")
                self.count.set("Inherited inputs (grey)")
        else:
            self.field.set_default(value)

    def add(self, paths):
        paths = path_values(paths)
        if not paths:
            return
        if self.control.multiple:
            inherited = self.default if isinstance(self.default, (list, tuple)) else []
            values = path_values([*(self.get() if self.overridden else inherited), *paths])
            self.listbox.delete(0, "end")
            self.listbox.insert("end", *values)
            self.overridden = True
            self._changed()
        elif len(paths) == 1:
            self.variable.set(paths[0])
        else:
            raise ValueError(f"{self.control.label} accepts only one path.")

    def _changed(self):
        count = self.listbox.size()
        self.listbox.configure(foreground="#203746")
        self.count.set(f"{count} input{'s' if count != 1 else ''} selected")
        self.changed()

    def remove_selected(self):
        if not self.overridden and not isinstance(self.default, (list, tuple)):
            return
        self.overridden = True
        for index in reversed(self.listbox.curselection()):
            self.listbox.delete(index)
        if not self.listbox.size():
            self.clear()
            return
        self._changed()

    def clear(self):
        if self.control.multiple:
            self.overridden = False
            self.set_default(self.default)
            self.changed()
        else:
            self.field.reset()

    def choose_files(self):
        options = dict(parent=self, initialdir=self.initial_directory(), title=self.control.file_button,
                       filetypes=[(self.control.label, self.control.pattern), ("All files", "*.*")])
        if self.control.option == "--output":
            path = filedialog.asksaveasfilename(**options, defaultextension=".json")
            selected = [path] if path else []
        elif self.control.multiple:
            selected = filedialog.askopenfilenames(**options)
        else:
            path = filedialog.askopenfilename(**options)
            selected = [path] if path else []
        self.add(selected)

    def choose_folder(self):
        path = filedialog.askdirectory(parent=self, initialdir=self.initial_directory(), title=self.control.folder_button)
        if path:
            self.add([path])

    def edit_config(self):
        try:
            value = self.get() or self.default
            if isinstance(value, DefaultHint):
                raise ValueError("Choose an experiment JSON file first.")
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = Path(self.initial_directory()) / path
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("The experiment must be a JSON object.")

            def save(document):
                destination = filedialog.asksaveasfilename(parent=self, initialdir=str(path.parent), initialfile=path.name,
                    title="Save experiment JSON", defaultextension=".json", filetypes=[("Experiment JSON", "*.json")])
                if not destination:
                    return False
                from src.translation_resume import atomic_text
                with atomic_text(Path(destination)) as stream:
                    json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                self.add([destination])
                self.changed()

            json_editor(self, "Edit experiment: load, generation, retry, and benchmark settings", data, save, "Save experiment as…")
        except (ValueError, OSError) as error:
            messagebox.showerror("Cannot edit experiment", str(error), parent=self)


class WorkflowControls(ttk.Notebook):
    def __init__(self, parent, name, initial_directory, changed):
        super().__init__(parent, height=120)
        self.name = name
        self.form = WORKFLOW_FORMS[name]
        self.pickers = {}
        self.variables = {}
        self.value_fields = {}
        self.flag_variables = {}
        self.flag_overrides = {}
        self.flag_widgets = {}
        self.page_heights = {}
        self.changed = changed
        self.initial_directory = initial_directory
        self.syncing = True
        self.default_error = ""
        try:
            self.defaults = workflow_defaults(name, {"--prompts-file": str(self.winfo_toplevel().prompt_library_path)}, cwd=initial_directory())
        except (ValueError, OSError, TypeError, KeyError) as error:
            self.defaults = {}
            self.default_error = f"Cannot read inherited settings: {error}"
        style = ttk.Style(self)
        for prefix, color in (("Inherited", COLORS["muted"]), ("Override", COLORS["ink"])):
            for suffix in ("TEntry", "TCombobox", "TCheckbutton"):
                style.configure(f"{prefix}.{suffix}", foreground=color)
                if suffix == "TCombobox":
                    style.map(f"{prefix}.{suffix}", foreground=[("readonly", color)])
        primary = PRESETS[name][1]
        inputs = [control for control in self.form.paths if control.option == primary or control.multiple]
        output_paths = [control for control in self.form.paths if control not in inputs]
        if inputs:
            height = min(185, sum(135 if control.multiple else 45 for control in inputs))
            paths = self._page("Inputs", height)
            paths.columnconfigure(1, weight=1)
            for row, control in enumerate(inputs):
                ttk.Label(paths, text=control.label).grid(row=row, column=0, sticky="nw", padx=(0, 10), pady=5)
                picker = PathPicker(paths, control, initial_directory, self._changed, self.defaults.get(control.option))
                picker.grid(row=row, column=1, sticky="ew", pady=5)
                self.pickers[control.option] = picker
        if output_paths or self.form.values or self.form.flags:
            height = min(185, 35 + 45 * len(output_paths) + 40 * ((len(self.form.values) + 1) // 2)
                         + 35 * ((len(self.form.flags) + 1) // 2))
            options = self._page("Options and output", height)
            options.columnconfigure(1, weight=1)
            options.columnconfigure(3, weight=1)
            ttk.Label(options, text="Grey = inherited default. Edit to override. Scroll for more options.", foreground="#536879").grid(
                row=0, column=0, columnspan=3, sticky="w", pady=(0, 5))
            ttk.Button(options, text="Reset overrides", command=self.reset_overrides).grid(row=0, column=3, sticky="e")
            for row, control in enumerate(output_paths, start=1):
                ttk.Label(options, text=control.label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
                picker = PathPicker(options, control, initial_directory, self._changed, self.defaults.get(control.option))
                picker.grid(row=row, column=1, columnspan=3, sticky="ew", pady=4)
                self.pickers[control.option] = picker
            start_row = 1 + len(output_paths)
            for index, control in enumerate(self.form.values):
                row, column = start_row + index // 2, (index % 2) * 2
                ttk.Label(options, text=control.label).grid(row=row, column=column, sticky="w", padx=(0, 8), pady=4)
                field = ttk.Frame(options)
                field.columnconfigure(0, weight=1)
                field.grid(row=row, column=column + 1, sticky="ew", padx=(0, 15), pady=4)
                widget = DefaultField(field, self.defaults.get(control.option, DefaultHint("Not set")), self._changed,
                                      kind=control.kind, choices=control.choices)
                self.variables[control.option] = widget.variable
                self.value_fields[control.option] = widget
                widget.grid(row=0, column=0, sticky="ew")
                mode = picker_mode(name, control.option)
                if mode:
                    widget.model_chooser = ModelChooser(widget.widget, widget, self.model_server_settings, mode)
                if control.option == "--instructions":
                    ttk.Button(field, text="Select prompts…", command=self.choose_prompts).grid(row=0, column=1, padx=(5, 0))
                elif control.kind == "json":
                    ttk.Button(field, text="Edit JSON…", command=lambda option=control.option: self.edit_json(option)).grid(row=0, column=1, padx=(5, 0))
            flags = ttk.Frame(options)
            flags.grid(row=start_row + (len(self.form.values) + 1) // 2, column=0, columnspan=4, sticky="ew", pady=6)
            for index, control in enumerate(self.form.flags):
                variable = tk.BooleanVar(value=bool(self.defaults.get(control.option, False)))
                self.flag_variables[control.option] = variable
                self.flag_overrides[control.option] = False
                widget = ttk.Checkbutton(flags, text=control.label, variable=variable)
                widget.grid(row=index // 2, column=index % 2, sticky="w", padx=(0, 20), pady=3)
                self.flag_widgets[control.option] = widget
                variable.trace_add("write", lambda *args, option=control.option: self._flag_changed(option))
                self._style_flag(control)
        self.bind("<<NotebookTabChanged>>", lambda event: self.configure(height=self.page_heights[self.select()]))
        if self.tabs():
            self.configure(height=self.page_heights[self.select()])
        self.syncing = False
        self._refresh_capabilities()
        for page in self.winfo_children():
            canvases = [widget for widget in page.winfo_children() if isinstance(widget, tk.Canvas)]
            if canvases:
                self._bind_wheel(page, canvases[0])

    def _bind_wheel(self, widget, canvas):
        if not isinstance(widget, (tk.Listbox, ttk.Scrollbar)):
            def scroll(event):
                direction = -1 if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0 else 1
                canvas.yview_scroll(direction, "units")
                return "break"
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, scroll)
        for child in widget.winfo_children():
            self._bind_wheel(child, canvas)

    def _style_flag(self, control):
        default = bool(self.defaults.get(control.option, False))
        widget = self.flag_widgets[control.option]
        widget.configure(style=("Override." if self.flag_overrides[control.option] else "Inherited.") + "TCheckbutton")
        native_only = {item.option for item in LOAD_FLAGS} | {"--keep-other-models"}
        provider_field = self.value_fields.get("--provider")
        provider = (provider_field.get() if provider_field else "") or self.defaults.get("--provider", "openai")
        disabled = (default and not control.opposite) or (provider == "openai" and control.option in native_only)
        widget.state(["disabled"] if disabled else ["!disabled"])

    def _refresh_capabilities(self):
        field = self.value_fields.get("--provider")
        provider = (field.get() if field else "") or self.defaults.get("--provider", "openai")
        for control in LOAD_VALUES:
            value = self.value_fields.get(control.option)
            if value is not None:
                value.widget.state(["disabled"] if provider == "openai" else ["!disabled"])

    def _flag_changed(self, option):
        if self.syncing:
            return
        self.flag_overrides[option] = self.flag_variables[option].get() != bool(self.defaults.get(option, False))
        control = next(control for control in self.form.flags if control.option == option)
        self._style_flag(control)
        self._changed()

    def _changed(self):
        if not self.syncing:
            self.refresh_defaults()
            self.changed()

    def refresh_defaults(self):
        try:
            options = self.get()
            options["--prompts-file"] = options.get("--prompts-file") or str(self.winfo_toplevel().prompt_library_path)
            updated = workflow_defaults(self.name, options, self.initial_directory())
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.default_error = f"Cannot read inherited settings: {error}"
            return
        self.default_error = ""
        self.syncing = True
        try:
            for option, picker in self.pickers.items():
                picker.set_default(updated.get(option, DefaultHint("Not set")))
            for option, field in self.value_fields.items():
                field.set_default(updated.get(option, DefaultHint("Not set")))
            for control in self.form.flags:
                variable = self.flag_variables[control.option]
                if not self.flag_overrides[control.option]:
                    variable.set(bool(updated.get(control.option, False)))
            self.defaults = updated
            for control in self.form.flags:
                self._style_flag(control)
            self._refresh_capabilities()
        finally:
            self.syncing = False

    def reset_overrides(self):
        self.syncing = True
        try:
            primary = PRESETS[self.name][1]
            for option, picker in self.pickers.items():
                if option != primary:
                    picker.clear()
            for field in self.value_fields.values():
                field.reset()
            for option, variable in self.flag_variables.items():
                self.flag_overrides[option] = False
                variable.set(bool(self.defaults.get(option, False)))
        finally:
            self.syncing = False
        self._changed()

    def _page(self, title, height):
        page = ttk.Frame(self)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        canvas = tk.Canvas(page, height=170, highlightthickness=0, background=COLORS["background"])
        vertical = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vertical.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        content = ttk.Frame(canvas, padding=(8, 3))
        window = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        for widget in (canvas, content):
            widget.bind("<MouseWheel>", lambda event: canvas.yview_scroll(-1 if event.delta > 0 else 1, "units"))
            widget.bind("<Button-4>", lambda event: canvas.yview_scroll(-1, "units"))
            widget.bind("<Button-5>", lambda event: canvas.yview_scroll(1, "units"))
        self.add(page, text=title)
        self.page_heights[str(page)] = height
        return content

    def get(self):
        values = {**{option: picker.get() for option, picker in self.pickers.items()},
                  **{option: field.get() for option, field in self.value_fields.items()},
                  **{option: variable.get() if self.flag_overrides[option] else None
                     for option, variable in self.flag_variables.items()}}
        provider = values.get("--provider") or self.defaults.get("--provider", "openai")
        if provider == "openai":
            native_only = {control.option for control in (*LOAD_VALUES, *LOAD_FLAGS)} | {"--keep-other-models"}
            for option in native_only:
                values.pop(option, None)
        return values

    def model_server_settings(self):
        values = self.get()
        base_url = values.get("--base-url") or self.defaults.get("--base-url", "http://127.0.0.1:1234")
        timeout = values.get("--timeout") or self.defaults.get("--timeout", 300)
        provider = values.get("--provider") or self.defaults.get("--provider", "openai")
        key_env = values.get("--api-key-env") or self.defaults.get("--api-key-env", "OPENAI_API_KEY")
        return str(base_url).strip().rstrip("/"), timeout, provider, key_env

    def edit_json(self, option):
        field = self.value_fields[option]
        try:
            value = json.loads(field.get()) if field.get() else field.default
            if not isinstance(value, dict):
                value = {}
        except ValueError:
            value = {}

        def apply(data):
            if option == "--generation-settings":
                from src.model_settings import generation_settings
                generation_settings(data)
            elif option == "--retry-policy":
                from src.api_retries import retry_policy
                retry_policy(data)
            field.variable.set(json.dumps(data, ensure_ascii=False))

        json_editor(self, option.lstrip("-").replace("-", " ").title(), value, apply)

    def add_primary(self, paths):
        option = PRESETS[self.name][1]
        if option not in self.pickers:
            raise ValueError("This workflow has no input path. Choose a workflow that accepts this file or folder.")
        self.pickers[option].add(paths)

    def instruction_selection(self):
        from src.prompt_catalog import load_catalog
        field = self.value_fields["--instructions"]
        if field.empty_override:
            return []
        try:
            document = load_catalog(self.catalog_path())
        except (OSError, ValueError):
            return []
        value = field.get() or self.defaults.get("--instructions")
        if isinstance(value, DefaultHint):
            value = document["default_instructions"] if "Automatic by model" in value.text else []
        try:
            selected = shlex.split(value) if isinstance(value, str) else list(value or [])
        except ValueError:
            return []
        constants = {item.get("constant"): alias for alias, item in document["presets"].items() if item.get("constant")}
        return [constants.get(alias, alias) for alias in selected]

    def set_instruction_selection(self, selected):
        field = self.value_fields["--instructions"]
        field.empty_override = not selected
        field.variable.set(shlex.join(selected))

    def catalog_path(self):
        picker = self.pickers.get("--prompts-file")
        value = (picker.get() or picker.default) if picker else self.winfo_toplevel().prompt_library_path
        if isinstance(value, DefaultHint):
            value = self.winfo_toplevel().prompt_library_path
        path = Path(value).expanduser()
        return (path if path.is_absolute() else Path(self.initial_directory()) / path).resolve()

    def choose_prompts(self):
        from src.gui_prompt_editor import PromptEditor
        from src.prompt_catalog import load_catalog
        import prompts
        try:
            load_catalog(self.catalog_path())
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot open prompt library", str(error), parent=self)
            return None
        editor = getattr(self, "prompt_editor", None)
        if editor is not None and editor.winfo_exists():
            editor.lift()
            editor.focus_set()
            return editor
        self.prompt_editor = PromptEditor(self)
        return self.prompt_editor
