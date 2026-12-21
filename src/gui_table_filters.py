"""Compact column filters shared by CSV previews and the recent-run table."""

import tkinter as tk
from decimal import Decimal, InvalidOperation
from tkinter import ttk


OPERATORS = ("Contains", "Equals", "Not equal", "At least", "At most")


def filter_matches(actual, raw, operator, expected):
    """Text accepts displayed or original values; numeric bounds use original precision."""
    if operator in {"At least", "At most"}:
        try:
            number, bound = Decimal(raw), Decimal(expected)
            if not number.is_finite() or not bound.is_finite():
                return False
            return number >= bound if operator == "At least" else number <= bound
        except InvalidOperation:
            return False
    candidates = (actual.casefold(), raw.casefold())
    expected = expected.casefold()
    if operator == "Contains":
        return any(expected in value for value in candidates)
    equal = expected in candidates
    return not equal if operator == "Not equal" else equal


class ColumnFilters(ttk.Frame):
    def __init__(self, parent, columns, on_change):
        super().__init__(parent)
        self.columns = list(columns)
        self.positions = {key: index for index, (key, _) in enumerate(self.columns)}
        self.on_change = on_change
        self.conditions = []
        self.suggestions = {}
        self.columnconfigure(0, weight=1)
        self.toggle_button = ttk.Button(self, text="Column filters", command=self.toggle)
        self.toggle_button.grid(row=0, column=0, sticky="w")
        self.body = ttk.Frame(self, padding=(0, 8, 0, 6))
        self.body.columnconfigure(2, weight=1)
        self.column = tk.StringVar(value=self.columns[0][1] if self.columns else "")
        self.operator = tk.StringVar(value=OPERATORS[0])
        self.value = tk.StringVar()
        self.error = tk.StringVar()
        self.column_picker = ttk.Combobox(self.body, textvariable=self.column, state="readonly",
                                         values=[label for _, label in self.columns], width=18)
        self.column_picker.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.column_picker.bind("<<ComboboxSelected>>", lambda event: self._update_suggestions())
        ttk.Combobox(self.body, textvariable=self.operator, state="readonly", values=OPERATORS,
                     width=11).grid(row=0, column=1, padx=(0, 6))
        self.value_picker = ttk.Combobox(self.body, textvariable=self.value, width=18)
        self.value_picker.grid(row=0, column=2, sticky="ew")
        self.value_picker.bind("<Return>", self.add)
        actions = ttk.Frame(self.body)
        actions.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(actions, text="Add filter", command=self.add).pack(side="left", padx=(0, 6))
        ttk.Button(actions, text="Clear filters", command=self.clear).pack(side="left")
        self.active = ttk.Frame(self.body)
        self.active.grid(row=2, column=0, columnspan=3, sticky="ew")
        ttk.Label(self.body, text="All filters and the search must match.", style="Muted.TLabel").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(self.body, textvariable=self.error, style="Muted.TLabel").grid(
            row=4, column=0, columnspan=3, sticky="w")

    def toggle(self):
        if self.body.winfo_manager():
            self.body.grid_remove()
        else:
            self.body.grid(row=1, column=0, sticky="ew")

    def _selected_key(self):
        index = self.column_picker.current()
        return self.columns[index][0] if index >= 0 else None

    def select_column(self, key):
        self.column_picker.current(self.positions[key])
        self.value.set("")
        self._update_suggestions()
        self.body.grid(row=1, column=0, sticky="ew")
        self.value_picker.focus_set()

    def set_suggestions(self, rows):
        # Bound dropdown menus for free-text columns and large CSV previews.
        choices = {key: set() for key, _ in self.columns}
        for row in rows:
            for index, (key, _) in enumerate(self.columns):
                if index < len(row) and len(choices[key]) < 200:
                    value = str(row[index])
                    if value and len(value) <= 100 and "\n" not in value:
                        choices[key].add(value)
        self.suggestions = {key: sorted(values, key=str.casefold) for key, values in choices.items()}
        self._update_suggestions()

    def _update_suggestions(self):
        self.value_picker.configure(values=self.suggestions.get(self._selected_key(), ()))

    def add(self, event=None):
        key = self._selected_key()
        if key is None:
            return "break"
        operator, value = self.operator.get(), self.value.get()
        if operator in {"At least", "At most"}:
            try:
                if not Decimal(value).is_finite():
                    raise InvalidOperation
            except InvalidOperation:
                self.error.set("Enter a finite number for a numeric filter.")
                return "break"
        condition = (key, operator, value)
        self.error.set("")
        if condition not in self.conditions:
            self.conditions.append(condition)
            self._changed()
        return "break"

    def remove(self, condition):
        self.conditions.remove(condition)
        self._changed()

    def clear(self):
        self.conditions.clear()
        self.value.set("")
        self.error.set("")
        self._changed()

    def _changed(self):
        for child in self.active.winfo_children():
            child.destroy()
        labels = dict(self.columns)
        for condition in self.conditions:
            key, operator, value = condition
            row = ttk.Frame(self.active)
            row.pack(fill="x", pady=(6, 0))
            row.columnconfigure(0, weight=1)
            label = f"{labels[key]} · {operator.lower()} · {value or '(empty)'}"
            ttk.Label(row, text=label, wraplength=650).grid(row=0, column=0, sticky="w")
            ttk.Button(row, text="Remove", command=lambda item=condition: self.remove(item)).grid(row=0, column=1)
        count = len(self.conditions)
        self.toggle_button.configure(text=f"Column filters ({count})" if count else "Column filters")
        self.on_change()

    def matches(self, values, raw_values=None):
        raw_values = values if raw_values is None else raw_values
        for key, operator, expected in self.conditions:
            index = self.positions[key]
            actual = str(values[index]) if index < len(values) else ""
            raw = str(raw_values[index]) if index < len(raw_values) else ""
            if not filter_matches(actual, raw, operator, expected):
                return False
        return True
