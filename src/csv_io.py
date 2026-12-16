"""Shared structural validation for dataset and result CSV files."""

import csv
from pathlib import Path


def read_csv(path, required_fields=(), *, allow_empty=False, reserved_fields=()):
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            if not fields or any(not field.strip() for field in fields):
                raise ValueError(f"{path}: missing or empty column headers.")
            if len(fields) != len(set(fields)):
                raise ValueError(f"{path}: duplicate column headers.")
            missing = set(required_fields) - set(fields)
            if missing:
                raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
            if set(fields) & set(reserved_fields):
                raise ValueError(f"{path}: output-only columns already present.")
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}: malformed CSV record ending on line {reader.line_num}.")
                rows.append(row)
    except csv.Error as error:
        raise ValueError(f"{path}: malformed CSV: {error}") from error
    if not rows and not allow_empty:
        raise ValueError(f"{path}: no data rows.")
    return fields, rows
