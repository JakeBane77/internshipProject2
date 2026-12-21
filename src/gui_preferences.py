"""Small, validated per-user desktop preferences; result files remain separate."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def preferences_path():
    if os.environ.get("TRANSLATION_BENCHMARK_GUI_STATE"):
        return Path(os.environ["TRANSLATION_BENCHMARK_GUI_STATE"])
    base = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "TranslationBenchmark" / "gui.json"


def csv_column_key(headers):
    schema = json.dumps(list(headers), ensure_ascii=False).encode("utf-8")
    return "csv:" + hashlib.sha256(schema).hexdigest()


class GuiPreferences:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else preferences_path()
        self.data = self._read()

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def window(self):
        value = self.data.get("window", {})
        if not isinstance(value, dict):
            return {}
        return {key: item for key, item in value.items()
                if key in {"width", "height"} and type(item) is int and 200 <= item <= 20000
                or key == "maximized" and type(item) is bool}

    def column_widths(self, key):
        tables = self.data.get("columns", {})
        widths = tables.get(key, {}) if isinstance(tables, dict) else {}
        if not isinstance(widths, dict):
            return {}
        return {column: width for column, width in widths.items()
                if isinstance(column, str) and type(width) is int and 20 <= width <= 10000}

    def set_columns(self, key, widths):
        if not isinstance(self.data.get("columns"), dict):
            self.data["columns"] = {}
        tables = self.data["columns"]
        tables.pop(key, None)
        tables[key] = widths
        while len(tables) > 100:
            tables.pop(next(iter(tables)))

    def save(self):
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix="gui-", suffix=".tmp", delete=False) as stream:
                temporary = stream.name
                json.dump(self.data, stream, ensure_ascii=False, indent=2)
            os.replace(temporary, self.path)
            return True
        except OSError:
            return False
        finally:
            if temporary and Path(temporary).exists():
                try:
                    Path(temporary).unlink()
                except OSError:
                    pass

