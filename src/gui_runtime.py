"""File previews and process execution for the desktop app (no GUI imports)."""

import codecs
import csv
import io
import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

from src.gui_workflows import PRESETS, workflow_arguments


ROOT = Path(__file__).resolve().parents[1]
PREVIEW_BYTES = 2 * 1024 * 1024
PREVIEW_ROWS = 1000
HIDDEN_FOLDERS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".cache"}


def python_executable():
    path = Path(sys.executable)
    if path.name.lower() == "pythonw.exe":
        path = path.with_name("python.exe")
    return str(path)


def quote_command(arguments, *, windows=None):
    """Quote argument data for the shell selected by CommandSession."""
    windows = os.name == "nt" if windows is None else windows
    if windows:
        # Windows PowerShell strips embedded quotes when forwarding native
        # arguments. Use explicit Legacy mode also on pwsh, and escape for the
        # Windows argument parser before protecting each literal from the shell.
        arguments = [str(arg) for arg in arguments]
        embedded_quotes = any('"' in arg for arg in arguments)
        if embedded_quotes:
            arguments = [re.sub(r'(\\*)"', lambda match: "\\" * (2 * len(match[1]) + 1) + '"', arg) for arg in arguments]
        command = "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in arguments)
        return ("$PSNativeCommandArgumentPassing = 'Legacy'; " if embedded_quotes else "") + command
    return shlex.join([str(arg) for arg in arguments])


def preset_command(name, target="", *, options=None, windows=None):
    script, *parameters = workflow_arguments(name, target, options)
    arguments = [python_executable(), "-u", str(ROOT / script), *parameters]
    return quote_command(arguments, windows=windows)


class ReadableHTML(HTMLParser):
    """Produce a passive text preview; full HTML is opened by the browser."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self.hidden.append(tag)
        elif not self.hidden:
            if tag in {"p", "div", "br", "tr", "li", "section", "h1", "h2", "h3", "h4", "pre"}:
                self.parts.append("\n")
            elif tag in {"td", "th"}:
                self.parts.append("\t")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
        elif tag in {"p", "div", "tr", "li", "section", "h1", "h2", "h3", "h4", "pre"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    def text(self):
        return "\n".join(line.strip() for line in "".join(self.parts).splitlines() if line.strip())


@dataclass
class FilePreview:
    path: Path
    source: str
    kind: str = "text"
    text: str = ""
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    note: str = ""


def read_preview(path, *, max_bytes=PREVIEW_BYTES, max_rows=PREVIEW_ROWS):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    truncated = len(data) > max_bytes
    data = data[:max_bytes]
    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    source = data.decode(encoding, errors="replace")
    if "\x00" in source:
        raise ValueError("This appears to be a binary file. Select a text, CSV, JSON, or HTML file.")
    preview = FilePreview(path=path, source=source, text=source)
    notes = []
    if truncated:
        scope = "Text/source preview" if path.suffix.lower() in {".html", ".htm"} else "Preview"
        notes.append(f"{scope} limited to the first {max_bytes // 1024:,} KiB; the file is unchanged.")
    if "\ufffd" in source:
        notes.append("Some characters could not be decoded as UTF-8/UTF-16.")
    suffix = path.suffix.lower()
    if suffix == ".json" and not truncated:
        try:
            preview.text = json.dumps(json.loads(source), ensure_ascii=False, indent=2)
            preview.kind = "json"
        except ValueError as error:
            notes.append(f"Invalid JSON; displaying source: {error}")
    elif suffix == ".csv":
        try:
            try:
                dialect = csv.Sniffer().sniff(source[:8192], delimiters=",;\t|")
            except csv.Error:
                # Sniffer can reject valid multiline records. The header still
                # identifies the separator without counting newlines in cells.
                try:
                    dialect = csv.Sniffer().sniff(source.splitlines()[0], delimiters=",;\t|")
                except (csv.Error, IndexError):
                    dialect = csv.excel
            reader = csv.reader(io.StringIO(source, newline=""), dialect, strict=True)
            preview.columns = next(reader, [])
            for index, row in enumerate(reader):
                if index >= max_rows:
                    notes.append(f"Table limited to the first {max_rows:,} data rows.")
                    break
                preview.rows.append(row)
            width = max([len(preview.columns)] + [len(row) for row in preview.rows])
            preview.columns += [f"Column {index + 1}" for index in range(len(preview.columns), width)]
            if width > 200:
                preview.columns = preview.columns[:200]
                preview.rows = [row[:200] for row in preview.rows]
                notes.append("Table limited to the first 200 columns; all columns remain in Source.")
            preview.kind = "csv"
        except csv.Error as error:
            notes.append(f"Incomplete or invalid CSV; displaying source: {error}")
    elif suffix in {".html", ".htm"}:
        parser = ReadableHTML()
        parser.feed(source)
        preview.kind, preview.text = "html", parser.text()
    preview.note = " ".join(notes)
    return preview


class CommandSession:
    """Run one shell command at a time; workers communicate through an event queue.

    This is a pipe-based process console, not a pseudo-terminal. Each command
    starts a fresh shell in the selected directory. No Tk calls happen here.
    """

    def __init__(self):
        self.events = queue.Queue(maxsize=256)
        self.process = None
        self.reader = None

    @property
    def running(self):
        return self.reader is not None and self.reader.is_alive()

    def start(self, command, cwd):
        if self.running:
            raise RuntimeError("A command is already running. Stop it before starting another.")
        if not command.strip():
            raise ValueError("Enter a command to run.")
        cwd = Path(cwd).resolve(strict=True)
        if not cwd.is_dir():
            raise ValueError("The working directory must be a folder.")
        environment = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        environment["PATH"] = str(Path(python_executable()).parent) + os.pathsep + environment.get("PATH", "")
        options = {}
        if os.name == "nt":
            shell = shutil.which("pwsh") or shutil.which("powershell")
            if not shell:
                raise OSError("PowerShell was not found on PATH.")
            # Propagate native executable failures as well as PowerShell errors.
            script = ("[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
                      "$OutputEncoding = [Console]::OutputEncoding\n$global:LASTEXITCODE = 0\n" + command
                      + "\nif (-not $?) { if ($LASTEXITCODE) { exit $LASTEXITCODE }; exit 1 }\nexit $LASTEXITCODE")
            arguments = [shell, "-NoLogo", "-NoProfile", "-Command", script]
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
            options["startupinfo"] = startup
        else:
            arguments = ["/bin/sh", "-c", command]
            options["start_new_session"] = True
        self.process = subprocess.Popen(arguments, cwd=cwd, env=environment,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, **options)
        self.reader = threading.Thread(target=self._read, args=(self.process,), daemon=True)
        self.reader.start()

    def _read(self, process):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while chunk := process.stdout.read1(4096):
                self.events.put(("output", decoder.decode(chunk)))
            tail = decoder.decode(b"", final=True)
            if tail:
                self.events.put(("output", tail))
        except OSError as error:
            self.events.put(("output", f"\nOutput error: {error}\n"))
        finally:
            process.stdout.close()
            process.stdin.close()
            self.events.put(("exit", process.wait()))

    def send(self, text):
        if not self.running or self.process.poll() is not None:
            raise RuntimeError("No command is waiting for input.")
        self.process.stdin.write((text + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def interrupt(self):
        if not self.running:
            return
        if os.name == "nt":
            self.process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(self.process.pid, signal.SIGINT)

    def kill(self):
        """Terminate the entire process tree, including translation/scoring children."""
        if not self.running:
            return
        if os.name == "nt":
            result = subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                                    capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode and self.process.poll() is None:
                raise OSError(result.stderr.decode(errors="replace").strip() or "Could not stop the process tree.")
        else:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
