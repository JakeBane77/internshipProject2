"""Durable translation checkpoints and validation for safe, resumable requests."""

import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime


def completed(row):
    return bool(row.get("prediction", "").strip() and not row.get("error", "")
                and row.get("finish_reason", "") in ("", "stop"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_path(output):
    return output.with_suffix(".state.json")


def request_state(input_path, model, prompt_format, variant, endpoint, payload, *, template_path=None, generation_settings=None):
    signature = hashlib.sha256(json.dumps({"endpoint": endpoint, "payload": payload},
                                         ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    state = {"version": 1, "input_sha256": file_hash(input_path), "requested_model": model,
            "prompt_format": prompt_format, "instruction_variant": variant, "request_sha256": signature,
            "max_tokens": payload.get("max_tokens", payload.get("max_completion_tokens"))}
    if template_path is not None:
        state["template_path"] = str(Path(template_path).resolve())
    if generation_settings:
        state["generation_settings"] = dict(generation_settings)
    return state


@contextmanager
def atomic_text(path):
    """The destination always contains the previous or the next complete checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = stream.name
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def save_rows(output, fields, rows):
    with atomic_text(output) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_state(output, state):
    with atomic_text(state_path(output)) as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


@contextmanager
def output_lock(output):
    """OS-owned lock is automatically released even if Python is killed."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another translation process is using {output}; stop it before resuming.") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_checkpoint(output, examples, state, fields):
    """Accept only aligned rows; repair only an incomplete final physical CSV record."""
    manifest = state_path(output)
    has_state = manifest.exists()
    if has_state:
        previous = json.loads(manifest.read_text(encoding="utf-8-sig"))
        # A template may move with an archived workflow. Its rendered request is fingerprinted.
        if {k: v for k, v in previous.items() if k != "template_path"} != {k: v for k, v in state.items() if k != "template_path"}:
            raise ValueError(f"Translation input/model/prompt/settings changed for {output}. Use the original settings or a new output file.")
    if not output.exists():
        return {}, False, has_state
    raw = output.read_bytes()
    body = raw[3:] if raw.startswith(b"\xef\xbb\xbf") else raw
    truncated = False
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as error:
        if error.end != len(body) or error.reason != "unexpected end of data":
            raise
        text, truncated = body[:error.start].decode("utf-8"), True
    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream, strict=True)
    headers = next(reader, None)
    if headers is None:
        if body:
            raise ValueError(f"Missing translation CSV header in {output}")
        return {}, True, has_state
    if len(headers) != len(set(headers)) or set(headers) != set(fields):
        raise ValueError(f"Unexpected translation columns in {output}; expected {', '.join(fields)}")
    records, repaired, discarded_tail = [], truncated, False
    while True:
        try:
            values = next(reader)
        except StopIteration:
            break
        except csv.Error:
            if stream.read():
                raise ValueError(f"Malformed CSV before the final record in {output}")
            repaired = True
            discarded_tail = True
            break
        if len(values) != len(headers):
            if stream.read():
                raise ValueError(f"Malformed CSV before the final record in {output}")
            repaired = True
            discarded_tail = True
            break
        records.append(dict(zip(headers, values)))
    if truncated and records and not discarded_tail:
        records.pop()  # A partially written UTF-8 character belongs to the final incomplete row.
    expected, found = {row["id"]: row for row in examples}, {}
    for row in records:
        identifier = row["id"]
        if identifier not in expected or identifier in found:
            raise ValueError(f"Unexpected or duplicate translation ID {identifier!r} in {output}")
        if any(row.get(key, "") != expected[identifier].get(key, "") for key in ("classification", "category", "source", "reference")):
            raise ValueError(f"Source/reference/classification/category changed for ID {identifier} in {output}")
        if row["prompt_format"] != state["prompt_format"] or row["instruction_variant"] != state["instruction_variant"]:
            raise ValueError(f"Prompt format or instruction mismatch for ID {identifier} in {output}")
        if not row["model"].strip() or (not has_state and row["model"] != state["requested_model"]):
            raise ValueError(f"Translation model mismatch for ID {identifier} in {output}")
        if row["elapsed_seconds"]:
            elapsed = float(row["elapsed_seconds"])
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"Invalid translation time for ID {identifier} in {output}")
        found[identifier] = row
    return found, repaired, has_state


def backup_checkpoint(output):
    directory = output.parent / "translation_backups"
    directory.mkdir(exist_ok=True)
    backup = directory / f"{output.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    shutil.copy2(output, backup)
    if state_path(output).exists():
        shutil.copy2(state_path(output), state_path(backup))
    return backup
