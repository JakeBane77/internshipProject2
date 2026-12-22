"""Validated JSON prompt definitions shared by CLI runners and the desktop editor."""

import json
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path
from string import Formatter


DEFAULT_PATH = Path(os.environ.get("TRANSLATION_BENCHMARK_PROMPTS_FILE") or Path(__file__).resolve().parents[1] / "prompts.json")
ALIAS = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


def validate_catalog(document):
    if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("Prompt library must be a version 1 JSON object.")
    presets = document.get("presets")
    if not isinstance(presets, dict) or not presets:
        raise ValueError("Keep at least one prompt in the library.")
    constants, formats = set(), {}
    for alias, item in presets.items():
        if not isinstance(alias, str) or not ALIAS.fullmatch(alias) or alias in {"custom", "tildeopen_reference", "completion_examples"}:
            raise ValueError("Prompt IDs must start with a lowercase letter and contain only lowercase letters, digits, or underscores (up to 64 characters).")
        if not isinstance(item, dict) or set(item) - {"title", "description", "constant", "text", "source_format"}:
            raise ValueError(f"Invalid prompt definition: {alias}.")
        for field in ("title", "text"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"{alias}: {field} cannot be empty.")
        if not isinstance(item.get("description", ""), str):
            raise ValueError(f"{alias}: description must be text.")
        if not isinstance(item.get("source_format"), str) or item["source_format"] not in {"raw", "json"}:
            raise ValueError(f"{alias}: choose raw text or JSON source input.")
        if item["text"] in formats and formats[item["text"]] != item["source_format"]:
            raise ValueError("Identical instruction text must use the same source input format.")
        formats[item["text"]] = item["source_format"]
        constant = item.get("constant")
        if constant is not None:
            if not isinstance(constant, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*_INSTRUCTION", constant) or constant in constants:
                raise ValueError(f"{alias}: legacy constant must be unique and end with _INSTRUCTION.")
            constants.add(constant)
    defaults = document.get("default_instructions")
    if not isinstance(defaults, list) or not defaults or any(not isinstance(alias, str) or alias not in presets for alias in defaults) or len(set(defaults)) != len(defaults):
        raise ValueError("Choose one or more distinct default benchmark prompts from the library.")
    if not isinstance(document.get("default_instruction"), str) or document["default_instruction"] not in presets:
        raise ValueError("The default translation prompt must exist in the library.")
    examples = document.get("completion_examples")
    if not isinstance(examples, list) or any(not isinstance(pair, list) or len(pair) != 2 or
                                            any(not isinstance(text, str) for text in pair) for pair in examples):
        raise ValueError("Completion examples must be pairs of English and Lithuanian text.")
    template = document.get("tildeopen_template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("The TildeOpen template cannot be empty.")
    try:
        fields = [name for _, name, spec, conversion in Formatter().parse(template) if name is not None]
        if fields != ["source"]:
            raise ValueError("The TildeOpen template must contain exactly one {source} placeholder.")
        template.format(source="Example source")
    except (ValueError, KeyError, IndexError, AttributeError) as error:
        raise ValueError(f"Invalid TildeOpen template: {error}") from error
    return deepcopy(document)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_catalog(path=DEFAULT_PATH):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return validate_catalog(json.load(stream, object_pairs_hook=_unique_pairs))


def save_catalog(path, document):
    document = validate_catalog(document)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix="prompts-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()
    return document
