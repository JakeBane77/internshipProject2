"""JSON-backed translation prompts with compatible preset aliases and constants."""

import argparse
import json
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from src.prompt_catalog import DEFAULT_PATH, load_catalog, save_catalog

@dataclass(frozen=True)
class InstructionPreset:
    text: str
    source_format: str = "raw"

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("An instruction preset needs nonempty text.")
        if self.source_format not in {"raw", "json"}:
            raise ValueError("Instruction source_format must be raw or json.")


INSTRUCTION_PRESETS = {}
INSTRUCTION_VARIANTS = {}
CATALOG = {}
CATALOG_PATH = DEFAULT_PATH


def install_catalog(document, path):
    global CATALOG, CATALOG_PATH, INSTRUCTION, DEFAULT_INSTRUCTIONS, COMPLETION_EXAMPLES, TILDEOPEN_PROMPT_TEMPLATE
    for item in CATALOG.get("presets", {}).values():
        if item.get("constant"):
            globals().pop(item["constant"], None)
    CATALOG, CATALOG_PATH = document, Path(path).resolve()
    INSTRUCTION_PRESETS.clear()
    INSTRUCTION_PRESETS.update({alias: InstructionPreset(item["text"], item["source_format"])
                                for alias, item in document["presets"].items()})
    INSTRUCTION_VARIANTS.clear()
    INSTRUCTION_VARIANTS.update({alias: item.text for alias, item in INSTRUCTION_PRESETS.items()})
    for alias, item in document["presets"].items():
        if item.get("constant"):
            globals()[item["constant"]] = item["text"]
    DEFAULT_INSTRUCTIONS = tuple(document["default_instructions"])
    INSTRUCTION = INSTRUCTION_VARIANTS[document["default_instruction"]]
    COMPLETION_EXAMPLES = tuple(tuple(pair) for pair in document["completion_examples"])
    TILDEOPEN_PROMPT_TEMPLATE = document["tildeopen_template"]


def reload_catalog(path=None):
    path = Path(path or CATALOG_PATH)
    document = load_catalog(path)
    install_catalog(document, path)
    return document


@contextmanager
def use_catalog(path):
    previous, previous_path = CATALOG, CATALOG_PATH
    reload_catalog(path)
    try:
        yield
    finally:
        install_catalog(previous, previous_path)


def cli_catalog(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--prompts-file", type=Path)
    options, _ = parser.parse_known_args(argv)
    return use_catalog(options.prompts_file) if options.prompts_file else nullcontext()


def instruction_name(instruction):
    return next((name for name, preset in INSTRUCTION_PRESETS.items() if preset.text == instruction), "custom")


def format_source_message(source, instruction):
    preset = INSTRUCTION_PRESETS.get(instruction_name(instruction))
    if preset is not None and preset.source_format == "json":
        return json.dumps({"source_text": source}, ensure_ascii=False)
    return source


reload_catalog(DEFAULT_PATH)
