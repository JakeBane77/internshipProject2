"""Translate with TranslateGemma through raw completions and a local Jinja prompt."""

import sys
import prompts
from functools import partial
from pathlib import Path

from jinja2 import Environment, StrictUndefined, TemplateError, meta

from prompts import format_source_message


DEFAULT_TEMPLATE = Path(__file__).resolve().parent / "templates" / "gemma_prompt.jinja"


def create_request_builder(instruction=None, template_path=None):
    """Compile once per translation run so template edits cannot mix request formats."""
    path = Path(template_path or DEFAULT_TEMPLATE)
    environment = Environment(autoescape=False, undefined=StrictUndefined, keep_trailing_newline=True)
    try:
        source = path.read_text(encoding="utf-8-sig")
        variables = meta.find_undeclared_variables(environment.parse(source))
        if not {"instruction", "source_text"}.issubset(variables):
            raise ValueError(f"Gemma template {path} must use instruction and source_text variables.")
        template = environment.from_string(source)
    except TemplateError as error:
        raise ValueError(f"Invalid Gemma Jinja template {path}: {error}") from error
    return partial(_build_request, instruction=prompts.INSTRUCTION if instruction is None else instruction, template=template)


def _build_request(model, source, prompt_format, max_tokens, *, instruction, template):
    from translate import is_translategemma_model
    if not is_translategemma_model(model):
        raise ValueError("Custom Jinja completions are only for TranslateGemma; regular Gemma uses chat completions.")
    if prompt_format != "completion":
        raise ValueError("The Gemma Jinja runner requires completion format.")
    try:
        prompt = template.render(bos_token="<bos>", instruction=instruction,
                                 source_text=format_source_message(source, instruction))
    except TemplateError as error:
        raise ValueError(f"Cannot render Gemma Jinja prompt: {error}") from error
    return "/v1/completions", {
        "model": model, "prompt": prompt, "temperature": 0, "seed": 42,
        "max_tokens": max_tokens, "stream": False, "stop": ["<end_of_turn>", "<eos>"],
    }


def build_request(model, source, prompt_format, max_tokens, instruction=None, *, template_path=None):
    return create_request_builder(instruction, template_path)(model, source, prompt_format, max_tokens)


def main(argv=None):
    from translate import main as run_translation
    return run_translation(argv, gemma_only=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Translation interrupted; rerun with the same --output to resume.", file=sys.stderr, flush=True)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
