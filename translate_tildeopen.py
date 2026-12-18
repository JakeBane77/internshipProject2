"""Run the test CSV with the reference TildeOpen completion prompt."""

import sys

from prompts import TILDEOPEN_PROMPT_TEMPLATE


DEFAULT_MAX_TOKENS = 512


def build_request(model, source, prompt_format, max_tokens):
    """Use the one-example prompt and newline stop from the supplied reference."""
    if prompt_format != "completion":
        raise ValueError("TildeOpen requires the completion prompt format.")
    return "/v1/completions", {
        "model": model,
        "prompt": TILDEOPEN_PROMPT_TEMPLATE.format(source=source),
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stop": ["\n"],
    }


def main(argv=None):
    # Reuse input validation, HTTP handling and CSV writing from the main runner.
    # Importing either module does not send requests or run translations.
    from translate import main as run_translation

    return run_translation(argv, tilde_only=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
