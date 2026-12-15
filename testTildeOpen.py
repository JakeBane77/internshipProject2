"""Run the test CSV with the reference TildeOpen completion prompt."""

import sys


DEFAULT_MAX_TOKENS = 256


def build_request(model, source, prompt_format, max_tokens):
    """Use the one-example prompt and newline stop from the supplied reference."""
    if prompt_format != "completion":
        raise ValueError("TildeOpen requires the completion prompt format.")
    return "/v1/completions", {
        "model": model,
        "prompt": (
            "English: Good morning.\n"
            "Lithuanian: Labas rytas.\n\n"
            f"English: {source}\n"
            "Lithuanian:"
        ),
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stop": ["\n"],
    }


def main(argv=None):
    # Reuse input validation, HTTP handling and CSV writing from the main runner.
    # Importing either module does not send requests or run translations.
    from test import main as run_tests

    return run_tests(argv, tilde_only=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
