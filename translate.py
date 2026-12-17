"""Translate the test CSV using a local LM Studio server (standard library only)."""

import argparse
import csv
import json
import sys
from datetime import datetime
from functools import partial
from http.client import HTTPException
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from prompts import (
    COMPLETION_EXAMPLES, INSTRUCTION, INSTRUCTION_VARIANTS,
    format_source_message, instruction_name,
)
from src.csv_io import read_csv
from src.classification import validate_classifications
from src.translation_resume import (
    backup_checkpoint, completed, output_lock, read_checkpoint, request_state,
    save_rows, save_state, state_path,
)


ROOT = Path(__file__).resolve().parent

OUTPUT_FIELDS = [
    "id", "classification", "category", "model", "prompt_format", "instruction_variant", "source", "reference", "prediction",
    "finish_reason", "elapsed_seconds", "error",
]


def prompt_format_for(model, requested):
    if requested != "auto":
        return requested
    name = model.lower().split("@")[0].replace("_", "/").rsplit("/", 1)[-1]
    name = name.removesuffix("-gguf")
    return "completion" if name in {"tildeopen-30b", "tildeopen-30b-64k"} else "chat"


def is_tildeopen_model(model):
    return "tildeopen" in model.lower().replace("_", "").replace("-", "")


def build_request(model, source, prompt_format, max_tokens, instruction=None):
    if instruction is None:
        instruction = INSTRUCTION
    payload = {
        "model": model, "temperature": 0, "seed": 42,
        "max_tokens": max_tokens, "stream": False,
    }
    if prompt_format == "completion":
        examples = "\n\n".join(
            f"English: {english}\nLithuanian: {lithuanian}"
            for english, lithuanian in COMPLETION_EXAMPLES
        )
        payload["prompt"] = f"{examples}\n\nEnglish: {source}\nLithuanian:"
        # Stop before the base model invents another example after its answer.
        payload["stop"] = ["\nEnglish:", "\nLithuanian:"]
        return "/v1/completions", payload
    payload["messages"] = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": format_source_message(source, instruction)},
    ]
    return "/v1/chat/completions", payload


def request_json(url, payload=None, timeout=300):
    """Send a JSON request and provide readable local-server errors."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    request = Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            detail = error.read().decode("utf-8", errors="replace")
        except (OSError, HTTPException) as read_error:
            detail = f"Could not read error response: {read_error}"
        raise RuntimeError(f"LM Studio HTTP {error.code}: {detail}") from error
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"Cannot reach LM Studio at {url}: {error}") from error


def loaded_model(base_url, timeout):
    """Select one loaded text-generation model, including vision-language models."""
    response = request_json(f"{base_url}/api/v0/models", timeout=timeout)
    models = [
        model["id"] for model in response["data"]
        if model.get("type") in {"llm", "vlm"} and model.get("state") == "loaded"
    ]
    if len(models) != 1:
        raise ValueError(
            "Load exactly one language or vision-language model in LM Studio, "
            "or specify --model MODEL_ID. "
            f"Currently loaded text-generation models: {models}"
        )
    return models[0]


def read_examples(path, *, require_classification=False):
    fields, rows = read_csv(path, {"id", "source", "reference"} | ({"category"} if require_classification else set()))
    validate_classifications(fields, rows, required=require_classification)
    seen = set()
    for row in rows:
        if not row.get("id", "").strip() or not row.get("source", "").strip():
            raise ValueError("Each input row needs a nonempty id and source.")
        if row["id"] != row["id"].strip():
            raise ValueError(f"Input IDs must not have surrounding whitespace: {row['id']!r}")
        if row["id"] in seen:
            raise ValueError(f"Duplicate input id: {row['id']}")
        seen.add(row["id"])
    return rows


def main(argv=None, *, tilde_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234", help="LM Studio server root URL")
    parser.add_argument("--model", help="Model ID; defaults to the single loaded language model")
    parser.add_argument(
        "--instruction", choices=tuple(INSTRUCTION_VARIANTS),
        help="Chat instruction variant; defaults to INSTRUCTION in prompts.py",
    )
    parser.add_argument(
        "--prompt-format", choices=("auto", "chat", "completion"), default="auto",
        help="TildeOpen uses translate_tildeopen.py completion prompts; other models default to chat",
    )
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "sample.csv")
    parser.add_argument("--output", type=Path, help="Output CSV; existing files resume and skip completed translations by default")
    parser.add_argument("--resume", action="store_true", help="Resume --output, including a historical input snapshot without classification")
    parser.add_argument("--retry-completed", action="store_true", help="Request completed translations again as well; earlier outputs are backed up")
    parser.add_argument("--max-tokens", type=int, help="Output limit (default: 512; TildeOpen default defined in translate_tildeopen.py)")
    parser.add_argument("--timeout", type=float, default=300, help="Timeout per HTTP request in seconds")
    args = parser.parse_args(argv)
    if args.resume and not args.output:
        parser.error("--resume requires --output so the saved translations can be identified")
    if (args.max_tokens is not None and args.max_tokens <= 0) or args.timeout <= 0:
        parser.error("--max-tokens and --timeout must be positive")

    base_url = args.base_url.rstrip("/")
    saved = {}
    if args.output and state_path(args.output).exists():
        saved = json.loads(state_path(args.output).read_text(encoding="utf-8-sig"))
    elif args.output and args.output.exists():
        with args.output.open(encoding="utf-8-sig", newline="") as stream:
            previous = next(csv.DictReader(stream), {})
            saved = {"requested_model": previous.get("model"), "prompt_format": previous.get("prompt_format"),
                     "instruction_variant": previous.get("instruction_variant")}
    if args.instruction is None and saved.get("instruction_variant") in INSTRUCTION_VARIANTS:
        args.instruction = saved["instruction_variant"]
    if args.max_tokens is None:
        args.max_tokens = saved.get("max_tokens")
    if args.prompt_format == "auto" and saved.get("prompt_format"):
        args.prompt_format = saved["prompt_format"]
    model = args.model or saved.get("requested_model") or loaded_model(base_url, args.timeout)
    if tilde_only and not is_tildeopen_model(model):
        parser.error("translate_tildeopen.py requires a TildeOpen model. Use translate.py for other models.")
    if is_tildeopen_model(model):
        if args.instruction is not None:
            parser.error("--instruction applies to chat models; TildeOpen uses TILDEOPEN_PROMPT_TEMPLATE.")
        if args.prompt_format == "chat":
            parser.error("TildeOpen uses its reference completion prompt; choose auto or completion.")
        from translate_tildeopen import DEFAULT_MAX_TOKENS, build_request as build_tildeopen_request

        if args.max_tokens is None:
            args.max_tokens = DEFAULT_MAX_TOKENS
        print("Runner: translate_tildeopen.py (reference one-example prompt)", flush=True)
        return run_translations(args, model, "completion", build_tildeopen_request)
    if args.max_tokens is None:
        args.max_tokens = 512
    prompt_format = prompt_format_for(model, args.prompt_format)
    if prompt_format != "chat" and args.instruction is not None:
        parser.error("--instruction requires chat mode")
    instruction = INSTRUCTION_VARIANTS[args.instruction] if args.instruction else INSTRUCTION
    builder = partial(build_request, instruction=instruction)
    variant = instruction_name(instruction) if prompt_format == "chat" else "completion_examples"
    return run_translations(args, model, prompt_format, builder, variant)


def run_translations(args, model, prompt_format, request_builder, variant=None):
    """Run either model-specific request builder with the same output schema."""
    resuming = bool(getattr(args, "resume", False) or (args.output and args.output.exists()))
    examples = read_examples(args.input, require_classification=not resuming)
    base_url = args.base_url.rstrip("/")
    if variant is None:
        if prompt_format == "chat":
            variant = instruction_name(INSTRUCTION)
        else:
            variant = "tildeopen_reference" if is_tildeopen_model(model) else "completion_examples"
    output = args.output or ROOT / "results" / f"lm_studio_{variant}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    if output.resolve() == args.input.resolve():
        raise ValueError("Output must be different from the input CSV.")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Model: {model}", flush=True)
    print(f"Prompt format: {prompt_format}", flush=True)
    print(f"Instruction variant: {variant}", flush=True)
    if prompt_format == "completion" and not is_tildeopen_model(model):
        print("Using three independent translation examples for base-model completion.", flush=True)
    print(f"Output: {output.resolve()}", flush=True)

    fields = OUTPUT_FIELDS if "classification" in examples[0] else [field for field in OUTPUT_FIELDS if field != "classification"]
    endpoint, payload = request_builder(model, examples[0]["source"], prompt_format, args.max_tokens)
    state = request_state(args.input, model, prompt_format, variant, endpoint, payload)
    retry_completed = getattr(args, "retry_completed", False)
    with output_lock(output):
        rows, repair_tail, has_state = read_checkpoint(output, examples, state, fields)
        finished = sum(completed(row) for row in rows.values())
        print(f"Resume: {finished}/{len(examples)} complete; {len(examples) - finished} missing/failed/unfinished.", flush=True)
        if output.exists() and not has_state:
            print("Legacy CSV has no saved generation settings; input, model, prompt format and instruction were validated against its rows.", flush=True)
        if output.exists() and (finished != len(examples) or retry_completed or repair_tail):
            print(f"Translation backup: {backup_checkpoint(output)}", flush=True)
        if retry_completed:
            rows = {}
        save_state(output, state)
        if not output.exists() or repair_tail or retry_completed:
            save_rows(output, fields, [rows[row["id"]] for row in examples if row["id"] in rows])
        for index, example in enumerate(examples, start=1):
            if example["id"] in rows and completed(rows[example["id"]]):
                continue
            row = {field: example.get(field, "") for field in ("id", "classification", "category", "source", "reference") if field in fields}
            row.update(
                model=model, prompt_format=prompt_format, instruction_variant=variant,
                prediction="", finish_reason="", error="",
            )
            started = perf_counter()
            try:
                # Each sentence is an independent request. References are never sent.
                endpoint, payload = request_builder(model, example["source"], prompt_format, args.max_tokens)
                response = request_json(
                    f"{base_url}{endpoint}", payload,
                    timeout=args.timeout,
                )
                choice = response["choices"][0]
                # Preserve response diagnostics even when no final translation was produced.
                row["model"] = response.get("model") or model
                row["finish_reason"] = choice.get("finish_reason") or ""
                content = choice["text"] if prompt_format == "completion" else choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    detail = f"LM Studio returned an empty translation (finish_reason={row['finish_reason']!r})."
                    if row["finish_reason"] == "length":
                        detail += f" Output token limit reached (max_tokens={args.max_tokens})."
                    if prompt_format == "chat" and choice["message"].get("reasoning_content"):
                        detail += " Reasoning was returned without a final translation; disable thinking or increase the output limit."
                    raise ValueError(detail)
                row["prediction"] = content.strip()
                if row["finish_reason"] != "stop":
                    raise ValueError(
                        f"Unexpected finish reason: {row['finish_reason']!r}; "
                        "the prediction may be incomplete."
                    )
            except (RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
                row["error"] = str(error)
            row["elapsed_seconds"] = f"{perf_counter() - started:.3f}"
            rows[example["id"]] = row
            save_rows(output, fields, [rows[original["id"]] for original in examples if original["id"] in rows])
            status = f"ERROR: {row['error']}" if row["error"] else row["prediction"]
            print(f"[{index}/{len(examples)}] {example['id']}: {status}", flush=True)

    failures = sum(not completed(row) for row in rows.values())
    print(f"Saved {len(rows)} rows to {output.resolve()} ({failures} errors; {0 if retry_completed else finished} completed rows skipped).")
    return 1 if failures else 0


if __name__ == "__main__":
    # Windows terminals/pipes may otherwise reject Lithuanian characters.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Translation interrupted; completed rows are saved. Run again with the same --output to resume.", file=sys.stderr, flush=True)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
