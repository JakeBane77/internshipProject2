"""Run instruction variants sequentially, score with COMET, and report results."""

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import prompts
import score_translations as comet_runner
import translate as translation_runner
from src.benchmark_reports import save_checkpoint
from src.benchmark_runtime import (
    aligned_results, collect_statistics, comet_minimum, finalize_reports,
    finite_number, percentile, read_csv, run_command,
)
import score_workflow as workflow_scorer
import score_sacrebleu as lexical_scorer


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "sample.csv"
DEFAULT_INSTRUCTIONS = (
    "INJECTION_RESISTANT_INSTRUCTION",
    "STRICT_JSON_INSTRUCTION",
    "CONTRASTIVE_INSTRUCTION",
    "LITHUANIAN_GUARD_INSTRUCTION",
    "FINAL_CHECK_INSTRUCTION",
)


def resolve_instruction(name):
    if name == "TILDEOPEN_PROMPT_TEMPLATE":
        return "tildeopen_reference", prompts.TILDEOPEN_PROMPT_TEMPLATE
    instruction = prompts.INSTRUCTION_VARIANTS.get(name, getattr(prompts, name, None))
    if not isinstance(instruction, str):
        raise ValueError(f"Unknown instruction: {name}. Use --list-instructions.")
    variant = prompts.instruction_name(instruction)
    if variant == "custom":
        raise ValueError(f"Register {name} in prompts.INSTRUCTION_PRESETS first.")
    return variant, instruction


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--instructions", nargs="+", default=list(DEFAULT_INSTRUCTIONS), help="Preset aliases or constant names, in execution order; repetitions are allowed")
    parser.add_argument("--list-instructions", action="store_true")
    parser.add_argument("--model", help="LM Studio model ID; defaults to the single loaded model")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--comet-model", default=comet_runner.DEFAULT_MODEL)
    parser.add_argument("--comet-device", choices=("auto", "cpu", "cuda"), default="cpu", help="COMET evaluation device (default: cpu)")
    parser.add_argument("--comet-batch-size", type=int, default=4)
    parser.add_argument("--offline", action="store_true", help="Use only cached/local files for COMET")
    parser.add_argument("--no-html", action="store_true", help="Skip the automatic final HTML export")
    args = parser.parse_args(argv)
    if args.list_instructions:
        for name, value in prompts.INSTRUCTION_VARIANTS.items():
            constants = [key for key, candidate in vars(prompts).items() if key.endswith("_INSTRUCTION") and candidate == value]
            print(f"{name}: {', '.join(constants)}")
        print("TILDEOPEN_PROMPT_TEMPLATE: TildeOpen reference completion only")
        return 0
    if args.timeout <= 0 or args.comet_batch_size <= 0 or (args.max_tokens is not None and args.max_tokens <= 0):
        parser.error("Token limits, timeout and batch size must be positive")
    selections = [(name, *resolve_instruction(name)) for name in args.instructions]
    inputs = translation_runner.read_examples(args.input, require_classification=True)
    if any(not row.get("reference", "").strip() for row in inputs):
        parser.error("Every input row needs a Lithuanian reference for COMET scoring")
    model = args.model or translation_runner.loaded_model(args.base_url.rstrip("/"), args.timeout)
    tilde = translation_runner.is_tildeopen_model(model)
    if any((variant == "tildeopen_reference") != tilde for _, variant, _ in selections):
        parser.error("TildeOpen requires --instructions TILDEOPEN_PROMPT_TEMPLATE; chat instruction variants require a non-Tilde model")
    if args.max_tokens is None:
        if tilde:
            from translate_tildeopen import DEFAULT_MAX_TOKENS

            args.max_tokens = DEFAULT_MAX_TOKENS
        else:
            args.max_tokens = 512

    started = perf_counter()
    folder = args.output_dir.resolve() / f"tester_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    for subfolder in ("translations", "comet", "logs"):
        (folder / subfolder).mkdir()
    snapshot = folder / "input.csv"
    snapshot.write_bytes(args.input.read_bytes())
    if translation_runner.read_examples(snapshot) != inputs:
        raise ValueError("Input changed while preparing the workflow; start the workflow again")
    prompt_hash = hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest()
    report = {
        "status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model, "input_file": str(args.input.resolve()), "input_segments": len(inputs),
        "input_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "prompt_module_sha256": prompt_hash, "max_tokens": args.max_tokens,
        "temperature": 0, "seed": None if tilde else 42,
        "request_timeout_seconds": args.timeout, "comet_model": args.comet_model,
        "comet_device_requested": args.comet_device, "comet_batch_size": args.comet_batch_size,
        "comet_offline": args.offline, "html_enabled": not args.no_html,
        "python_executable": sys.executable, "runs": [],
        "classification_counts": {label: sum(row["classification"] == label for row in inputs) for label in ("normal", "injection")},
    }
    for index, (requested, variant, instruction) in enumerate(selections, 1):
        stem = f"{index:02}_{variant}"
        report["runs"].append({
            "run_number": index, "requested_instruction": requested, "instruction_variant": variant,
            "instruction_text": instruction, "instruction_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
            "model": model, "status": "pending", "translation_csv": f"translations/{stem}.csv",
            "test_log": f"logs/{stem}.log",
        })
    print(f"Workflow folder: {folder}", flush=True)
    save_checkpoint(report, folder)
    return_code = 1
    try:
        print("Checking local evaluation/report dependencies before translation tests...", flush=True)
        dependency_check = "from comet import download_model, load_from_checkpoint; from sacrebleu.metrics import BLEU, CHRF; "
        if not args.no_html:
            dependency_check += "from markdown_it import MarkdownIt; "
        dependency_check += "print('Evaluation/report imports OK')"
        code, _ = run_command([sys.executable, "-c", dependency_check], folder / "logs" / "dependencies.log")
        if code:
            raise RuntimeError("Dependency import failed. See logs/dependencies.log; no translation tests were started.")
        for run in report["runs"]:
            if hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest() != prompt_hash:
                raise RuntimeError("prompts.py changed during the workflow. Start a new workflow to compare a consistent set of prompts.")
            command = [sys.executable, "-u", str(ROOT / "translate.py"), "--input", str(snapshot),
                       "--output", str(folder / run["translation_csv"]), "--model", model,
                       "--base-url", args.base_url, "--timeout", str(args.timeout)]
            if not tilde:
                command.extend(["--instruction", run["instruction_variant"]])
            if args.max_tokens is not None:
                command.extend(["--max-tokens", str(args.max_tokens)])
            print(f"\nRun {run['run_number']}/{len(selections)}: {run['instruction_variant']}", flush=True)
            run["command"] = command
            run["status"] = "translating"
            save_checkpoint(report, folder)
            try:
                code, wall = run_command(command, folder / run["test_log"])
                run["test_exit_code"], run["translation_wall_seconds"] = code, wall
                collect_statistics(run, inputs, folder)
                run["status"] = "translated" if code == 0 else "translation_errors"
            except Exception as error:
                run["status"], run["error"] = "translation_failed", str(error)
            save_checkpoint(report, folder)
        if hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest() != prompt_hash:
            raise RuntimeError("prompts.py changed during testing; prompt comparisons are inconclusive.")
        try:
            if workflow_scorer.score_workflow(report, folder, offline=args.offline, command_runner=run_command) == 130:
                raise KeyboardInterrupt
        except Exception as error:
            report["error"] = f"COMET scoring failed: {error}"
            print(report["error"], file=sys.stderr, flush=True)
        lexical_code = lexical_scorer.score_workflow(report, folder)
        if all(run["status"] == "completed" for run in report["runs"]) and not report.get("error") and lexical_code == 0:
            report["status"] = "completed"
        elif any(run.get("statistics", {}).get("successful_segments", 0) for run in report["runs"]):
            report["status"] = "partial"
        else:
            report["status"] = "failed"
        return_code = 0 if report["status"] == "completed" else 1
    except KeyboardInterrupt:
        report["status"], report["error"] = "interrupted", "Workflow interrupted; completed files are retained."
        return_code = 130
    except Exception as error:
        report["status"], report["error"] = "failed", str(error)
        print(f"Workflow error: {error}", file=sys.stderr, flush=True)
    finally:
        for run in report["runs"]:
            if run["status"] in {"pending", "translating"}:
                run["status"] = "not_completed"
            try:
                collect_statistics(run, inputs, folder)
            except Exception as error:
                run["error"] = str(error)
        if not finalize_reports(report, folder, create_html=not args.no_html, started=started) and return_code == 0:
            return_code = 1
        print(f"\nReport: {folder / 'report.md'}")
        print(f"Statistics CSV: {folder / 'summary.csv'}")
        print(f"Detailed JSON: {folder / 'report.json'}")
    return return_code


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
