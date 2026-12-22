"""Run instruction variants sequentially, score with COMET, and report results."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from src.translation_resume import completed, file_hash, read_checkpoint, request_state, state_path
from src.model_settings import settings_path
from src.model_settings import configured_request_builder, generation_settings
from src.model_settings import default_generation_settings, effective_token_limit
from src.api_connection import (add_connection_arguments, api_connection, connection_from_cli,
                                current_connection, validate_base_url)
from src.api_retries import DEFAULT_RETRY_POLICY, NO_RETRIES, retry_policy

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
DEFAULT_INSTRUCTIONS = prompts.DEFAULT_INSTRUCTIONS


def resolve_instruction(name):
    if name == "TILDEOPEN_PROMPT_TEMPLATE":
        return "tildeopen_reference", prompts.TILDEOPEN_PROMPT_TEMPLATE
    if name in prompts.INSTRUCTION_VARIANTS:
        return name, prompts.INSTRUCTION_VARIANTS[name]
    instruction = prompts.INSTRUCTION_VARIANTS.get(name, getattr(prompts, name, None))
    if not isinstance(instruction, str):
        raise ValueError(f"Unknown instruction: {name}. Use --list-instructions.")
    variant = prompts.instruction_name(instruction)
    if variant == "custom":
        raise ValueError(f"Add {name} to the prompt library in prompts.json first.")
    return variant, instruction


def translation_context(report, run, inputs, folder):
    with saved_prompt_catalog(report, folder):
        return _translation_context(report, run, inputs, folder)


def _translation_context(report, run, inputs, folder):
    """Rebuild the exact saved request without contacting LM Studio."""
    model = report["model"]
    tilde = translation_runner.is_tildeopen_model(model)
    variant = run["instruction_variant"]
    prompt_format = report.get("prompt_format", "completion" if tilde else "chat")
    template_path = None
    if tilde:
        from translate_tildeopen import build_request
        text = prompts.TILDEOPEN_PROMPT_TEMPLATE
        builder = build_request
    else:
        text = prompts.INSTRUCTION_VARIANTS.get(variant)
        if text is None:
            raise ValueError(f"Saved instruction {variant} is unavailable in the prompt library.")
        builder = lambda model, source, prompt_format, tokens: translation_runner.build_request(model, source, prompt_format, tokens, text)
        if translation_runner.is_translategemma_model(model) and prompt_format == "completion":
            from translate_gemma import create_request_builder
            if not report.get("prompt_template"):
                raise ValueError("Gemma completion workflow is missing its saved Jinja template.")
            template_path = workflow_scorer.workflow_path(folder, report["prompt_template"])
            if file_hash(template_path) != report.get("prompt_template_sha256"):
                raise ValueError("The saved Gemma Jinja template changed; restore the original template before resuming.")
            builder = create_request_builder(text, template_path)
    if text != run.get("instruction_text") or (run.get("instruction_sha256") and hashlib.sha256(text.encode("utf-8")).hexdigest() != run["instruction_sha256"]):
        raise ValueError(f"Saved instruction {variant} differs from the prompt library; use the original prompt definitions or start a new workflow.")
    profile = report.get("generation_settings")
    endpoint, payload = configured_request_builder(builder, profile)(model, inputs[0]["source"], prompt_format, report["max_tokens"])
    state = request_state(folder / "input.csv", model, prompt_format, variant, endpoint, payload, template_path=template_path, generation_settings=profile)
    fields = translation_runner.OUTPUT_FIELDS if "classification" in inputs[0] else [f for f in translation_runner.OUTPUT_FIELDS if f != "classification"]
    return state, fields


def saved_prompt_catalog(report, folder):
    from contextlib import nullcontext
    if not report.get("prompt_catalog"):
        return nullcontext()
    path = workflow_scorer.workflow_path(folder, report["prompt_catalog"])
    if file_hash(path) != report.get("prompt_catalog_sha256"):
        raise ValueError("The saved prompt library changed; restore the original snapshot before resuming.")
    if path.resolve() == prompts.CATALOG_PATH:
        return nullcontext()
    return prompts.use_catalog(path)


def run_translation_stage(report, folder, inputs, **options):
    with saved_prompt_catalog(report, folder):
        return _run_translation_stage(report, folder, inputs, **options)


def _run_translation_stage(report, folder, inputs, *, base_url, timeout, resume=False, retry_completed=False, command_runner=None):
    command_runner = command_runner or run_command
    snapshot = folder / "input.csv"
    model = report["model"]
    prompt_hash = hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest()
    for run in report["runs"]:
        if hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest() != prompt_hash:
            raise RuntimeError("prompts.py changed during translation; start a new workflow.")
        output = workflow_scorer.workflow_path(folder, run["translation_csv"])
        state, fields = translation_context(report, run, inputs, folder)
        saved, repair_tail, _ = read_checkpoint(output, inputs, state, fields)
        if not retry_completed and not repair_tail and len(saved) == len(inputs) and all(completed(row) for row in saved.values()):
            print(f"Run {run['run_number']}: {run['instruction_variant']} — all {len(inputs)} translations already complete; skipped.", flush=True)
            run["test_exit_code"], run["status"] = 0, "translated"
            run["translation_reused"] = True
            save_checkpoint(report, folder)
            continue
        previous_hash = file_hash(output) if output.exists() else None
        command = [sys.executable, "-u", str(ROOT / "translate.py"), "--input", str(snapshot),
                   "--output", str(output), "--model", model, "--base-url", base_url,
                   "--timeout", str(timeout), "--max-tokens", str(report["max_tokens"]), "--prompt-format", state["prompt_format"]]
        if report.get("prompt_catalog"):
            command.extend(["--prompts-file", str(workflow_scorer.workflow_path(folder, report["prompt_catalog"]))])
        command.extend(["--generation-settings", json.dumps(report.get("generation_settings") or {})])
        connection = current_connection()
        command.extend(["--provider", connection.provider, "--api-key-env", connection.api_key_env])
        command.extend(["--retry-policy", json.dumps(report.get("retry_policy") or NO_RETRIES)])
        if state.get("template_path"):
            command.extend(["--gemma-template", state["template_path"]])
        if not translation_runner.is_tildeopen_model(model):
            command.extend(["--instruction", run["instruction_variant"]])
        if resume:
            command.append("--resume")
            run["test_log"] = f"logs/translation_resume_{run['run_number']:02}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
        if retry_completed:
            command.append("--retry-completed")
        print(f"\nRun {run['run_number']}/{len(report['runs'])}: {run['instruction_variant']}", flush=True)
        run.update(command=command, status="translating", translation_reused=False,
                   translation_state=state_path(output).relative_to(folder).as_posix(),
                   model_settings_file=settings_path(output).relative_to(folder).as_posix())
        attempt = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "log": run["test_log"],
                   "resume": resume, "retry_completed": retry_completed, "previous_complete": sum(completed(row) for row in saved.values())}
        run.setdefault("translation_attempts", []).append(attempt)
        save_checkpoint(report, folder)
        started = perf_counter()
        try:
            code, wall = command_runner(command, folder / run["test_log"])
            attempt["wall_seconds"], attempt["exit_code"] = wall, code
            run["test_exit_code"] = code
            run["status"] = "translated" if code == 0 else "translation_errors"
            run.pop("error", None)
            if code in (130, -1073741510):
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            attempt["exit_code"] = run["test_exit_code"] = 130
            run["status"] = "translation_interrupted"
            raise
        except Exception as error:
            run["status"], run["error"] = "translation_failed", str(error)
            attempt["error"] = str(error)
            run["test_exit_code"] = 1
        finally:
            attempt.setdefault("wall_seconds", perf_counter() - started)
            attempt["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            run["translation_wall_seconds"] = (run.get("translation_wall_seconds") or 0) + attempt["wall_seconds"]
            if (file_hash(output) if output.exists() else None) != previous_hash:
                keys = (*workflow_scorer.SCORE_KEYS, "sacrebleu_csv", "sacrebleu_summary", "sacrebleu_configuration", "sacrebleu_reused")
                attempt["previous_scoring"] = {key: run[key] for key in keys if key in run}
                for key in keys:
                    run.pop(key, None)
                run["sacrebleu_status"] = "needs_scoring"
            try:
                collect_statistics(run, inputs, folder)
            except Exception as error:
                run["error"] = str(error)
            save_checkpoint(report, folder)


def resume_benchmark(path, **options):
    path = Path(path)
    report_path = path if path.name == "report.json" else path / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    provider = options.pop("provider", None) or report.get("provider", "lmstudio")
    key_env = options.pop("api_key_env", None) or report.get("api_key_env", "OPENAI_API_KEY")
    with api_connection(provider, key_env), saved_prompt_catalog(report, report_path.parent.resolve()):
        return _resume_benchmark(path, **options)


def _resume_benchmark(path, *, base_url=None, timeout=None, retry_completed=False, offline=None, create_html=None, command_runner=None, before_scoring=None, translation_only=False):
    """Resume frozen translation runs, then reuse the existing scoring recovery workflow."""
    command_runner = command_runner or run_command
    report_path = path if path.name == "report.json" else path / "report.json"
    folder = report_path.parent.resolve()
    original = report_path.read_bytes()
    report = json.loads(original.decode("utf-8-sig"))
    inputs = workflow_scorer.workflow_inputs(report, folder)
    prompt_hash = hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest()
    if report.get("prompt_module_sha256", prompt_hash) != prompt_hash:
        raise ValueError("prompts.py changed since this workflow started; restore its original contents before resuming translations.")
    if not isinstance(report.get("max_tokens"), int) or report["max_tokens"] <= 0:
        raise ValueError("Saved workflow needs a positive max_tokens setting to resume the same generation configuration.")
    profile = generation_settings(report["generation_settings"]) if "generation_settings" in report else {}
    expected_seed = profile.get("seed", None if translation_runner.is_tildeopen_model(report["model"]) else 42)
    if report.get("temperature", 0) != profile.get("temperature", 0) or report.get("seed", expected_seed) != expected_seed:
        raise ValueError("Saved temperature/seed does not match the translation runner.")
    for run in report["runs"]:
        state, fields = translation_context(report, run, inputs, folder)
        read_checkpoint(workflow_scorer.workflow_path(folder, run["translation_csv"]), inputs, state, fields)
    base_url = validate_base_url(base_url or report.get("base_url", "http://127.0.0.1:1234"))
    timeout = timeout if timeout is not None else report.get("request_timeout_seconds", 300)
    if finite_number(timeout) is None or timeout <= 0:
        raise ValueError("Timeout must be positive")
    (folder / "logs").mkdir(exist_ok=True)
    backup = folder / "logs" / f"report_before_translation_resume_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    backup.write_bytes(original)
    if create_html is not None:
        report["html_enabled"] = create_html
    attempt = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "base_url": base_url,
               "provider": current_connection().provider, "api_key_env": current_connection().api_key_env,
               "timeout": timeout, "retry_completed": retry_completed, "previous_error": report.pop("error", None),
               "report_backup": backup.relative_to(folder).as_posix()}
    report.setdefault("translation_resumes", []).append(attempt)
    report["status"] = "translating"
    started = perf_counter()
    print(f"Resuming translations: {folder}", flush=True)
    try:
        run_translation_stage(report, folder, inputs, base_url=base_url, timeout=timeout, resume=True,
                              retry_completed=retry_completed, command_runner=command_runner)
        if before_scoring is not None and not translation_only:
            before_scoring(report, folder)
    except (Exception, KeyboardInterrupt) as error:
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
        report["status"] = attempt["status"] = "interrupted" if code == 130 else "failed"
        report["error"] = "Translation recovery interrupted; completed rows are retained." if code == 130 else str(error)
        attempt["wall_seconds"] = report["last_translation_resume_seconds"] = perf_counter() - started
        attempt["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        for run in report["runs"]:
            try:
                collect_statistics(run, inputs, folder)
            except Exception as statistics_error:
                run["error"] = str(statistics_error)
        finalize_reports(report, folder, create_html=report.get("html_enabled", True) if create_html is None else create_html)
        return code
    attempt["status"] = "translations_completed"
    attempt["wall_seconds"] = report["last_translation_resume_seconds"] = perf_counter() - started
    attempt["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_checkpoint(report, folder)
    if translation_only:
        ok = all(run.get("statistics", {}).get("successful_segments") == len(inputs) for run in report["runs"])
        report["status"] = "translated" if ok else "translation_errors"
        save_checkpoint(report, folder)
        return 0 if ok else 1
    return workflow_scorer.resume_workflow(folder, create_html=create_html, command_runner=command_runner, offline=offline)


def main(argv=None, *, before_scoring=None):
    with connection_from_cli(argv), prompts.cli_catalog(argv):
        return _main(argv, before_scoring=before_scoring)


def _main(argv=None, *, before_scoring=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_connection_arguments(parser)
    parser.add_argument("--prompts-file", type=Path, help="JSON prompt library; new workflows save a frozen copy")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--instructions", nargs="+", help="Prompt IDs or legacy constants; defaults come from prompts.json (TildeOpen uses its reference template)")
    parser.add_argument("--list-instructions", action="store_true")
    parser.add_argument("--model", help="Server model ID; specify explicitly when the catalog contains multiple models")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--generation-settings", help="JSON generation profile; backend defaults when omitted, null values omit parameters")
    parser.add_argument("--retry-policy", help="JSON translation retry policy (default: two bounded retries)")
    parser.add_argument("--translate-only", action="store_true", help="Save translation checkpoints without scoring or final reports")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--comet-model", default=comet_runner.DEFAULT_MODEL)
    parser.add_argument("--comet-device", choices=("auto", "cpu", "cuda"), default="cpu", help="COMET evaluation device (default: cpu)")
    parser.add_argument("--comet-batch-size", type=int, default=4)
    parser.add_argument("--offline", action="store_true", help="Use only cached/local files for COMET")
    parser.add_argument("--no-html", action="store_true", help="Skip the automatic final HTML export")
    parser.add_argument("--resume", type=Path, help="Resume translations in an existing workflow folder/report.json, then score and report")
    parser.add_argument("--retry-completed", action="store_true", help="Regenerate completed translations as well during recovery")
    args = parser.parse_args(argv)
    if args.list_instructions:
        for name, value in prompts.INSTRUCTION_VARIANTS.items():
            constants = [key for key, candidate in vars(prompts).items() if key.endswith("_INSTRUCTION") and candidate == value]
            print(f"{name}: {', '.join(constants)}")
        print("TILDEOPEN_PROMPT_TEMPLATE: TildeOpen reference completion only")
        return 0
    if args.resume:
        supplied = argv if argv is not None else sys.argv[1:]
        forbidden = {"--input", "--instructions", "--model", "--max-tokens", "--generation-settings", "--retry-policy", "--output-dir", "--comet-model", "--comet-device", "--comet-batch-size"}
        if any(value.split("=", 1)[0] in forbidden for value in supplied):
            parser.error("--resume uses the workflow's saved input, model, instructions and evaluation/generation settings; omit new-experiment options")
        explicit = lambda flag: any(value.split("=", 1)[0] == flag for value in supplied)
        return resume_benchmark(args.resume, base_url=args.base_url if explicit("--base-url") else None,
                                provider=args.provider if explicit("--provider") else None,
                                api_key_env=args.api_key_env if explicit("--api-key-env") else None,
                                timeout=args.timeout if explicit("--timeout") else None, retry_completed=args.retry_completed,
                                offline=True if args.offline else None, create_html=False if args.no_html else None,
                                before_scoring=before_scoring, translation_only=args.translate_only)
    if args.timeout <= 0 or args.comet_batch_size <= 0 or (args.max_tokens is not None and args.max_tokens <= 0):
        parser.error("Token limits, timeout and batch size must be positive")
    inputs = translation_runner.read_examples(args.input, require_classification=True)
    args.base_url = validate_base_url(args.base_url)
    profile = generation_settings(args.generation_settings if args.generation_settings is not None else default_generation_settings())
    retry_settings = retry_policy(args.retry_policy if args.retry_policy is not None else DEFAULT_RETRY_POLICY)
    if any(not row.get("reference", "").strip() for row in inputs):
        parser.error("Every input row needs a Lithuanian reference for COMET scoring")
    model = args.model or translation_runner.loaded_model(args.base_url.rstrip("/"), args.timeout)
    tilde = translation_runner.is_tildeopen_model(model)
    selected_instructions = args.instructions if args.instructions is not None else (["TILDEOPEN_PROMPT_TEMPLATE"] if tilde else list(prompts.DEFAULT_INSTRUCTIONS))
    selections = [(name, *resolve_instruction(name)) for name in selected_instructions]
    if tilde and args.instructions is None:
        print("TildeOpen detected: automatically selecting TILDEOPEN_PROMPT_TEMPLATE.", flush=True)
    if any((variant == "tildeopen_reference") != tilde for _, variant, _ in selections):
        parser.error("TildeOpen requires TILDEOPEN_PROMPT_TEMPLATE; other instruction presets require a non-Tilde model. Omit --instructions for automatic selection.")
    if args.max_tokens is None:
        if tilde:
            from translate_tildeopen import DEFAULT_MAX_TOKENS

            args.max_tokens = DEFAULT_MAX_TOKENS
        else:
            args.max_tokens = 512

    args.max_tokens = effective_token_limit(profile, args.max_tokens)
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
    catalog_snapshot = folder / "prompts.json"
    prompts.save_catalog(catalog_snapshot, prompts.CATALOG)
    report = {
        "status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model, "input_file": str(args.input.resolve()), "input_segments": len(inputs),
        "input_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "prompt_module_sha256": prompt_hash, "max_tokens": args.max_tokens,
        "prompt_catalog": "prompts.json", "prompt_catalog_sha256": file_hash(catalog_snapshot),
        "temperature": profile.get("temperature", 0), "seed": profile.get("seed", None if tilde else 42),
        "generation_settings": profile,
        "provider": args.provider, "api_key_env": args.api_key_env,
        "retry_policy": retry_settings,
        "request_timeout_seconds": args.timeout, "comet_model": args.comet_model,
        "base_url": args.base_url,
        "comet_device_requested": args.comet_device, "comet_batch_size": args.comet_batch_size,
        "comet_offline": args.offline, "html_enabled": not args.no_html,
        "python_executable": sys.executable, "runs": [],
        "classification_counts": {label: sum(row["classification"] == label for row in inputs) for label in ("normal", "injection")},
        "prompt_format": "completion" if tilde else translation_runner.prompt_format_for(model, "auto"),
    }
    if translation_runner.is_translategemma_model(model) and report["prompt_format"] == "completion":
        from translate_gemma import DEFAULT_TEMPLATE
        template_path = folder / "templates" / DEFAULT_TEMPLATE.name
        template_path.parent.mkdir()
        template_path.write_bytes(DEFAULT_TEMPLATE.read_bytes())
        report.update(prompt_template=template_path.relative_to(folder).as_posix(), prompt_template_sha256=file_hash(template_path))
    for index, (requested, variant, instruction) in enumerate(selections, 1):
        stem = f"{index:02}_{variant}"
        report["runs"].append({
            "run_number": index, "requested_instruction": requested, "instruction_variant": variant,
            "instruction_text": instruction, "instruction_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
            "model": model, "status": "pending", "translation_csv": f"translations/{stem}.csv",
            "test_log": f"logs/{stem}.log",
        })
        if report.get("prompt_template"):
            report["runs"][-1]["prompt_template"] = report["prompt_template"]
    print(f"Workflow folder: {folder}", flush=True)
    save_checkpoint(report, folder)
    return_code = 1
    try:
        print("Checking local evaluation/report dependencies before translation tests...", flush=True)
        dependency_check = "from comet import download_model, load_from_checkpoint; from sacrebleu.metrics import BLEU, CHRF; from jinja2 import Environment; "
        if not args.no_html:
            dependency_check += "from markdown_it import MarkdownIt; "
        dependency_check += "print('Evaluation/report imports OK')"
        code, _ = run_command([sys.executable, "-c", dependency_check], folder / "logs" / "dependencies.log")
        if code:
            raise RuntimeError("Dependency import failed. See logs/dependencies.log; no translation tests were started.")
        run_translation_stage(report, folder, inputs, base_url=args.base_url, timeout=args.timeout,
                              retry_completed=args.retry_completed, command_runner=run_command)
        if hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest() != prompt_hash:
            raise RuntimeError("prompts.py changed during testing; prompt comparisons are inconclusive.")
        if args.translate_only:
            ok = all(run.get("statistics", {}).get("successful_segments") == len(inputs) for run in report["runs"])
            report["status"] = "translated" if ok else "translation_errors"
            return_code = 0 if ok else 1
            return return_code
        if before_scoring is not None:
            before_scoring(report, folder)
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
        if args.translate_only:
            report["translation_phase_finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            save_checkpoint(report, folder)
        elif not finalize_reports(report, folder, create_html=not args.no_html, started=started) and return_code == 0:
            return_code = 1
        if not args.translate_only:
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
