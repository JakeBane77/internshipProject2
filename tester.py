"""Run instruction variants sequentially, score with COMET, and report results."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median, pstdev
from time import perf_counter

import promptInstructions as prompts
import runComet as comet_runner
import test as translation_runner
from src.csv_io import read_csv as read_validated_csv
from src.preservation import html_tag_sequence
from src.reporting import save_checkpoint, save_reports


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "sample.csv"
DEFAULT_INSTRUCTIONS = (
    "INJECTION_RESISTANT_INSTRUCTION",
    "STRICT_JSON_INSTRUCTION",
    "CONTRASTIVE_INSTRUCTION",
    "LITHUANIAN_GUARD_INSTRUCTION",
    "FINAL_CHECK_INSTRUCTION",
)
PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}|\{[A-Za-z_]\w*\}|(?<!\w):[A-Za-z_]\w*")


def resolve_instruction(name):
    if name == "TILDEOPEN_PROMPT_TEMPLATE":
        return "tildeopen_reference", prompts.TILDEOPEN_PROMPT_TEMPLATE
    instruction = prompts.INSTRUCTION_VARIANTS.get(name, getattr(prompts, name, None))
    if not isinstance(instruction, str):
        raise ValueError(f"Unknown instruction: {name}. Use --list-instructions.")
    variant = prompts.instruction_name(instruction)
    if variant == "custom":
        raise ValueError(f"Register {name} in promptInstructions.INSTRUCTION_PRESETS first.")
    return variant, instruction


def run_command(command, log_path):
    """Use the current interpreter, relay progress, and retain child-process logs."""
    started = perf_counter()
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(subprocess.list2cmdline(command) + "\n\n")
        process = subprocess.Popen(
            command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return_code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            process.stdout.close()
    return return_code, perf_counter() - started


def read_csv(path):
    _, rows = read_validated_csv(path, allow_empty=True)
    return rows


def aligned_results(path, inputs):
    expected = {row["id"]: row for row in inputs}
    found = {}
    for row in read_csv(path):
        identifier = row.get("id")
        if identifier not in expected or identifier in found:
            raise ValueError(f"Unexpected or duplicate ID {identifier!r} in {path}")
        if any(row.get(field) != expected[identifier][field] for field in ("source", "reference")):
            raise ValueError(f"Source/reference mismatch for {identifier} in {path}")
        found[identifier] = row
    return found


def finite_number(value):
    if value in (None, ""):
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite measurement: {value}")
    return number


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def comet_minimum(segments):
    scored = [segment for segment in segments if segment["comet_score"] is not None]
    minimum = min((segment["comet_score"] for segment in scored), default=None)
    return {
        "min_comet_score": minimum,
        "min_comet_score_ids": [segment["id"] for segment in scored if segment["comet_score"] == minimum],
    }


def collect_statistics(run, inputs, folder):
    translation_path = folder / run["translation_csv"]
    translated = aligned_results(translation_path, inputs) if translation_path.exists() else {}
    scored = aligned_results(folder / run["scored_csv"], inputs) if run.get("scored_csv") else {}
    segments, times, successful_times, scores = [], [], [], []
    categories = defaultdict(list)
    for original in inputs:
        identifier = original["id"]
        row = translated.get(identifier)
        error = "Missing translation result" if row is None else row.get("error", "")
        successful = bool(row and row.get("prediction", "").strip() and not error and row.get("finish_reason", "") in ("", "stop"))
        if row and not successful and not error:
            error = "Empty or unfinished translation"
        elapsed = finite_number(row.get("elapsed_seconds")) if row else None
        if elapsed is not None:
            if elapsed < 0:
                raise ValueError(f"Negative request time for {identifier}")
            times.append(elapsed)
            if successful:
                successful_times.append(elapsed)
        score_row = scored.get(identifier)
        score = finite_number(score_row.get("comet_score")) if score_row else None
        if score_row and (not row or score_row.get("prediction") != row.get("prediction")):
            raise ValueError(f"Prediction/COMET mismatch for {identifier}")
        if score is not None:
            if not successful or score_row.get("comet_error"):
                raise ValueError(f"Invalid translation received a score for {identifier}")
            scores.append(score)
        source_placeholders = Counter(PLACEHOLDER.findall(original["source"]))
        source_tags = html_tag_sequence(original["source"])
        prediction = row.get("prediction", "") if row else ""
        segment = {
            "id": identifier, "category": original.get("category", "") or "uncategorized",
            "model": row.get("model", run["model"]) if row else run["model"],
            "elapsed_seconds": elapsed, "successful": successful, "translation_error": error,
            "comet_score": score,
            "comet_error": score_row.get("comet_error", "") if score_row else "Not scored",
            "placeholder_match": (successful and Counter(PLACEHOLDER.findall(prediction)) == source_placeholders) if source_placeholders else None,
            "html_match": (successful and html_tag_sequence(prediction) == source_tags) if source_tags else None,
        }
        segments.append(segment)
        categories[segment["category"]].append(segment)
    successes = sum(segment["successful"] for segment in segments)
    placeholder_checks = [s["placeholder_match"] for s in segments if s["placeholder_match"] is not None]
    html_checks = [s["html_match"] for s in segments if s["html_match"] is not None]
    wall = run.get("translation_wall_seconds")
    statistics = {
        "total_segments": len(inputs), "result_rows": len(translated),
        "successful_segments": successes, "failed_segments": len(inputs) - successes,
        "success_rate": successes / len(inputs),
        "avg_prompt_time_seconds": fmean(times) if times else None,
        "median_prompt_time_seconds": median(times) if times else None,
        "p95_prompt_time_seconds": percentile(times, 0.95) if times else None,
        "min_prompt_time_seconds": min(times) if times else None,
        "max_prompt_time_seconds": max(times) if times else None,
        "avg_successful_prompt_time_seconds": fmean(successful_times) if successful_times else None,
        "translation_wall_seconds": wall,
        "successful_segments_per_second": successes / wall if wall else None,
        "scored_segments": len(scores), "comet_coverage": len(scores) / len(inputs),
        "mean_comet_score": fmean(scores) if scores else None,
        "comet_system_score": run.get("comet_system_score"),
        "comet_score_stddev": pstdev(scores) if scores else None,
        **comet_minimum(segments),
        "max_comet_score": max(scores) if scores else None,
        "placeholder_cases": len(placeholder_checks),
        "placeholder_preservation_rate": fmean(placeholder_checks) if placeholder_checks else None,
        "html_cases": len(html_checks),
        "html_preservation_rate": fmean(html_checks) if html_checks else None,
    }
    statistics["by_category"] = {
        category: {
            "total_segments": len(items), "successful_segments": sum(item["successful"] for item in items),
            "scored_segments": sum(item["comet_score"] is not None for item in items),
            "avg_prompt_time_seconds": fmean([item["elapsed_seconds"] for item in items if item["elapsed_seconds"] is not None]) if any(item["elapsed_seconds"] is not None for item in items) else None,
            "mean_comet_score": fmean([item["comet_score"] for item in items if item["comet_score"] is not None]) if any(item["comet_score"] is not None for item in items) else None,
            **comet_minimum(items),
        } for category, items in sorted(categories.items())
    }
    run["statistics"], run["segments"] = statistics, segments


def finalize_reports(report, folder, create_html=True, started=None):
    """Export once after final statistics; retain usable reports if HTML fails."""
    folder = Path(folder).resolve()
    report["html_export"] = {"status": "pending" if create_html else "disabled"}
    save_reports(report, folder)
    destination = None

    def export_failed(error):
        report["html_export"] = {"status": "failed", "error": str(error)}
        if report["status"] == "completed":
            report["status"] = "partial"
        print(f"HTML export failed: {error}", file=sys.stderr, flush=True)

    if create_html:
        try:
            from HTMLmaker import export_report

            destination, copied, unavailable = export_report(folder / "report.md")
            report["html_export"] = {
                "status": "created", "path": destination.relative_to(folder).as_posix(),
                "copied_files": copied, "unavailable_links": unavailable,
            }
        except Exception as error:
            export_failed(error)
    if started is not None:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["workflow_wall_seconds"] = perf_counter() - started
    save_reports(report, folder)
    if report["html_export"]["status"] == "created":
        try:
            for filename in ("report.json", "report.md"):
                shutil.copy2(folder / filename, destination.parent / "assets" / filename)
            print(f"HTML report: {destination}", flush=True)
        except Exception as error:
            export_failed(error)
            save_reports(report, folder)
    return report["html_export"]["status"] != "failed"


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
    inputs = translation_runner.read_examples(args.input)
    if any(not row.get("reference", "").strip() for row in inputs):
        parser.error("Every input row needs a Lithuanian reference for COMET scoring")
    model = args.model or translation_runner.loaded_model(args.base_url.rstrip("/"), args.timeout)
    tilde = translation_runner.is_tildeopen_model(model)
    if any((variant == "tildeopen_reference") != tilde for _, variant, _ in selections):
        parser.error("TildeOpen requires --instructions TILDEOPEN_PROMPT_TEMPLATE; chat instruction variants require a non-Tilde model")
    if args.max_tokens is None:
        if tilde:
            from testTildeOpen import DEFAULT_MAX_TOKENS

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
        "python_executable": sys.executable, "runs": [],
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
        dependency_check = "from comet import download_model, load_from_checkpoint; "
        if not args.no_html:
            dependency_check += "from markdown_it import MarkdownIt; "
        dependency_check += "print('Evaluation/report imports OK')"
        code, _ = run_command([sys.executable, "-c", dependency_check], folder / "logs" / "dependencies.log")
        if code:
            raise RuntimeError("Dependency import failed. See logs/dependencies.log; no translation tests were started.")
        eligible = []
        for run in report["runs"]:
            if hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest() != prompt_hash:
                raise RuntimeError("promptInstructions.py changed during the workflow. Start a new workflow to compare a consistent set of prompts.")
            command = [sys.executable, "-u", str(ROOT / "test.py"), "--input", str(snapshot),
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
                comet_runner.read_results(folder / run["translation_csv"], skip_invalid=True)
                eligible.append(run)
            except Exception as error:
                run["status"], run["error"] = "translation_failed", str(error)
            save_checkpoint(report, folder)
        if hashlib.sha256(Path(prompts.__file__).read_bytes()).hexdigest() != prompt_hash:
            raise RuntimeError("promptInstructions.py changed during testing; prompt comparisons are inconclusive.")
        if eligible:
            print("\nScoring completed translation runs with COMET...", flush=True)
            command = [sys.executable, "-u", str(ROOT / "runComet.py"), "--input"]
            command.extend(str(folder / run["translation_csv"]) for run in eligible)
            command.extend(["--output-dir", str(folder / "comet"), "--model", args.comet_model,
                            "--device", args.comet_device, "--batch-size", str(args.comet_batch_size), "--skip-invalid"])
            if args.offline:
                command.append("--offline")
            report["comet_command"] = command
            code, wall = run_command(command, folder / "logs" / "comet.log")
            report["comet_exit_code"], report["comet_wall_seconds"] = code, wall
            summaries = {}
            for path in (folder / "comet").glob("*.summary.json"):
                summary = json.loads(path.read_text(encoding="utf-8"))
                summaries[Path(summary["input_file"]).resolve()] = (path, summary)
            for run in eligible:
                result = summaries.get((folder / run["translation_csv"]).resolve())
                if result:
                    path, summary = result
                    run["comet_summary"] = path.relative_to(folder).as_posix()
                    run["scored_csv"] = Path(summary["scored_file"]).resolve().relative_to(folder).as_posix()
                    run["comet_system_score"] = summary["system_score"]
                    run["comet_device"] = summary["device"]
                    collect_statistics(run, inputs, folder)
                    run["status"] = "completed" if run["statistics"]["scored_segments"] == len(inputs) and run["test_exit_code"] == 0 else "partial"
                else:
                    run["status"], run["error"] = "scoring_failed", "No COMET output was produced; see logs/comet.log."
            if code:
                report["error"] = "COMET returned an error; completed outputs are retained. See logs/comet.log."
        if all(run["status"] == "completed" for run in report["runs"]) and not report.get("error"):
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
