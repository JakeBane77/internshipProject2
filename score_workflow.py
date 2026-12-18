"""Run or resume COMET scoring for a saved run_benchmark workflow without translating again."""

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from time import perf_counter

import score_translations as comet_runner
from src.csv_io import read_csv
from src.benchmark_reports import save_checkpoint
from src.benchmark_runtime import aligned_results, collect_statistics, discover_workflows, finalize_reports, finite_number, run_command
from translate import read_examples


ROOT = Path(__file__).resolve().parent
SCORE_KEYS = ("scored_csv", "comet_summary", "comet_system_score", "comet_device", "comet_reused")


def workflow_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Artifact outside workflow folder: {name}")
    return path


def workflow_inputs(report, folder):
    if not isinstance(report, dict) or not report.get("model") or not report.get("runs"):
        raise ValueError("Expected a run_benchmark report with a model and instruction runs.")
    snapshot = workflow_path(folder, "input.csv")
    inputs = read_examples(snapshot)
    if any(not row["reference"].strip() for row in inputs):
        raise ValueError("Every input row needs a nonempty reference for COMET.")
    if report.get("input_segments") != len(inputs):
        raise ValueError("Input count does not match the saved workflow report.")
    if report.get("input_sha256") != hashlib.sha256(snapshot.read_bytes()).hexdigest():
        raise ValueError("Input snapshot changed since the workflow was created.")
    numbers = set()
    for run in report["runs"]:
        if run["run_number"] in numbers:
            raise ValueError("Duplicate instruction run number in workflow report.")
        numbers.add(run["run_number"])
        for key in ("translation_csv", "translation_state", "request_attempts_file", "prompt_template", "scored_csv", "comet_summary", "test_log", "sacrebleu_csv", "sacrebleu_summary"):
            if run.get(key):
                workflow_path(folder, run[key])
    return inputs


def saved_summaries(directory, attempt):
    results = []
    for path in sorted(directory.rglob("*.summary.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True):
        try:
            summary = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(summary, dict):
                raise ValueError("Expected a JSON object")
            results.append((path, summary))
        except (OSError, ValueError) as error:
            attempt.setdefault("ignored_outputs", []).append({"file": str(path), "error": str(error)})
    return results


def attach_scores(run, inputs, folder, candidates, data, input_hash, model, device, batch_size, attempt, *, reused):
    """Accept only complete, matching outputs; orphaned partial CSVs are rescored."""
    fields, original, samples, valid_indices, excluded = data
    original_by_id = {row["id"]: row for row in original}
    valid_ids = {original[index]["id"] for index in valid_indices}
    for summary_path, summary in candidates:
        if (Path(str(summary.get("input_file", ""))).name != Path(run["translation_csv"]).name
                or summary.get("input_sha256") != input_hash or summary.get("comet_model") != model
                or summary.get("batch_size") != batch_size
                or (device != "auto" and summary.get("device") != device)):
            continue
        try:
            summary_path = workflow_path(folder, str(summary_path))
            checkpoint = str(summary.get("checkpoint") or "").replace("\\", "/")
            checkpoint_key = checkpoint.split("/snapshots/", 1)[1].split("/", 1)[0] if "/snapshots/" in checkpoint else checkpoint
            if not checkpoint_key or (attempt.get("checkpoint_identity") and attempt["checkpoint_identity"] != checkpoint_key):
                raise ValueError("COMET checkpoint revision/path differs from reused scores; use --force to rescore all runs together")
            score_path = summary_path.with_name(summary_path.name.removesuffix(".summary.json") + ".csv")
            if Path(summary["scored_file"]).name != score_path.name:
                raise ValueError("Scored-file name does not match summary")
            _, scored_rows = read_csv(score_path, set(fields) | set(comet_runner.SCORE_FIELDS))
            found = aligned_results(score_path, inputs)
            if set(found) != set(original_by_id) or len(scored_rows) != len(original):
                raise ValueError("Scored output is incomplete or contains unexpected IDs")
            segments = summary.get("segments", [])
            details = {(item["model"], item["id"]): item for item in segments}
            if len(details) != len(original) or len(segments) != len(original):
                raise ValueError("COMET summary does not contain every original ID")
            scores = []
            for identifier, row in found.items():
                if any(row[field] != original_by_id[identifier][field] for field in fields):
                    raise ValueError(f"Translation changed for {identifier}")
                score = finite_number(row["comet_score"])
                if row["comet_model"] != model or ((score is not None) != (identifier in valid_ids)):
                    raise ValueError(f"Missing or mismatched score for {identifier}")
                if score is not None and row["comet_error"]:
                    raise ValueError(f"Scored row has an error for {identifier}")
                detail = details.get((row["model"], identifier))
                if detail is None or finite_number(detail.get("comet_score")) != score or detail.get("comet_error", "") != row["comet_error"]:
                    raise ValueError(f"CSV/summary score mismatch for {identifier}")
                if score is not None:
                    scores.append(score)
            if (summary.get("total_segments") != len(original) or summary.get("scored_segments") != len(samples)
                    or summary.get("excluded_segments") != len(excluded)
                    or summary.get("device") not in {"cpu", "cuda"}
                    or finite_number(summary.get("system_score")) is None
                    or finite_number(summary.get("mean_score")) != fmean(scores)):
                raise ValueError("Invalid COMET summary measurements")
            trial = deepcopy(run)
            trial.update(comet_summary=summary_path.relative_to(folder).as_posix(),
                         scored_csv=score_path.relative_to(folder).as_posix(),
                         comet_system_score=summary["system_score"], comet_device=summary["device"], comet_reused=reused)
            collect_statistics(trial, inputs, folder)
            trial["status"] = "completed" if trial["statistics"]["scored_segments"] == len(inputs) and trial.get("test_exit_code") in (None, 0) else "partial"
            trial.pop("error", None)
            run.update(trial)
            run.pop("error", None)
            attempt["checkpoint_identity"] = checkpoint_key
            return True
        except (OSError, ValueError, KeyError, TypeError) as error:
            attempt.setdefault("ignored_outputs", []).append({"file": str(summary_path), "error": str(error)})
    return False


def score_workflow(report, folder, *, model=None, device=None, batch_size=None, offline=None, force=False, command_runner=None):
    """Shared COMET stage used by run_benchmark.py and the standalone recovery command."""
    folder = Path(folder).resolve()
    inputs = workflow_inputs(report, folder)
    model = model or report.get("comet_model", comet_runner.DEFAULT_MODEL)
    device = device or report.get("comet_device_requested", "cpu")
    batch_size = batch_size if batch_size is not None else report.get("comet_batch_size", 4)
    offline = offline if offline is not None else report.get("comet_offline", False)
    if device not in {"auto", "cpu", "cuda"} or batch_size <= 0:
        raise ValueError("Select auto/cpu/cuda and a positive COMET batch size.")
    command_runner = command_runner or run_command
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    started = perf_counter()
    attempt = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
               "model": model, "device_requested": device, "batch_size": batch_size, "offline": offline,
               "force": force, "reused_runs": [], "scored_runs": [],
               "previous_workflow_error": report.pop("error", None),
               "previous_scores": {str(run["run_number"]): {key: run[key] for key in SCORE_KEYS if key in run}
                                   for run in report["runs"]}}
    report.setdefault("comet_attempts", []).append(attempt)
    report.update(comet_model=model, comet_device_requested=device, comet_batch_size=batch_size, comet_offline=offline)
    comet_folder = workflow_path(folder, "comet")
    log_folder = workflow_path(folder, "logs")
    log_folder.mkdir(parents=True, exist_ok=True)
    candidates = [] if force else saved_summaries(comet_folder, attempt)
    pending = []
    for run in report["runs"]:
        if run.get("sacrebleu_summary"):
            from score_sacrebleu import read_output
            try:
                read_output(workflow_path(folder, run["sacrebleu_summary"]), workflow_path(folder, run["translation_csv"]))
            except (OSError, ValueError, KeyError, TypeError):
                run.pop("sacrebleu_summary", None)
                run.pop("sacrebleu_csv", None)
                run["sacrebleu_status"] = "needs_rescoring"
        for key in SCORE_KEYS:
            run.pop(key, None)
        run.pop("statistics", None)
        run.pop("segments", None)
        try:
            path = workflow_path(folder, run["translation_csv"])
            collect_statistics(run, inputs, folder)
            data = comet_runner.read_results(path, skip_invalid=True)
            input_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if attach_scores(run, inputs, folder, candidates, data, input_hash, model, device, batch_size, attempt, reused=True):
                attempt["reused_runs"].append(run["run_number"])
                print(f"Reusing COMET scores: run {run['run_number']} ({run['instruction_variant']})", flush=True)
            else:
                run["status"] = "scoring"
                run.pop("error", None)
                pending.append((run, data, input_hash))
        except (OSError, ValueError, KeyError, TypeError) as error:
            run["status"], run["error"] = "translation_failed", str(error)
    save_checkpoint(report, folder)
    code, wall, failure = 0, 0, None
    if pending:
        output = comet_folder / f"scoring_{timestamp}"
        log_path = log_folder / f"comet_{timestamp}.log"
        command = [sys.executable, "-u", str(ROOT / "score_translations.py"), "--input"]
        command.extend(str(workflow_path(folder, run["translation_csv"])) for run, _, _ in pending)
        command.extend(["--output-dir", str(output), "--model", model, "--device", device,
                        "--batch-size", str(batch_size), "--skip-invalid"])
        if offline:
            command.append("--offline")
        attempt.update(command=command, log=log_path.relative_to(folder).as_posix(), output_dir=output.relative_to(folder).as_posix())
        report["comet_command"], report["comet_log"] = command, attempt["log"]
        save_checkpoint(report, folder)
        print(f"\nScoring {len(pending)} translation runs with COMET; reusing {len(attempt['reused_runs'])}...", flush=True)
        process_started = perf_counter()
        try:
            code, wall = command_runner(command, log_path)
        except (Exception, KeyboardInterrupt) as error:
            failure = error
            code, wall = (130 if isinstance(error, KeyboardInterrupt) else 1), perf_counter() - process_started
        completed = saved_summaries(output, attempt)
        for run, data, input_hash in pending:
            if attach_scores(run, inputs, folder, completed, data, input_hash, model, device, batch_size, attempt, reused=False):
                attempt["scored_runs"].append(run["run_number"])
            else:
                run["status"] = "scoring_interrupted" if code == 130 else "scoring_failed"
                run["error"] = f"No complete matching COMET output was produced; see {attempt['log']}."
        if code:
            report["error"] = f"COMET {'was interrupted' if code == 130 else 'returned an error'}; completed outputs are retained. See {attempt['log']}."
    eligible = len(attempt["reused_runs"]) + len(pending)
    if not eligible:
        code = 1
        report["error"] = "No valid translation results are available for COMET; see individual run errors."
    elif any(run["status"] in {"scoring_failed", "scoring_interrupted"} for run in report["runs"]) and not code:
        code = 1
        report["error"] = "COMET did not produce complete outputs for every eligible run; see individual run errors."
    report["comet_exit_code"], report["comet_wall_seconds"] = code, wall
    attempt.update(status="interrupted" if code == 130 else "failed" if code else "completed",
                   exit_code=code, process_wall_seconds=wall, wall_seconds=perf_counter() - started,
                   finished_at_utc=datetime.now(timezone.utc).isoformat())
    save_checkpoint(report, folder)
    if failure is not None:
        raise failure
    return code


def resume_workflow(path, *, create_html=None, command_runner=None, **options):
    path = Path(path).expanduser().resolve()
    path = path / "report.json" if path.is_dir() else path
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    folder = path.parent
    inputs = workflow_inputs(report, folder)
    logs = workflow_path(folder, "logs")
    logs.mkdir(exist_ok=True)
    backup = logs / f"report_before_scoring_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    backup.write_bytes(path.read_bytes())
    if create_html is None:
        create_html = report.get("html_enabled", report.get("html_export", {}).get("status") != "disabled")
    report["html_enabled"] = create_html
    report["status"] = "scoring"
    started, code = perf_counter(), 1
    try:
        stage_code = score_workflow(report, folder, command_runner=command_runner, **options)
        if stage_code == 130:
            raise KeyboardInterrupt
        from score_sacrebleu import score_workflow as score_lexical
        lexical_code = score_lexical(report, folder)
        if all(run["status"] == "completed" for run in report["runs"]) and not report.get("error") and lexical_code == 0:
            report["status"], code = "completed", 0
        else:
            report["status"] = "partial" if any(run.get("statistics", {}).get("successful_segments", 0) for run in report["runs"]) else "failed"
    except KeyboardInterrupt:
        report["status"], report["error"], code = "interrupted", "COMET recovery interrupted; completed files are retained.", 130
    except Exception as error:
        report["status"], report["error"] = "failed", str(error)
        print(f"Scoring recovery failed: {error}", file=sys.stderr, flush=True)
    finally:
        for run in report["runs"]:
            try:
                collect_statistics(run, inputs, folder)
            except (OSError, ValueError, KeyError, TypeError) as error:
                run["error"] = str(error)
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["last_scoring_resume_seconds"] = perf_counter() - started
        if not finalize_reports(report, folder, create_html=create_html) and code == 0:
            code = 1
        print(f"Report: {folder / 'report.md'}")
        print(f"Report backup: {backup}")
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, help="Existing run_benchmark folder or report.json; defaults to the latest workflow")
    parser.add_argument("--model", help="COMET checkpoint override; stored workflow setting is reused by default")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), help="Stored device setting is reused; new workflows default to CPU")
    parser.add_argument("--batch-size", type=int, help="Stored batch size is reused by default")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--force", action="store_true", help="Rescore all valid runs, preserving earlier output files")
    html = parser.add_mutually_exclusive_group()
    html.add_argument("--html", dest="create_html", action="store_true")
    html.add_argument("--no-html", dest="create_html", action="store_false")
    parser.set_defaults(create_html=None)
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.workflow is None:
        candidates = discover_workflows(ROOT / "results")
        if not candidates:
            parser.error("No run_benchmark workflow found. Specify --workflow PATH.")
        args.workflow = max(candidates, key=lambda path: path.parent.name)
    return resume_workflow(args.workflow, model=args.model, device=args.device, batch_size=args.batch_size,
                           offline=args.offline, force=args.force, create_html=args.create_html)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print(f"Scoring recovery failed: {error}", file=sys.stderr)
        sys.exit(1)
