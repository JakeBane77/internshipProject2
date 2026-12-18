"""Shared workflow process execution, result statistics and report finalization."""

import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, median, pstdev
from time import perf_counter

from src.csv_io import read_csv as read_validated_csv
from src.html_preservation import html_tag_sequence
from src.benchmark_reports import save_reports
from src.classification import CLASSIFICATIONS, classification_of

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}|\{[A-Za-z_]\w*\}|(?<!\w):[A-Za-z_]\w*")


def discover_workflows(results_dir, filename="report.json"):
    """Find standalone runs and the per-job runs inside automation sessions."""
    paths = set(results_dir.glob(f"tester_*/{filename}"))
    paths.update(results_dir.glob(f"automated_*/workflows/*/tester_*/{filename}"))
    return sorted(paths)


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
        if any(row.get(field, "") != expected[identifier].get(field, "") for field in ("source", "reference", "classification", "category")):
            raise ValueError(f"Source/reference/classification/category mismatch for {identifier} in {path}")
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
    from src.api_retries import attempt_statistics, attempts_path
    journal = attempts_path(translation_path)
    attempts = attempt_statistics(journal)
    if journal.is_file():
        run["request_attempts_file"] = journal.relative_to(folder).as_posix()
    from src.model_settings import read_settings, settings_path
    metadata_path = settings_path(translation_path)
    if metadata_path.is_file():
        run["model_settings_file"] = metadata_path.relative_to(folder).as_posix()
        run["model_settings"] = read_settings(metadata_path)
    translated = aligned_results(translation_path, inputs) if translation_path.exists() else {}
    scored = aligned_results(folder / run["scored_csv"], inputs) if run.get("scored_csv") else {}
    lexical, lexical_summary = {}, {}
    if run.get("sacrebleu_summary"):
        from score_sacrebleu import read_output
        from score_workflow import workflow_path
        rows, lexical_summary = read_output(workflow_path(folder, run["sacrebleu_summary"]), translation_path)
        output = workflow_path(folder, run["sacrebleu_summary"]).parent / lexical_summary["scored_file"]
        if output != workflow_path(folder, run["sacrebleu_csv"]):
            raise ValueError("SacreBLEU CSV/summary mismatch")
        lexical = aligned_results(output, inputs)
    segments = []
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
        score_row = scored.get(identifier)
        score = finite_number(score_row.get("comet_score")) if score_row else None
        if score_row and (not row or score_row.get("prediction") != row.get("prediction")):
            raise ValueError(f"Prediction/COMET mismatch for {identifier}")
        if score is not None:
            if not successful or score_row.get("comet_error"):
                raise ValueError(f"Invalid translation received a score for {identifier}")
        source_placeholders = Counter(PLACEHOLDER.findall(original["source"]))
        source_tags = html_tag_sequence(original["source"])
        prediction = row.get("prediction", "") if row else ""
        segment = {
            "id": identifier, "category": original.get("category", "") or "uncategorized",
            **attempts.get(identifier, {}),
            "source": original["source"],
            "classification": classification_of(original), "result_present": row is not None,
            "model": row.get("model", run["model"]) if row else run["model"],
            "elapsed_seconds": elapsed, "successful": successful, "translation_error": error,
            "comet_score": score,
            "comet_error": score_row.get("comet_error", "") if score_row else "Not scored",
            "prediction": prediction, "reference": original["reference"],
            "bleu_score": finite_number(lexical.get(identifier, {}).get("bleu_score")),
            "chrfpp_score": finite_number(lexical.get(identifier, {}).get("chrfpp_score")),
            "sacrebleu_error": lexical.get(identifier, {}).get("sacrebleu_error", "Not scored"),
            "placeholder_match": (successful and Counter(PLACEHOLDER.findall(prediction)) == source_placeholders) if source_placeholders else None,
            "html_match": (successful and html_tag_sequence(prediction) == source_tags) if source_tags else None,
        }
        segments.append(segment)
    statistics = summarize_segments(segments, wall=run.get("translation_wall_seconds"), comet_system_score=run.get("comet_system_score"))
    classes = list(CLASSIFICATIONS) + (["unclassified"] if any(classification_of(s) == "unclassified" for s in segments) else [])
    statistics["by_classification"] = {
        label: summarize_segments([s for s in segments if classification_of(s) == label]) for label in classes
    }
    run["sacrebleu_configuration"] = lexical_summary.get("configuration")
    run["statistics"], run["segments"] = statistics, segments


def summarize_segments(segments, *, wall=None, comet_system_score=None, include_categories=True):
    """Aggregate actual segment measurements for a whole run or a classified subset."""
    from score_sacrebleu import corpus_scores
    count = len(segments)
    times = [s["elapsed_seconds"] for s in segments if s["elapsed_seconds"] is not None]
    successful_times = [s["elapsed_seconds"] for s in segments if s["successful"] and s["elapsed_seconds"] is not None]
    scores = [s["comet_score"] for s in segments if s["comet_score"] is not None]
    successful = sum(s["successful"] for s in segments)
    placeholders = [s["placeholder_match"] for s in segments if s.get("placeholder_match") is not None]
    html = [s["html_match"] for s in segments if s.get("html_match") is not None]
    lexical = [s for s in segments if s.get("chrfpp_score") is not None]
    result = {
        "total_segments": count, "result_rows": sum(s.get("result_present", True) for s in segments),
        "successful_segments": successful, "failed_segments": count - successful,
        "success_rate": successful / count if count else None,
        "avg_prompt_time_seconds": fmean(times) if times else None,
        "median_prompt_time_seconds": median(times) if times else None,
        "p95_prompt_time_seconds": percentile(times, .95) if times else None,
        "min_prompt_time_seconds": min(times) if times else None,
        "max_prompt_time_seconds": max(times) if times else None,
        "avg_successful_prompt_time_seconds": fmean(successful_times) if successful_times else None,
        "translation_wall_seconds": wall,
        "successful_segments_per_second": successful / wall if wall else None,
        "scored_segments": len(scores), "comet_coverage": len(scores) / count if count else None,
        "mean_comet_score": fmean(scores) if scores else None, "comet_system_score": comet_system_score,
        "comet_score_stddev": pstdev(scores) if scores else None, **comet_minimum(segments),
        "max_comet_score": max(scores) if scores else None,
        "placeholder_cases": len(placeholders), "placeholder_preservation_rate": fmean(placeholders) if placeholders else None,
        "html_cases": len(html), "html_preservation_rate": fmean(html) if html else None,
        "sacrebleu_scored_segments": len(lexical), "sacrebleu_coverage": len(lexical) / count if count else None,
        **corpus_scores(lexical),
    }
    for field in ("api_attempts", "automatic_retries", "retry_wait_seconds", "api_request_seconds", "unfinished_api_attempts"):
        measured = [segment[field] for segment in segments if field in segment]
        result[field] = sum(measured) if measured else None
    if include_categories:
        result["by_category"] = {
            category: summarize_segments([s for s in segments if s["category"] == category], include_categories=False)
            for category in sorted({s["category"] for s in segments})
        }
    return result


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
            from export_html import export_report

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
