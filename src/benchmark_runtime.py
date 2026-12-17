"""Shared workflow process execution, result statistics and report finalization."""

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

from src.csv_io import read_csv as read_validated_csv
from src.html_preservation import html_tag_sequence
from src.benchmark_reports import save_reports

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}|\{[A-Za-z_]\w*\}|(?<!\w):[A-Za-z_]\w*")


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
    lexical, lexical_summary = {}, {}
    if run.get("sacrebleu_summary"):
        from score_sacrebleu import read_output
        from score_workflow import workflow_path
        rows, lexical_summary = read_output(workflow_path(folder, run["sacrebleu_summary"]), translation_path)
        output = workflow_path(folder, run["sacrebleu_summary"]).parent / lexical_summary["scored_file"]
        if output != workflow_path(folder, run["sacrebleu_csv"]):
            raise ValueError("SacreBLEU CSV/summary mismatch")
        lexical = aligned_results(output, inputs)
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
            "prediction": prediction, "reference": original["reference"],
            "bleu_score": finite_number(lexical.get(identifier, {}).get("bleu_score")),
            "chrfpp_score": finite_number(lexical.get(identifier, {}).get("chrfpp_score")),
            "sacrebleu_error": lexical.get(identifier, {}).get("sacrebleu_error", "Not scored"),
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
    lexical_count = sum(item["chrfpp_score"] is not None for item in segments)
    statistics.update(sacrebleu_scored_segments=lexical_count, sacrebleu_coverage=lexical_count / len(inputs),
                      corpus_bleu=lexical_summary.get("corpus_bleu"), corpus_chrfpp=lexical_summary.get("corpus_chrfpp"))
    for category, values in statistics["by_category"].items():
        category_scores = {"corpus_bleu": None, "corpus_chrfpp": None}
        if lexical_summary:
            from score_sacrebleu import corpus_scores
            category_scores = corpus_scores(item for item in categories[category] if item["chrfpp_score"] is not None)
        values.update(sacrebleu_scored_segments=sum(item["chrfpp_score"] is not None for item in categories[category]), **category_scores)
    run["sacrebleu_configuration"] = lexical_summary.get("configuration")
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
