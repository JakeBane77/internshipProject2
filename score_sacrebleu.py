"""Score saved translations with SacreBLEU BLEU and chrF++, or resume a benchmark."""

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import sacrebleu
from sacrebleu.metrics import BLEU, CHRF
from src.classification import CLASSIFICATIONS, classification_of


ROOT = Path(__file__).resolve().parent
SCORE_FIELDS = ["bleu_score", "chrfpp_score", "sacrebleu_error"]


def metrics(*, sentence=False):
    return BLEU(tokenize="13a", smooth_method="exp", effective_order=sentence), CHRF(word_order=2)


def configuration():
    bleu, chrf = metrics()
    bleu.corpus_score(["signature sample"], [["signature sample"]])
    chrf.corpus_score(["signature sample"], [["signature sample"]])
    sentence_bleu, _ = metrics(sentence=True)
    sentence_bleu.sentence_score("sample", ["sample"])
    return {"version": sacrebleu.__version__, "bleu_signature": str(bleu.get_signature()),
            "chrfpp_signature": str(chrf.get_signature()),
            "sentence_bleu_signature": str(sentence_bleu.get_signature())}


def corpus_scores(rows):
    """Aggregate raw texts, never average sentence scores. Empty sets are unavailable."""
    rows = list(rows)
    if not rows:
        return {"corpus_bleu": None, "corpus_chrfpp": None}
    predictions = [row["prediction"] for row in rows]
    references = [[row["reference"] for row in rows]]
    bleu, chrf = metrics()
    return {"corpus_bleu": bleu.corpus_score(predictions, references).score,
            "corpus_chrfpp": chrf.corpus_score(predictions, references).score}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_score(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 100.000000001:
        raise ValueError(f"Invalid SacreBLEU score: {value}")
    return number


def read_output(summary_path, input_path):
    """Validate complete artifacts and their input/config fingerprints before reuse."""
    from src.csv_io import read_csv
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary["configuration"] != configuration() or summary["input_sha256"] != digest(input_path):
        raise ValueError("SacreBLEU settings or translation input changed; run score_sacrebleu.py again")
    filename = summary["scored_file"]
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise ValueError("Invalid SacreBLEU artifact path")
    output = summary_path.parent / filename
    if digest(output) != summary["scored_sha256"]:
        raise ValueError("SacreBLEU scored CSV changed; run score_sacrebleu.py again")
    _, originals = read_csv(input_path)
    _, rows = read_csv(output, required_fields=SCORE_FIELDS)
    from score_translations import read_results
    _, _, _, indices, excluded = read_results(input_path, skip_invalid=True, allow_no_valid=True)
    eligible = set(indices)
    if len(originals) != len(rows):
        raise ValueError("Incomplete SacreBLEU CSV")
    for index, (original, row) in enumerate(zip(originals, rows)):
        if any(row.get(key) != value for key, value in original.items()):
            raise ValueError("SacreBLEU output does not match the translation CSV")
        if bool(row["bleu_score"]) != bool(row["chrfpp_score"]):
            raise ValueError("Incomplete SacreBLEU measurements")
        if (index in eligible) != bool(row["bleu_score"]) or row["sacrebleu_error"] != excluded.get(index, ""):
            raise ValueError("Incorrect SacreBLEU score coverage")
        if row["bleu_score"]:
            if row["sacrebleu_error"]:
                raise ValueError("Excluded translation received a SacreBLEU score")
            for key in SCORE_FIELDS[:2]:
                valid_score(row[key])
    if summary["scored_segments"] != len(eligible) or summary["total_segments"] != len(rows):
        raise ValueError("SacreBLEU summary count mismatch")
    # Validate aggregate values from the actual texts, not mutable report statistics.
    valid = [row for index, row in enumerate(rows) if index in eligible]
    for key, value in corpus_scores(valid).items():
        if summary[key] != value:
            raise ValueError("SacreBLEU corpus summary mismatch")
    return rows, summary


def score_file(input_path, output_dir, *, stem=None, force=False):
    """Save all IDs, including excluded rows. Write the summary last as a completion marker."""
    from score_translations import read_results
    input_hash = digest(input_path)
    # COMET's reader applies the same incomplete/error/empty-row exclusions without importing COMET.
    fields, rows, _, indices, excluded = read_results(input_path, skip_invalid=True, allow_no_valid=True)
    if set(fields) & set(SCORE_FIELDS):
        raise ValueError("Input already contains SacreBLEU score columns")
    config = configuration()
    fingerprint = hashlib.sha256((input_hash + json.dumps(config, sort_keys=True)).encode()).hexdigest()[:20]
    basename = f"{stem or input_path.stem}_{fingerprint}"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{basename}.summary.json"
    if not force:
        for candidate in sorted(output_dir.glob(f"{basename}*.summary.json"), reverse=True):
            try:
                _, summary = read_output(candidate, input_path)
                return candidate, summary, True
            except (OSError, ValueError, KeyError, TypeError):
                pass
    # Never overwrite earlier scores, including corrupt or interrupted output.
    if summary_path.exists() or (output_dir / f"{basename}.csv").exists() or force:
        basename += f"_{datetime.now():%Y%m%d_%H%M%S_%f}"
        summary_path = output_dir / f"{basename}.summary.json"
    output_path = output_dir / f"{basename}.csv"
    eligible = set(indices)
    bleu, chrf = metrics(sentence=True)
    for index, row in enumerate(rows):
        row.update(bleu_score="", chrfpp_score="", sacrebleu_error="")
        if index in eligible:
            row["bleu_score"] = bleu.sentence_score(row["prediction"], [row["reference"]]).score
            row["chrfpp_score"] = chrf.sentence_score(row["prediction"], [row["reference"]]).score
        else:
            row["sacrebleu_error"] = excluded[index]
    valid = [row for index, row in enumerate(rows) if index in eligible]
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "input_file": input_path.name,
               "input_sha256": input_hash, "configuration": config,
               "total_segments": len(rows), "scored_segments": len(valid), "excluded_segments": len(rows) - len(valid),
               **corpus_scores(valid),
               "by_model": {model: corpus_scores(row for row in valid if row["model"] == model)
                            for model in sorted({row["model"] for row in rows})},
               "by_category": {category: corpus_scores(row for row in valid if row.get("category", "") == category)
                               for category in sorted({row.get("category", "") for row in rows})},
               "by_classification": {label: {
                   "total_segments": sum(classification_of(row) == label for row in rows),
                   "scored_segments": sum(classification_of(row) == label for row in valid),
                   **corpus_scores(row for row in valid if classification_of(row) == label)}
                   for label in (*CLASSIFICATIONS, "unclassified")
                   if label in CLASSIFICATIONS or any(classification_of(row) == label for row in rows)},
               "scored_file": output_path.name}
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary["scored_sha256"] = digest(output_path)
    if digest(input_path) != input_hash:
        raise ValueError("Translation CSV changed during SacreBLEU scoring; retry with a stable file")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary_path, summary, False


def score_workflow(report, folder, *, force=False):
    """CPU-only, resumable lexical scoring. Does not change COMET artifacts/statuses."""
    from score_workflow import workflow_inputs, workflow_path
    from src.benchmark_runtime import collect_statistics
    from src.benchmark_reports import save_checkpoint
    inputs = workflow_inputs(report, folder)
    started = perf_counter()
    code = 0
    for run in report["runs"]:
        run["sacrebleu_status"] = "scoring"
        run.pop("sacrebleu_error", None)
        # A stale lexical score must not prevent recovery or remain visible after failure.
        run.pop("sacrebleu_csv", None)
        run.pop("sacrebleu_summary", None)
        save_checkpoint(report, folder)
        try:
            source = workflow_path(folder, run["translation_csv"])
            # Validate snapshot alignment before publishing scores.
            from src.benchmark_runtime import aligned_results
            aligned_results(source, inputs)
            path, summary, reused = score_file(source, folder / "sacrebleu", stem=f"run_{run['run_number']:02}", force=force)
            run.update(sacrebleu_csv=(path.parent / summary["scored_file"]).relative_to(folder).as_posix(),
                       sacrebleu_summary=path.relative_to(folder).as_posix(), sacrebleu_reused=reused)
            collect_statistics(run, inputs, folder)
            run["sacrebleu_status"] = "completed" if summary["scored_segments"] == len(inputs) else "partial"
            if run["sacrebleu_status"] != "completed":
                code = 1
            print(f"SacreBLEU run {run['run_number']}: BLEU {summary['corpus_bleu']}, chrF++ {summary['corpus_chrfpp']}" + (" (reused)" if reused else ""), flush=True)
        except KeyboardInterrupt:
            run["sacrebleu_status"] = "interrupted"
            save_checkpoint(report, folder)
            raise
        except Exception as error:
            run["sacrebleu_status"], run["sacrebleu_error"] = "failed", str(error)
            run.pop("sacrebleu_csv", None)
            run.pop("sacrebleu_summary", None)
            try:
                collect_statistics(run, inputs, folder)
            except (OSError, ValueError, KeyError, TypeError):
                run.pop("statistics", None)
                run.pop("segments", None)
            code = 1
            print(f"SacreBLEU run {run['run_number']} failed: {error}", file=sys.stderr, flush=True)
        save_checkpoint(report, folder)
    report.update(sacrebleu_configuration=configuration(), sacrebleu_exit_code=code,
                  sacrebleu_wall_seconds=perf_counter() - started)
    save_checkpoint(report, folder)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--workflow", type=Path, help="Saved workflow folder or report.json; default: latest workflow")
    group.add_argument("--input", type=Path, nargs="+", help="Translation CSV files to score independently")
    parser.add_argument("--output-dir", type=Path, help="Output folder for --input CSVs")
    parser.add_argument("--force", action="store_true", help="Save fresh scores instead of reusing matching outputs")
    parser.add_argument("--html", action=argparse.BooleanOptionalAction, default=None, help="Override saved workflow HTML preference")
    args = parser.parse_args(argv)
    if args.output_dir and not args.input:
        parser.error("--output-dir is used with --input; workflow results stay inside their saved folder")
    if args.input:
        for path in args.input:
            summary_path, _, reused = score_file(path, args.output_dir or path.parent / "sacrebleu", force=args.force)
            print(f"{'Reused' if reused else 'Saved'}: {summary_path}")
        return 0
    from score_workflow import workflow_inputs
    from src.benchmark_runtime import collect_statistics, discover_workflows, finalize_reports
    path = args.workflow
    if path is None:
        candidates = discover_workflows(ROOT / "results")
        if not candidates:
            raise ValueError("No saved benchmark found; specify --workflow or --input")
        path = max(candidates, key=lambda candidate: candidate.parent.name)
    folder = (path if path.is_dir() else path.parent).resolve()
    report_path = folder / "report.json"
    original = report_path.read_bytes()
    report = json.loads(original.decode("utf-8-sig"))
    inputs = workflow_inputs(report, folder)
    create_html = report.get("html_enabled", report.get("html_export", {}).get("status") != "disabled") if args.html is None else args.html
    report["html_enabled"] = create_html
    (folder / "logs").mkdir(exist_ok=True)
    backup = folder / "logs" / f"report_before_sacrebleu_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    backup.write_bytes(original)
    code = 1
    try:
        code = score_workflow(report, folder, force=args.force)
        complete = all(run.get("status") == "completed" and run.get("sacrebleu_status") == "completed" for run in report["runs"])
        recovered_interruption = report.get("status") == "interrupted"
        if complete and recovered_interruption:
            report.pop("error", None)  # Previous interruption is retained in the report backup.
        report["status"] = "completed" if complete and not report.get("error") else "partial"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        code = 130
        for run in report["runs"]:
            if run.get("sacrebleu_status") == "scoring":
                run["sacrebleu_status"] = "interrupted"
    finally:
        for run in report["runs"]:
            try:
                collect_statistics(run, inputs, folder)
            except (OSError, ValueError, KeyError, TypeError) as error:
                run["sacrebleu_error"] = str(error)
                code = code or 1
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if not finalize_reports(report, folder, create_html=create_html):
            code = code or 1
    print(f"Report: {report_path}; backup: {backup}")
    return code


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except Exception as error:
        print(f"SacreBLEU scoring failed: {error}", file=sys.stderr)
        sys.exit(1)
