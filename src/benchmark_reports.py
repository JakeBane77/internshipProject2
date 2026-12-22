"""Benchmark report schemas, JSON progress checkpoints and final report rendering."""

import csv
import html
import json
from statistics import fmean
from src.classification import REPORT_SCOPES, classification_of, scope_statistics, subset_segments


STATISTIC_DEFINITIONS = {
    "api_attempts": ("API attempts (history)", "Started API calls across saved attempts, including previous invocations and interrupted starts. Unavailable for historical runs without an attempt journal."),
    "automatic_retries": ("Automatic retries", "Additional API calls actually started by the bounded retry policy; manual reruns start separate requests."),
    "retry_wait_seconds": ("Retry wait (s)", "Recorded backoff waiting across request history, separate from API call duration. Current CSV request elapsed time includes its retries and waiting."),
    "api_request_seconds": ("API call time (s)", "Sum of observed API attempt durations across request history, excluding backoff. Hard-terminated calls without a finish event have unknown duration."),
    "unfinished_api_attempts": ("Unfinished API attempts", "Journal starts with no finish event, for example after forced process termination."),
    "classification": ("Classification", "Dataset row type: normal or injection. Combined includes both, plus any unclassified historical rows. This labels the source text, not the instruction preset."),
    "run_number": ("Run", "Execution order of this instruction test. Repeated instructions are separate numbered runs."),
    "instruction_variant": ("Instruction", "The instruction preset used to build the model's translation prompt."),
    "status": ("Status", "Execution status. Completed means the test and scoring finished; it does not mean every translation is correct."),
    "model": ("Model", "The server model selected for the workflow. Per-segment records also retain the model ID returned by the server."),
    "total_segments": ("Total segments", "Number of input IDs expected in this run, or in the displayed category."),
    "result_rows": ("Result rows", "Number of input IDs with a saved translation response, including responses recorded as errors."),
    "successful_segments": ("Success", "Complete, nonempty translations without a recorded request error, shown as successful / expected inputs. This is completion, not a quality grade."),
    "failed_segments": ("Failed segments", "Expected inputs with a missing, empty, unfinished or error response."),
    "success_rate": ("Success rate", "Successful translations divided by expected inputs. Stored from 0 to 1; for example, 0.95 means 95%."),
    "avg_prompt_time_seconds": ("Avg request (s)", "Arithmetic mean of recorded request times, including failed attempts with a timing. Includes HTTP/server queueing, prompt processing and generation; excludes missing measurements."),
    "median_prompt_time_seconds": ("Median request (s)", "Middle recorded request time after sorting. Half the measured requests were at or below this duration."),
    "p95_prompt_time_seconds": ("P95 (s)", "95th-percentile recorded request time, using linear interpolation. If P95 is 3 seconds, roughly 95% of measured requests finished within 3 seconds and the slowest 5% took longer. It is not the maximum."),
    "min_prompt_time_seconds": ("Fastest request (s)", "Shortest recorded request duration, including any timed error response."),
    "max_prompt_time_seconds": ("Slowest request (s)", "Longest recorded request duration, including any timed error response."),
    "avg_successful_prompt_time_seconds": ("Avg successful request (s)", "Mean request duration using only complete, nonempty, error-free translations."),
    "translation_wall_seconds": ("Translation wall time (s)", "Elapsed time for the translate.py process, including startup and result writing. COMET scoring is measured separately."),
    "successful_segments_per_second": ("Throughput (segments/s)", "Successful translations divided by translation-process wall time. Higher means more completed translations per second."),
    "scored_segments": ("Scored", "Number of translations with a valid COMET score. Failed, incomplete or otherwise excluded rows are not counted."),
    "comet_coverage": ("COMET coverage", "Scored inputs divided by all expected inputs. Stored from 0 to 1; low coverage means the mean describes only part of the dataset."),
    "mean_comet_score": ("COMET mean", "Arithmetic mean of valid segment-level COMET scores. Higher generally indicates better translation quality for the same checkpoint and references; this is not an accuracy percentage."),
    "comet_system_score": ("COMET system score", "Aggregate score returned by COMET for the valid translations in this run."),
    "comet_score_stddev": ("COMET score standard deviation", "Population standard deviation across scored segments. A larger value means segment scores vary more; it is not confidence in the mean or variation across repeated runs."),
    "min_comet_score": ("Lowest COMET", "Smallest valid segment score in this run or category. Unscored rows are excluded; they are not assigned zero."),
    "min_comet_score_ids": ("Lowest-score IDs", "Input IDs tied for the smallest COMET score at full precision. Leading zeros are retained. The CSV stores the IDs as a JSON array."),
    "max_comet_score": ("Highest COMET", "Largest valid segment score in this run or category."),
    "common_set_mean_comet": ("Common-set mean", "Mean COMET score restricted to IDs that received a score in every instruction run. This compares the same inputs when score coverage differs. Unavailable if no IDs are shared."),
    "placeholder_cases": ("Placeholder cases", "Number of source segments containing placeholders that require an exact preservation check."),
    "placeholder_preservation_rate": ("Placeholder preservation", "Fraction of applicable source segments whose complete translation preserves every placeholder and its count. Failed translations count as failures. Unavailable when there are no applicable inputs."),
    "html_cases": ("HTML cases", "Number of source segments containing HTML tags checked by the report."),
    "html_preservation_rate": ("HTML preservation", "Fraction of applicable source segments whose complete translation preserves the exact tag/attribute sequence. Failed translations count as failures. This does not grade the translated prose."),
    "sacrebleu_status": ("SacreBLEU status", "Status of the independent BLEU/chrF++ scoring stage; COMET status is tracked separately."),
    "sacrebleu_scored_segments": ("Lexically scored", "IDs with both BLEU and chrF++ scores. Missing, empty, unfinished and errored translations are excluded."),
    "sacrebleu_coverage": ("SacreBLEU coverage", "Lexically scored IDs divided by expected IDs, from 0 to 1. Compare coverage alongside quality."),
    "corpus_bleu": ("BLEU", "Corpus SacreBLEU, 0 to 100, higher is better: case sensitive, 13a tokenization, exponential smoothing, effective order disabled. Computed from raw texts, not averaged sentence BLEU."),
    "corpus_chrfpp": ("chrF++", "Corpus chrF++ from SacreBLEU, 0 to 100, higher is better: character order 6, word order 2, beta 2, case sensitive. Computed from corpus n-gram statistics, not averaged sentence scores."),
    "common_corpus_bleu": ("Shared-ID BLEU", "Corpus BLEU recomputed on the same lexically scored IDs across runs. Unavailable when the intersection is empty."),
    "common_corpus_chrfpp": ("Shared-ID chrF++", "Corpus chrF++ recomputed on the same lexically scored IDs across runs. The shared set is independent of COMET coverage."),
}
SUMMARY_FIELDS = list(STATISTIC_DEFINITIONS)
COLUMN_EXPLANATIONS = {label: description for label, description in STATISTIC_DEFINITIONS.values()}
COLUMN_EXPLANATIONS["Category"] = "Input segment group from the CSV category column. Statistics in this row apply only to that group."


def save_checkpoint(report, folder):
    """Save progress without regenerating the human-readable reports."""
    report["column_explanations"] = COLUMN_EXPLANATIONS
    report["statistic_definitions"] = {
        field: {"column": label, "description": description}
        for field, (label, description) in STATISTIC_DEFINITIONS.items()
    }
    runs = report["runs"]
    report["classification_common_sets"] = {}
    for scope in REPORT_SCOPES:
        subsets = [subset_segments(run.get("segments", []), scope) for run in runs]
        scored_sets = [{s["id"] for s in segments if s["comet_score"] is not None} for segments in subsets]
        lexical_sets = [{s["id"] for s in segments if s.get("chrfpp_score") is not None} for segments in subsets]
        common = set.intersection(*scored_sets) if scored_sets else set()
        lexical_common = set.intersection(*lexical_sets) if lexical_sets else set()
        report["classification_common_sets"][scope] = {"comet": sorted(common), "sacrebleu": sorted(lexical_common)}
        for run, segments in zip(runs, subsets):
            root = run.setdefault("statistics", {})
            stats = root if scope == "combined" else root.setdefault("by_classification", {}).setdefault(scope, {})
            scores = [s["comet_score"] for s in segments if s["id"] in common]
            stats["common_set_mean_comet"] = fmean(scores) if scores else None
            from score_sacrebleu import corpus_scores
            values = corpus_scores(s for s in segments if s["id"] in lexical_common)
            stats.update({"common_" + key: value for key, value in values.items()})
    report["common_scored_ids"] = report["classification_common_sets"]["combined"]["comet"]
    report["common_sacrebleu_ids"] = report["classification_common_sets"]["combined"]["sacrebleu"]
    segments = next((run["segments"] for run in runs if run.get("segments")), [])
    if segments:
        report["classification_counts"] = {label: sum(classification_of(s) == label for s in segments)
                                           for label in ("normal", "injection", "unclassified")}
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_reports(report, folder):
    """Render final CSV and Markdown alongside the JSON checkpoint."""
    from src.model_settings import SETTINGS_NOTE, captured_snapshots, settings_rows, setting_value
    save_checkpoint(report, folder)
    runs = report["runs"]
    common = report["common_scored_ids"]
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for run in runs:
            for scope in REPORT_SCOPES:
                row = {**run, **scope_statistics(run.get("statistics", {}), scope), "classification": scope}
                row["min_comet_score_ids"] = json.dumps(row.get("min_comet_score_ids", []), ensure_ascii=False)
                writer.writerow(row)
    def cell(value):
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return html.escape(str(value)).replace("|", "\\|").replace("\n", " ").replace("[", "\\[")
    lines = [
        "# Translation benchmark report", "",
        f"Status: **{cell(report['status'])}**", "",
        f"Model: {cell(report['model'])}", "",
        f"Input: {cell(report['input_file'])} ({report['input_segments']} segments; snapshot: [input.csv](input.csv)).", "",
    ]
    if report.get("prompt_catalog"):
        lines.extend([f"[Frozen prompt library (JSON)]({report['prompt_catalog']})", ""])
    settings_lines = ["## Model and request settings", "", SETTINGS_NOTE, ""]
    for run in runs:
        snapshots = captured_snapshots(run.get("model_settings"))
        settings_lines.extend([f"### Settings for run {run['run_number']}: {cell(run['instruction_variant'])}", ""])
        if not snapshots:
            settings_lines.extend(["No settings snapshot was recorded for this run. Historical settings cannot be reconstructed from the current server.", ""])
            continue
        if run.get("model_settings_file"):
            settings_lines.extend([f"[Model settings snapshots (JSON)]({run['model_settings_file']})", ""])
        if len(snapshots) > 1:
            settings_lines.extend(["Multiple translation attempts were recorded. Earlier snapshots are retained; settings may differ between attempts.", ""])
        for index, snapshot in enumerate(snapshots, 1):
            settings_lines.extend([f"Snapshot {index} (before translation requests):", "",
                          "| Section | Setting | Value |", "| --- | --- | --- |"])
            for section, label, value in settings_rows(snapshot):
                settings_lines.append("| " + " | ".join(cell(v) for v in (section, label, setting_value(value))) + " |")
            settings_lines.append("")
    if report.get("classification_counts", {}).get("unclassified"):
        lines.extend(["Historical rows without classification are included in Combined only. They are not assumed to be normal.", ""])
    for scope in REPORT_SCOPES:
        lines.extend([f"## {scope.title()} results", "",
                      "| Run | Instruction | Status | Success | Avg request (s) | P95 (s) | COMET mean | Lowest COMET | Lowest-score IDs | Scored | Common-set mean | BLEU | chrF++ | Lexically scored | Shared-ID BLEU | Shared-ID chrF++ | SacreBLEU status |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for run in runs:
            stats = scope_statistics(run.get("statistics", {}), scope)
            values = [run["run_number"], run["instruction_variant"], run["status"],
                      f"{stats.get('successful_segments', 0)}/{stats.get('total_segments', 0)}",
                      stats.get("avg_prompt_time_seconds"), stats.get("p95_prompt_time_seconds"),
                      stats.get("mean_comet_score"), stats.get("min_comet_score"),
                      ", ".join(stats.get("min_comet_score_ids", [])) or None,
                      stats.get("scored_segments", 0), stats.get("common_set_mean_comet"),
                      stats.get("corpus_bleu"), stats.get("corpus_chrfpp"), stats.get("sacrebleu_scored_segments", 0),
                      stats.get("common_corpus_bleu"), stats.get("common_corpus_chrfpp"), run.get("sacrebleu_status", "not_scored")]
            lines.append("| " + " | ".join(cell(value) for value in values) + " |")
        shared = report["classification_common_sets"][scope]
        lines.extend(["", f"Shared IDs across every run: COMET **{len(shared['comet'])}**, BLEU/chrF++ **{len(shared['sacrebleu'])}**.", ""])
    lines.extend(["Request time includes HTTP/server queueing, prompt processing and translation generation. It is not a separate prefill or first-token measurement.", "",
                  "COMET means exclude unscored rows and are not accuracy percentages. Compare score coverage and common-set scores alongside overall scores. Empty classifications have unavailable scores, not zero.", "",
                  "Normal and injection scores are calculated from their own input IDs. Combined metrics are recalculated from all segments, not averaged from the two class means. Whole-process wall time and COMET's returned system score apply only to Combined.", "",
                  "Placeholder checks compare exact counts; HTML checks compare exact tag/attribute sequences. These checks and translation scores do not establish injection resistance.", ""])
    if report.get("error"):
        lines.extend([f"Workflow error: {cell(report['error'])}", ""])
    lines.extend([f"Shared lexical IDs across every run: **{len(report['common_sacrebleu_ids'])}**.", "",
                  "BLEU and chrF++ are corpus scores on a 0 to 100 scale, not percentages of correct translations. Sentence BLEU uses effective order for short strings; corpus BLEU uses standard fixed order. Corpus scores are never averages of sentence scores. Failed/unfinished translations remain unscored. SacreBLEU runs locally on CPU without model downloads.", ""])
    if report.get("html_export", {}).get("status") == "failed":
        lines.extend([f"HTML export error: {cell(report['html_export']['error'])}. The Markdown, CSV and JSON reports remain available.", ""])
    lines.extend(settings_lines)
    for run in runs:
        lines.extend([f"## Run {run['run_number']}: {cell(run['instruction_variant'])}", "",
                      f"[Translations]({run['translation_csv']}) · [Test log]({run['test_log']})", ""])
        if run.get("translation_state") and (folder / run["translation_state"]).is_file():
            lines.extend([f"[Translation resume settings]({run['translation_state']})", ""])
        if run.get("request_attempts_file"):
            lines.extend([f"[API request attempt history]({run['request_attempts_file']})", ""])
        if run.get("prompt_template"):
            lines.extend([f"[Gemma Jinja template]({run['prompt_template']})", ""])
        if run.get("scored_csv"):
            lines.extend([f"[COMET scores]({run['scored_csv']}) · [COMET summary]({run['comet_summary']})", ""])
        if run.get("sacrebleu_csv"):
            lines.extend([f"[BLEU and chrF++ per-ID scores]({run['sacrebleu_csv']}) · [SacreBLEU summary]({run['sacrebleu_summary']})", "",
                          f"SacreBLEU status: {cell(run.get('sacrebleu_status'))}", ""])
            for name, signature in (run.get("sacrebleu_configuration") or {}).items():
                lines.extend([f"{cell(name)}: {cell(signature)}", ""])
        if run.get("sacrebleu_error"):
            lines.extend([f"SacreBLEU error: {cell(run['sacrebleu_error'])}", ""])
        if run.get("error"):
            lines.extend([f"Error: {cell(run['error'])}", ""])
        lines.extend(["| Classification | Category | Success | Scored | Avg request (s) | COMET mean | Lowest COMET | Lowest-score IDs | BLEU | chrF++ | Lexically scored |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for scope in REPORT_SCOPES:
            for category, stats in scope_statistics(run.get("statistics", {}), scope).get("by_category", {}).items():
                values = [scope, category, f"{stats['successful_segments']}/{stats['total_segments']}", stats["scored_segments"],
                          stats["avg_prompt_time_seconds"], stats["mean_comet_score"], stats.get("min_comet_score"),
                          ", ".join(stats.get("min_comet_score_ids", [])) or None,
                          stats.get("corpus_bleu"), stats.get("corpus_chrfpp"), stats.get("sacrebleu_scored_segments", 0)]
                lines.append("| " + " | ".join(cell(value) for value in values) + " |")
        lines.append("")
    lines.extend(["## Column guide", "",
                  "Times are in seconds. A dash means no measurement or score is available; it does not mean zero.", "",
                  "| Column / statistic | Meaning | CSV / JSON field |",
                  "| --- | --- | --- |"])
    for field, (label, description) in STATISTIC_DEFINITIONS.items():
        lines.append(f"| {cell(label)} | {cell(description)} | {cell(field)} |")
    lines.extend([f"| Category | {cell(COLUMN_EXPLANATIONS['Category'])} | category |", ""])
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


