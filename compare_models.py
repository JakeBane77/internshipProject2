"""Compare saved benchmark results across models and prompts in an offline HTML report."""

import argparse
import csv
import hashlib
import itertools
import json
import shutil
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from urllib.parse import quote

from src.comparison_report import render_comparison
from src.comparison_heatmaps import build_heatmaps
from src.classification import REPORT_SCOPES, classification_of, subset_segments
from src.benchmark_runtime import discover_workflows
from translate import read_examples
from run_benchmark import collect_statistics


ROOT = Path(__file__).resolve().parent
SUMMARY_FIELDS = [
    "api_attempts", "automatic_retries", "retry_wait_seconds", "api_request_seconds", "unfinished_api_attempts",
    "classification", "group", "model", "instruction_variant", "instruction_sha256", "run_number", "workflow", "status",
    "total_segments", "successful_segments", "failed_segments", "scored_segments",
    "comet_coverage", "mean_comet_score", "common_scored_segments", "common_set_mean_comet",
    "quality_rank", "min_comet_score", "min_comet_score_ids", "avg_prompt_time_seconds",
    "median_prompt_time_seconds", "p95_prompt_time_seconds", "translation_wall_seconds",
    "placeholder_preservation_rate", "html_preservation_rate",
    "sacrebleu_status", "sacrebleu_scored_segments", "sacrebleu_coverage", "corpus_bleu", "corpus_chrfpp",
    "common_corpus_bleu", "common_corpus_chrfpp", "lexical_common_scored_segments", "bleu_rank", "chrfpp_rank",
]


def local_artifact(folder, name):
    """Reports may reference files only inside their own workflow folder."""
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Artifact outside workflow folder: {name}")
    return path


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict) or not report.get("model") or not isinstance(report.get("runs"), list):
        raise ValueError(f"Invalid run_benchmark report: {path}")
    return report


def select_reports(results_dir, requested=None, all_runs=False):
    """Explicit selections are retained; discovery selects the latest workflow per model."""
    if requested:
        requested = [path.expanduser() for path in requested]
        paths = [path / "report.json" if path.is_dir() else path for path in requested]
    else:
        paths = discover_workflows(results_dir)
    paths = sorted({path.expanduser().resolve() for path in paths})
    if not paths:
        raise ValueError("No run_benchmark reports found. Use --input PATH ... or --results-dir DIR.")
    reports = [(path, read_report(path)) for path in paths]
    if not requested and not all_runs:
        latest = {}
        for path, report in reports:
            key = (report.get("created_at_utc", ""), path.stat().st_mtime_ns)
            if report["model"] not in latest or key > latest[report["model"]][0]:
                latest[report["model"]] = (key, path, report)
        reports = [(path, report) for _, path, report in latest.values()]
    return sorted(reports, key=lambda item: (item[1]["model"], str(item[0])))


def checkpoint_identity(summary, model):
    """Hub revisions remain comparable even when their cache paths differ."""
    checkpoint = str(summary.get("checkpoint", "")).replace("\\", "/")
    if "/snapshots/" in checkpoint:
        return model + "@" + checkpoint.split("/snapshots/", 1)[1].split("/", 1)[0]
    return checkpoint or model


def compare_group(group, members, notices, *, prompts=False):
    """Compute shared-set ranks; paired comparisons are retained for model view."""
    metric_key = "prompt_statistics" if prompts else "statistics"
    identity_key = "instruction_sha256" if prompts else "model"
    scored = [entry for entry in members if entry["statistics"]["scored_segments"]]
    if len({entry["checkpoint_identity"] for entry in scored}) > 1:
        raise ValueError(f"{group['id']}: different COMET checkpoint revisions/paths; compare these reports separately.")
    score_maps = {entry["id"]: {segment["id"]: segment["comet_score"] for segment in entry["segments"]
                               if segment["comet_score"] is not None} for entry in scored}
    common = set.intersection(*(set(scores) for scores in score_maps.values())) if score_maps else set()
    group["common_scored_ids"] = sorted(common)
    group["scored_models"] = len({entry["model"] for entry in scored})
    group["scored_prompts"] = len({entry["instruction_sha256"] for entry in scored})
    distinct = len({entry[identity_key] for entry in scored})
    for entry in members:
        scores = score_maps.get(entry["id"], {})
        entry.setdefault(metric_key, {}).update(
            common_scored_segments=len(common) if scores else 0,
            common_set_mean_comet=fmean(scores[key] for key in common) if scores and common else None,
            quality_rank=None,
        )
    if distinct >= 2 and common:
        for entry in scored:
            value = entry[metric_key]["common_set_mean_comet"]
            entry[metric_key]["quality_rank"] = 1 + sum(other[metric_key]["common_set_mean_comet"] > value for other in scored)
    elif distinct >= 2:
        notices.append(f"{group['id']}: scored entries have no shared scored IDs; quality rankings are unavailable.")
    pairs = []
    for first, second in itertools.combinations([] if prompts else scored, 2):
        if first[identity_key] == second[identity_key]:
            continue
        a, b = score_maps[first["id"]], score_maps[second["id"]]
        shared = sorted(a.keys() & b.keys())
        deltas = [{"id": identifier, "score_a": a[identifier], "score_b": b[identifier],
                   "delta_a_minus_b": a[identifier] - b[identifier]} for identifier in shared]
        pairs.append({"group": group["id"], "entry_a": first["id"], "entry_b": second["id"],
                      "model_a": first["model"], "model_b": second["model"],
                      "instruction_a": first["instruction_variant"], "instruction_b": second["instruction_variant"],
                      "instruction_sha256_a": first["instruction_sha256"], "instruction_sha256_b": second["instruction_sha256"],
                      "shared_segments": len(shared),
                      "mean_a": fmean(a[key] for key in shared) if shared else None,
                      "mean_b": fmean(b[key] for key in shared) if shared else None,
                      "mean_delta": fmean(row["delta_a_minus_b"] for row in deltas) if deltas else None,
                      "wins_a": sum(row["delta_a_minus_b"] > 0 for row in deltas),
                      "wins_b": sum(row["delta_a_minus_b"] < 0 for row in deltas),
                      "ties": sum(row["delta_a_minus_b"] == 0 for row in deltas), "segments": deltas})
    compare_lexical(group, members, pairs, notices, metric_key=metric_key, identity_key=identity_key, make_pairs=not prompts)
    return pairs


def compare_lexical(group, members, pairs, notices, *, metric_key, identity_key, make_pairs=True):
    """Independent coverage and corpus aggregation for each lexical comparison."""
    from score_sacrebleu import corpus_scores
    scored = [entry for entry in members if entry["statistics"].get("sacrebleu_scored_segments")]
    configs = {json.dumps(entry.get("sacrebleu_configuration"), sort_keys=True) for entry in scored}
    compatible = len(configs) <= 1
    maps = {entry["id"]: {s["id"]: s for s in entry["segments"] if s.get("chrfpp_score") is not None} for entry in scored}
    common = set.intersection(*(set(rows) for rows in maps.values())) if maps and compatible else set()
    group["common_sacrebleu_ids"] = sorted(common)
    group["sacrebleu_configuration"] = scored[0].get("sacrebleu_configuration") if scored and compatible else None
    if not compatible:
        notices.append(f"{group['id']}: different SacreBLEU signatures; shared lexical scores, ranks and paired comparisons are unavailable.")
    distinct = len({entry[identity_key] for entry in scored})
    for entry in members:
        values = corpus_scores(maps[entry["id"]][key] for key in sorted(common)) if common and entry["id"] in maps else corpus_scores([])
        entry.setdefault(metric_key, {}).update({"common_" + key: value for key, value in values.items()},
                                               lexical_common_scored_segments=len(common) if entry["id"] in maps else 0,
                                               bleu_rank=None, chrfpp_rank=None)
    for metric, rank in (("common_corpus_bleu", "bleu_rank"), ("common_corpus_chrfpp", "chrfpp_rank")):
        if distinct >= 2 and common:
            for entry in scored:
                entry[metric_key][rank] = 1 + sum(other[metric_key][metric] > entry[metric_key][metric] for other in scored)
    if not compatible or not make_pairs:
        return
    for first, second in itertools.combinations(scored, 2):
        if first[identity_key] == second[identity_key]:
            continue
        pair = next((pair for pair in pairs if pair["entry_a"] == first["id"] and pair["entry_b"] == second["id"]), None)
        if pair is None:
            pair = {"group": group["id"], "entry_a": first["id"], "entry_b": second["id"],
                    **{f"{name}_{side}": entry[name] for side, entry in (("a", first), ("b", second))
                       for name in ("model", "instruction_sha256")},
                    "instruction_a": first["instruction_variant"], "instruction_b": second["instruction_variant"],
                    "shared_segments": 0, "mean_a": None, "mean_b": None, "mean_delta": None,
                    "wins_a": 0, "wins_b": 0, "ties": 0, "segments": []}
            pairs.append(pair)
        a, b = maps[first["id"]], maps[second["id"]]
        shared = sorted(a.keys() & b.keys())
        values_a, values_b = corpus_scores(a[key] for key in shared), corpus_scores(b[key] for key in shared)
        pair["lexical_shared_ids"] = shared
        pair["lexical_scores"] = {metric: {"score_a": values_a[metric], "score_b": values_b[metric],
                                                 "delta_a_minus_b": values_a[metric] - values_b[metric] if shared else None}
                                  for metric in ("corpus_bleu", "corpus_chrfpp")}


def prompt_comparisons(entries, notices):
    cohorts, groups = {}, []
    for entry in entries:
        entry["prompt_group"] = None
        entry["prompt_statistics"] = {"common_scored_segments": 0, "common_set_mean_comet": None, "quality_rank": None}
        identity = {**entry["comparison_settings"], "model": entry["model"],
                    "prompt_format": entry.get("prompt_format"), "prompt_template_sha256": entry.get("prompt_template_sha256")}
        cohorts.setdefault(json.dumps(identity, sort_keys=True), (identity, []))[1].append(entry)
    for identity, members in cohorts.values():
        revisions = {entry["checkpoint_identity"] for entry in members if entry["statistics"]["scored_segments"]}
        partitions = {}
        for entry in members:
            # Unknown checkpoints on unscored runs can join a cohort with one known revision.
            revision = next(iter(revisions), None) if len(revisions) <= 1 else entry["checkpoint_identity"] if entry["statistics"]["scored_segments"] else None
            partitions.setdefault(revision, []).append(entry)
        if len(revisions) > 1:
            notices.append(f"{identity['model']}: prompt comparisons are separated by COMET checkpoint revision/path.")
        for revision, comparable in partitions.items():
            definitions = {entry["instruction_sha256"] for entry in comparable}
            if len(definitions) < 2:
                continue
            group = {"id": f"P{len(groups) + 1:02}", **identity, "checkpoint_identity": revision,
                     "entry_ids": [entry["id"] for entry in comparable], "prompt_count": len(definitions)}
            for entry in comparable:
                entry["prompt_group"] = group["id"]
            compare_group(group, comparable, notices, prompts=True)
            groups.append(group)
    if not groups:
        notices.append("No model has two different compatible prompt definitions; the prompt-comparison view is unavailable.")
    return groups


def build_comparison(reports):
    entries, groups, notices, sources = [], {}, [], []
    for source_index, (path, report) in enumerate(reports, 1):
        folder = path.parent
        snapshot = folder / "input.csv"
        inputs = read_examples(snapshot)
        snapshot_hash = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        if report.get("input_sha256") and report["input_sha256"] != snapshot_hash:
            raise ValueError(f"Input snapshot hash mismatch: {snapshot}")
        if report.get("input_segments") != len(inputs):
            raise ValueError(f"Input count mismatch: {path}")
        if report.get("prompt_template"):
            template = local_artifact(folder, report["prompt_template"])
            if hashlib.sha256(template.read_bytes()).hexdigest() != report.get("prompt_template_sha256"):
                raise ValueError(f"Prompt template hash mismatch: {template}")
        if report.get("prompt_catalog"):
            catalog = local_artifact(folder, report["prompt_catalog"])
            if hashlib.sha256(catalog.read_bytes()).hexdigest() != report.get("prompt_catalog_sha256"):
                raise ValueError(f"Prompt library hash mismatch: {catalog}")
        canonical = [{**{key: row.get(key, "") for key in ("id", "category", "source", "reference")},
                      "classification": classification_of(row)}
                     for row in sorted(inputs, key=lambda row: row["id"])]
        dataset = hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        sources.append({"path": str(path), "model": report["model"], "status": report.get("status"),
                        "input_sha256": snapshot_hash, "dataset_fingerprint": dataset,
                        "created_at_utc": report.get("created_at_utc"), "source_index": source_index})
        if report.get("status") != "completed":
            notices.append(f"{report['model']} / {folder.name}: workflow status is {report.get('status', 'unknown')}.")
        if report.get("error"):
            notices.append(f"{report['model']}: {report['error']}")
        seen_runs = set()
        for original in report["runs"]:
            run = deepcopy(original)
            if run["run_number"] in seen_runs:
                raise ValueError(f"Duplicate run number in {path}: {run['run_number']}")
            seen_runs.add(run["run_number"])
            for key in ("translation_csv", "translation_state", "model_settings_file", "request_attempts_file", "prompt_template", "scored_csv", "comet_summary", "test_log", "sacrebleu_csv", "sacrebleu_summary"):
                if run.get(key):
                    local_artifact(folder, run[key])
            if run.get("scored_csv") and not local_artifact(folder, run["scored_csv"]).is_file():
                raise ValueError(f"Missing scored CSV in {path}: {run['scored_csv']}")
            collect_statistics(run, inputs, folder)
            prompt = run.get("instruction_text", "")
            if not prompt:
                raise ValueError(f"Missing instruction text in {path}, run {run['run_number']}")
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if run.get("instruction_sha256") and run["instruction_sha256"] != prompt_hash:
                raise ValueError(f"Instruction hash mismatch in {path}, run {run['run_number']}")
            comet_model = report.get("comet_model", "unknown")
            summary = {}
            if run.get("comet_summary"):
                summary = json.loads(local_artifact(folder, run["comet_summary"]).read_text(encoding="utf-8-sig"))
                if summary.get("comet_model") != comet_model:
                    raise ValueError(f"COMET checkpoint name mismatch in {path}")
            settings = {key: report.get(key) for key in ("max_tokens", "temperature", "seed")}
            settings["generation_settings"] = report.get("generation_settings") or None
            identity = {"dataset": dataset, "instruction": run["instruction_variant"],
                        "instruction_sha256": prompt_hash, "comet_model": comet_model, **settings}
            group_key = json.dumps(identity, sort_keys=True)
            group = groups.setdefault(group_key, {"id": f"G{len(groups) + 1:02}", **identity, "entry_ids": []})
            entry_id = f"S{source_index:02}R{run['run_number']:02}"
            group["entry_ids"].append(entry_id)
            entry = {
                "id": entry_id, "group": group["id"], "source_index": source_index,
                "model": report["model"], "instruction_variant": run["instruction_variant"],
                "run_number": run["run_number"], "workflow": folder.name, "status": run.get("status", "unknown"),
                "comet_model": comet_model, "checkpoint_identity": checkpoint_identity(summary, comet_model),
                "comparison_settings": {"dataset": dataset, "comet_model": comet_model, **settings},
                "instruction_sha256": prompt_hash, "instruction_text": prompt,
                "comet_device": run.get("comet_device", report.get("comet_device_requested")),
                "error": run.get("error", ""), "source_report": str(path),
                "statistics": run["statistics"], "segments": run["segments"],
                "sacrebleu_configuration": run.get("sacrebleu_configuration"),
                "sacrebleu_status": run.get("sacrebleu_status", "not_scored"),
                "prompt_format": report.get("prompt_format"), "prompt_template_sha256": report.get("prompt_template_sha256"),
                "model_settings": run.get("model_settings"),
                "classification": "combined",
                "artifacts": {**{key: run[key] for key in ("translation_csv", "translation_state", "model_settings_file", "request_attempts_file", "prompt_template", "scored_csv", "comet_summary", "test_log", "sacrebleu_csv", "sacrebleu_summary") if run.get(key)},
                              **({"prompt_catalog": report["prompt_catalog"]} if report.get("prompt_catalog") else {})},
            }
            if not run["statistics"]["scored_segments"]:
                notices.append(f"{entry['model']} / {entry['instruction_variant']}: no COMET scores; excluded from COMET rankings.")
            if not run["statistics"].get("sacrebleu_scored_segments"):
                notices.append(f"{entry['model']} / {entry['instruction_variant']}: no BLEU/chrF++ scores; run score_sacrebleu.py --workflow {folder.name} to add them.")
            entries.append(entry)
    if not entries:
        raise ValueError("Selected reports contain no instruction runs.")
    if len({entry["model"] for entry in entries}) < 2:
        notices.append("Only one model is present; cross-model quality rankings are unavailable.")
    pairs = []
    for group in groups.values():
        members = [entry for entry in entries if entry["id"] in group["entry_ids"]]
        pairs.extend(compare_group(group, members, notices))
    prompt_groups = prompt_comparisons(entries, notices)
    heatmap_groups = build_heatmaps(entries, notices)
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "sources": sources,
            "groups": list(groups.values()), "entries": entries, "pairs": pairs,
            "prompt_groups": prompt_groups, "heatmap_groups": heatmap_groups, "notices": notices}
    if any(classification_of(s) == "unclassified" for entry in entries for s in entry["segments"]):
        notices.append("Historical rows without classification appear in Combined only. Normal and Injection require labeled input snapshots; no labels are inferred from predictions or ID names.")
    result["classification_views"] = {}
    for scope in ("normal", "injection"):
        scoped_entries = deepcopy(entries)
        scoped_groups, scoped_notices = deepcopy(result["groups"]), []
        for entry in scoped_entries:
            entry["segments"] = subset_segments(entry["segments"], scope)
            entry["statistics"] = entry["statistics"]["by_classification"][scope]
            entry["classification"] = scope
        scoped_pairs = []
        for group in scoped_groups:
            members = [entry for entry in scoped_entries if entry["id"] in group["entry_ids"]]
            scoped_pairs.extend(compare_group(group, members, scoped_notices))
        result["classification_views"][scope] = {
            "classification": scope, "entries": scoped_entries, "groups": scoped_groups, "pairs": scoped_pairs,
            "prompt_groups": prompt_comparisons(scoped_entries, scoped_notices),
            "heatmap_groups": build_heatmaps(scoped_entries, scoped_notices), "notices": scoped_notices,
        }
    return result


def comparison_views(comparison):
    return [(scope, comparison if scope == "combined" else comparison["classification_views"][scope]) for scope in REPORT_SCOPES]



def write_comparison(comparison, output_parent):
    folder = output_parent.resolve() / f"comparison_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    for source in comparison["sources"]:
        origin = Path(source["path"]).parent
        target = folder / "assets" / f"source_{source['source_index']:02}"
        target.mkdir(parents=True)
        names = {"report.json", "report.md", "summary.csv", "input.csv"}
        for entry in comparison["entries"]:
            if entry["source_index"] == source["source_index"]:
                names.update(entry["artifacts"].values())
                entry["report_link"] = f"assets/source_{source['source_index']:02}/report.json"
                entry["artifact_links"] = {
                    label: f"assets/source_{source['source_index']:02}/" + quote(local_artifact(origin, entry["artifacts"][key]).relative_to(origin).as_posix(), safe="/")
                    for key, label in (("translation_csv", "Translations"), ("model_settings_file", "Model settings"), ("request_attempts_file", "API attempts"), ("prompt_template", "Jinja template"), ("scored_csv", "COMET scores"), ("sacrebleu_csv", "BLEU / chrF++ scores"), ("sacrebleu_summary", "SacreBLEU settings"))
                    if entry["artifacts"].get(key) and local_artifact(origin, entry["artifacts"][key]).is_file()
                }
                for view in comparison["classification_views"].values():
                    scoped = next(e for e in view["entries"] if e["id"] == entry["id"])
                    scoped["report_link"], scoped["artifact_links"] = entry["report_link"], entry["artifact_links"]
        for name in sorted(names):
            path = local_artifact(origin, name)
            if path.is_file():
                destination = target / path.relative_to(origin)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for scope, view in comparison_views(comparison):
            for entry in view["entries"]:
                row = {**entry, **entry["statistics"], "classification": scope}
                row["min_comet_score_ids"] = json.dumps(row["min_comet_score_ids"], ensure_ascii=False)
                writer.writerow(row)
    with (folder / "prompt_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for scope, view in comparison_views(comparison):
            for entry in view["entries"]:
                if entry["prompt_group"] is None:
                    continue
                row = {**entry, **entry["statistics"], **entry["prompt_statistics"], "group": entry["prompt_group"], "classification": scope}
                row["min_comet_score_ids"] = json.dumps(row["min_comet_score_ids"], ensure_ascii=False)
                writer.writerow(row)
    with (folder / "heatmaps.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["classification", "cohort", "model", "instruction_variant", "instruction_sha256", "entry_id", "workflow", "run_number",
                  "comet", "comet_shared_ids", "chrfpp", "chrfpp_shared_ids", "bleu", "bleu_shared_ids",
                  "execution_time_seconds", "execution_time_shared_ids"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        entries_by_id = {e["id"]: e for e in comparison["entries"]}
        for scope, view in comparison_views(comparison):
            for group in view["heatmap_groups"]:
                for entry_id in group["entry_ids"]:
                    entry = entries_by_id[entry_id]
                    values = {"classification": scope, "cohort": group["id"], "entry_id": entry_id,
                              **{key: entry[key] for key in ("model", "instruction_variant", "instruction_sha256", "workflow", "run_number")}}
                    for metric, data in group["metrics"].items():
                        value = data["values"][entry_id]
                        values[metric + "_seconds" if metric == "execution_time" else metric] = value
                        values[metric + "_shared_ids"] = len(data["common_ids"]) if value is not None else 0
                    writer.writerow(values)
    segment_fields = ["group", "prompt_group", "entry_id", "model", "instruction_variant", "id", "classification", "category", "successful",
                      "elapsed_seconds", "comet_score", "bleu_score", "chrfpp_score", "translation_error", "comet_error", "sacrebleu_error"]
    with (folder / "segments.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=segment_fields, extrasaction="ignore")
        writer.writeheader()
        for entry in comparison["entries"]:
            for segment in entry["segments"]:
                writer.writerow({**segment, "group": entry["group"], "entry_id": entry["id"],
                                 "prompt_group": entry["prompt_group"],
                                 "model": entry["model"], "instruction_variant": entry["instruction_variant"]})
    (folder / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    destination = folder / "report.html"
    destination.write_text(render_comparison(comparison), encoding="utf-8")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", help="Workflow folders or report.json files; default: latest workflow per model")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results", help="Parent folder for a new timestamped comparison (default: results/)")
    parser.add_argument("--all-runs", action="store_true", help="Include historical workflows during automatic discovery")
    args = parser.parse_args(argv)
    reports = select_reports(args.results_dir, args.input, args.all_runs)
    comparison = build_comparison(reports)
    destination = write_comparison(comparison, args.output_dir)
    print(f"Compared {len(reports)} workflows, {len(comparison['entries'])} instruction runs, {len(comparison['groups'])} model groups, {len(comparison['prompt_groups'])} prompt groups, {len(comparison['heatmap_groups'])} heatmap cohorts.")
    print(f"HTML report: {destination}")
    print(f"Data: {destination.parent / 'summary.csv'}")
    print(f"Prompt data: {destination.parent / 'prompt_summary.csv'}")
    print(f"Heatmap data: {destination.parent / 'heatmaps.csv'}")
    for notice in comparison["notices"]:
        print(f"Note: {notice}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
        sys.exit(1)
