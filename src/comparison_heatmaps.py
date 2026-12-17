"""Model-by-prompt matrices with shared inputs across the complete experiment."""

import json
from collections import defaultdict
from statistics import fmean

from score_sacrebleu import corpus_scores


def build_heatmaps(entries, notices):
    cohorts, result = {}, []
    for entry in entries:
        identity = entry["comparison_settings"]
        cohorts.setdefault(json.dumps(identity, sort_keys=True), (identity, []))[1].append(entry)
    for identity, members in cohorts.values():
        revisions = {e["checkpoint_identity"] for e in members if e["statistics"]["scored_segments"]}
        partitions = defaultdict(list)
        for entry in members:
            revision = (next(iter(revisions), None) if len(revisions) <= 1 else
                        entry["checkpoint_identity"] if entry["statistics"]["scored_segments"] else None)
            partitions[revision].append(entry)
        for revision, comparable in partitions.items():
            group = {"id": f"H{len(result) + 1:02}", **identity, "checkpoint_identity": revision,
                     "entry_ids": [e["id"] for e in comparable],
                     "total_segments": comparable[0]["statistics"]["total_segments"]}
            definitions, by_cell = {}, defaultdict(list)
            for entry in comparable:
                key = entry["instruction_sha256"]
                definitions.setdefault(key, {"sha256": key, "label": entry["instruction_variant"],
                                             "text": entry["instruction_text"]})
                by_cell[(entry["model"], key)].append(entry["id"])
            group["prompts"] = list(definitions.values())
            group["rows"] = []
            for model in sorted({e["model"] for e in comparable}):
                repeats = max(len(by_cell[(model, key)]) for key in definitions)
                for index in range(repeats):
                    group["rows"].append({"model": model, "repeat": index + 1,
                                          "label": model + (f" ({index + 1})" if repeats > 1 else ""),
                                          "cells": {key: by_cell[(model, key)][index] for key in definitions
                                                    if len(by_cell[(model, key)]) > index}})
            group["metrics"] = {}
            for metric, label, field in (("comet", "COMET", "comet_score"),
                                          ("chrfpp", "chrF++", "chrfpp_score"),
                                          ("bleu", "BLEU", "bleu_score"),
                                          ("execution_time", "Average request time (s)", "elapsed_seconds")):
                maps = {e["id"]: {s["id"]: s for s in e["segments"] if s.get(field) is not None
                                  and (metric != "execution_time" or s["successful"])} for e in comparable}
                eligible = [samples for samples in maps.values() if samples]
                shared = set.intersection(*(set(samples) for samples in eligible)) if eligible else set()
                warning = ""
                if metric in ("chrfpp", "bleu"):
                    configs = {json.dumps(e.get("sacrebleu_configuration"), sort_keys=True)
                               for e in comparable if maps[e["id"]]}
                    if len(configs) > 1:
                        shared = set()
                        warning = "Different SacreBLEU signatures; common-set lexical scores are unavailable."
                values = {}
                for entry in comparable:
                    samples = [maps[entry["id"]][key] for key in sorted(shared)] if maps[entry["id"]] else []
                    if metric in ("chrfpp", "bleu"):
                        values[entry["id"]] = corpus_scores(samples)["corpus_" + metric]
                    else:
                        values[entry["id"]] = fmean(s[field] for s in samples) if samples else None
                group["metrics"][metric] = {"label": label, "higher_is_better": metric != "execution_time",
                                             "common_ids": sorted(shared), "eligible_entries": len(eligible),
                                             "values": values, "warning": warning}
                if warning:
                    notices.append(f"{group['id']} / {label}: {warning}")
            result.append(group)
    return result
