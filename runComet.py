"""Score translation-result CSVs locally with the COMET Python library."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "Unbabel/wmt22-comet-da"
SCORE_FIELDS = ["comet_score", "comet_model", "comet_error"]
REQUIRED_FIELDS = {"id", "model", "source", "prediction", "reference"}


def read_results(path, skip_invalid=False):
    """Validate rows before loading weights; retain excluded rows in the output."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = REQUIRED_FIELDS - set(fields)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
        if len(fields) != len(set(fields)) or set(fields) & set(SCORE_FIELDS):
            raise ValueError(f"{path}: duplicate headers or existing COMET columns.")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no translations to score.")

    seen = set()
    samples, indices, excluded = [], [], {}
    for index, row in enumerate(rows):
        label = f"{path}: row {index + 2}"
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{label}: malformed CSV row.")
        key = (row["model"].strip(), row["id"].strip())
        if all(key):
            if key in seen:
                raise ValueError(f"{label}: duplicate model/id pair: {key!r}")
            seen.add(key)
        reasons = [f"empty {field}" for field in sorted(REQUIRED_FIELDS) if not row[field].strip()]
        if row.get("error", "").strip():
            reasons.append(f"translation error: {row['error']}")
        finish = row.get("finish_reason", "").strip()
        if finish and finish != "stop":
            reasons.append(f"unfinished translation (finish_reason={finish!r})")
        if reasons:
            reason = "; ".join(reasons)
            if not skip_invalid:
                raise ValueError(f"{label}: {reason}. Use --skip-invalid to retain but exclude invalid rows.")
            excluded[index] = reason
            continue
        indices.append(index)
        samples.append({"src": row["source"], "mt": row["prediction"], "ref": row["reference"]})
    if not samples:
        raise ValueError(f"{path}: no valid translations remain after validation.")
    return fields, rows, samples, indices, excluded


def load_evaluator(model_name, requested_device, offline=False):
    """Load a reference-based checkpoint and select a locally available device."""
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import torch
        from comet import download_model, load_from_checkpoint
    except ImportError as error:
        raise RuntimeError(
            f"COMET dependencies could not be imported: {error}. "
            "Install them using .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt"
        ) from error

    device = requested_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation. Use --device cpu or a CUDA-enabled PyTorch build.")
    print(f"COMET model: {model_name}", flush=True)
    print(f"Device: {device}", flush=True)

    candidate = Path(model_name).expanduser()
    if candidate.is_file():
        checkpoint = str(candidate.resolve())
    elif candidate.suffix.lower() == ".ckpt" or candidate.exists():
        raise ValueError(f"Expected a local .ckpt file, not {candidate}.")
    elif offline:
        # COMET's download helper can fall back to a legacy network downloader.
        # Resolve cached Hub files directly to keep offline mode offline.
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(repo_id=model_name, local_files_only=True)
        checkpoint = str(Path(snapshot) / "checkpoints" / "model.ckpt")
    else:
        print("Resolving checkpoint; missing model/tokenizer files will be downloaded and cached.", flush=True)
        checkpoint = download_model(model_name)

    evaluator = load_from_checkpoint(checkpoint, local_files_only=offline)
    if not evaluator.requires_references():
        raise ValueError("Select a reference-based COMET model; this evaluator requires source, prediction, and reference.")
    return evaluator, device, str(Path(checkpoint).resolve())


def group_scores(rows, score_by_index, field):
    groups = defaultdict(lambda: {"total": 0, "scores": []})
    for index, row in enumerate(rows):
        key = row.get(field, "").strip() or "unknown"
        groups[key]["total"] += 1
        if index in score_by_index:
            groups[key]["scores"].append(score_by_index[index])
    return {
        key: {
            "total_segments": group["total"],
            "scored_segments": len(group["scores"]),
            "excluded_segments": group["total"] - len(group["scores"]),
            "mean_score": fmean(group["scores"]) if group["scores"] else None,
        }
        for key, group in sorted(groups.items())
    }


def segment_scores(rows, score_by_index, excluded):
    """Keep every original ID, including exclusions and IDs shared by models."""
    return [
        {
            "id": row["id"],
            "model": row["model"],
            "category": row.get("category", ""),
            "comet_score": score_by_index.get(index),
            "comet_error": excluded.get(index, ""),
        }
        for index, row in enumerate(rows)
    ]


def score_results(evaluator, samples, batch_size, device):
    output = evaluator.predict(
        samples,
        batch_size=batch_size,
        gpus=1 if device == "cuda" else 0,
        accelerator=device,
        num_workers=0,
        length_batching=False,
        progress_bar=True,
    )
    scores = [float(score) for score in output.scores]
    system_score = float(output.system_score)
    if len(scores) != len(samples) or not all(math.isfinite(score) for score in scores):
        raise ValueError("COMET returned missing, non-finite, or mismatched segment scores.")
    if not math.isfinite(system_score):
        raise ValueError("COMET returned a non-finite system score.")
    return scores, system_score


def package_versions():
    versions = {}
    for package in ("unbabel-comet", "torch", "pytorch-lightning", "transformers", "setuptools"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", help="Translation-result CSV(s); defaults to the latest lm_studio CSV")
    parser.add_argument("--output", type=Path, help="New scored CSV path, for a single input only")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Reference-based COMET Hub ID or local .ckpt path")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-invalid", action="store_true", help="Retain failed/incomplete rows with blank scores and an exclusion reason")
    parser.add_argument("--offline", action="store_true", help="Use only cached/local model and tokenizer files")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    inputs = args.input
    if not inputs:
        candidates = [path for path in (ROOT / "results").glob("lm_studio_*.csv") if "_comet" not in path.stem]
        if not candidates:
            parser.error("No translation results found. Specify --input results/FILE.csv.")
        inputs = [max(candidates, key=lambda path: path.stat().st_mtime_ns)]
    if args.output and len(inputs) != 1:
        parser.error("--output requires a single input; use --output-dir for multiple files")
    if len({path.resolve() for path in inputs}) != len(inputs):
        parser.error("The same input file was specified more than once")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    jobs = []
    output_paths = set()
    input_paths = {path.resolve() for path in inputs}
    for path in inputs:
        data = read_results(path, args.skip_invalid)
        output = args.output or args.output_dir / f"{path.stem}_comet_{timestamp}.csv"
        summary_path = output.with_suffix(".summary.json")
        if output.suffix.lower() != ".csv":
            raise ValueError("The scored output must have a .csv extension.")
        for destination in (output, summary_path):
            resolved = destination.resolve()
            if resolved in input_paths or resolved in output_paths or destination.exists():
                raise ValueError(f"Output already exists or conflicts with another file: {destination}")
            output_paths.add(resolved)
        jobs.append((path, output, summary_path, data))

    # Validate every input/output before loading a model or downloading weights.
    evaluator, device, checkpoint = load_evaluator(args.model, args.device, args.offline)
    for path, output, summary_path, data in jobs:
        fields, rows, samples, indices, excluded = data
        print(f"Scoring {len(samples)}/{len(rows)} segments from {path.resolve()}", flush=True)
        scores, system_score = score_results(evaluator, samples, args.batch_size, device)
        score_by_index = dict(zip(indices, scores))
        summary = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_file": str(path.resolve()),
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "scored_file": str(output.resolve()),
            "comet_model": args.model,
            "checkpoint": checkpoint,
            "device": device,
            "batch_size": args.batch_size,
            "num_workers": 0,
            "length_batching": False,
            "python_version": sys.version,
            "package_versions": package_versions(),
            "total_segments": len(rows),
            "scored_segments": len(scores),
            "excluded_segments": len(excluded),
            "system_score": system_score,
            "mean_score": fmean(scores),
            "by_model": group_scores(rows, score_by_index, "model"),
            "by_category": group_scores(rows, score_by_index, "category"),
            "segments": segment_scores(rows, score_by_index, excluded),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields + SCORE_FIELDS)
            writer.writeheader()
            for index, row in enumerate(rows):
                writer.writerow({
                    **row,
                    "comet_score": score_by_index.get(index, ""),
                    "comet_model": args.model,
                    "comet_error": excluded.get(index, ""),
                })
        with summary_path.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"COMET system score: {system_score:.6f}; excluded segments: {len(excluded)}")
        print(f"Scores: {output.resolve()}")
        print(f"Summary: {summary_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Evaluation interrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
