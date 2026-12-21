"""Human-readable workflow discovery and display-only table formatting."""

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from src.design_system import SCORE_DIGITS, TIME_DIGITS


def friendly_model(identifier):
    name = str(identifier).replace("\\", "/").split("/")[-1]
    name = re.sub(r"@.*$|\.gguf$", "", name, flags=re.I)
    lower = name.lower()
    size = re.search(r"(\d+(?:\.\d+)?)b(?:\b|_)", lower)
    if "eurollm" in lower:
        brand = "EuroLLM"
    elif "qwen" in lower:
        version = re.search(r"qwen[-_]?(\d+(?:\.\d+)?)", lower)
        brand = "Qwen" + (version[1] if version else "")
    elif "translategemma" in lower.replace("-", "").replace("_", ""):
        brand = "TranslateGemma"
    elif "gemma" in lower:
        version = re.search(r"gemma[-_](\d+)[-_]", lower)
        brand = "Gemma" + (" " + version[1] if version else "")
    elif "tildeopen" in lower.replace("-", "").replace("_", ""):
        brand = "TildeOpen"
    else:
        return re.sub(r"[-_]", " ", name).strip() or "Unknown model"
    return brand + (" " + size[1] + "B" if size else "")


def basename(value):
    return str(value).replace("\\", "/").rstrip("/").split("/")[-1]


def status_label(value):
    if value in {"completed", "complete"}:
        return "Completed"
    if value in {"running", "translating", "scoring", "loading"}:
        return "Running"
    if value in {"failed", "translation_failed", "translation_errors"}:
        return "Failed"
    if value in {"partial", "translation_interrupted", "interrupted"}:
        return "Needs attention"
    return str(value or "Unknown").replace("_", " ").capitalize()


@lru_cache(maxsize=256)
def _metadata(filename, modified, size, kind="run"):
    # Current workflow headers precede the large per-segment runs array.
    with Path(filename).open(encoding="utf-8-sig") as stream:
        text = stream.read(256 * 1024)
    fields = {"created_at_utc", "sources", "status"} if kind == "comparison" else {
        "model", "input_file", "status", "created_at_utc", "input_segments", "classification_counts"}
    if size <= 256 * 1024 and kind == "run":
        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError("Not a workflow object")
        return {key: result[key] for key in fields if key in result}
    decoder, position, result = json.JSONDecoder(), 0, {}
    if not text.lstrip().startswith("{"):
        raise ValueError("Not a workflow object")
    position = text.index("{") + 1
    while position < len(text):
        while position < len(text) and text[position] in " \r\n\t,":
            position += 1
        key, position = decoder.raw_decode(text, position)
        if key == "runs" or (kind == "comparison" and key in {"groups", "entries"}):
            break
        position = text.index(":", position) + 1
        while text[position].isspace():
            position += 1
        value, position = decoder.raw_decode(text, position)
        if key in fields:
            result[key] = value
        if kind == "comparison" and key == "sources":
            break
    return result


@dataclass(frozen=True)
class RecentRun:
    report: Path
    model: str
    dataset: str
    status: str
    started: datetime
    segments: int = 0
    origin: Path | None = None
    resumable: bool = True

    @property
    def identity(self):
        return self.origin or self.report

    @property
    def title(self):
        return f"{friendly_model(self.model)} · {self.dataset}"

    @property
    def date_label(self):
        local = self.started.astimezone()
        return f"{local.day} {local:%b}, {local:%H:%M}"

    @property
    def html(self):
        direct = self.report.parent / "report.html"
        if direct.is_file():
            return direct
        return next(iter(sorted(self.report.parent.glob("html_report_*/report.html"), reverse=True)), None)

    @property
    def translations(self):
        return sorted((self.report.parent / "translations").glob("*.csv"))


def _started(raw_date, modified):
    started = datetime.fromisoformat(raw_date.replace("Z", "+00:00")) if raw_date else datetime.fromtimestamp(modified).astimezone()
    return started if started.tzinfo else started.astimezone()


def _run_record(path, *, origin=None, resumable=True):
    stat = path.stat()
    data = _metadata(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if not isinstance(data.get("model"), str):
        raise ValueError("Missing model")
    return RecentRun(path.resolve(), data["model"], dataset_label(origin or path, data.get("input_file", "Unknown dataset")),
                     status_label(data.get("status")), _started(data.get("created_at_utc"), stat.st_mtime),
                     int(data.get("input_segments", 0)), origin, resumable)


def discover_recent_runs(results):
    results = Path(results)
    paths = [*results.glob("tester_*/report.json"), *results.glob("automated_*/workflows/*/tester_*/report.json")]
    records, ignored = [], 0
    for path in paths:
        try:
            records.append(_run_record(path))
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            ignored += 1
    return sorted(records, key=lambda run: run.started, reverse=True), ignored


@dataclass(frozen=True)
class RecentComparison:
    report: Path
    started: datetime
    runs: tuple[RecentRun, ...]
    status: str

    @property
    def models(self):
        return list(dict.fromkeys(friendly_model(run.model) for run in self.runs))

    @property
    def title(self):
        models = self.models
        label = " vs ".join(models[:2])
        if len(models) > 2:
            label += f" +{len(models) - 2}"
        return f"Comparison · {label}"

    @property
    def dataset(self):
        return ", ".join(dict.fromkeys(run.dataset for run in self.runs))

    @property
    def date_label(self):
        local = self.started.astimezone()
        return f"{local.day} {local:%b}, {local:%H:%M}"

    @property
    def html(self):
        path = self.report.parent / "report.html"
        return path if path.is_file() else None

    @property
    def segments(self):
        path = self.report.parent / "segments.csv"
        return path if path.is_file() else None


def discover_recent_comparisons(results, runs):
    """Use saved source references, including portable copies when originals moved."""
    results = Path(results).resolve()
    known = {run.report: run for run in runs}
    by_folder = {}
    for run in runs:
        by_folder.setdefault(run.report.parent.name, []).append(run)
    paths = [*results.glob("comparison_*/comparison.json"),
             *results.glob("automated_*/comparison_*/comparison.json"),
             *results.glob("automated_*/comparison.json")]
    records, ignored = [], 0
    for path in paths:
        try:
            stat = path.stat()
            data = _metadata(str(path), stat.st_mtime_ns, stat.st_size, "comparison")
            sources = data.get("sources")
            if not isinstance(sources, list) or not sources:
                raise ValueError("No comparison sources")
            members, saved_statuses = {}, []
            for index, source in enumerate(sources, 1):
                raw_path = source.get("path")
                if not isinstance(raw_path, str) or not raw_path:
                    raise ValueError("Missing source path")
                origin = Path(raw_path)
                candidates = [origin] if origin.is_absolute() else [results.parent / origin, path.parent / origin, results / origin]
                original = next((candidate.resolve() for candidate in candidates if candidate.is_file()), candidates[0].resolve())
                run = known.get(original)
                if run is None:
                    # Workspace relocation changes roots, but timestamped workflow names survive.
                    parts = raw_path.replace("\\", "/").split("/")
                    folder_name = parts[-2] if len(parts) > 1 else ""
                    matches = by_folder.get(folder_name, [])
                    if len(matches) == 1:
                        run = matches[0]
                if run is None and original.is_file():
                    try:
                        run = _run_record(original)
                    except (OSError, ValueError, TypeError, KeyError, IndexError):
                        pass
                if run is None:
                    source_index = source.get("source_index", index)
                    if not isinstance(source_index, int) or source_index < 1:
                        source_index = index
                    snapshot = path.parent / "assets" / f"source_{source_index:02}" / "report.json"
                    try:
                        run = _run_record(snapshot, origin=original, resumable=False)
                    except (OSError, ValueError, TypeError, KeyError, IndexError):
                        run = RecentRun(original, str(source.get("model") or "Unknown model"), "Unknown dataset",
                                        "Unavailable", _started(source.get("created_at_utc"), stat.st_mtime),
                                        resumable=False)
                members.setdefault(run.identity, run)
                saved_statuses.append(status_label(source["status"]) if source.get("status") else run.status)
            status = "Completed" if (path.parent / "report.html").is_file() and all(
                value == "Completed" for value in saved_statuses) else "Needs attention"
            records.append(RecentComparison(path.resolve(), _started(data.get("created_at_utc"), stat.st_mtime),
                                            tuple(members.values()), status))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            ignored += 1
    return sorted(records, key=lambda record: record.started, reverse=True), ignored


@dataclass(frozen=True)
class RecentAutomation:
    report: Path
    started: datetime
    runs: tuple[RecentRun, ...]
    comparisons: tuple[RecentComparison, ...]
    status: str
    models: tuple[str, ...]
    dataset: str

    @property
    def title(self):
        label = " vs ".join(self.models[:2]) or "Translation session"
        if len(self.models) > 2:
            label += f" +{len(self.models) - 2}"
        return f"Automated · {label}"

    @property
    def date_label(self):
        local = self.started.astimezone()
        return f"{local.day} {local:%b}, {local:%H:%M}"

    @property
    def html(self):
        return next((comparison.html for comparison in self.comparisons if comparison.html), None)

    @property
    def segments(self):
        return next((comparison.segments for comparison in self.comparisons if comparison.segments), None)


@dataclass(frozen=True)
class RecentTranslation:
    report: Path
    run: RecentRun

    @property
    def title(self):
        label = re.sub(r"^\d+_", "", self.report.stem).replace("_", " ")
        return label.capitalize() + " · CSV"

    @property
    def model(self):
        return self.run.model

    @property
    def dataset(self):
        return self.run.dataset

    @property
    def status(self):
        return "Saved"

    @property
    def date_label(self):
        return self.run.date_label


@lru_cache(maxsize=32)
def _automation_metadata(filename, modified, size):
    data = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
    config = data.get("configuration", {})
    return {"status": data.get("status"), "created_at_utc": data.get("created_at_utc"),
            "models": [item.get("model", "Unknown model") for item in config.get("models", [])],
            "datasets": [basename(item.get("original", item.get("snapshot", ""))) for item in data.get("datasets", [])]
                         or [basename(item) for item in config.get("datasets", [])]}


def discover_recent_automations(results, runs, comparisons):
    records, ignored = [], 0
    for path in Path(results).glob("automated_*/automation.json"):
        try:
            path = path.resolve()
            stat = path.stat()
            data = _automation_metadata(str(path), stat.st_mtime_ns, stat.st_size)
            children = tuple(comparison for comparison in comparisons if path.parent in comparison.report.parents)
            members = {run.identity: run for run in runs if path.parent in run.report.parents}
            for comparison in children:
                members.update({run.identity: run for run in comparison.runs})
            models = tuple(dict.fromkeys(friendly_model(model) for model in data["models"])) or tuple(
                dict.fromkeys(friendly_model(run.model) for run in members.values()))
            datasets = ", ".join(dict.fromkeys(data["datasets"])) or ", ".join(
                dict.fromkeys(run.dataset for run in members.values()))
            records.append(RecentAutomation(path, _started(data["created_at_utc"], stat.st_mtime),
                                            tuple(members.values()), children, status_label(data["status"]), models, datasets))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            ignored += 1
    return sorted(records, key=lambda record: record.started, reverse=True), ignored


@lru_cache(maxsize=32)
def _session_datasets(filename, modified, size):
    document = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
    originals = {item.get("snapshot"): item.get("original") for item in document.get("datasets", [])}
    return {str(job.get("workflow", "")).replace("\\", "/"): originals.get(job.get("input")) for job in document.get("jobs", [])}


def dataset_label(report, original):
    if report.parent.parent.parent.name == "workflows":
        session = report.parent.parent.parent.parent
        manifest = session / "automation.json"
        try:
            stat = manifest.stat()
            mapping = _session_datasets(str(manifest.resolve()), stat.st_mtime_ns, stat.st_size)
            mapped = mapping.get(report.relative_to(session).as_posix())
            if mapped:
                return basename(mapped)
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return re.sub(r"^\d+_", "", basename(original))
    return basename(original)


def default_columns(headers):
    if len(headers) <= 8:
        return list(range(len(headers)))
    normalized = [re.sub(r"[^a-z0-9]", "", name.lower()) for name in headers]
    if "source" in normalized and any(name in normalized for name in ("prediction", "translation")):
        preferred = ("source", "prediction", "translation", "cometscore", "bleuscore", "chrfppscore", "elapsedseconds")
        return [normalized.index(name) for name in preferred if name in normalized][:7]
    preferred = ("model", "instructionvariant", "instruction", "status",
                 "cometscore", "cometmean", "meancometscore", "corpusbleu", "bleuscore", "corpuschrfpp", "chrfppscore",
                 "elapsedseconds", "avgrequestseconds", "avgrequests", "success", "classification", "category")
    selected = [normalized.index(name) for name in preferred if name in normalized]
    if not selected:
        selected = [index for index, name in enumerate(normalized) if not any(token in name for token in (
            "sha256", "signature", "checkpoint", "instanceid", "runid", "entryid", "modelsettings")) and name not in {"id", "run", "entry"}]
    return selected[:8] or list(range(min(8, len(headers))))


def column_label(header):
    labels = {"prediction": "Translation", "comet_score": "COMET", "bleu_score": "BLEU", "chrfpp_score": "chrF++",
              "elapsed_seconds": "Request (s)", "instruction_variant": "Prompt", "model": "Model", "id": "ID"}
    return labels.get(header, header.replace("_", " ").capitalize())


def display_cell(header, value):
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", header).lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    if re.search(r"(?:^|_)(?:id|ids|uuid|guid|hash|sha256|signature|fingerprint|key)$", normalized):
        return value
    if header.lower() == "model":
        return friendly_model(value)
    if header.lower() == "status":
        return status_label(value)
    numeric = any(part in header.lower() for part in ("score", "comet", "bleu", "chrf", "second", "time", "request", "rate", "mean", "median", "p95", "throughput", "coverage"))
    if numeric and re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value.strip()):
        number = float(value)
        if math.isfinite(number):
            digits = TIME_DIGITS if any(part in header.lower() for part in ("second", "time", "request")) else SCORE_DIGITS
            return f"{number:.{digits}f}"
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ↵ ")
