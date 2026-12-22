"""Resolve inherited GUI values locally without loading scoring dependencies."""

import ast
import json
import shlex
import prompts
from src.prompt_catalog import load_catalog
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.gui_workflows import WORKFLOW_FORMS


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DefaultHint:
    text: str


@lru_cache(maxsize=None)
def literal_default(module, name):
    """Read literal constants without importing CLI modules such as SacreBLEU."""
    tree = ast.parse((ROOT / module).read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Default {name} is missing from {module}")


def default_text(value, kind="text"):
    if isinstance(value, DefaultHint):
        return value.text
    if value is None:
        return "Automatic"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return shlex.join([str(item) for item in value]) if kind == "words" else "; ".join(str(item) for item in value)
    return str(value) if value != "" else "(empty)"


def _read_document(path):
    status = path.stat()
    return _cached_document(str(path), status.st_mtime_ns, status.st_size)


@lru_cache(maxsize=8)
def _cached_document(filename, modified, size):
    path = Path(filename)
    with path.open(encoding="utf-8-sig") as stream:
        document = json.load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return document


def _path(value, cwd):
    path = Path(value).expanduser()
    return path if path.is_absolute() else cwd / path


def _latest(filename="report.json", by_time=False):
    results = ROOT / "results"
    candidates = [*results.glob(f"tester_*/{filename}"), *results.glob(f"automated_*/workflows/*/tester_*/{filename}")]
    if not candidates:
        return None
    return max(candidates, key=(lambda path: path.stat().st_mtime_ns) if by_time else (lambda path: path.parent.name))


def workflow_defaults(name, options=None, cwd=ROOT):
    options, cwd = options or {}, Path(cwd)
    form = WORKFLOW_FORMS[name]
    baseline = literal_default("automated_benchmark.py", "BENCHMARK_SETTINGS")
    defaults = {control.option: DefaultHint("Not set") for control in (*form.paths, *form.values)}
    defaults.update({control.option: False for control in form.flags})
    defaults.update({"--base-url": "http://127.0.0.1:1234", "--timeout": baseline["timeout"],
                     "--provider": "openai", "--api-key-env": "OPENAI_API_KEY",
                     "--output-dir": str(ROOT / "results"), "--results-dir": str(ROOT / "results")})
    catalog_defaults = list(prompts.DEFAULT_INSTRUCTIONS)
    if any(control.option == "--prompts-file" for control in form.paths):
        catalog_path = _path(options.get("--prompts-file") or prompts.CATALOG_PATH, cwd)
        defaults["--prompts-file"] = str(catalog_path.resolve())
        catalog_defaults = load_catalog(catalog_path)["default_instructions"]
    if name == "Run benchmark":
        instructions = catalog_defaults
        defaults.update({"--input": str(ROOT / "data" / "sample.csv"),
                         "--model": DefaultHint("Automatic: single advertised model"),
                         "--max-tokens": baseline["max_tokens"], "--instructions": instructions,
                         "--generation-settings": literal_default("src/model_settings.py", "DEFAULT_GENERATION_SETTINGS" if options.get("--provider", "openai") == "lmstudio" else "OPENAI_GENERATION_SETTINGS"),
                         "--retry-policy": literal_default("src/api_retries.py", "DEFAULT_RETRY_POLICY")})
        for key in ("comet_model", "comet_device", "comet_batch_size"):
            defaults["--" + key.replace("_", "-")] = baseline[key]
        model = options.get("--model", "")
        if model and "tildeopen" in model.lower().replace("_", "").replace("-", ""):
            defaults["--instructions"] = ["TILDEOPEN_PROMPT_TEMPLATE"]
        elif not model:
            defaults["--instructions"] = DefaultHint("Automatic by model: " + " ".join(instructions))
    elif name in {"Run automated benchmark", "Validate experiment (dry run)"}:
        config_path = _path(options.get("--config") or ROOT / "benchmark_config.json", cwd)
        document = _read_document(config_path)
        benchmark = {**baseline, **document.get("benchmark", {})}
        models = [model if isinstance(model, dict) else {"model": model} for model in document.get("models", [])]
        defaults.update({"--config": str(ROOT / "benchmark_config.json"),
                         "--datasets": [str(_path(value, config_path.parent).resolve()) for value in document.get("datasets", [])],
                         "--models": [model["model"] for model in models],
                         "--base-url": document.get("base_url", defaults["--base-url"]),
                         "--provider": document.get("provider", "openai"),
                         "--api-key-env": document.get("api_key_env", "OPENAI_API_KEY"),
                         "--offline": benchmark["offline"], "--no-html": not benchmark["html_enabled"],
                         "--keep-other-models": not document.get("unload_existing_models", True),
                         "--fail-fast": not document.get("continue_on_error", True),
                         "--limit-rows": DefaultHint("All rows")})
        for key in ("timeout", "max_tokens", "comet_model", "comet_device", "comet_batch_size"):
            value = benchmark[key]
            if key == "comet_model" and str(value).endswith(".ckpt"):
                value = str(_path(value, config_path.parent).resolve())
            defaults["--" + key.replace("_", "-")] = value
        chosen = options.get("--models")
        if chosen:
            chosen = shlex.split(chosen) if isinstance(chosen, str) else chosen
            known = {model["model"]: model for model in models}
            models = [known.get(model, {"model": model}) for model in chosen]
        inherited_instructions = document.get("instructions", catalog_defaults)
        model_values = {
            "--instructions": [model.get("instructions", inherited_instructions) for model in models],
            "--max-tokens": [model.get("max_tokens", benchmark["max_tokens"]) for model in models],
            "--context-length": [{**literal_default("model_manager.py", "DEFAULT_LOAD_SETTINGS"),
                                  **document.get("load_settings", {}), **model.get("load_settings", {})}["context_length"] for model in models],
        }
        for option, values in model_values.items():
            defaults[option] = values[0] if values and all(value == values[0] for value in values) else DefaultHint("Per-model settings")
            if defaults[option] is None:
                defaults[option] = DefaultHint("Automatic by model")
    elif name in {"Resume benchmark", "Resume automated benchmark", "Score workflow"}:
        option = "--workflow" if name == "Score workflow" else "--resume"
        selected = options.get(option)
        path = _path(selected, cwd) if selected else (_latest() if name == "Score workflow" else None)
        if option == "--workflow":
            defaults[option] = str(path.parent) if path else DefaultHint("Latest workflow (none found)")
        else:
            defaults[option] = DefaultHint("Select a saved workflow or session (required)")
        if path:
            filename = "automation.json" if name == "Resume automated benchmark" else "report.json"
            path = path if path.name == filename else path / filename
            document = _read_document(path)
            if name == "Resume automated benchmark":
                config = document.get("configuration", {})
                defaults["--provider"] = config.get("provider", "lmstudio")
                defaults["--api-key-env"] = config.get("api_key_env", "OPENAI_API_KEY")
                defaults["--base-url"] = config.get("base_url", defaults["--base-url"])
                defaults["--timeout"] = config.get("benchmark", {}).get("timeout", baseline["timeout"])
            else:
                defaults["--provider"] = document.get("provider", "lmstudio")
                defaults["--api-key-env"] = document.get("api_key_env", "OPENAI_API_KEY")
                defaults["--base-url"] = document.get("base_url", defaults["--base-url"])
                defaults["--timeout"] = document.get("request_timeout_seconds", baseline["timeout"])
                defaults["--offline"] = document.get("comet_offline", False)
                defaults["--no-html"] = not document.get("html_enabled", True)
                if name == "Score workflow":
                    defaults.update({"--model": document.get("comet_model", baseline["comet_model"]),
                                     "--device": document.get("comet_device_requested", "cpu"),
                                     "--batch-size": document.get("comet_batch_size", 4),
                                     "--html": document.get("html_enabled", True)})
        elif name == "Score workflow":
            defaults.update({"--model": DefaultHint("Saved workflow checkpoint"), "--device": DefaultHint("Saved workflow device"),
                             "--batch-size": DefaultHint("Saved workflow batch size"), "--html": True})
    elif name == "Compare models":
        defaults["--input"] = DefaultHint("Automatic: latest workflow per model")
    elif name == "Export HTML":
        path = _latest("report.md", by_time=True)
        defaults["--input"] = str(path) if path else DefaultHint("Latest report.md (none found)")
        defaults["--output-dir"] = DefaultHint("New html_report_* folder beside the report")
    elif name in {"List models", "Model settings", "Load model", "Unload model"}:
        if name in {"Load model", "Unload model"}:
            defaults["--provider"] = "lmstudio"
        defaults["--output"] = DefaultHint("Terminal only; response is not saved")
        if name != "List models":
            defaults["model"] = DefaultHint("Required: loaded instance ID" if name == "Unload model" else "Required: model key / instance ID")
        if name == "Load model":
            for key, value in literal_default("model_manager.py", "DEFAULT_LOAD_SETTINGS").items():
                defaults["--" + key.replace("_", "-")] = value
            defaults["--num-experts"] = DefaultHint("Model default (MoE only)")
    provider = options.get("--provider") or defaults.get("--provider", "openai")
    if provider == "openai" and "--context-length" in defaults:
        defaults["--context-length"] = DefaultHint("Server managed (LM Studio only)")
    return deepcopy(defaults)
