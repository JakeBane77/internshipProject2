"""Workflow-specific desktop controls and validated CLI argument construction."""

import math
import os
import shlex
import json
from dataclasses import dataclass


PRESETS = {
    "Run benchmark": ("run_benchmark.py", "--input", "Grey values use program defaults; edit a field to override it."),
    "Run automated benchmark": ("automated_benchmark.py", "--config", "Choose an experiment and optionally override its datasets, models, and prompts."),
    "Validate experiment (dry run)": ("automated_benchmark.py", "--config", "Validate an experiment without contacting a server or writing results."),
    "Resume benchmark": ("run_benchmark.py", "--resume", "Select a saved workflow folder or report.json to resume."),
    "Resume automated benchmark": ("automated_benchmark.py", "--resume", "Select a session folder or automation.json; saved experiment settings are reused."),
    "Score workflow": ("score_workflow.py", "--workflow", "Select a workflow to score; blank uses the latest workflow."),
    "Compare models": ("compare_models.py", "--input", "Add multiple workflow folders and/or report.json files. Blank discovers workflows."),
    "Export HTML": ("export_html.py", "--input", "Select a report.md; blank exports the latest report."),
    "List models": ("model_manager.py", None, "List the configured server's advertised models; native mode also reports loaded instances."),
    "Model settings": ("model_manager.py", None, "Inspect reported model metadata; native mode additionally exposes loaded configuration."),
    "Load model": ("model_manager.py", None, "Load a downloaded model with the selected load settings."),
    "Unload model": ("model_manager.py", None, "Unload the exact loaded instance ID returned by List models."),
    "List instructions": ("run_benchmark.py", None, "Show the available translation instruction presets."),
}


@dataclass(frozen=True)
class PathControl:
    option: str
    label: str
    file_button: str = ""
    folder_button: str = ""
    pattern: str = "*.*"
    multiple: bool = False


@dataclass(frozen=True)
class ValueControl:
    option: str
    label: str
    kind: str = "text"
    choices: tuple = ()
    required: bool = False


@dataclass(frozen=True)
class FlagControl:
    option: str
    label: str
    opposite: str = ""


@dataclass(frozen=True)
class WorkflowForm:
    run_label: str
    paths: tuple = ()
    values: tuple = ()
    flags: tuple = ()


OUTPUT = PathControl("--output-dir", "Output folder", folder_button="Choose output folder…")
CONFIG = PathControl("--config", "Experiment", "Choose experiment JSON…", pattern="*.json")
PROMPT_LIBRARY = PathControl("--prompts-file", "Prompt library", "Choose prompt library JSON…", pattern="*.json")
WORKFLOW = PathControl("--workflow", "Saved workflow", "Choose report.json…", "Choose workflow folder…", "*.json")
SERVER = (ValueControl("--provider", "API backend", choices=("openai", "lmstudio")),
          ValueControl("--base-url", "Server / API base URL"),
          ValueControl("--api-key-env", "API key environment variable"),
          ValueControl("--timeout", "Request timeout (s)", "positive_number"))
SCORING = (ValueControl("--comet-model", "COMET checkpoint"),
           ValueControl("--comet-device", "Scoring device", choices=("cpu", "cuda", "auto")),
           ValueControl("--comet-batch-size", "Scoring batch size", "positive_int"))
SAMPLING = (ValueControl("--max-tokens", "Output token limit", "positive_int"),
            ValueControl("--instructions", "Instruction presets", "words"))
OFFLINE = FlagControl("--offline", "Offline scoring")
NO_HTML = FlagControl("--no-html", "Skip HTML export")
AUTOMATION_PATHS = (CONFIG, PathControl("--datasets", "Dataset overrides", "Add dataset CSVs…", pattern="*.csv", multiple=True), OUTPUT, PROMPT_LIBRARY)
AUTOMATION_VALUES = (ValueControl("--models", "Model keys", "words"), *SAMPLING,
                     ValueControl("--limit-rows", "First N rows per dataset", "positive_int"),
                     ValueControl("--context-length", "Model context length", "positive_int"), *SERVER, *SCORING)
AUTOMATION_FLAGS = (OFFLINE, NO_HTML, FlagControl("--keep-other-models", "Keep other models loaded"),
                    FlagControl("--fail-fast", "Stop after first error"))
JSON_SETTINGS = (ValueControl("--generation-settings", "Generation settings", "json"),
                 ValueControl("--retry-policy", "API retry policy", "json"))
MANAGER_OUTPUT = PathControl("--output", "Save response", file_button="Save response as JSON…", pattern="*.json")
MODEL_KEY = ValueControl("model", "Model ID / instance ID", required=True)
LOAD_VALUES = (
    ValueControl("--context-length", "Context length", "positive_int"),
    ValueControl("--eval-batch-size", "Evaluation batch size", "positive_int"),
    ValueControl("--physical-batch-size", "Physical batch size", "positive_int"),
    ValueControl("--parallel", "Parallel predictions", "positive_int"),
    ValueControl("--context-checkpoints", "Context checkpoints", "nonnegative_int"),
    ValueControl("--num-experts", "Experts (MoE models)", "positive_int"),
    ValueControl("--lazy-mode", "On-demand loading", choices=("auto", "on", "off")),
    ValueControl("--reasoning-budget-message", "Reasoning budget message"),
)
LOAD_FLAGS = tuple(FlagControl(option, label, "--no-" + option[2:]) for option, label in (
    ("--flash-attention", "Flash Attention"), ("--offload-kv-cache-to-gpu", "Offload KV cache to GPU"),
    ("--speculative-draft-mtp", "Speculative decoding (MTP)"), ("--speculative-draft-simple", "Speculative decoding (simple)")))
MANAGER_ACTIONS = {"List models": "list", "Model settings": "settings", "Load model": "load", "Unload model": "unload"}

WORKFLOW_FORMS = {
    "Run benchmark": WorkflowForm("Run benchmark", (
        PathControl("--input", "Dataset", "Choose dataset CSV…", pattern="*.csv"), OUTPUT, PROMPT_LIBRARY),
        (ValueControl("--model", "Model ID"), *SAMPLING, *SERVER, *SCORING, *JSON_SETTINGS),
        (FlagControl("--translate-only", "Translate only"), OFFLINE, NO_HTML)),
    "Run automated benchmark": WorkflowForm("Run experiment", AUTOMATION_PATHS, AUTOMATION_VALUES,
        (*AUTOMATION_FLAGS, FlagControl("--dry-run", "Validate only (dry run)"))),
    "Validate experiment (dry run)": WorkflowForm("Validate experiment", AUTOMATION_PATHS, AUTOMATION_VALUES, AUTOMATION_FLAGS),
    "Resume benchmark": WorkflowForm("Resume benchmark", (
        PathControl("--resume", "Saved workflow", "Choose report.json…", "Choose workflow folder…", "*.json"),),
        SERVER, (FlagControl("--translate-only", "Translate only"), OFFLINE, NO_HTML,
                 FlagControl("--retry-completed", "Regenerate completed translations"))),
    "Resume automated benchmark": WorkflowForm("Resume experiment", (
        PathControl("--resume", "Saved session", "Choose automation.json…", "Choose session folder…", "*.json"),),
        tuple(control for control in SERVER if control.option != "--provider")),
    "Score workflow": WorkflowForm("Score workflow", (WORKFLOW,), (
        ValueControl("--model", "COMET checkpoint"),
        ValueControl("--device", "Scoring device", choices=("cpu", "cuda", "auto")),
        ValueControl("--batch-size", "Scoring batch size", "positive_int")),
        (FlagControl("--offline", "Offline scoring", "--no-offline"),
         FlagControl("--force", "Rescore existing results"), FlagControl("--html", "Generate HTML report", "--no-html"))),
    "Compare models": WorkflowForm("Compare models", (
        PathControl("--input", "Workflows to compare", "Add report JSON files…", "Add workflow folder…", "*.json", True),
        PathControl("--results-dir", "Discovery folder", folder_button="Choose results folder…"), OUTPUT),
        flags=(FlagControl("--all-runs", "Include historical runs during discovery"),)),
    "Export HTML": WorkflowForm("Export HTML", (
        PathControl("--input", "Markdown report", "Choose report Markdown…", pattern="*.md"), OUTPUT)),
    "List models": WorkflowForm("List models", (
        PathControl("--output", "Save model list", file_button="Save list as JSON…", pattern="*.json"),), SERVER),
    "Model settings": WorkflowForm("Inspect model settings", (MANAGER_OUTPUT,), (MODEL_KEY, *SERVER)),
    "Load model": WorkflowForm("Load model", (MANAGER_OUTPUT,), (MODEL_KEY, *SERVER, *LOAD_VALUES),
        (FlagControl("--keep-other-models", "Keep other models loaded"), *LOAD_FLAGS)),
    "Unload model": WorkflowForm("Unload model", (MANAGER_OUTPUT,), (MODEL_KEY, *SERVER)),
    "List instructions": WorkflowForm("List instructions", (PROMPT_LIBRARY,)),
}


def path_values(value):
    """Keep selected path order and remove duplicates without splitting on spaces."""
    if isinstance(value, (str, os.PathLike)):
        value = [value]
    result, seen = [], set()
    for item in value or ():
        item = str(item).strip()
        key = os.path.normcase(os.path.normpath(item))
        if item and key not in seen:
            result.append(item)
            seen.add(key)
    return result


def workflow_arguments(name, target="", options=None):
    """Return a script name and arguments using only options supported by its CLI."""
    script, primary, _ = PRESETS[name]
    form = WORKFLOW_FORMS[name]
    paths = {control.option: control for control in form.paths}
    values = {control.option: control for control in form.values}
    flags = {control.option: control for control in form.flags}
    options = dict(options or {})
    if target:
        if not primary:
            raise ValueError("This workflow does not accept an input path.")
        if primary in options:
            raise ValueError("Specify the workflow input only once.")
        options[primary] = target
    for control in form.flags:
        if control.opposite and control.opposite in options:
            value = options.pop(control.opposite)
            if not isinstance(value, bool):
                raise ValueError(f"{control.label} must be enabled or disabled.")
            if value:
                if control.option in options and options[control.option] is not None:
                    raise ValueError(f"Choose either {control.option} or {control.opposite}.")
                options[control.option] = False
    unknown = options.keys() - (paths.keys() | values.keys() | flags.keys())
    if unknown:
        raise ValueError(f"Unsupported options for {name}: {', '.join(sorted(unknown))}")
    if name.startswith("Resume ") and not path_values(options.get(primary)):
        raise ValueError("Select the saved workflow or session to resume.")
    arguments = [script]
    if name in {"Load model", "Unload model"}:
        provider = options.get("--provider", "lmstudio")
        if provider == "openai":
            raise ValueError("OpenAI-compatible endpoints do not support loading or unloading. Choose the lmstudio backend for native management.")
    if name in MANAGER_ACTIONS:
        arguments.append(MANAGER_ACTIONS[name])
    elif name == "List instructions":
        arguments.append("--list-instructions")
    elif name == "Validate experiment (dry run)":
        arguments.append("--dry-run")
    for control in form.values:
        if not control.option.startswith("--"):
            value = str(options.get(control.option) or "").strip()
            if not value and control.required:
                raise ValueError(f"Enter {control.label.lower()}.")
            if value:
                arguments.append(value)
    for control in form.paths:
        selected = path_values(options.get(control.option))
        if len(selected) > 1 and not control.multiple:
            raise ValueError(f"{control.label} accepts only one path.")
        if selected:
            arguments += [control.option, *selected]
    for control in form.values:
        if not control.option.startswith("--"):
            continue
        value = options.get(control.option, "")
        if value is None or value == "":
            if control.required:
                raise ValueError(f"Enter {control.label.lower()}.")
            continue
        if control.kind == "words":
            try:
                value = shlex.split(value) if isinstance(value, str) else list(value)
            except ValueError as error:
                raise ValueError(f"{control.label}: {error}") from error
            if value:
                arguments += [control.option, *value]
            continue
        value = str(value).strip()
        if not value:
            if control.required:
                raise ValueError(f"Enter {control.label.lower()}.")
            continue
        if control.choices and value not in control.choices:
            raise ValueError(f"{control.label}: choose {', '.join(control.choices)}.")
        if control.option == "--api-key-env":
            from src.api_connection import validate_key_env
            validate_key_env(value)
        if control.option == "--base-url":
            from src.api_connection import validate_base_url
            validate_base_url(value)
        if control.kind == "json":
            try:
                parsed = json.loads(value)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected a JSON object")
                if control.option == "--generation-settings":
                    from src.model_settings import generation_settings
                    generation_settings(parsed)
                elif control.option == "--retry-policy":
                    from src.api_retries import retry_policy
                    retry_policy(parsed)
                value = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
            except ValueError as error:
                raise ValueError(f"{control.label}: {error}") from error
        if control.kind in {"positive_int", "positive_number", "nonnegative_int"}:
            try:
                number = float(value) if control.kind == "positive_number" else int(value)
                if number < 0 or (number == 0 and control.kind != "nonnegative_int") or not math.isfinite(number):
                    raise ValueError
            except (ValueError, OverflowError) as error:
                expected = "integer" if control.kind == "positive_int" else "number"
                if control.kind == "nonnegative_int":
                    expected = "nonnegative integer"
                else:
                    expected = "positive " + expected
                raise ValueError(f"{control.label} must be a {expected}.") from error
        arguments += [control.option, value] if control.option.startswith("--") else [value]
    for control in form.flags:
        value = options.get(control.option)
        if value is None:
            continue
        if not isinstance(value, bool):
            raise ValueError(f"{control.label} must be enabled or disabled.")
        if value:
            arguments.append(control.option)
        elif control.opposite:
            arguments.append(control.opposite)
    if name in {"Load model", "Unload model"} and "--provider" not in options:
        arguments += ["--provider", "lmstudio"]
    return arguments
