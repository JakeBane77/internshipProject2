"""Benchmark and compare configured models/datasets; optionally manage native LM Studio loads."""

import argparse
import csv
import json
import math
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import compare_models
import prompts
import run_benchmark
import score_workflow
import translate
from model_manager import DEFAULT_BASE_URL, DEFAULT_LOAD_SETTINGS, ModelManager, save_json, utc_now, validate_settings
from src.benchmark_reports import save_checkpoint
from src.model_settings import DEFAULT_GENERATION_SETTINGS, generation_settings
from src.model_settings import OPENAI_GENERATION_SETTINGS
from src.api_connection import (add_connection_arguments, api_connection, validate_base_url, validate_key_env)
from src.translation_resume import completed, file_hash, output_lock, read_checkpoint
from src.api_retries import DEFAULT_RETRY_POLICY, NO_RETRIES, retry_policy


ROOT = Path(__file__).resolve().parent

DEFAULT_CONFIG = ROOT / "benchmark_config.json"
BENCHMARK_SETTINGS = {
    "max_tokens": 512,
    "timeout": 300,
    "comet_model": "Unbabel/wmt22-comet-da",
    "comet_device": "cpu",
    "comet_batch_size": 4,
    "offline": False,
    "html_enabled": True,
}


def session_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Path outside automation session: {name}")
    return path


def load_config(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate configuration key: {key}")
            result[key] = value
        return result
    document = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    allowed = {"version", "models", "datasets", "instructions", "load_settings", "generation_settings",
               "benchmark", "base_url", "unload_existing_models", "continue_on_error", "retry_policy", "provider", "api_key_env"}
    if not isinstance(document, dict) or set(document) - allowed:
        raise ValueError("Config must be a JSON object with supported experiment keys")
    if type(document.get("version", 1)) is not int or document.get("version", 1) != 1:
        raise ValueError("Unsupported experiment configuration version")
    for key in ("models", "datasets"):
        if not isinstance(document.get(key), list) or not document[key]:
            raise ValueError(f"Config {key} must be a nonempty list")
    for key in ("unload_existing_models", "continue_on_error"):
        if key in document and type(document[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    if not isinstance(document.get("benchmark", {}), dict) or set(document.get("benchmark", {})) - set(BENCHMARK_SETTINGS):
        raise ValueError("Unknown benchmark configuration option")
    return document


def configuration(args):
    config_path = args.config.expanduser().resolve()
    document = load_config(config_path)
    provider = getattr(args, "provider", None) or document.get("provider", "openai")
    if provider not in ("openai", "lmstudio"):
        raise ValueError("Provider must be openai or lmstudio")
    key_env = validate_key_env(getattr(args, "api_key_env", None) or document.get("api_key_env", "OPENAI_API_KEY"))
    if provider == "openai" and args.context_length is not None:
        raise ValueError("--context-length requires --provider lmstudio; compatible servers manage their own load configuration")
    specs = [{"model": spec} if isinstance(spec, str) else deepcopy(spec) for spec in document["models"]]
    for spec in specs:
        if (not isinstance(spec, dict) or not isinstance(spec.get("model"), str) or not spec["model"].strip()
                or set(spec) - {"model", "load_settings", "generation_settings", "instructions", "max_tokens"}):
            raise ValueError("Models must be keys or objects with model/load_settings/generation_settings/instructions/max_tokens")
    if args.models:
        known = {spec["model"]: spec for spec in specs}
        specs = [deepcopy(known.get(model, {"model": model})) for model in args.models]
    dataset_values = args.datasets or document["datasets"]
    datasets = []
    for value in dataset_values:
        if not isinstance(value, (str, Path)):
            raise ValueError("Datasets must be CSV paths")
        path = Path(value).expanduser()
        datasets.append(str((path if args.datasets or path.is_absolute() else config_path.parent / path).resolve()))
    instructions = list(args.instructions) if args.instructions is not None else deepcopy(document.get("instructions", list(prompts.DEFAULT_INSTRUCTIONS)))
    shared_load = validate_settings({**DEFAULT_LOAD_SETTINGS, **document.get("load_settings", {})})
    baseline_generation = DEFAULT_GENERATION_SETTINGS if provider == "lmstudio" else OPENAI_GENERATION_SETTINGS
    shared_generation = generation_settings({**baseline_generation, **document.get("generation_settings", {})})
    network_policy = retry_policy(document.get("retry_policy", DEFAULT_RETRY_POLICY))
    base_url = args.base_url or document.get("base_url", DEFAULT_BASE_URL)
    base_url = validate_base_url(base_url)
    options = {**BENCHMARK_SETTINGS, **document.get("benchmark", {})}
    if isinstance(options["comet_model"], str) and options["comet_model"].endswith(".ckpt"):
        options["comet_model"] = str((config_path.parent / options["comet_model"]).resolve())
    for key in ("max_tokens", "timeout", "comet_model", "comet_device", "comet_batch_size", "offline"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.no_html:
        options["html_enabled"] = False
    for spec in specs:
        spec["load_settings"] = {**shared_load, **spec.get("load_settings", {})}
        if args.context_length is not None:
            spec["load_settings"]["context_length"] = args.context_length
        validate_settings(spec["load_settings"])
        if provider == "openai":
            spec["load_settings"] = {}
        selected = args.instructions if args.instructions is not None else spec.get("instructions", instructions)
        if selected is not None:
            if not isinstance(selected, (list, tuple)) or not selected:
                raise ValueError("Instructions must be a nonempty list, or None for automatic model defaults")
            for name in selected:
                variant, _ = run_benchmark.resolve_instruction(name)
                if (variant == "tildeopen_reference") != translate.is_tildeopen_model(spec["model"]):
                    raise ValueError(f"Instruction {name} is incompatible with {spec['model']}; use a per-model instructions override")
        spec["instructions"] = list(selected) if selected is not None else None
        spec["generation_settings"] = generation_settings({**shared_generation, **spec.get("generation_settings", {})})
        spec["max_tokens"] = args.max_tokens if args.max_tokens is not None else spec.get("max_tokens", options["max_tokens"])
        if spec["max_tokens"] is not None and (type(spec["max_tokens"]) is not int or spec["max_tokens"] <= 0):
            raise ValueError("max_tokens must be a positive integer or None for the model default")
    if not specs or not datasets:
        raise ValueError("Configure at least one model and one dataset")
    if (type(options["timeout"]) not in (int, float) or not math.isfinite(options["timeout"]) or options["timeout"] <= 0
            or type(options["comet_batch_size"]) is not int or options["comet_batch_size"] <= 0
            or (args.limit_rows is not None and args.limit_rows <= 0)):
        raise ValueError("Timeout, COMET batch size and limit-rows must be positive")
    if options["comet_device"] not in ("cpu", "cuda", "auto") or not isinstance(options["comet_model"], str) or not options["comet_model"].strip():
        raise ValueError("Configure a COMET model/checkpoint and comet_device cpu, cuda or auto")
    if type(options["offline"]) is not bool or type(options["html_enabled"]) is not bool:
        raise ValueError("offline and html_enabled must be True or False")
    for path in datasets:
        rows = translate.read_examples(Path(path), require_classification=True)
        if any(not row["reference"].strip() for row in rows):
            raise ValueError(f"Every row needs a Lithuanian reference: {path}")
    return {"models": specs, "datasets": datasets, "instructions": instructions, "benchmark": options,
            "provider": provider, "api_key_env": key_env,
            "model_management": "native" if provider == "lmstudio" else "server_managed",
            "base_url": base_url, "limit_rows": args.limit_rows,
            "retry_policy": network_policy, "config_file": str(config_path), "config_sha256": file_hash(config_path),
            "unload_existing_models": provider == "lmstudio" and document.get("unload_existing_models", True) and not args.keep_other_models,
            "continue_on_error": document.get("continue_on_error", True) and not args.fail_fast}


def new_session(config, output_dir):
    folder = output_dir.resolve() / f"automated_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "inputs").mkdir()
    source_config = Path(config["config_file"])
    (folder / "experiment_config.json").write_bytes(source_config.read_bytes())
    if file_hash(folder / "experiment_config.json") != config["config_sha256"]:
        raise ValueError("Configuration changed while preparing the session")
    datasets = []
    for index, original in enumerate(config["datasets"], 1):
        source = Path(original)
        snapshot = folder / "inputs" / f"{index:02}_{source.name}"
        if config["limit_rows"] is None:
            snapshot.write_bytes(source.read_bytes())
        else:
            rows = translate.read_examples(source, require_classification=True)[:config["limit_rows"]]
            with snapshot.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
        datasets.append({"original": original, "snapshot": snapshot.relative_to(folder).as_posix(), "sha256": file_hash(snapshot)})
    session = {"version": 1, "status": "pending", "created_at_utc": utc_now(), "configuration": config,
               "prompt_module_sha256": file_hash(Path(prompts.__file__)), "datasets": datasets,
               "comparison_dir": str(folder), "jobs": [], "model_events": []}
    prompts.save_catalog(folder / "prompts.json", prompts.CATALOG)
    session.update(prompt_catalog="prompts.json", prompt_catalog_sha256=file_hash(folder / "prompts.json"))
    for spec in config["models"]:
        for dataset in datasets:
            number = len(session["jobs"]) + 1
            session["jobs"].append({"id": f"J{number:03}", "model": spec["model"], "load_settings": spec["load_settings"],
                                    "input": dataset["snapshot"], "input_sha256": dataset["sha256"],
                                    "instructions": spec["instructions"], "max_tokens": spec["max_tokens"],
                                    "generation_settings": spec["generation_settings"],
                                    "workflow_parent": f"workflows/{number:03}", "status": "pending", "attempts": []})
    save_json(folder / "automation.json", session)
    return folder, session


def find_workflow(folder, job):
    if job.get("workflow"):
        path = session_path(folder, job["workflow"])
        if not path.is_file():
            raise ValueError(f"Saved workflow report is missing: {path}")
        return path
    paths = list(session_path(folder, job["workflow_parent"]).glob("tester_*/report.json"))
    if len(paths) > 1:
        raise ValueError(f"More than one workflow for {job['id']}; select its original report in automation.json")
    if paths:
        job["workflow"] = paths[0].relative_to(folder).as_posix()
        return paths[0]
    return None


def translations_complete(path):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    inputs = score_workflow.workflow_inputs(report, path.parent)
    for run in report["runs"]:
        state, fields = run_benchmark.translation_context(report, run, inputs, path.parent)
        rows, repair_tail, _ = read_checkpoint(score_workflow.workflow_path(path.parent, run["translation_csv"]), inputs, state, fields)
        if repair_tail or len(rows) != len(inputs) or not all(completed(row) for row in rows.values()):
            return False
    return True


def benchmark_arguments(session, folder, job, workflow, *, base_url, timeout, translation_only=False):
    options = session["configuration"]["benchmark"]
    connection = ["--provider", session["configuration"].get("provider", "lmstudio"),
                  "--api-key-env", session["configuration"].get("api_key_env", "OPENAI_API_KEY")]
    if workflow:
        return ["--resume", str(workflow), "--base-url", base_url, "--timeout", str(timeout), *connection, *(["--translate-only"] if translation_only else [])]
    command = ["--model", job["model"], "--input", str(session_path(folder, job["input"])),
               "--output-dir", str(session_path(folder, job["workflow_parent"])), "--base-url", base_url,
               "--timeout", str(timeout), "--comet-model", options["comet_model"],
               "--comet-device", options["comet_device"], "--comet-batch-size", str(options["comet_batch_size"])]
    if job["instructions"] is not None:
        command.extend(["--instructions", *job["instructions"]])
    if session.get("prompt_catalog"):
        command.extend(["--prompts-file", str(session_path(folder, session["prompt_catalog"]))])
    if job["max_tokens"] is not None:
        command.extend(["--max-tokens", str(job["max_tokens"])])
    command.extend(["--generation-settings", json.dumps(job.get("generation_settings") or {})])
    command.extend(connection)
    command.extend(["--retry-policy", json.dumps(session["configuration"].get("retry_policy") or NO_RETRIES)])
    if translation_only:
        command.append("--translate-only")
    if options["offline"]:
        command.append("--offline")
    if not options["html_enabled"]:
        command.append("--no-html")
    return command


def run_session(folder, session, *, base_url=None, timeout=None, manager=None, benchmark_runner=None):
    config = session["configuration"]
    with api_connection(config.get("provider", "lmstudio"), config.get("api_key_env", "OPENAI_API_KEY")), run_benchmark.saved_prompt_catalog(session, folder):
        return _run_session(folder, session, base_url=base_url, timeout=timeout, manager=manager, benchmark_runner=benchmark_runner)


def _run_session(folder, session, *, base_url=None, timeout=None, manager=None, benchmark_runner=None):
    # Keep new and resumed sessions self-contained, including older manifests with external destinations.
    session["comparison_dir"] = str(folder.resolve())
    config = session["configuration"]
    base_url = validate_base_url(base_url or config["base_url"])
    timeout = timeout if timeout is not None else config["benchmark"]["timeout"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be a positive finite number")
    native = config.get("provider", "lmstudio") == "lmstudio"
    manager = (manager or ModelManager(base_url, timeout)) if native else None
    benchmark_runner = benchmark_runner or run_benchmark.main
    previous_events = list(session.get("model_events", []))

    def checkpoint():
        session["model_events"] = previous_events + (manager.events if manager else [])
        session["updated_at_utc"] = utc_now()
        save_json(folder / "automation.json", session)

    try:
        if file_hash(Path(prompts.__file__)) != session["prompt_module_sha256"]:
            raise ValueError("prompts.py changed since this automation started; restore it before resuming")
        for dataset in session["datasets"]:
            if file_hash(session_path(folder, dataset["snapshot"])) != dataset["sha256"]:
                raise ValueError(f"Automation input snapshot changed: {dataset['snapshot']}")
        records = None
        for job in session["jobs"]:
            workflow = find_workflow(folder, job)
            if workflow and translations_complete(workflow) and json.loads(workflow.read_text(encoding="utf-8-sig")).get("status") == "completed":
                job["status"] = "completed"
                continue
            job["status"] = "pending"
            if workflow and translations_complete(workflow):
                continue
            if not native:
                continue
            if records is None:
                records = manager.list_models()
            record = manager.resolve_model(job["model"], records)
            validate_settings(job["load_settings"])
            if record.get("max_context_length") and job["load_settings"].get("context_length", 0) > record["max_context_length"]:
                raise ValueError(f"Context exceeds supported maximum for {job['model']}")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        session["status"], session["error"] = "failed", str(error)
        checkpoint()
        print(f"Automation validation failed: {error}", file=sys.stderr, flush=True)
        return 1
    session.pop("error", None)
    session.update(status="running", last_started_at_utc=utc_now())
    checkpoint()
    interrupted, cleanup_failed = False, False
    try:
        batches = {}
        for job in session["jobs"]:
            if job["status"] == "completed":
                print(f"{job['id']}: completed workflow reused ({job['model']}).", flush=True)
                continue
            key = json.dumps({"model": job["model"], "load_settings": job["load_settings"]}, sort_keys=True)
            batches.setdefault(key, []).append(job)
        for jobs in batches.values():
            batch = {"id": f"B{len(session.setdefault('batches', [])) + 1:03}", "model": jobs[0]["model"],
                     "jobs": [job["id"] for job in jobs], "started_at_utc": utc_now(), "status": "loading"}
            session["batches"].append(batch)
            attempts, previous, needs_translation = {}, {}, {}
            for job in jobs:
                previous[job["id"]] = job["attempts"][-1] if job["attempts"] else {}
                attempt = {"started_at_utc": utc_now(), "base_url": base_url, "timeout": timeout, "batch": batch["id"]}
                job["attempts"].append(attempt)
                attempts[job["id"]] = attempt
                workflow = find_workflow(folder, job)
                needs_translation[job["id"]] = not workflow or not translations_complete(workflow)
                job.pop("error", None)
                job.pop("cleanup_error", None)
            receipt, scorable, stop_after_batch = None, [], False
            try:
                checkpoint()
                if native and any(needs_translation.values()):
                    receipt = manager.load(jobs[0]["model"], jobs[0]["load_settings"], replace_loaded=config["unload_existing_models"])
                    receipt_path = folder / "model_management" / f"{batch['id']}.json"
                    save_json(receipt_path, receipt)
                    batch["model_load"] = receipt_path.relative_to(folder).as_posix()
                elif native and any(item.get("model_load") and not item.get("model_unloaded_before_scoring") for item in previous.values()):
                    manager.pending_model = jobs[0]["model"]
                batch["model_management"] = "native" if native else "server_managed"
                batch["status"] = "translating"
                checkpoint()
                for job in jobs:
                    attempt = attempts[job["id"]]
                    workflow = find_workflow(folder, job)
                    if needs_translation[job["id"]]:
                        job["status"] = "translating"
                        if native:
                            attempt["model_load"] = batch["model_load"]
                        attempt["model_management"] = batch["model_management"]
                        checkpoint()
                        print(f"\n{job['id']}/{len(session['jobs'])}: {job['model']} / {job['input']}", flush=True)
                        code = benchmark_runner(benchmark_arguments(session, folder, job, workflow, base_url=base_url,
                                                                   timeout=timeout, translation_only=True))
                        attempt["translation_exit_code"] = code
                        workflow = find_workflow(folder, job)
                        job["status"] = "translated" if code == 0 else "translation_errors"
                    else:
                        code = 0
                        job["status"] = "translated"
                        attempt["translations_reused"] = True
                    if workflow:
                        scorable.append(job)
                    if code == 130:
                        interrupted = True
                        job["status"], attempt["exit_code"] = "interrupted", 130
                        break
                    if code and not config["continue_on_error"]:
                        stop_after_batch = True
                        break
            except KeyboardInterrupt:
                interrupted = True
                batch["status"] = "interrupted"
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                batch["error"] = str(error)
                stop_after_batch = not config["continue_on_error"]
                for job in jobs:
                    if job not in scorable:
                        job["status"], job["error"] = "failed", str(error)
                        attempts[job["id"]]["error"] = str(error)
                print(f"Batch {batch['id']} failed: {error}", file=sys.stderr, flush=True)
            finally:
                try:
                    unloaded = manager.cleanup() if native else []
                except (OSError, RuntimeError, ValueError) as error:
                    cleanup_failed, unloaded = True, []
                    batch["cleanup_error"] = str(error)
                    for job in jobs:
                        job["status"], job["cleanup_error"] = "failed", str(error)
                for job in jobs:
                    attempt = attempts[job["id"]]
                    workflow = find_workflow(folder, job)
                    if native and not cleanup_failed:
                        attempt["model_unloaded_before_scoring"] = True
                    if workflow:
                        report = json.loads(workflow.read_text(encoding="utf-8-sig"))
                        report.setdefault("automation_attempts", []).append({"session": str(folder), "job": job["id"],
                            "batch": batch["id"], "model_load": receipt if needs_translation[job["id"]] else None,
                            "model_management": "native" if native else "server_managed",
                            "unloaded_before_scoring": unloaded, "ready_for_scoring_at_utc": utc_now() if not cleanup_failed else None})
                        save_checkpoint(report, workflow.parent)
                    attempt["finished_at_utc"] = utc_now()
                batch["unloaded_at_utc"] = utc_now() if native and not cleanup_failed else None
                checkpoint()
            if interrupted or cleanup_failed:
                batch["status"] = "interrupted" if interrupted else "failed"
                batch["finished_at_utc"] = utc_now()
                checkpoint()
                break
            batch["status"] = "scoring"
            checkpoint()
            for job in scorable:
                attempt = attempts[job["id"]]
                try:
                    job["status"] = "scoring"
                    checkpoint()
                    workflow = find_workflow(folder, job)
                    code = score_workflow.resume_workflow(workflow, command_runner=run_benchmark.run_command)
                    attempt["exit_code"] = code
                    report = json.loads(workflow.read_text(encoding="utf-8-sig"))
                    job["status"] = "completed" if code == 0 and report.get("status") == "completed" else "partial"
                    if code == 130:
                        interrupted = True
                        job["status"] = "interrupted"
                    elif code:
                        job["error"] = "Scoring incomplete; resume the automation session to retry saved outputs."
                except KeyboardInterrupt:
                    interrupted = True
                    job["status"], attempt["exit_code"] = "interrupted", 130
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                    job["status"], job["error"], attempt["error"] = "failed", str(error), str(error)
                finally:
                    attempt["finished_at_utc"] = utc_now()
                    checkpoint()
                if interrupted or (job["status"] != "completed" and not config["continue_on_error"]):
                    stop_after_batch = True
                    break
            batch["finished_at_utc"] = utc_now()
            batch["status"] = "completed" if all(job["status"] == "completed" for job in jobs) else "partial"
            checkpoint()
            if stop_after_batch:
                break
        if interrupted:
            session["status"] = "interrupted"
            return 130
        paths = [find_workflow(folder, job) for job in session["jobs"]]
        paths = [path for path in paths if path is not None]
        if paths:
            selected = compare_models.select_reports(folder, requested=paths)
            comparison = compare_models.build_comparison(selected)
            comparison["notices"].extend(f"Automation {job['id']} / {job['model']}: {job.get('error', job['status'])}"
                                         for job in session["jobs"] if job["status"] != "completed")
            destination = compare_models.write_comparison(comparison, folder)
            session["comparison_report"] = str(destination)
            print(f"\nAutomation comparison: {destination}", flush=True)
        session["status"] = "completed" if paths and all(job["status"] == "completed" for job in session["jobs"]) else "partial"
        return 0 if session["status"] == "completed" else 1
    except KeyboardInterrupt:
        session["status"] = "interrupted"
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        session["status"], session["error"] = "failed", str(error)
        print(f"Automation failed: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        session["finished_at_utc"] = utc_now()
        checkpoint()


def main(argv=None):
    with prompts.cli_catalog(argv):
        return _main(argv)


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_connection_arguments(parser, provider_default=None)
    parser.set_defaults(api_key_env=None)
    parser.add_argument("--prompts-file", type=Path, help="JSON prompt library; sessions save a frozen copy")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Experiment JSON; relative dataset paths resolve from this file")
    parser.add_argument("--models", nargs="+", help="Override configured server model IDs (downloaded keys in native mode)")
    parser.add_argument("--datasets", nargs="+", type=Path, help="Override configured input CSVs (relative to working directory)")
    parser.add_argument("--instructions", nargs="+", help="Override configured instruction presets")
    parser.add_argument("--base-url")
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--comet-model")
    parser.add_argument("--comet-device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--comet-batch-size", type=int)
    parser.add_argument("--offline", action="store_true", default=None)
    parser.add_argument("--no-html", action="store_true")
    parser.add_argument("--keep-other-models", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--limit-rows", type=int, help="Use only the first N rows of each dataset for a smoke test")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print configuration without server calls or new files")
    parser.add_argument("--resume", type=Path, help="Resume an automation folder or automation.json using its frozen configuration")
    args = parser.parse_args(argv)
    if args.resume:
        supplied = argv if argv is not None else sys.argv[1:]
        allowed = {"--resume", "--base-url", "--timeout", "--api-key-env"}
        if any(item.startswith("--") and item.split("=", 1)[0] not in allowed for item in supplied):
            parser.error("--resume uses the saved configuration; only --base-url, --timeout and --api-key-env may be overridden")
        path = args.resume if args.resume.name == "automation.json" else args.resume / "automation.json"
        folder = path.parent.resolve()
        with output_lock(path):
            session = json.loads(path.read_text(encoding="utf-8-sig"))
            if session.get("version") != 1:
                raise ValueError("Unsupported automation session version")
            if args.api_key_env is not None:
                session["configuration"]["api_key_env"] = validate_key_env(args.api_key_env)
            return run_session(folder, session, base_url=args.base_url, timeout=args.timeout)
    config = configuration(args)
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    folder, session = new_session(config, args.output_dir)
    print(f"Automation session: {folder}", flush=True)
    print("Load policy: server managed; native load/unload settings are not applied." if config["provider"] == "openai" else
          "Load policy: unload existing language models before each load; embeddings are retained." if config["unload_existing_models"] else "Load policy: retain other language models.", flush=True)
    with output_lock(folder / "automation.json"):
        return run_session(folder, session)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Automation interrupted; resume using --resume SESSION_FOLDER.", file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
