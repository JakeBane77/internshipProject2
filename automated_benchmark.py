"""Run configured models/datasets sequentially, unload before scoring, then compare this session."""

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
from src.translation_resume import completed, file_hash, output_lock, read_checkpoint


ROOT = Path(__file__).resolve().parent

# Edit this configuration, or override it with the command-line options below.
MODELS = [
    {"model": "qwen/qwen3-4b-2507", "load_settings": dict(DEFAULT_LOAD_SETTINGS)},
    {"model": "eurollm-9b-instruct@q5_k_m", "load_settings": dict(DEFAULT_LOAD_SETTINGS)},
]
DATASETS = [ROOT / "data" / "movieTest.csv"]
INSTRUCTIONS = list(run_benchmark.DEFAULT_INSTRUCTIONS)
GENERATION_SETTINGS = dict(DEFAULT_GENERATION_SETTINGS)
BENCHMARK_SETTINGS = {
    "max_tokens": 512,
    "timeout": 300,
    "comet_model": "Unbabel/wmt22-comet-da",
    "comet_device": "cpu",
    "comet_batch_size": 4,
    "offline": False,
    "html_enabled": True,
}
BASE_URL = DEFAULT_BASE_URL
UNLOAD_EXISTING_MODELS = True
CONTINUE_ON_ERROR = True


def session_path(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError(f"Path outside automation session: {name}")
    return path


def configuration(args):
    specs = deepcopy(MODELS)
    if args.models:
        known = {spec["model"]: spec for spec in specs}
        specs = [deepcopy(known.get(model, {"model": model, "load_settings": dict(DEFAULT_LOAD_SETTINGS)})) for model in args.models]
    datasets = [str(Path(path).expanduser().resolve()) for path in (args.datasets or DATASETS)]
    instructions = list(args.instructions) if args.instructions is not None else deepcopy(INSTRUCTIONS)
    options = dict(BENCHMARK_SETTINGS)
    for key in ("max_tokens", "timeout", "comet_model", "comet_device", "comet_batch_size", "offline"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if args.no_html:
        options["html_enabled"] = False
    for spec in specs:
        if isinstance(spec, str):
            raise ValueError("MODELS entries must be dictionaries with a model key and optional load_settings/instructions/max_tokens")
        spec["load_settings"] = {**DEFAULT_LOAD_SETTINGS, **spec.get("load_settings", {})}
        if args.context_length is not None:
            spec["load_settings"]["context_length"] = args.context_length
        validate_settings(spec["load_settings"])
        selected = args.instructions if args.instructions is not None else spec.get("instructions", instructions)
        if selected is not None:
            if not isinstance(selected, (list, tuple)) or not selected:
                raise ValueError("Instructions must be a nonempty list, or None for automatic model defaults")
            for name in selected:
                variant, _ = run_benchmark.resolve_instruction(name)
                if (variant == "tildeopen_reference") != translate.is_tildeopen_model(spec["model"]):
                    raise ValueError(f"Instruction {name} is incompatible with {spec['model']}; use a per-model instructions override")
        spec["instructions"] = list(selected) if selected is not None else None
        spec["generation_settings"] = generation_settings({**GENERATION_SETTINGS, **spec.get("generation_settings", {})})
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
            "base_url": args.base_url or BASE_URL, "limit_rows": args.limit_rows,
            "unload_existing_models": UNLOAD_EXISTING_MODELS and not args.keep_other_models,
            "continue_on_error": CONTINUE_ON_ERROR and not args.fail_fast}


def new_session(config, output_dir):
    folder = output_dir.resolve() / f"automated_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "inputs").mkdir()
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


def benchmark_arguments(session, folder, job, workflow, *, base_url, timeout):
    options = session["configuration"]["benchmark"]
    if workflow:
        return ["--resume", str(workflow), "--base-url", base_url, "--timeout", str(timeout)]
    command = ["--model", job["model"], "--input", str(session_path(folder, job["input"])),
               "--output-dir", str(session_path(folder, job["workflow_parent"])), "--base-url", base_url,
               "--timeout", str(timeout), "--comet-model", options["comet_model"],
               "--comet-device", options["comet_device"], "--comet-batch-size", str(options["comet_batch_size"])]
    if job["instructions"] is not None:
        command.extend(["--instructions", *job["instructions"]])
    if job["max_tokens"] is not None:
        command.extend(["--max-tokens", str(job["max_tokens"])])
    command.extend(["--generation-settings", json.dumps(job.get("generation_settings") or {})])
    if options["offline"]:
        command.append("--offline")
    if not options["html_enabled"]:
        command.append("--no-html")
    return command


def run_session(folder, session, *, base_url=None, timeout=None, manager=None, benchmark_runner=None):
    # Keep new and resumed sessions self-contained, including older manifests with external destinations.
    session["comparison_dir"] = str(folder.resolve())
    config = session["configuration"]
    base_url = base_url or config["base_url"]
    timeout = timeout if timeout is not None else config["benchmark"]["timeout"]
    manager = manager or ModelManager(base_url, timeout)
    benchmark_runner = benchmark_runner or run_benchmark.main
    previous_events = list(session.get("model_events", []))

    def checkpoint():
        session["model_events"] = previous_events + manager.events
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
        for job in session["jobs"]:
            workflow = find_workflow(folder, job)
            if job["status"] == "completed":
                print(f"{job['id']}: completed workflow reused ({job['model']}).", flush=True)
                continue
            previous_attempt = job["attempts"][-1] if job["attempts"] else {}
            attempt = {"started_at_utc": utc_now(), "base_url": base_url, "timeout": timeout}
            job["attempts"].append(attempt)
            receipt = None
            job.pop("error", None)
            try:
                job["status"] = "loading"
                checkpoint()
                if not workflow or not translations_complete(workflow):
                    receipt = manager.load(job["model"], job["load_settings"], replace_loaded=config["unload_existing_models"])
                    receipt_path = folder / "model_management" / f"{job['id']}_{len(job['attempts']):03}.json"
                    save_json(receipt_path, receipt)
                    attempt["model_load"] = receipt_path.relative_to(folder).as_posix()
                elif previous_attempt.get("model_load") and not previous_attempt.get("model_unloaded_before_scoring"):
                    # A process killed between translation and the unload hook can leave its instance loaded.
                    manager.pending_model = job["model"]

                def before_scoring(report, workflow_folder):
                    job["workflow"] = (workflow_folder / "report.json").relative_to(folder).as_posix()
                    unloaded = manager.cleanup()
                    attempt["model_unloaded_before_scoring"] = True
                    report.setdefault("automation_attempts", []).append({"session": str(folder), "job": job["id"],
                        "model_load": receipt, "unloaded_before_scoring": unloaded, "ready_for_scoring_at_utc": utc_now()})
                    save_checkpoint(report, workflow_folder)
                    job["status"] = "scoring"
                    checkpoint()

                job["status"] = "translating" if receipt else "scoring"
                checkpoint()
                print(f"\n{job['id']}/{len(session['jobs'])}: {job['model']} / {job['input']}", flush=True)
                code = benchmark_runner(benchmark_arguments(session, folder, job, workflow, base_url=base_url, timeout=timeout), before_scoring=before_scoring)
                attempt["exit_code"] = code
                workflow = find_workflow(folder, job)
                report_status = json.loads(workflow.read_text(encoding="utf-8-sig")).get("status") if workflow else None
                job["status"] = "completed" if code == 0 and report_status == "completed" else "partial"
                if code == 130:
                    raise KeyboardInterrupt
                if code != 0:
                    job["error"] = "Benchmark incomplete; inspect its report/logs, then resume this automation session."
            except KeyboardInterrupt:
                job["status"], attempt["exit_code"] = "interrupted", 130
                interrupted = True
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
                job["status"], job["error"], attempt["error"] = "failed", str(error), str(error)
                print(f"{job['id']} failed: {error}", file=sys.stderr, flush=True)
            finally:
                try:
                    manager.cleanup()
                except (OSError, RuntimeError, ValueError) as error:
                    cleanup_failed = True
                    job["cleanup_error"] = str(error)
                    job["status"] = "failed"
                find_workflow(folder, job)
                attempt["finished_at_utc"] = utc_now()
                checkpoint()
            if interrupted or cleanup_failed or (job["status"] != "completed" and not config["continue_on_error"]):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Downloaded model keys; default: MODELS above")
    parser.add_argument("--datasets", nargs="+", type=Path, help="Input CSVs; default: DATASETS above")
    parser.add_argument("--instructions", nargs="+", help="Instruction presets; default: INSTRUCTIONS above")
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
        allowed = {"--resume", "--base-url", "--timeout"}
        if any(item.startswith("--") and item.split("=", 1)[0] not in allowed for item in supplied):
            parser.error("--resume uses the saved configuration; only --base-url and --timeout may be overridden")
        path = args.resume if args.resume.name == "automation.json" else args.resume / "automation.json"
        folder = path.parent.resolve()
        with output_lock(path):
            session = json.loads(path.read_text(encoding="utf-8-sig"))
            if session.get("version") != 1:
                raise ValueError("Unsupported automation session version")
            return run_session(folder, session, base_url=args.base_url, timeout=args.timeout)
    config = configuration(args)
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0
    folder, session = new_session(config, args.output_dir)
    print(f"Automation session: {folder}", flush=True)
    print("Load policy: unload existing language models before each load; embeddings are retained." if config["unload_existing_models"] else "Load policy: retain other language models.", flush=True)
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
