"""Inspect server models through a compatible API; optionally load/unload native LM Studio instances."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep

from src.model_settings import fetch_metadata
from src.translation_resume import atomic_text
from translate import request_json
from src.api_connection import (add_connection_arguments, api_connection, api_url,
                                list_openai_models, validate_base_url)


DEFAULT_BASE_URL = "http://127.0.0.1:1234"
DEFAULT_LOAD_SETTINGS = {
    "context_length": 2048,
    "eval_batch_size": 512,
    "flash_attention": True,
    "offload_kv_cache_to_gpu": True,
    "physical_batch_size": 128,
    "parallel": 1,
    "context_checkpoints": 32,
    "lazy_mode": "auto",
    "reasoning_budget_message": "",
    "speculative_draft_mtp": False,
    "speculative_draft_simple": False,
}
INTEGER_SETTINGS = {"context_length", "eval_batch_size", "num_experts", "physical_batch_size", "parallel", "context_checkpoints"}
BOOLEAN_SETTINGS = {"flash_attention", "offload_kv_cache_to_gpu", "speculative_draft_mtp", "speculative_draft_simple"}
STRING_SETTINGS = {"lazy_mode", "reasoning_budget_message"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    with atomic_text(Path(path)) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError("load_settings must be a dictionary")
    unknown = set(settings) - INTEGER_SETTINGS - BOOLEAN_SETTINGS - STRING_SETTINGS
    if unknown:
        raise ValueError(f"Unsupported REST load settings: {sorted(unknown)}. Supported: {sorted(INTEGER_SETTINGS | BOOLEAN_SETTINGS | STRING_SETTINGS)}")
    for key, value in settings.items():
        if key in INTEGER_SETTINGS and (type(value) is not int or value < (0 if key == "context_checkpoints" else 1)):
            raise ValueError(f"{key} must be a positive integer")
        if key in BOOLEAN_SETTINGS and type(value) is not bool:
            raise ValueError(f"{key} must be True or False")
        if key in STRING_SETTINGS and not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        if key == "lazy_mode" and value not in ("auto", "on", "off"):
            raise ValueError("lazy_mode must be auto, on or off")
    return dict(settings)


class ModelManager:
    def __init__(self, base_url=DEFAULT_BASE_URL, timeout=300, *, poll_interval=.25):
        if timeout <= 0 or poll_interval < 0:
            raise ValueError("Timeout must be positive and poll_interval nonnegative")
        self.base_url, self.timeout = validate_base_url(base_url), timeout
        self.poll_interval = poll_interval
        self.events = []
        self.owned_instances = set()
        self.pending_model = None

    def list_models(self):
        response = request_json(api_url(self.base_url, "/api/v1/models"), timeout=self.timeout)
        if not isinstance(response, dict) or not isinstance(response.get("models"), list):
            raise RuntimeError("Model management requires LM Studio's native /api/v1/models API")
        return response["models"]

    @staticmethod
    def resolve_model(model, records):
        matches = [record for record in records if model in (
            record.get("key"), record.get("selected_variant"),
            *(instance.get("id") for instance in record.get("loaded_instances", [])))]
        if len(matches) != 1:
            raise ValueError(f"Expected one downloaded model matching {model!r}; found {len(matches)}. Use model_manager.py list for exact IDs.")
        if matches[0].get("type") not in ("llm", "vlm"):
            raise ValueError(f"{model} is not a translation language model")
        return matches[0]

    def settings(self, model):
        # This class manages native instances even when called outside its CLI.
        from src.api_connection import current_connection
        with api_connection("lmstudio", current_connection().api_key_env):
            metadata = fetch_metadata(self.base_url, model, self.timeout)
        if metadata["status"] == "unavailable":
            raise RuntimeError("Could not capture selected model settings: " + "; ".join(metadata["warnings"]))
        return {"captured_at_utc": utc_now(), "requested_model": model, "server": metadata}

    def _post(self, operation, payload):
        event = {"operation": operation, "started_at_utc": utc_now(), "request": payload, "status": "running"}
        self.events.append(event)
        started = monotonic()
        try:
            response = request_json(api_url(self.base_url, f"/api/v1/models/{operation}"), payload, timeout=self.timeout)
            event.update(status="completed", response=response)
            return response
        except BaseException as error:
            event.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            raise
        finally:
            event.update(finished_at_utc=utc_now(), wall_seconds=monotonic() - started)

    def loaded_instances(self):
        return [{"model": record["key"], **instance} for record in self.list_models()
                if record.get("type") in ("llm", "vlm") for instance in record.get("loaded_instances", [])]

    def _wait(self, instance_id, *, loaded):
        deadline = monotonic() + self.timeout
        while True:
            matches = [instance for instance in self.loaded_instances() if instance.get("id") == instance_id]
            if bool(matches) == loaded:
                return matches[0] if loaded else None
            if monotonic() >= deadline:
                raise RuntimeError(f"Timed out waiting for {instance_id} to be {'loaded' if loaded else 'unloaded'}")
            sleep(self.poll_interval)

    def unload(self, instance_id):
        if not any(instance.get("id") == instance_id for instance in self.loaded_instances()):
            self.owned_instances.discard(instance_id)
            return {"instance_id": instance_id, "status": "already_unloaded"}
        print(f"Unloading LM Studio instance: {instance_id}", flush=True)
        response = self._post("unload", {"instance_id": instance_id})
        self._wait(instance_id, loaded=False)
        self.owned_instances.discard(instance_id)
        return {**response, "status": "unloaded"}

    def unload_all(self):
        """Unload language-model instances; embedding models are left alone."""
        instances = self.loaded_instances()
        for instance in instances:
            self.unload(instance["id"])
        return instances

    def cleanup(self):
        """Release instances loaded by this manager, including failed readiness checks."""
        targets = set(self.owned_instances)
        if self.pending_model:
            record = self.resolve_model(self.pending_model, self.list_models())
            targets.update(item["id"] for item in record.get("loaded_instances", []))
        responses = [self.unload(instance_id) for instance_id in sorted(targets)]
        self.pending_model = None
        return responses

    def load(self, model, settings=None, *, replace_loaded=True):
        settings = validate_settings(DEFAULT_LOAD_SETTINGS if settings is None else settings)
        record = self.resolve_model(model, self.list_models())
        maximum = record.get("max_context_length")
        if maximum and settings.get("context_length", 0) > maximum:
            raise ValueError(f"Requested context exceeds {model}'s supported maximum ({maximum})")
        before = self.loaded_instances()
        selected_ids = {item["id"] for item in record.get("loaded_instances", [])}
        removed = [instance for instance in before if replace_loaded or instance["id"] in selected_ids]
        for instance in removed:
            self.unload(instance["id"])
        print(f"Loading LM Studio model: {model}; settings: {json.dumps(settings)}", flush=True)
        self.pending_model = model
        response = self._post("load", {"model": model, **settings, "echo_load_config": True})
        instance_id = response.get("instance_id")
        if isinstance(instance_id, str) and instance_id:
            self.owned_instances.add(instance_id)
        if response.get("status") != "loaded" or not isinstance(instance_id, str) or not instance_id:
            raise RuntimeError(f"LM Studio did not confirm a loaded instance: {response}")
        self._wait(instance_id, loaded=True)
        observed = self.settings(instance_id)
        self.pending_model = None
        return {"requested_model": model, "model_key": record["key"], "instance_id": instance_id,
                "requested_settings": settings, "load_response": response,
                "settings": observed, "unloaded_before_load": removed}


def main(argv=None):
    from src.api_connection import connection_from_cli
    with connection_from_cli(argv):
        return _main(argv)


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_connection_arguments(parser)
    parser.add_argument("action", choices=("list", "settings", "load", "unload"), nargs="?", default="list")
    parser.add_argument("model", nargs="?", help="Downloaded model key for load/settings, exact instance ID for unload")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, help="Also save the response/settings as JSON")
    parser.add_argument("--keep-other-models", action="store_true", help="When loading, unload only existing instances of the selected model")
    for name in sorted(INTEGER_SETTINGS):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in sorted(BOOLEAN_SETTINGS):
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction)
    for name in sorted(STRING_SETTINGS):
        parser.add_argument("--" + name.replace("_", "-"))
    args = parser.parse_args(argv)
    if args.action != "list" and not args.model:
        parser.error("This action requires a model/instance ID")
    if args.provider == "openai" and (args.keep_other_models or any(
            getattr(args, key) is not None for key in INTEGER_SETTINGS | BOOLEAN_SETTINGS | STRING_SETTINGS)):
        parser.error("Native load settings require --provider lmstudio; compatible endpoints do not apply them")
    manager = ModelManager(args.base_url, args.timeout)
    if args.provider == "openai":
        if args.action in {"load", "unload"}:
            parser.error("Loading/unloading is unavailable through OpenAI-compatible endpoints. Use --provider lmstudio for native local management.")
        if args.action == "list":
            result = {"data": list_openai_models(args.base_url, args.timeout)}
        else:
            metadata = fetch_metadata(args.base_url, args.model, args.timeout)
            if metadata["status"] == "unavailable":
                raise RuntimeError("Could not capture selected model metadata: " + "; ".join(metadata["warnings"]))
            result = {"captured_at_utc": utc_now(), "requested_model": args.model,
                      "server": metadata}
    elif args.action == "list":
        result = {"models": manager.list_models()}
    elif args.action == "settings":
        result = manager.settings(args.model)
    elif args.action == "unload":
        result = manager.unload(args.model)
    else:
        settings = {**DEFAULT_LOAD_SETTINGS, **{key: getattr(args, key) for key in INTEGER_SETTINGS | BOOLEAN_SETTINGS | STRING_SETTINGS if getattr(args, key) is not None}}
        result = manager.load(args.model, settings, replace_loaded=not args.keep_other_models)
    if args.output:
        save_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Model management interrupted.", file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
