"""Capture LM Studio metadata and explicit request settings before translation."""

import json
import math
from datetime import datetime, timezone
from http.client import HTTPException
from urllib.request import urlopen

from src.translation_resume import atomic_text


DEFAULT_GENERATION_SETTINGS = {
    "temperature": 0, "seed": 42, "top_k": 20, "top_p": .85,
    "min_p": .05, "repeat_penalty": 1.05, "presence_penalty": 0, "frequency_penalty": 0,
}
# These are the user's saved GUI defaults. They are declarations, not API overrides.
INHERITED_LM_STUDIO_DEFAULTS = {
    "gpu_offload": "all model layers", "cpu_thread_pool_size": 8, "cpu_threads": 8,
    "unified_kv_cache": True, "keep_model_in_memory": True, "try_mmap": True,
    "rope_frequency_base": "auto", "rope_frequency_scale": "auto",
    "reasoning_budget": 0, "context_overflow_policy": "truncateMiddle",
    "k_cache_quantization": "no override", "v_cache_quantization": "no override",
    "llama_cpp_arguments_override": False, "structured_output": False,
}
INHERITED_SETTINGS_NOTE = "User-declared saved LM Studio defaults. Inherited from the model's saved profile; not applied or verified by this API. GPU layer counts depend on the model."


def generation_settings(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Generation settings must be a JSON object")
    unknown = set(value) - set(DEFAULT_GENERATION_SETTINGS)
    if unknown:
        raise ValueError(f"Unsupported generation settings: {sorted(unknown)}")
    for key, number in value.items():
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number")
        if key in ("seed", "top_k") and (type(number) is not int or number < (1 if key == "top_k" else 0)):
            raise ValueError(f"{key} must be a {'positive' if key == 'top_k' else 'nonnegative'} integer")
        if key in ("top_p", "min_p") and not 0 <= number <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
        if key in ("temperature", "repeat_penalty") and number < 0:
            raise ValueError(f"{key} must be nonnegative")
        if key in ("presence_penalty", "frequency_penalty") and not -2 <= number <= 2:
            raise ValueError(f"{key} must be between -2 and 2")
    return dict(value)


def configured_request_builder(builder, settings):
    """Keep legacy builders intact; explicit profiles are frozen with new requests."""
    settings = generation_settings(settings) if settings is not None else {}
    def request(*args):
        endpoint, payload = builder(*args)
        return endpoint, {**payload, **settings}
    return request


SETTINGS_NOTE = (
    "Request parameters are the values explicitly sent by this script. Omitted sampling parameters "
    "use server defaults, which these metadata endpoints do not expose. Loaded configuration contains "
    "only server-reported values; missing GPU offload, revision, chat-template or active thinking settings "
    "are unavailable, not inferred. A model's maximum context is distinct from its loaded context. "
    "Snapshots describe the server at capture time; changing settings during a run is not monitored."
)


def settings_path(output):
    return output.with_suffix(".model_settings.json")


def _get_json(url, timeout):
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


def fetch_metadata(base_url, model, timeout):
    """Use native v1, falling back to v0 on older servers; never guess a model."""
    warnings = []
    for endpoint, key in (("/api/v1/models", "models"), ("/api/v0/models", "data")):
        try:
            data = _get_json(base_url.rstrip("/") + endpoint, min(timeout, 5))
            models = data.get(key)
            if not isinstance(models, list):
                raise ValueError(f"Response has no {key} list")
            matches = []
            for record in models:
                if not isinstance(record, dict):
                    continue
                instances = record.get("loaded_instances") or []
                aliases = [record.get("id"), record.get("key"), record.get("selected_variant")]
                aliases.extend(instance.get("id") for instance in instances)
                if model in aliases:
                    matches.append(record)
            if len(matches) != 1:
                raise ValueError(f"Expected one exact match for {model}; found {len(matches)}")
            record = matches[0]
            instance = None
            config = {}
            if key == "models":
                instances = record.get("loaded_instances") or []
                exact = [item for item in instances if item.get("id") == model]
                if len(exact) == 1:
                    instance = exact[0]
                elif len(instances) == 1:
                    instance = instances[0]
                if instance is not None:
                    config = instance.get("config") or {}
                    if not isinstance(config, dict):
                        raise ValueError("Loaded configuration is not an object")
                else:
                    warnings.append("No uniquely selected loaded instance; loaded configuration is unavailable.")
            elif record.get("state") == "loaded":
                if record.get("loaded_context_length") is not None:
                    config["context_length"] = record["loaded_context_length"]
            else:
                warnings.append("Selected model is not reported as loaded; configuration is unavailable before auto-loading.")
            return {"status": "captured" if config else "partial", "endpoint": endpoint,
                    "model": record, "selected_instance": instance, "load_settings": config, "warnings": warnings,
                    "inherited_defaults": dict(INHERITED_LM_STUDIO_DEFAULTS), "inherited_defaults_note": INHERITED_SETTINGS_NOTE}
        except (OSError, HTTPException, ValueError, TypeError, AttributeError) as error:
            warnings.append(f"{endpoint}: {error}")
    return {"status": "unavailable", "endpoint": None, "model": {}, "selected_instance": None,
            "load_settings": {}, "warnings": warnings}


def read_settings(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("snapshots"), list):
        raise ValueError(f"Invalid model settings snapshot: {path}")
    if any(not isinstance(item, dict) for item in data["snapshots"]):
        raise ValueError(f"Invalid model settings history: {path}")
    return data


def save_snapshot(output, base_url, model, timeout, prompt_format, variant, endpoint, payload, *, pending_ids=None, retry_settings=None):
    """Append an observation atomically; the caller holds the translation output lock."""
    path = settings_path(output)
    data = read_settings(path) if path.exists() else {"version": 1, "snapshots": []}
    snapshot = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(), "requested_model": model,
        "base_url": base_url, "prompt_format": prompt_format, "instruction_variant": variant,
        "request_timeout_seconds": timeout,
        "pending_ids": list(pending_ids or []),
        "retry_policy": retry_settings,
        "request": {"endpoint": endpoint, "parameters": {key: value for key, value in payload.items()
                                                          if key not in ("prompt", "messages", "input")}},
        "server": fetch_metadata(base_url, model, timeout), "note": SETTINGS_NOTE,
    }
    data["snapshots"].append(snapshot)
    with atomic_text(path) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Model settings saved before translation: {path} (metadata: {snapshot['server']['status']})", flush=True)
    return snapshot


def settings_rows(snapshot):
    """Shared human-readable rows for benchmark and cross-model reports."""
    server = snapshot.get("server", {})
    model = server.get("model", {})
    instance = server.get("selected_instance") or {}
    rows = [("Capture", "Captured at (UTC)", snapshot.get("captured_at_utc")),
            ("Capture", "Metadata status", server.get("status")),
            ("Capture", "Metadata endpoint", server.get("endpoint")),
            ("Capture", "Pending IDs at capture", snapshot.get("pending_ids")),
            ("Model", "Requested model", snapshot.get("requested_model"))]
    for label, key, legacy in (("Name", "display_name", None), ("Model key", "key", "id"),
                               ("Architecture", "architecture", "arch"), ("Quantization", "quantization", None),
                               ("Format", "format", "compatibility_type"), ("Parameters", "params_string", None),
                               ("Size (bytes)", "size_bytes", None), ("Maximum context length", "max_context_length", None)):
        value = model.get(key, model.get(legacy) if legacy else None)
        rows.append(("Model", label, value))
    rows.extend([("Loaded instance", "Instance ID", instance.get("id")),
                 ("Loaded instance", "Engine", instance.get("engine"))])
    rows.extend(("Load configuration", key, value) for key, value in server.get("load_settings", {}).items())
    if server.get("inherited_defaults"):
        rows.append(("Saved GUI defaults (declared)", "Status", server.get("inherited_defaults_note")))
        rows.extend(("Saved GUI defaults (declared)", key, value) for key, value in server["inherited_defaults"].items())
    rows.extend([("Request", "Endpoint", snapshot.get("request", {}).get("endpoint")),
                 ("Request", "Prompt format", snapshot.get("prompt_format")),
                 ("Request", "Instruction", snapshot.get("instruction_variant")),
                 ("Request", "HTTP timeout (s)", snapshot.get("request_timeout_seconds"))])
    rows.extend(("Request parameter", key, value) for key, value in snapshot.get("request", {}).get("parameters", {}).items())
    rows.extend(("Retry policy", key, value) for key, value in (snapshot.get("retry_policy") or {}).items())
    for warning in server.get("warnings", []):
        rows.append(("Capture", "Notice", warning))
    return rows


def setting_value(value):
    if value is None:
        return "Unavailable / not reported"
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)
