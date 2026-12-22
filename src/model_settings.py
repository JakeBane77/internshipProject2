"""Capture compatible/native server metadata and explicit request settings before translation."""

import json
import math
from datetime import datetime, timezone
from http.client import HTTPException

from src.translation_resume import atomic_text
from src.api_connection import api_url, current_connection, list_openai_models, request_json


DEFAULT_GENERATION_SETTINGS = {
    "temperature": 0, "seed": 42, "top_k": 20, "top_p": .85,
    "min_p": .05, "repeat_penalty": 1.05, "presence_penalty": 0, "frequency_penalty": 0,
}
OPENAI_GENERATION_SETTINGS = {
    "temperature": 0, "seed": 42, "top_p": .85,
    "presence_penalty": 0, "frequency_penalty": 0,
}


def default_generation_settings():
    return dict(DEFAULT_GENERATION_SETTINGS if current_connection().provider == "lmstudio" else OPENAI_GENERATION_SETTINGS)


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
    unknown = set(value) - (set(DEFAULT_GENERATION_SETTINGS) | {"max_tokens", "max_completion_tokens", "reasoning_effort"})
    if unknown:
        raise ValueError(f"Unsupported generation settings: {sorted(unknown)}")
    if "max_tokens" in value and value["max_tokens"] is None and not value.get("max_completion_tokens"):
        raise ValueError("Omitting max_tokens requires a positive max_completion_tokens budget")
    for key, number in value.items():
        if number is None:
            continue
        if key == "reasoning_effort":
            if number not in ("none", "minimal", "low", "medium", "high", "xhigh"):
                raise ValueError("Invalid reasoning_effort")
            continue
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError(f"{key} must be a finite number")
        if key in ("max_tokens", "max_completion_tokens") and (type(number) is not int or number <= 0):
            raise ValueError(f"{key} must be a positive integer")
        if key in ("seed", "top_k") and (type(number) is not int or number < (1 if key == "top_k" else 0)):
            raise ValueError(f"{key} must be a {'positive' if key == 'top_k' else 'nonnegative'} integer")
        if key in ("top_p", "min_p") and not 0 <= number <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
        if key in ("temperature", "repeat_penalty") and number < 0:
            raise ValueError(f"{key} must be nonnegative")
        if key in ("presence_penalty", "frequency_penalty") and not -2 <= number <= 2:
            raise ValueError(f"{key} must be between -2 and 2")
    return dict(value)


def effective_token_limit(settings, fallback):
    settings = settings or {}
    return settings.get("max_completion_tokens") or settings.get("max_tokens") or fallback


def configured_request_builder(builder, settings):
    """Keep legacy builders intact; explicit profiles are frozen with new requests."""
    settings = generation_settings(settings) if settings is not None else {}
    def request(*args):
        endpoint, payload = builder(*args)
        payload = {key: value for key, value in {**payload, **settings}.items() if value is not None}
        if payload.get("max_completion_tokens") is not None:
            if endpoint != "/v1/chat/completions":
                raise ValueError("max_completion_tokens applies only to chat completions")
            payload.pop("max_tokens", None)
        return endpoint, payload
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
    return request_json(url, timeout=timeout)


def fetch_metadata(base_url, model, timeout):
    """Query the selected backend's read-only catalog; never guess a model or its settings."""
    if current_connection().provider == "openai":
        try:
            records = list_openai_models(base_url, min(timeout, 5), get_json=_get_json)
            matches = [record for record in records if record["id"] == model]
            if len(matches) != 1:
                raise ValueError(f"Expected one exact catalog match for {model}; found {len(matches)}")
            return {"status": "partial", "endpoint": "/v1/models", "model": matches[0],
                    "selected_instance": None, "load_settings": {},
                    "warnings": ["OpenAI-compatible model listing does not verify loaded configuration or effective sampling settings."]}
        except (OSError, RuntimeError, HTTPException, ValueError, TypeError) as error:
            return {"status": "unavailable", "endpoint": "/v1/models", "model": {},
                    "selected_instance": None, "load_settings": {}, "warnings": [str(error)]}
    warnings = []
    for endpoint, key in (("/api/v1/models", "models"), ("/api/v0/models", "data")):
        try:
            data = _get_json(api_url(base_url, endpoint), min(timeout, 5))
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
        except (OSError, RuntimeError, HTTPException, ValueError, TypeError, AttributeError) as error:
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
        "provider": current_connection().provider, "api_key_env": current_connection().api_key_env,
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
    server = snapshot.get("server") or {}
    model = server.get("model") or {}
    instance = server.get("selected_instance") or {}
    request = snapshot.get("request") or {}
    rows = [("Capture", "Captured at (UTC)", snapshot.get("captured_at_utc")),
            ("Capture", "API backend", snapshot.get("provider", "lmstudio")),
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
    rows.extend(("Load configuration", key, value) for key, value in (server.get("load_settings") or {}).items())
    if server.get("inherited_defaults"):
        rows.append(("Saved GUI defaults (declared)", "Status", server.get("inherited_defaults_note")))
        rows.extend(("Saved GUI defaults (declared)", key, value) for key, value in server["inherited_defaults"].items())
    rows.extend([("Request", "Endpoint", request.get("endpoint")),
                 ("Request", "Prompt format", snapshot.get("prompt_format")),
                 ("Request", "Instruction", snapshot.get("instruction_variant")),
                 ("Request", "HTTP timeout (s)", snapshot.get("request_timeout_seconds"))])
    rows.extend(("Request parameter", key, value) for key, value in (request.get("parameters") or {}).items())
    rows.extend(("Retry policy", key, value) for key, value in (snapshot.get("retry_policy") or {}).items())
    for warning in server.get("warnings") or []:
        rows.append(("Capture", "Notice", warning))
    return rows


def captured_snapshots(settings):
    """Missing/nullable optional history in a report means no recorded captures."""
    return (settings or {}).get("snapshots") or []


def setting_value(value):
    if value is None:
        return "Unavailable / not reported"
    if isinstance(value, (dict, list, bool)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)
