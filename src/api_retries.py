"""Bounded translation retries and an append-only request attempt journal."""

import json
import math
import os
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from time import perf_counter, sleep
from uuid import uuid4


DEFAULT_RETRY_POLICY = {"max_retries": 2, "backoff_seconds": 1.0, "max_backoff_seconds": 10.0}
NO_RETRIES = {"max_retries": 0, "backoff_seconds": 1.0, "max_backoff_seconds": 10.0}
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}


class APIRequestError(RuntimeError):
    def __init__(self, message, *, status=None, retryable=False, retry_after=None):
        super().__init__(message)
        self.status, self.retryable, self.retry_after = status, retryable, retry_after


def retry_policy(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict) or set(value) - set(DEFAULT_RETRY_POLICY):
        raise ValueError(f"Retry policy must contain only {', '.join(DEFAULT_RETRY_POLICY)}")
    result = {**DEFAULT_RETRY_POLICY, **value}
    if type(result["max_retries"]) is not int or not 0 <= result["max_retries"] <= 10:
        raise ValueError("max_retries must be an integer from 0 to 10")
    for key in ("backoff_seconds", "max_backoff_seconds"):
        if type(result[key]) not in (int, float) or not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f"{key} must be a finite nonnegative number")
    if result["max_backoff_seconds"] > 60:
        raise ValueError("max_backoff_seconds must be at most 60")
    return result


def attempts_path(output):
    return output.with_suffix(".request_attempts.jsonl")


def append_event(path, event):
    """The translation output lock also protects this journal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Repair only a torn final event left by a terminated writer.
    if path.exists():
        with path.open("rb+") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            if size:
                stream.seek(size - 1)
                if stream.read(1) != b"\n":
                    stream.seek(0)
                    content = stream.read()
                    stream.truncate(content.rfind(b"\n") + 1)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def retry_after_seconds(value):
    if value is None:
        return None
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            delay = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0, delay) if math.isfinite(delay) else None


def request_with_retries(transport, url, payload, timeout, policy, *, journal, identifier):
    policy = retry_policy(policy)
    request_id = uuid4().hex
    for index in range(policy["max_retries"] + 1):
        common = {"id": identifier, "request_id": request_id, "attempt": index + 1}
        append_event(journal, {**common, "event": "started", "at_utc": datetime.now(timezone.utc).isoformat(), "retry_policy": policy})
        started = perf_counter()
        try:
            response = transport(url, payload, timeout=timeout)
        except BaseException as error:
            retrying = isinstance(error, APIRequestError) and error.retryable and index < policy["max_retries"]
            append_event(journal, {**common, "event": "finished", "elapsed_seconds": perf_counter() - started,
                                  "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                                  "http_status": getattr(error, "status", None), "error": str(error), "will_retry": retrying})
            if not retrying:
                raise
            delay = min(policy["max_backoff_seconds"], error.retry_after if error.retry_after is not None
                        else policy["backoff_seconds"] * 2 ** index)
            print(f"{identifier}: temporary API error; retry {index + 1}/{policy['max_retries']} in {delay:.2f}s: {error}", flush=True)
            waiting = perf_counter()
            try:
                sleep(delay)
            finally:
                append_event(journal, {**common, "event": "backoff", "planned_seconds": delay,
                                      "elapsed_seconds": perf_counter() - waiting})
        else:
            append_event(journal, {**common, "event": "finished", "status": "success",
                                  "elapsed_seconds": perf_counter() - started, "will_retry": False})
            return response


def attempt_statistics(path):
    """History includes previous invocations; unfinished starts are counted explicitly."""
    if not path.is_file():
        return {}
    starts, finishes, waits = {}, {}, {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            event = json.loads(line.decode("utf-8"))
            key = (event["request_id"], event["attempt"])
            if event["event"] == "started":
                starts[key] = event
            elif event["event"] == "finished":
                finishes[key] = event
            elif event["event"] == "backoff":
                waits[key] = event
    result = {}
    for key, event in starts.items():
        row = result.setdefault(event["id"], {"api_attempts": 0, "automatic_retries": 0,
                              "retry_wait_seconds": 0, "api_request_seconds": 0, "unfinished_api_attempts": 0})
        row["api_attempts"] += 1
        row["automatic_retries"] += event["attempt"] > 1
        row["unfinished_api_attempts"] += key not in finishes
        row["api_request_seconds"] += finishes.get(key, {}).get("elapsed_seconds", 0)
        row["retry_wait_seconds"] += waits.get(key, {}).get("elapsed_seconds", 0)
    return result
