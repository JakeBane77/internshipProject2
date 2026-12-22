"""Shared OpenAI-compatible connection, authentication and model discovery.

Only environment variable names are persisted. Credentials are read when sending
a request and never become part of a command, checkpoint or request payload.
"""

import argparse
import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from src.api_retries import APIRequestError, RETRYABLE_STATUSES, retry_after_seconds


PROVIDERS = ("openai", "lmstudio")
DEFAULT_BASE_URL = "http://127.0.0.1:1234"
DEFAULT_KEY_ENV = "OPENAI_API_KEY"


class SameOriginRedirects(HTTPRedirectHandler):
    """Keep credentials and translation input on the configured server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        def origin(url):
            address = urlsplit(url)
            return address.scheme, address.hostname, address.port or (443 if address.scheme == "https" else 80)
        if origin(req.full_url) != origin(newurl):
            raise APIRequestError("API redirect to a different server was rejected; configure its URL explicitly.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


urlopen = build_opener(SameOriginRedirects()).open


@dataclass(frozen=True)
class Connection:
    provider: str = "openai"
    api_key_env: str = DEFAULT_KEY_ENV


_connection = ContextVar("benchmark_api_connection", default=Connection())


def current_connection():
    return _connection.get()


def validate_key_env(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("API key environment variable must be a variable name, such as OPENAI_API_KEY")
    return name


@contextmanager
def api_connection(provider="openai", api_key_env=DEFAULT_KEY_ENV):
    if provider not in PROVIDERS:
        raise ValueError("Provider must be openai or lmstudio")
    token = _connection.set(Connection(provider, validate_key_env(api_key_env)))
    try:
        yield current_connection()
    finally:
        _connection.reset(token)


def add_connection_arguments(parser, *, provider_default="openai"):
    parser.add_argument("--provider", choices=PROVIDERS, default=provider_default,
                        help="openai: standard inference/model listing; lmstudio: enable native local model management")
    parser.add_argument("--api-key-env", default=DEFAULT_KEY_ENV,
                        help="Environment variable containing the optional API key (default: OPENAI_API_KEY); never pass the key itself")


def connection_from_cli(argv, *, provider_default="openai", key_env_default=DEFAULT_KEY_ENV):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_connection_arguments(parser, provider_default=provider_default)
    parser.set_defaults(api_key_env=key_env_default)
    args, _ = parser.parse_known_args(argv)
    return api_connection(args.provider, args.api_key_env)


def validate_base_url(base_url):
    if not isinstance(base_url, str):
        raise ValueError("Server URL must be an HTTP or HTTPS URL")
    base_url = base_url.strip().rstrip("/")
    address = urlsplit(base_url)
    if (address.scheme not in {"http", "https"} or not address.hostname
            or address.query or address.fragment or address.username is not None or address.password is not None):
        raise ValueError("Server URL must be HTTP or HTTPS without credentials, query or fragment")
    address.port
    return base_url


def api_url(base_url, endpoint):
    """Accept server roots, /v1 API bases and reverse-proxy prefixes."""
    base = validate_base_url(base_url)
    if endpoint.startswith("/v1/") and base.endswith("/v1"):
        return base + endpoint[3:]
    if endpoint.startswith("/api/") and base.endswith("/v1"):
        base = base[:-3]
    return base + endpoint


def redact(value):
    secret = os.environ.get(current_connection().api_key_env, "")
    return str(value).replace(secret, "[redacted]") if secret else str(value)


def request_json(url, payload=None, timeout=300):
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    secret = os.environ.get(current_connection().api_key_env, "")
    if secret:
        if "\r" in secret or "\n" in secret:
            raise ValueError("API key contains an invalid newline")
        headers["Authorization"] = "Bearer " + secret
    request = Request(url, data=body, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            detail = redact(error.read().decode("utf-8", errors="replace"))
        except (OSError, HTTPException) as read_error:
            detail = redact(read_error)
        raise APIRequestError(f"API HTTP {error.code}: {detail}", status=error.code,
                              retryable=error.code in RETRYABLE_STATUSES,
                              retry_after=retry_after_seconds(error.headers.get("Retry-After") if error.headers else None)) from None
    except (OSError, HTTPException) as error:
        raise APIRequestError(f"Cannot reach API at {url}: {redact(error)}", retryable=True) from None


def list_openai_models(base_url, timeout, *, get_json=None):
    """Read the standard catalog, including servers that paginate model listings."""
    get_json = get_json or (lambda url, seconds: request_json(url, timeout=seconds))
    url = api_url(base_url, "/v1/models")
    rows, seen, cursors = [], set(), set()
    while True:
        response = get_json(url, timeout)
        if not isinstance(response, dict) or not isinstance(response.get("data"), list):
            raise ValueError("OpenAI-compatible /models must return a data array")
        for record in response["data"]:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"].strip():
                raise ValueError("Model listing contains a model without a valid id")
            if record["id"] not in seen:
                rows.append(record)
                seen.add(record["id"])
        if not response.get("has_more"):
            return rows
        cursor = response.get("last_id")
        if not isinstance(cursor, str) or not cursor or cursor in cursors:
            raise ValueError("Model listing pagination did not advance")
        cursors.add(cursor)
        url = api_url(base_url, "/v1/models") + "?" + urlencode({"after": cursor})
