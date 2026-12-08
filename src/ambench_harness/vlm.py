"""Replaceable, synchronous VLM clients for AM-Bench orchestration."""

from __future__ import annotations

import base64
import binascii
import http.client
import json
import math
from queue import Empty, Queue
import socket
from threading import Thread
from time import monotonic
from typing import Any, Callable
from urllib.parse import urlsplit


_MAX_REQUEST_BYTES = 24_000_000
_MAX_RESPONSE_BYTES = 2_000_000
_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


class VlmError(RuntimeError):
    """A failed model request with a log-safe telemetry event."""

    def __init__(self, code: str, event: dict[str, Any]):
        super().__init__(f"VLM {event['purpose']} failed ({code})")
        self.code = code
        self.event = event


class _RequestError(Exception):
    pass


class VlmClient:
    """Use the native AM-Bench server or an OpenAI-compatible vision endpoint.

    Native planning submits the explicitly requested view, otherwise front,
    wrist, or the first available view. OpenAI planning can submit many views.
    Each view is a raw base64-encoded JPEG or PNG.
    """

    def __init__(
        self,
        url: str,
        *,
        backend: str = "native",
        model: str | None = None,
        timeout_s: float = 30,
        api_key: str | None = None,
    ):
        if backend not in {"native", "openai"}:
            raise ValueError("backend must be native or openai")
        if backend == "openai" and not model:
            raise ValueError("model is required for the openai backend")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")

        endpoint = urlsplit(url)
        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("url must be an HTTP(S) service URL without credentials, query, or fragment")

        self.backend = backend
        self.model = model
        self.timeout_s = timeout_s
        self._connection_class = (
            http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
        )
        self._host = endpoint.hostname
        self._port = endpoint.port
        self._base_path = endpoint.path.rstrip("/")
        self._headers = {"Accept": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    def health(self) -> dict[str, Any]:
        """Return service readiness and reject a different native API."""
        if self.backend == "openai":
            payload, _ = self._call("health", f"{self._openai_base}/models", None, lambda data: data)
            return {"ready": True, "models": payload.get("data", [])}

        def check(payload: dict[str, Any]) -> dict[str, Any]:
            ready = payload.get("ready")
            if type(ready) is not bool:
                raise _RequestError("incompatible_server")
            if ready:
                operations = payload.get("operations")
                if not isinstance(operations, list) or not all(
                    operation in operations for operation in ("plan",)
                ):
                    raise _RequestError("incompatible_server")
            return payload

        payload, _ = self._call("health", f"{self._base_path}/health", None, check)
        return payload

    def decide(
        self, context: dict[str, Any], images: dict[str, str], purpose: str = "plan"
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return a validated `{"tool": name, "args": {...}}` and a call event."""
        started = monotonic()
        tools = context.get("tools")
        if not isinstance(tools, dict) or not tools:
            raise self._failure("invalid_tools", purpose, started)

        def check(payload: dict[str, Any]) -> dict[str, Any]:
            call = payload.get("call") if self.backend == "native" else payload
            if not isinstance(call, dict):
                raise _RequestError("invalid_call")
            tool = call.get("tool")
            args = call.get("args")
            if not isinstance(tool, str) or tool not in tools or not isinstance(args, dict):
                raise _RequestError("invalid_call")
            return {"tool": tool, "args": args}

        view = context.get("view")
        if view is not None and (not isinstance(view, str) or view not in images):
            raise self._failure("missing_view", purpose, started)
        if self.backend == "native":
            if view is None:
                view = next((preferred for preferred in ("front", "wrist") if preferred in images), None)
                if view is None:
                    view = next(iter(images), None)
            if view is None or not _valid_image(images[view]):
                raise self._failure("missing_image", purpose, started)
            request = {"context": {**context, "purpose": purpose}, "image": images[view]}
            return self._call(purpose, f"{self._base_path}/plan", request, check, [view], started=started)

        if not all(_valid_image(image) for image in images.values()):
            raise self._failure("invalid_image", purpose, started)
        displayed = {view: images[view]} if view is not None else images
        if purpose == "search_viewpoint":
            from .tools.search import VIEWPOINT_SYSTEM

            return self._chat(purpose, VIEWPOINT_SYSTEM, context, displayed, check, started)
        return self._chat(
            purpose,
            "Choose one skill from context.tools using the language instruction. "
            "Use its description and argument requirements to make the call. Use only the listed "
            "tools. Return exactly one JSON object with a string tool and object args.",
            {"purpose": purpose, "context": context},
            displayed,
            check,
            started,
        )

    @property
    def _openai_base(self) -> str:
        return self._base_path.removesuffix("/chat/completions") or "/v1"

    def _chat(
        self,
        purpose: str,
        instructions: str,
        context: dict[str, Any],
        images: dict[str, str],
        parse: Callable[[dict[str, Any]], Any],
        started: float,
    ) -> tuple[Any, dict[str, Any]]:
        try:
            content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False, allow_nan=False)}]
        except (ValueError, TypeError):
            raise self._failure("invalid_request", purpose, started) from None
        for name, image in images.items():
            mime = "image/png" if image.startswith("iVBORw0KGgo") else "image/jpeg"
            content.extend([
                {"type": "text", "text": f"View: {name}"},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image}"}},
            ])
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
            "response_format": {"type": "json_object"},
            "stream": False,
        }

        def unwrap(payload: dict[str, Any]) -> Any:
            try:
                choice = payload["choices"][0]
                if choice.get("finish_reason") not in {None, "stop"}:
                    raise _RequestError("incomplete_response")
                answer = _json_object(choice["message"]["content"])
            except (KeyError, IndexError, TypeError, AttributeError, ValueError, RecursionError):
                raise _RequestError("invalid_response") from None
            return parse(answer)

        return self._call(
            purpose, f"{self._openai_base}/chat/completions", request, unwrap,
            list(images), started=started,
        )

    def _call(
        self,
        purpose: str,
        path: str,
        request: dict[str, Any] | None,
        parse: Callable[[dict[str, Any]], Any],
        views: list[str] | None = None,
        *,
        started: float | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if started is None:
            started = monotonic()
        payload = None
        try:
            if request is not None:
                try:
                    body = json.dumps(request, ensure_ascii=False, allow_nan=False).encode()
                except (ValueError, TypeError):
                    raise _RequestError("invalid_request") from None
                if len(body) > _MAX_REQUEST_BYTES:
                    raise _RequestError("request_too_large")
            else:
                body = None

            remaining = self.timeout_s - (monotonic() - started)
            if remaining <= 0:
                raise _RequestError("timeout")
            payload = self._request(path, body, remaining)
            result = parse(payload)
        except _RequestError as error:
            raise self._failure(str(error), purpose, started, views, payload) from None
        return result, self._event(purpose, started, "ok", views, payload)

    def _request(self, path: str, body: bytes | None, timeout_s: float) -> dict[str, Any]:
        # Socket timeouts alone reset when a server dribbles bytes.
        result: Queue[dict[str, Any] | _RequestError] = Queue(maxsize=1)
        connection = self._connection_class(self._host, self._port, timeout=timeout_s)
        transport: socket.socket | None = None

        def send() -> None:
            nonlocal transport
            try:
                headers = self._headers.copy()
                if body is not None:
                    headers["Content-Type"] = "application/json"
                connection.request("GET" if body is None else "POST", path, body=body, headers=headers)
                transport = connection.sock
                with connection.getresponse() as response:
                    if response.status != 200:
                        raise _RequestError(f"http_{response.status}")
                    raw = response.read(_MAX_RESPONSE_BYTES + 1)
                    if len(raw) > _MAX_RESPONSE_BYTES:
                        raise _RequestError("response_too_large")
                result.put(_json_object(raw))
            except _RequestError as error:
                result.put(error)
            except TimeoutError:
                result.put(_RequestError("timeout"))
            except (OSError, http.client.HTTPException):
                result.put(_RequestError("transport_error"))
            except (TypeError, ValueError, RecursionError):
                result.put(_RequestError("invalid_response"))
            finally:
                connection.close()

        deadline = monotonic() + timeout_s
        Thread(target=send, daemon=True).start()
        try:
            payload = result.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            pending_socket = transport or connection.sock
            if pending_socket is not None:
                try:
                    pending_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            raise _RequestError("timeout") from None
        if isinstance(payload, _RequestError):
            raise payload
        return payload

    def _failure(
        self,
        code: str,
        purpose: str,
        started: float,
        views: list[str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> VlmError:
        event = self._event(purpose, started, "timeout" if code == "timeout" else "error", views, payload)
        event["error_code"] = code
        return VlmError(code, event)

    def _event(
        self,
        purpose: str,
        started: float,
        outcome: str,
        views: list[str] | None,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        duration = monotonic() - started
        usage = payload.get("usage") if payload else None
        usage = usage if isinstance(usage, dict) else {}
        return {
            "kind": "vlm",
            "backend": self.backend,
            "model": self.model,
            "purpose": purpose,
            "views": views or [],
            "duration_s": duration,
            "blocked_s": duration,
            "input_tokens": _token_count(usage, "prompt_tokens", "input_tokens"),
            "output_tokens": _token_count(usage, "completion_tokens", "output_tokens"),
            "outcome": outcome,
        }


def _json_object(data: bytes | str) -> dict[str, Any]:
    if not isinstance(data, (bytes, str)):
        raise ValueError("expected JSON text")
    decoded = json.loads(data, parse_constant=_invalid_json_constant, parse_float=_json_float)
    if not isinstance(decoded, dict):
        raise ValueError("expected a JSON object")
    return decoded


def _invalid_json_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON constant {name}")


def _json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("invalid JSON number")
    return value


def _valid_image(image: Any) -> bool:
    return isinstance(image, str) and bool(image) and not image.startswith("data:")


def _token_count(usage: dict[str, Any], *fields: str) -> int | None:
    for field in fields:
        value = usage.get(field)
        if type(value) is int and value >= 0:
            return value
    return None


def _image_size(image: str) -> tuple[int, int]:
    data = base64.b64decode(image, validate=True)
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24 and data[12:16] == b"IHDR":
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data.startswith(b"\xff\xd8"):
        index = 2
        while index + 4 <= len(data) and data[index] == 0xFF:
            index += 1
            while index < len(data) and data[index] == 0xFF:
                index += 1
            if index + 3 > len(data):
                break
            marker = data[index]
            if marker in {0xD9, 0xDA}:
                break
            length = int.from_bytes(data[index + 1:index + 3], "big")
            if length < 2 or index + 1 + length > len(data):
                break
            if marker in _JPEG_SOF and length >= 8:
                return int.from_bytes(data[index + 6:index + 8], "big"), int.from_bytes(data[index + 4:index + 6], "big")
            index += 1 + length
    raise ValueError("expected PNG or JPEG dimensions")
