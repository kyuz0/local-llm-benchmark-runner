from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import Any

import aiohttp

from .errors import BenchmarkError


@dataclass(frozen=True)
class StreamResult:
    usage: dict[str, Any]
    finish_reason: str | None
    request_start: float
    first_output: float | None
    last_output: float | None
    stream_end: float
    content: str
    content_chunks: int
    token_events: int = 0
    extensions: dict[str, Any] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)


class HttpClient:
    def __init__(
        self,
        endpoint: str,
        *,
        api_key_env: str | None = None,
        timeout_seconds: int = 3600,
        token_event_filter: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None,
    ) -> None:
        endpoint = endpoint.rstrip("/")
        self.api_root = endpoint if endpoint.endswith("/v1") else f"{endpoint}/v1"
        self.server_root = self.api_root[:-3]
        self.timeout_seconds = timeout_seconds
        self.token_event_filter = token_event_filter
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)
        self.headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise BenchmarkError(f"API key environment variable is unset: {api_key_env}")
            self.headers["Authorization"] = f"Bearer {key}"

    def queued_request_timeout_seconds(self, request_count: int) -> int:
        """Budget for requests submitted together but possibly served serially."""
        return self.timeout_seconds * max(1, int(request_count))

    async def models(self, session: aiohttp.ClientSession) -> dict[str, Any]:
        async with session.get(
            f"{self.api_root}/models", headers=self.headers, timeout=self.timeout
        ) as response:
            body = await response.text()
            if response.status != 200:
                raise BenchmarkError(f"GET /v1/models returned HTTP {response.status}")
        try:
            return json.loads(body)
        except json.JSONDecodeError as error:
            raise BenchmarkError("GET /v1/models returned invalid JSON") from error

    async def post_completion_json(
        self,
        session: aiohttp.ClientSession,
        payload: dict[str, Any],
        *,
        timeout_seconds: int | None = None,
    ) -> tuple[dict[str, Any], float, float]:
        request_timeout_seconds = timeout_seconds or self.timeout_seconds
        request_timeout = aiohttp.ClientTimeout(total=request_timeout_seconds)
        started = time.perf_counter()
        try:
            async with session.post(
                f"{self.api_root}/completions",
                headers=self.headers,
                json=payload,
                timeout=request_timeout,
            ) as response:
                body = await response.text()
                ended = time.perf_counter()
                if response.status != 200:
                    raise BenchmarkError(
                        f"POST /v1/completions returned HTTP {response.status}"
                    )
        except asyncio.TimeoutError as error:
            raise BenchmarkError(
                f"Completions request timed out after {request_timeout_seconds} seconds"
            ) from error
        try:
            return json.loads(body), started, ended
        except json.JSONDecodeError as error:
            raise BenchmarkError("Completions returned invalid JSON") from error

    async def stream_completion(
        self, session: aiohttp.ClientSession, payload: dict[str, Any], *, record_events: bool = False
    ) -> StreamResult:
        usage: dict[str, Any] | None = None
        finish_reason: str | None = None
        first_output: float | None = None
        last_output: float | None = None
        content_parts: list[str] = []
        events = []
        content_chunks = 0
        extensions: dict[str, Any] = {}
        token_events = 0
        started = time.perf_counter()
        try:
            async with session.post(
                f"{self.api_root}/completions",
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            ) as response:
                if response.status != 200:
                    raise BenchmarkError(
                        f"streaming Completions returned HTTP {response.status}"
                    )
                while True:
                    raw = await response.content.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as error:
                        raise BenchmarkError("stream contains an invalid JSON event") from error
                    if not isinstance(chunk, dict):
                        raise BenchmarkError("stream event must be a JSON object")
                    if chunk.get("error"):
                        raise BenchmarkError("server returned an error during the completion stream")
                    if isinstance(chunk.get("timings"), dict):
                        extensions["timings"] = chunk["timings"]
                    if isinstance(chunk.get("strix"), dict):
                        extensions.setdefault("strix", {}).update(chunk["strix"])
                    if record_events:
                        for name in ("gufo", "speculative", "speculation", "metrics"):
                            if isinstance(chunk.get(name), dict):
                                extensions.setdefault(name, {}).update(chunk[name])
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices") or ():
                        choice_finish = choice.get("finish_reason")
                        if choice_finish is not None:
                            finish_reason = str(choice_finish)
                        piece = choice.get("text")
                        # A generated token may intentionally render as an empty
                        # string (for example a suppressed special token).  It is
                        # still a token event and must define TTFT even though it
                        # contributes no user-visible text.  A choice carrying a
                        # finish_reason is the terminal marker, not another token.
                        generation_event = (
                            isinstance(piece, str) and choice_finish is None
                            and (self.token_event_filter is None or self.token_event_filter(chunk, choice))
                        )
                        if generation_event:
                            now = time.perf_counter()
                            token_events += 1
                            first_output = first_output or now
                            last_output = now
                        if record_events and isinstance(piece, str):
                            token_ids = choice.get("token_ids")
                            ids = (token_ids if isinstance(token_ids, list)
                                   and all(type(t) is int and t >= 0 for t in token_ids) else None)
                            events.append({"at": time.perf_counter(), "text": piece, "finish_reason": choice_finish,
                                           "generation_event": generation_event, "token_ids": ids})
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)
                            content_chunks += 1
                ended = time.perf_counter()
        except asyncio.TimeoutError as error:
            raise BenchmarkError(
                f"streaming Completions timed out after {self.timeout_seconds} seconds"
            ) from error
        if usage is None:
            raise BenchmarkError("completion stream completed without usage")
        if (first_output is None or last_output is None) and not record_events:
            raise BenchmarkError("completion stream completed without a generated-token event")
        return StreamResult(
            usage=usage,
            finish_reason=finish_reason,
            request_start=started,
            first_output=first_output,
            last_output=last_output,
            stream_end=ended,
            content="".join(content_parts),
            content_chunks=content_chunks,
            token_events=token_events,
            extensions=extensions, events=events,
        )

    async def metrics(self, session: aiohttp.ClientSession) -> str:
        async with session.get(
            f"{self.server_root}/metrics", headers=self.headers, timeout=self.timeout
        ) as response:
            body = await response.text()
            if response.status != 200:
                raise BenchmarkError(f"GET /metrics returned HTTP {response.status}")
            return body
