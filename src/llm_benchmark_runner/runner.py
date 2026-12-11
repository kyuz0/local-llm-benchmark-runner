from __future__ import annotations

import asyncio
import json
import secrets
import sys
import time
from collections.abc import Callable
from pathlib import Path

import aiohttp

from .cache import POLICIES, record_cache, verify_metric_delta
from .errors import BenchmarkError
from .http import HttpClient
from .storage import digest, read_json, write_json
from .tokenization import TokenCounter
from .vllm import parse_vllm_metrics
from .workload.completions import CompletionFixtureFactory, completion_payload, qualify_token_prompts
from .workload.profiles import APPEND, OUTPUT, legacy_sampling
from .workload.trace import TRACE_PATH


class Runner:
    def __init__(
        self,
        *,
        settings: dict,
        endpoint: str,
        api_key_env: str | None,
        timeout: int,
        tokenizer: TokenCounter,
        progress: Callable[[str], None],
        directory: Path | None = None,
        ready_command: list[str] | None = None,
        progress_file: Path | None = None,
    ) -> None:
        from .execution_contract import validate_execution_contract
        validate_execution_contract(settings)
        self.settings = settings
        self.model = settings["model"]
        self.policy = POLICIES[settings["adapter"]]
        self.tokenizer = tokenizer
        self.progress = progress
        self.client = HttpClient(
            endpoint, api_key_env=api_key_env, timeout_seconds=timeout,
            token_event_filter=self.policy.is_generation_event,
        )
        self.directory = directory
        self.ready_command = ready_command
        self.progress_file = progress_file
        self.epoch = secrets.token_hex(12)
        self.fixture_epoch = self.epoch
        self.factory: CompletionFixtureFactory | None = None
        self.stage = "Checking model and tokenizer"

    def emit(self, stage: str, message: str, **fields) -> None:
        self.stage = message
        if self.progress_file:
            event = {"stage": stage, "message": message, "epoch": self.epoch, **fields}
            with self.progress_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
        self.progress(message)

    async def wait_for_readiness(self, concurrency: int) -> None:
        if self.ready_command is None:
            return
        self.emit("post-warmup-readiness", f"C{concurrency} post-warm-up readiness", concurrency=concurrency)
        process = await asyncio.create_subprocess_exec(*self.ready_command, stdout=sys.stderr)
        try:
            status = await process.wait()
        except asyncio.CancelledError:
            if process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            await process.wait()
            raise
        if status:
            raise BenchmarkError(f"post-warm-up readiness command exited with status {status}")

    async def metrics(self, session):
        if self.policy.name == "vllm":
            return parse_vllm_metrics(
                await self.client.metrics(session),
                allow_disabled_prefix_caching=self.settings["allow_disabled_cache"],
            )
        return None

    async def qualify(self, session, required_context: int) -> dict:
        models = (await self.client.models(session)).get("data") or []
        matched = [model for model in models if model.get("id") == self.model]
        if len(matched) != 1:
            raise BenchmarkError(f"served model {self.model!r} did not appear exactly once in /v1/models")
        model = matched[0]
        self.policy.validate_capabilities(model)
        reported_context = (
            model.get("context_length")
            or (model.get("top_provider") or {}).get("context_length")
            or (model.get("meta") or {}).get("n_ctx")
        )
        if reported_context is not None and int(reported_context) < required_context:
            raise BenchmarkError(f"model reports {reported_context} context tokens; this test needs {required_context}")

        before = await self.metrics(session)
        qualification = await qualify_token_prompts(
            client=self.client, session=session, model=self.model, tokenizer=self.tokenizer,
            corpus_path=TRACE_PATH, prompt_format=self.settings["prompt_format"],
            **self.payload_options(0),
        )
        after = await self.metrics(session)
        if before and after:
            verify_metric_delta(before, after, sum(row["server_tokens"] for row in qualification["probes"]))
        self.factory = self.make_factory(qualification["prompt_overhead"], required_context)
        return {**qualification, "reported_context": reported_context}

    def make_factory(self, overhead, required_context):
        return CompletionFixtureFactory(
            tokenizer=self.tokenizer, corpus_path=TRACE_PATH, pp=APPEND,
            max_depth=required_context - APPEND - OUTPUT,
            prompt_overhead=overhead,
            setup_prefix_extra_tokens=self.policy.prime_extra_input,
        )

    def payload_options(self, repeat: int) -> dict:
        return {
            **legacy_sampling(self.settings, repeat),
            "drafter": self.settings["drafter"],
            "top_k": self.settings["top_k"],
            "suppress_tokens": self.settings["suppress_tokens"],
        }

    def request_payload(self, prompt, repeat: int, *, prime: bool) -> tuple[dict, str]:
        from .execution_contract import validate_execution_contract
        validate_execution_contract(self.settings)
        payload = completion_payload(
            model=self.model, prompt=prompt, max_tokens=self.policy.prime_output if prime else self.settings["output_tokens"],
            stream=not prime, tokenizer=self.tokenizer, prompt_format=self.settings["prompt_format"],
            **self.payload_options(repeat),
        )
        if self.settings.get("generation_policy") != "fixed-output" and self.settings.get("renderer", {}).get("stop"):
            payload["stop"] = self.settings["renderer"]["stop"]
        request_hash = digest(payload)
        if self.directory:
            path = self.directory / "requests" / f"{request_hash}.json.gz"
            if path.exists():
                raise BenchmarkError("the same request appeared twice in this run")
            write_json(path, payload)
        return payload, request_hash

    async def prime(self, session, fixture, repeat: int, concurrency: int) -> dict:
        payload, request_hash = self.request_payload(fixture.setup, repeat, prime=True)
        body, started, ended = await self.client.post_completion_json(
            session, payload, timeout_seconds=self.client.queued_request_timeout_seconds(concurrency),
        )
        usage = body.get("usage") or {}
        if (
            usage.get("completion_tokens") != self.policy.prime_output
            or usage.get("prompt_tokens") != fixture.setup.expected_server_tokens
        ):
            raise BenchmarkError("the history request reported unexpected prompt or output token counts")
        return {
            "request_sha256": request_hash, "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"], "request_start": started, "stream_end": ended,
            **({"usage": usage} if self.settings["schema_version"] == 2 else {}),
        }

    async def followup(self, session, fixture, repeat: int, slot: int) -> dict:
        payload, request_hash = self.request_payload(fixture.measured, repeat, prime=False)
        result = await self.client.stream_completion(session, payload)
        usage = self.policy.completion_usage(result)
        if usage.get("prompt_tokens") != fixture.measured.expected_server_tokens:
            raise BenchmarkError(
                f"request {slot + 1} expected {fixture.measured.expected_server_tokens} prompt tokens, "
                f"server reported {token_count(usage.get('prompt_tokens'))}"
            )
        if usage.get("completion_tokens") != OUTPUT:
            raise BenchmarkError(
                f"request {slot + 1} expected {OUTPUT} output tokens, "
                f"server reported {token_count(usage.get('completion_tokens'))}"
            )
        return {
            "slot": slot, "request_sha256": request_hash, "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "prompt_tokens_details": usage.get("prompt_tokens_details"),
            "response_extensions": result.extensions,
            "finish_reason": result.finish_reason, "token_events": result.token_events,
            "request_start": result.request_start, "first_output": result.first_output,
            "last_output": result.last_output, "stream_end": result.stream_end,
        }

    async def batch(self, session, concurrency: int, depth: int, repeat: int, phase: str) -> dict:
        if self.factory is None:
            raise BenchmarkError("qualify the endpoint before measuring it")
        fixture_set = self.settings["fixture_set"]
        fixtures = [
            self.factory.fixture(
                identity=f"{fixture_set}:c{concurrency}:e{self.fixture_epoch}:{phase}:d{depth}:r{repeat}:s{slot}",
                depth=depth,
            )
            for slot in range(concurrency)
        ]
        from .execution_contract import validate_fixture_append
        for fixture in fixtures:
            validate_fixture_append(fixture, self.settings["followup_tokens"])
        primes = [None] * concurrency
        if depth:
            before = await self.metrics(session)
            primes = await asyncio.gather(*(self.prime(session, f, repeat, concurrency) for f in fixtures))
            after = await self.metrics(session)
            if before and after:
                verify_metric_delta(before, after, sum(prime["prompt_tokens"] for prime in primes))
        before = await self.metrics(session)
        batch_start = time.perf_counter()
        requests = await asyncio.gather(*(
            self.followup(session, fixture, repeat, slot) for slot, fixture in enumerate(fixtures)
        ))
        after = await self.metrics(session)
        metrics = after.batch_evidence(before) if before and after else None
        metrics = record_cache(
            self.policy, requests, depth, metrics,
            missing_cached_zero=self.settings["missing_cached_zero"],
        )
        return {
            "concurrency": concurrency, "depth": depth, "repeat": repeat, "phase": phase,
            "epoch": self.epoch, "batch_start": batch_start, "primes": primes,
            "requests": requests, "cache_metrics": metrics,
        }

    async def probe(self) -> dict:
        depth = next((d for d in self.settings["depths"] if d > 0), 0)
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(force_close=True)) as session:
            qualification = await self.qualify(session, depth + APPEND + OUTPUT)
            batch = await self.batch(session, 1, depth, 0, "probe")
        request = batch["requests"][0]
        return {
            "status": "passed", "overhead_tokens": qualification["prompt_overhead"],
            "history_tokens": depth, "cached_tokens": request["cached_depth_tokens"],
            "prompt_tokens": request["prompt_tokens"], "output_tokens": request["completion_tokens"],
        }

    async def run(self, levels: tuple[int, ...]) -> None:
        qualifications = self.directory / "qualification"
        batches = self.directory / "batches"
        depths = self.settings["depths"]
        repeats = self.settings["repeats"]
        if self.settings.get("paired_fixtures"):
            self.fixture_epoch = str(sum(1 for _ in qualifications.glob("*.json")))
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=max(8, max(levels) * 2), force_close=True),
        ) as session:
            self.emit("qualification", "Checking model and tokenizer")
            qualification = await self.qualify(session, max(depths) + APPEND + OUTPUT)
            for path in qualifications.glob("*.json"):
                if read_json(path)["prompt_overhead"] != qualification["prompt_overhead"]:
                    raise BenchmarkError("the endpoint now reports a different prompt overhead")
            write_json(qualifications / f"{self.epoch}.json", qualification)
            for concurrency in levels:
                if all(batch_path(batches, concurrency, depth, repeat).is_file()
                       for depth in depths for repeat in range(repeats)):
                    continue
                self.emit("warmup", f"C{concurrency} warm-up", concurrency=concurrency)
                warmup = await self.batch(session, concurrency, 0, -1, "warmup")
                write_json(batches / f"c{concurrency}-warmup-{self.epoch}.json", warmup)
                await self.wait_for_readiness(concurrency)
                for depth in depths:
                    for repeat in range(repeats):
                        path = batch_path(batches, concurrency, depth, repeat)
                        if path.is_file():
                            continue
                        self.emit("measurement", f"C{concurrency} · history {depth:,} · repeat {repeat + 1}/{repeats}",
                                  concurrency=concurrency, depth=depth, repeat=repeat + 1)
                        batch = await self.batch(session, concurrency, depth, repeat, "measured")
                        write_json(path, batch)


def batch_path(directory: Path, concurrency: int, depth: int, repeat: int) -> Path:
    return directory / f"c{concurrency}-d{depth}-r{repeat}.json"



def token_count(value: object) -> str:
    return str(value) if type(value) is int else "a missing or invalid count"
