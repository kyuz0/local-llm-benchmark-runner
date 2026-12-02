"""Execution and saved evidence for model-native coding turns."""

import asyncio
import re
import time

import aiohttp

from .cache import POLICIES, record_cache, verify_metric_delta
from .errors import BenchmarkError
from .runner import Runner
from .storage import digest, read_json, write_json
from .workload.coding import CodingFactory, PACK, reference_vectors
from .workload.completions import CompletionFixtureFactory, completion_payload


def matrix(settings):
    for clients in settings["concurrency"]:
        for depth in settings["depths"]:
            for case in settings["cases"]:
                for repeat in range(settings["repeats"]):
                    yield clients, depth, case, repeat


def filename(clients, depth, case, repeat):
    return f"c{clients}-d{depth}-{case}-r{repeat}.json"


def sample_options(settings, repeat):
    sample = {
        **settings["renderer"]["sampling"],
        "ignore_eos": False,
        "seed": settings["seed"] + max(0, repeat),
        "drafter": settings["drafter"],
        "suppress_tokens": settings["suppress_tokens"],
    }
    if settings["top_k"] is not None:
        sample["top_k"] = settings["top_k"]
    return sample


def cache_account(settings, requests, depths, metrics):
    policy = POLICIES[settings["adapter"]]
    if policy.name == "vllm" and len(set(depths)) > 1:
        details = [(r["prompt_tokens_details"] or {}).get("cached_tokens") for r in requests]
        if any(type(n) is not int or not 0 <= n <= d for n, d in zip(details, depths)):
            raise BenchmarkError("mixed natural history lengths require per-lane vLLM cache evidence")
        sum_prompt = sum(r["prompt_tokens"] for r in requests)
        hits = sum(details)
        if metrics["delta"] != {"queries": sum_prompt, "hits": hits, "computed": sum_prompt - hits}:
            raise BenchmarkError("vLLM counters disagree with the observed per-lane hits")
        for r, d, hit in zip(requests, depths, details):
            r.update(
                cached_depth_tokens=hit,
                new_prompt_tokens=r["prompt_tokens"] - hit,
                replayed_history_tokens=max(0, d - hit),
                cache_evidence="vllm-request-usage-and-exclusive-metrics",
            )
        result = {**metrics, "accounting": "observed-requests-v2"}
    elif policy.name == "vllm":
        result = record_cache(policy, requests, depths[0], metrics)
    else:
        if metrics is not None:
            raise BenchmarkError("unexpected cache metrics")
        for r, d in zip(requests, depths):
            record_cache(policy, [r], d, None, missing_cached_zero=settings["missing_cached_zero"])
        result = None
    for r, d in zip(requests, depths):
        r["followup_prompt_tokens"] = r["prompt_tokens"] - d
    return result


def repeated_tail(text):
    # Four exact repetitions with at least 64 characters of evidence. Check the
    # literal suffix before trimming so a reply ending in spaces is detectable.
    for end in (text[-512:], text.rstrip()[-512:]):
        for size in range(1, min(64, len(end) // 4) + 1):
            copies = max(4, (64 + size - 1) // size)
            if end.endswith(end[-size:] * copies):
                return True
    return False


def classify_spans(text, spec, marker):
    """Offsets refer to the unmodified raw stream, even when delimiters cross SSE events."""
    controls = {spec["start"]: "reasoning", spec["end"]: "end"}
    if marker:
        controls[marker] = "answer"
    state = "unknown"
    recognized = False
    answer_opened = False
    ranges = {"answer": [], "reasoning": []}
    start = 0
    for control in re.finditer("|".join(re.escape(k) for k in sorted(controls, key=len, reverse=True)), text):
        if state in ranges:
            ranges[state].append((start, control.start()))
        tag = controls[control.group()]
        if tag == "end":
            # An isolated turn terminator provides no evidence about the next role.
            state = "answer" if state == "reasoning" and spec["answer_after_end"] else "unknown"
        else:
            state = tag
            recognized = True
        answer_opened |= state == "answer"
        start = control.end()
    if state in ranges:
        ranges[state].append((start, len(text)))
    parts = [text[a:b] for a, b in ranges["answer"]]
    first = next(
        (
            a + len(value) - len(value.lstrip())
            for (a, b), value in zip(ranges["answer"], parts)
            if value.strip()
        ),
        None,
    )
    return (
        "".join(parts) if recognized else None,
        first,
        [text[a:b] for a, b in ranges["reasoning"]],
        parts,
        answer_opened,
    )


def assess(r, settings):
    text = r["content"]
    events = r["events"]
    marker = settings["renderer"].get("answer_marker")
    spans = settings["renderer"].get("reasoning_spans")
    marker_at = text.find(marker) if marker else -1
    answer_opened = marker_at >= 0
    if spans:
        answer, offset, thoughts, answers, answer_opened = classify_spans(text, spans, marker)
    else:
        if marker:
            answer = text[marker_at + len(marker) :] if answer_opened else ""
            start = marker_at + len(marker) if answer_opened else len(text)
        elif settings["renderer"]["thinking"].lower() in {"off", "none", "not-applicable"}:
            answer, start = text, 0
        else:
            answer, start = None, len(text)
        offset = start + len(answer) - len(answer.lstrip()) if answer and answer.strip() else None
        thoughts = [text[:marker_at] if marker_at >= 0 else (text if marker else "")]
        answers = [answer] if answer is not None else []
    first_visible = None
    if offset is not None:
        length = 0
        for event in events:
            length += len(event["text"])
            if length > offset:
                first_visible = event["at"] - r["request_start"]
                break
    trimmed = (answer if answer is not None else text).strip()
    # An exact periodic whole reply. An ordinary copied code block is not a loop.
    period = (trimmed + trimmed).find(trimmed, 1) if trimmed else 0
    repetitive = len(trimmed) >= 32 and 0 < period <= 32 and len(trimmed) >= 4 * period
    tail_loop = repeated_tail(text)
    answer_loop = any(repeated_tail(part) for part in answers)
    reasoning_loop = any(repeated_tail(part) for part in thoughts)
    answer_repeats = repetitive or answer_loop
    repetitive = answer_repeats or tail_loop or (bool(spans) and reasoning_loop)
    capped = r["finish_reason"] == "length" or r["completion_tokens"] >= settings["output_tokens"]
    if not text.strip():
        status = "blank"
    elif answer is None:
        status = "answer-channel-unknown"
    elif not trimmed:
        status = "no-visible-answer"
    elif answer_repeats if spans else repetitive:
        status = "repeated-pattern"
    else:
        status = "visible-ungraded"
    reasons = []
    if status != "visible-ungraded":
        reasons.append(status)
    if (tail_loop or reasoning_loop) and "repeated-pattern" not in reasons:
        reasons.append("repeated-pattern")
    if capped:
        reasons.append("output-cap")
    elif r["finish_reason"] != "stop":
        reasons.append("natural-stop-unconfirmed")
    return {
        "answer_status": status,
        "review_reasons": reasons,
        "repeated_pattern": repetitive,
        "raw_tail_repetition": tail_loop,
        "answer_tail_repetition": answer_loop,
        "reasoning_tail_repetition": reasoning_loop,
        "answer_marker_observed": marker_at >= 0 if marker else None,
        "capped_before_answer_marker": bool(capped and marker and not answer_opened),
        **(
            {
                "visible_answer": answer,
                "reasoning_span_count": len(thoughts),
                "answer_channel_opened": answer_opened,
            }
            if spans
            else {}
        ),
        "output_cap_reached": capped,
        "first_visible_answer_seconds": first_visible,
        "rendered_characters": len(text),
    }


class CodingRunner(Runner):
    def __init__(self, *, pack=PACK, **kwargs):
        super().__init__(**kwargs)
        self.pack = pack

    def payload_options(self, repeat):
        return sample_options(self.settings, repeat)

    def make_factory(self, overhead, required_context):
        if overhead != self.settings["renderer"].get("expected_prompt_overhead", 0):
            raise BenchmarkError(
                f"raw endpoint adds {overhead} tokens; this renderer profile expects another overhead"
            )
        return CodingFactory(
            self.tokenizer, self.settings, overhead, self.policy.prime_extra_input, self.pack
        )

    async def qualify(self, session, required_context=0):
        q = await super().qualify(session, required_context)
        checks = []
        for golden in reference_vectors(self.settings["renderer"]):
            ids = golden["token_ids"]
            n = len(ids) + q["prompt_overhead"]
            prompt = CompletionFixtureFactory._prompt(ids, expected_server_tokens=n)
            payload = completion_payload(
                model=self.model,
                prompt=prompt,
                max_tokens=self.policy.prime_output,
                stream=False,
                prompt_format=self.settings["prompt_format"],
                tokenizer=self.tokenizer,
                **self.payload_options(0),
            )
            if self.settings["renderer"]["stop"]:
                payload["stop"] = self.settings["renderer"]["stop"]
            result, _, _ = await self.client.post_completion_json(session, payload)
            if result.get("usage", {}).get("prompt_tokens") != n:
                raise BenchmarkError("endpoint token count for the independent golden chat prompt disagrees")
            checks.append({"prompt_tokens": n, "sha256": digest(ids)})
        self.context = q["reported_context"]
        return {**q, "goldens": checks, "golden_prompt_tokens": checks[0]["prompt_tokens"]}

    async def followup(self, session, fixture, prepared, slot):
        payload, request_hash = prepared
        result = await self.client.stream_completion(session, payload, record_events=True)
        usage = self.policy.completion_usage(result)
        output = usage.get("completion_tokens")
        if usage.get("prompt_tokens") != fixture.measured.expected_server_tokens:
            raise BenchmarkError("server usage disagrees with the rendered coding prompt")
        if type(output) is not int or not 0 <= output <= self.settings["output_tokens"]:
            raise BenchmarkError("invalid completion_tokens for the configured output cap")
        return {
            "slot": slot,
            "request_sha256": request_hash,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": output,
            "prompt_tokens_details": usage.get("prompt_tokens_details"),
            "usage": usage,
            "response_extensions": result.extensions,
            "finish_reason": result.finish_reason,
            "stream_event_count": result.token_events,
            "content": result.content,
            "events": result.events,
            "request_start": result.request_start,
            "first_output": result.first_output,
            "last_output": result.last_output,
            "stream_end": result.stream_end,
        }

    async def measure(self, session, clients, depth, case, repeat, phase):
        fixtures = []
        for lane in range(clients):
            identity = f"{self.settings['seed']}:{self.isolation}:{phase}:{case}:c{clients}:d{depth}:r{repeat}:s{lane}"
            f = self.factory.fixture(identity=identity, depth=depth, case=case)
            if self.context and f.measured.expected_server_tokens + self.settings["output_tokens"] > int(
                self.context
            ):
                raise BenchmarkError("rendered prompt plus output budget exceeds the reported context")
            fixtures.append(f)
        primes = [None] * clients
        if depth:
            before = await self.metrics(session)
            primes = await asyncio.gather(*(self.prime(session, f, repeat, clients) for f in fixtures))
            after = await self.metrics(session)
            if before and after:
                verify_metric_delta(before, after, sum(p["prompt_tokens"] for p in primes))
        prepared = [self.request_payload(f.measured, repeat, prime=False) for f in fixtures]
        before = await self.metrics(session)
        start = time.perf_counter()
        requests = await asyncio.gather(
            *(self.followup(session, f, prepared[lane], lane) for lane, f in enumerate(fixtures))
        )
        after = await self.metrics(session)
        depths = [f.depth for f in fixtures]
        metrics = cache_account(
            self.settings, requests, depths, after.batch_evidence(before) if before and after else None
        )
        return dict(
            clients=clients,
            depth_target=depth,
            case=case,
            repeat=repeat,
            phase=phase,
            epoch=self.epoch,
            batch_start=start,
            history_tokens=depths,
            primes=primes,
            requests=requests,
            cache_metrics=metrics,
        )

    async def probe(self):
        async with aiohttp.ClientSession() as session:
            self.isolation = self.epoch
            q = await self.qualify(session)
            depth = next((d for d in self.settings["depths"] if d > 0), 0)
            b = await self.measure(
                session, 1, depth, self.settings["cases"][0], 0, "probe"
            )
        r = b["requests"][0]
        assessment = assess(r, self.settings)
        return {
            "status": "needs-review" if assessment["review_reasons"] else "passed",
            "content": r["content"],
            "usage": r["usage"],
            "finish_reason": r["finish_reason"],
            "streamed_events": r["events"],
            "request_start": r["request_start"],
            "first_output": r["first_output"],
            "last_output": r["last_output"],
            "stream_end": r["stream_end"],
            "raw_golden_tokens": q["golden_prompt_tokens"],
            "history_tokens": b["history_tokens"][0],
            "cached_tokens": r["cached_depth_tokens"],
            "output_tokens": r["completion_tokens"],
            **assessment,
        }

    async def run(self, levels):
        qdir = self.directory / "qualification"
        self.isolation = self.epoch if any(qdir.glob("*.json")) else "paired"
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=max(8, 2 * max(levels)), force_close=True)
        ) as session:
            self.emit("qualification", "Checking model and coding renderer")
            q = await self.qualify(session)
            write_json(qdir / f"{self.epoch}.json", {"qualification": q, "sha256": digest(q)})
            warmed = set()
            for clients, depth, case, repeat in matrix(self.settings):
                path = self.directory / "batches" / filename(clients, depth, case, repeat)
                if path.exists():
                    continue
                if clients not in warmed:
                    self.emit("warmup", f"C{clients} warm-up", concurrency=clients)
                    warm = await self.measure(session, clients, 0, case, -1, "warmup")
                    write_json(
                        path.parent / f"warmup-c{clients}-{self.epoch}.json",
                        {"batch": warm, "sha256": digest(warm)},
                    )
                    reasons = sorted(
                        {
                            reason
                            for r in warm["requests"]
                            for reason in assess(r, self.settings)["review_reasons"]
                        }
                    )
                    if reasons:
                        raise BenchmarkError(
                            "coding warm-up needs review ("
                            + ", ".join(reasons)
                            + "). Saved warm-up evidence; timed work is stopped"
                        )
                    await self.wait_for_readiness(clients)
                    warmed.add(clients)
                self.emit("measurement", f"C{clients} {case}, history bin {depth:,}, repeat {repeat + 1}",
                          concurrency=clients, case=case, depth=depth, repeat=repeat + 1)
                batch = await self.measure(session, clients, depth, case, repeat, "measured")
                write_json(path, {"batch": batch, "sha256": digest(batch)})
