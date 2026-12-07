from __future__ import annotations

from dataclasses import dataclass

from .errors import BenchmarkError
from .http import StreamResult
from .vllm import VllmMetrics


@dataclass(frozen=True)
class CachePolicy:
    name: str
    prime_output: int = 1
    prime_extra_input: int = 0

    def is_generation_event(self, chunk: dict, choice: dict) -> bool:
        policy = chunk.get("strix")
        return not (
            self.name in {"strix", "strix-qwen"}
            and choice.get("text") == ""
            and isinstance(policy, dict)
            and "sampling_requested" in policy
            and "max_tokens_effective" in policy
            and "prefill_ms" not in policy
        )

    def completion_usage(self, result: StreamResult) -> dict:
        native = result.extensions.get("strix", {}).get("prefix_cache")
        if self.name != "strix" or not isinstance(native, dict):
            return result.usage
        details = dict(result.usage.get("prompt_tokens_details") or {})
        details["cached_tokens"] = native.get("hit_tokens")
        if "prefill_tokens" in native:
            details["cache_write_tokens"] = native["prefill_tokens"]
        return {**result.usage, "prompt_tokens_details": details}

    def validate_capabilities(self, model: dict) -> None:
        if self.name == "dwarfstar":
            required = {"max_tokens", "temperature", "stream", "ignore_eos"}
            if missing := required - set(model.get("supported_parameters") or ()):
                raise BenchmarkError(f"DwarfStar omitted supported parameters {sorted(missing)}")


POLICIES = {
    name: CachePolicy(name)
    for name in ("llama-cpp", "loom", "radiance", "affinity", "gufo", "maya", "strix", "strix-qwen", "vllm")
}
POLICIES["dwarfstar"] = CachePolicy("dwarfstar", prime_output=0)
POLICIES["maya-glm"] = CachePolicy("maya-glm", prime_extra_input=1)


def record_cache(
    policy: CachePolicy,
    requests: list[dict],
    depth: int,
    metrics: dict | None,
    *,
    missing_cached_zero: bool = False,
) -> dict | None:
    if policy.name == "vllm":
        if metrics is None:
            raise BenchmarkError("vLLM requires exclusive /metrics evidence")
        return record_vllm(requests, depth, metrics)
    if metrics is not None:
        raise BenchmarkError("unexpected vLLM metrics for this adapter")
    for request in requests:
        details = request.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens")
        if cached is None and depth == 0 and missing_cached_zero and policy.name != "strix-qwen":
            cached = 0
        prompt = request["prompt_tokens"]
        if type(cached) is not int or not 0 <= cached <= prompt:
            raise BenchmarkError(f"{policy.name} omitted or returned an invalid cached token count")
        observed = policy.name in {"radiance", "affinity", "strix-qwen"}
        if observed:
            valid = cached <= depth
        elif policy.name == "gufo":
            # Qwen4 extends from four-token-aligned component checkpoints.
            # Require the native cache evidence before accepting that replay;
            # the one-token prime may still yield the existing +1 cache hit.
            component = request.get("response_extensions", {}).get("timings", {}).get("component_cache")
            aligned_restore = (
                depth > 0 and cached == depth - depth % 4
                and isinstance(component, dict)
                and component.get("schema") == "component-cache-v1"
                and component.get("selected_tokens") == cached
                and component.get("prefilled_tokens") == prompt - cached
            )
            valid = not depth or depth <= cached <= depth + 1 or aligned_restore
        else:
            valid = not depth or cached == depth
        if not valid:
            raise BenchmarkError(f"{policy.name} reported {cached} cached tokens for depth {depth}")
        computed = prompt - cached
        if "cache_write_tokens" in details and details["cache_write_tokens"] != computed:
            raise BenchmarkError("cache_write_tokens disagrees with computed prompt tokens")
        native = request.get("response_extensions", {}).get("strix", {}).get("prefix_cache")
        request.update(
            cached_depth_tokens=cached,
            new_prompt_tokens=computed,
            replayed_history_tokens=max(0, depth - cached),
            cache_evidence="strix-prefix-cache" if policy.name == "strix" and isinstance(native, dict)
            else "strix-qwen-request-usage" if policy.name == "strix-qwen" else "completion-usage",
        )
        if observed:
            request["followup_prompt_tokens"] = prompt - depth
    return None


def record_vllm(requests: list[dict], depth: int, metrics: dict) -> dict:
    block = metrics["block_size"]
    delta = metrics["delta"]
    queries = sum(request["prompt_tokens"] for request in requests)
    if type(block) is not int or block < 1:
        raise BenchmarkError("vLLM reported an invalid cache block size")
    lane_counts = [(r.get("prompt_tokens_details") or {}).get("cached_tokens") for r in requests]
    if all(type(count) is int for count in lane_counts):
        cached_counts = lane_counts
        accounting = "observed-requests-v1"
    elif depth and len(requests) == 1:
        cached_counts = [delta["hits"]]
        accounting = "observed-c1-v1"
    elif depth:
        cached_counts = [depth // block * block] * len(requests)
        accounting = "block-aligned"
    else:
        count, remainder = divmod(delta["hits"], len(requests))
        if remainder or count % block:
            raise BenchmarkError("vLLM depth-zero hits do not divide into block-aligned lanes")
        cached_counts = [count] * len(requests)
        accounting = "block-aligned"
    if any(
        type(count) is not int or not 0 <= count <= (depth or request["prompt_tokens"])
        for count, request in zip(cached_counts, requests)
    ):
        raise BenchmarkError("vLLM cached token count exceeds its prompt history")
    if any(observed is not None and (type(observed) is not int or observed != inferred)
           for observed, inferred in zip(lane_counts, cached_counts)):
        raise BenchmarkError("vLLM per-request cache use disagrees with this batch")
    hits = sum(cached_counts)
    if delta != {"queries": queries, "hits": hits, "computed": queries - hits}:
        raise BenchmarkError(f"vLLM metrics disagree with this batch: {delta!r}")
    for request, count in zip(requests, cached_counts):
        request.update(
            cached_depth_tokens=count,
            new_prompt_tokens=request["prompt_tokens"] - count,
            replayed_history_tokens=max(0, depth - count),
            cache_evidence="vllm-request-usage-and-exclusive-metrics"
            if accounting == "observed-requests-v1" else "vllm-exclusive-metrics",
        )
        if depth and accounting.startswith("observed"):
            request["followup_prompt_tokens"] = request["prompt_tokens"] - depth
    return {**metrics, "accounting": accounting}


def verify_metric_delta(before: VllmMetrics, after: VllmMetrics, prompt_tokens: int) -> None:
    delta = after.delta(before)
    if delta["queries"] != prompt_tokens or delta["computed"] != prompt_tokens - delta["hits"]:
        raise BenchmarkError("vLLM metrics include unrelated traffic or inconsistent counts")
