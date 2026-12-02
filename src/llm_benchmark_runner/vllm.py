from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .errors import BenchmarkError


@dataclass(frozen=True)
class VllmMetrics:
    queries: int
    hits: int
    computed: int
    block_size: int
    enabled: bool
    local_cached: int | None = None
    external_cached: int | None = None

    def batch_evidence(self, prior: "VllmMetrics") -> dict[str, Any]:
        values = {
            "queries": self.queries - prior.queries,
            "hits": self.hits - prior.hits,
            "computed": self.computed - prior.computed,
        }
        if any(value < 0 for value in values.values()):
            raise BenchmarkError("vLLM metrics counters reset during the batch")
        evidence: dict[str, Any] = {"block_size": self.block_size, "delta": values,
                                    "prefix_caching_enabled": self.enabled}
        sources = (self.local_cached, prior.local_cached,
                   self.external_cached, prior.external_cached)
        if all(value is not None for value in sources):
            local = self.local_cached - prior.local_cached
            external = self.external_cached - prior.external_cached
            if local < 0 or external < 0:
                raise BenchmarkError("vLLM metrics counters reset during the batch")
            # Prefix lookups can repeat while a request waits for admission.
            # The prompt-source counters count its admitted prefill once.
            evidence.update(
                counter_basis="prompt-tokens-by-source",
                lookup_delta=values,
                prompt_token_source_delta={
                    "local_compute": values["computed"],
                    "local_cache_hit": local,
                    "external_kv_transfer": external,
                },
                delta={
                    "queries": values["computed"] + local + external,
                    "hits": local + external,
                    "computed": values["computed"],
                },
            )
        return evidence

    def delta(self, prior: "VllmMetrics") -> dict[str, int]:
        return self.batch_evidence(prior)["delta"]


def parse_vllm_metrics(body: str, *, allow_disabled_prefix_caching: bool = False) -> VllmMetrics:
    values: dict[str, Any] = {}
    def record(key: str, value: int | bool) -> None:
        if key in values:
            raise BenchmarkError(f"vLLM reports multiple metric series for {key}; use an exclusive endpoint")
        values[key] = value

    for line in body.splitlines():
        if line.startswith("vllm:prefix_cache_queries_total{"):
            record("queries", int(float(line.rsplit(" ", 1)[1])))
        elif line.startswith("vllm:prefix_cache_hits_total{"):
            record("hits", int(float(line.rsplit(" ", 1)[1])))
        elif (
            line.startswith("vllm:prompt_tokens_by_source_total{")
            and 'source="local_compute"' in line
        ):
            record("computed", int(float(line.rsplit(" ", 1)[1])))
        elif line.startswith("vllm:prompt_tokens_by_source_total{"):
            source_fields = {
                "local_cache_hit": "local_cached",
                "external_kv_transfer": "external_cached",
            }
            for source, field in source_fields.items():
                if f'source="{source}"' in line:
                    record(field, int(float(line.rsplit(" ", 1)[1])))
        elif line.startswith("vllm:cache_config_info{"):
            block = re.search(r'block_size="(\d+)"', line)
            enabled = re.search(r'enable_prefix_caching="(True|False)"', line)
            if block:
                record("block_size", int(block.group(1)))
            if enabled:
                record("enabled", enabled.group(1) == "True")
    required = {"queries", "hits", "computed", "block_size", "enabled"}
    missing = required - values.keys()
    if missing:
        raise BenchmarkError(f"vLLM metrics missing {sorted(missing)}")
    result = VllmMetrics(**values)
    if not result.enabled and not allow_disabled_prefix_caching:
        raise BenchmarkError("vLLM prefix caching is disabled")
    return result
