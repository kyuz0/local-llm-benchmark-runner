import pytest

from llm_benchmark_runner.cache import POLICIES, record_cache, verify_metric_delta
from llm_benchmark_runner.errors import BenchmarkError
from llm_benchmark_runner.vllm import parse_vllm_metrics


@pytest.mark.parametrize("adapter,cached,credited,replay", [
    ("radiance", 0, 2048, 8192),
    ("affinity", 4096, 2048, 4096),
    ("gufo", 8193, 2047, 0),
    ("loom", 8192, 2048, 0),
    ("maya-glm", 8192, 2048, 0),
    ("dwarfstar", 8192, 2048, 0),
])
def test_report_counts_preserve_existing_adapter_policy(adapter, cached, credited, replay):
    request = {"prompt_tokens": 10240, "prompt_tokens_details": {"cached_tokens": cached}}
    record_cache(POLICIES[adapter], [request], 8192, None)
    assert request["replayed_history_tokens"] == replay
    assert request["cached_depth_tokens"] == cached
    assert request.get("followup_prompt_tokens", request["new_prompt_tokens"]) == credited


def test_only_accept_missing_cache_data_when_explicitly_allowed_at_depth_zero():
    request = {"prompt_tokens": 2048}
    policy = POLICIES["llama-cpp"]
    with pytest.raises(BenchmarkError, match="cached token count"):
        record_cache(policy, [request], 0, None)
    record_cache(policy, [request], 0, None, missing_cached_zero=True)
    assert request["cached_depth_tokens"] == 0
    with pytest.raises(BenchmarkError, match="cached token count"):
        record_cache(policy, [{"prompt_tokens": 10240}], 8192, None, missing_cached_zero=True)


def vllm_metrics(queries, hits, computed):
    return parse_vllm_metrics(
        f'vllm:prefix_cache_queries_total{{model_name="test"}} {queries}\n'
        f'vllm:prefix_cache_hits_total{{model_name="test"}} {hits}\n'
        f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {computed}\n'
        'vllm:cache_config_info{block_size="256",enable_prefix_caching="True"} 1\n'
    )


def test_vllm_observed_cache_requires_matching_exclusive_counters():
    before = vllm_metrics(0, 0, 0)
    after = vllm_metrics(20480, 8192, 12288)
    poisoned = vllm_metrics(20481, 8192, 12289)
    requests = [
        {"prompt_tokens": 10240, "prompt_tokens_details": {"cached_tokens": 8192}},
        {"prompt_tokens": 10240, "prompt_tokens_details": {"cached_tokens": 0}},
    ]
    evidence = record_cache(POLICIES["vllm"], requests, 8192, after.batch_evidence(before))
    assert evidence["accounting"] == "observed-requests-v1"
    assert requests[1]["replayed_history_tokens"] == 8192
    assert requests[1]["followup_prompt_tokens"] == 2048
    with pytest.raises(BenchmarkError, match="this batch"):
        record_cache(POLICIES["vllm"], requests, 8192, poisoned.batch_evidence(before))
    with pytest.raises(BenchmarkError, match="unrelated"):
        verify_metric_delta(before, poisoned, 20480)


def test_vllm_uses_actual_lane_counts_even_at_zero_history():
    before = vllm_metrics(0, 0, 0)
    after = vllm_metrics(4096, 512, 3584)
    requests = [
        {"prompt_tokens": 2048, "prompt_tokens_details": {"cached_tokens": 512}},
        {"prompt_tokens": 2048, "prompt_tokens_details": {"cached_tokens": 0}},
    ]
    record_cache(POLICIES["vllm"], requests, 0, after.batch_evidence(before))
    assert [r["new_prompt_tokens"] for r in requests] == [1536, 2048]
    requests[1].pop("prompt_tokens_details")
    with pytest.raises(BenchmarkError, match="per-request cache use disagrees"):
        record_cache(POLICIES["vllm"], requests, 0, after.batch_evidence(before))


def test_vllm_refuses_ambiguous_metric_series():
    with pytest.raises(BenchmarkError, match="multiple metric series"):
        parse_vllm_metrics(
            'vllm:prefix_cache_queries_total{model_name="first"} 0\n'
            'vllm:prefix_cache_queries_total{model_name="second"} 1\n'
        )


def gufo_aligned_request(cached=16316):
    return {
        "prompt_tokens": 18367,
        "prompt_tokens_details": {"cached_tokens": cached},
        "response_extensions": {"timings": {"component_cache": {
            "schema": "component-cache-v1", "selected_tokens": cached,
            "prefilled_tokens": 18367 - cached,
        }}},
    }


def test_gufo_aligned_checkpoint_replays_history_without_crediting_extra_append():
    from llm_benchmark_runner.coding_run import cache_account

    request = gufo_aligned_request()
    cache_account({"adapter": "gufo", "missing_cached_zero": False}, [request], [16319], None)
    assert request["cached_depth_tokens"] == 16316
    assert request["new_prompt_tokens"] == 2051
    assert request["replayed_history_tokens"] == 3
    assert request["followup_prompt_tokens"] == 2048


@pytest.mark.parametrize("cached", [0, 16315, 16317, 16321])
def test_gufo_rejects_unexplained_partial_or_excess_cache_hits(cached):
    with pytest.raises(BenchmarkError, match="cached tokens"):
        record_cache(POLICIES["gufo"], [gufo_aligned_request(cached)], 16319, None)


@pytest.mark.parametrize("field,value", [
    ("schema", "unknown"), ("selected_tokens", 16319), ("prefilled_tokens", 2048),
])
def test_gufo_aligned_restore_requires_matching_component_evidence(field, value):
    request = gufo_aligned_request()
    request["response_extensions"]["timings"]["component_cache"][field] = value
    with pytest.raises(BenchmarkError, match="cached tokens"):
        record_cache(POLICIES["gufo"], [request], 16319, None)


def test_gufo_partial_hit_without_native_component_evidence_remains_invalid():
    request = gufo_aligned_request()
    request.pop("response_extensions")
    with pytest.raises(BenchmarkError, match="cached tokens"):
        record_cache(POLICIES["gufo"], [request], 16319, None)
