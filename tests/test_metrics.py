from __future__ import annotations

import unittest

from llm_benchmark_runner.vllm import VllmMetrics, parse_vllm_metrics
from llm_benchmark_runner.errors import BenchmarkError
from llm_benchmark_runner.workload.metrics import batch_metrics, request_metrics, summarize


class MetricTests(unittest.TestCase):
    def test_request_and_aggregate_formulas(self) -> None:
        observations = [
            {
                "new_prompt_tokens": 2000,
                "completion_tokens": 128,
                "request_start": 10.0,
                "first_output": 12.0,
                "last_output": 16.0,
                "stream_end": 16.0,
            },
            {
                "new_prompt_tokens": 2100,
                "completion_tokens": 128,
                "request_start": 10.1,
                "first_output": 13.0,
                "last_output": 17.0,
                "stream_end": 17.0,
            },
        ]
        self.assertEqual(request_metrics(observations[0])["pp_tps"], 1000.0)
        aggregate = batch_metrics(observations, 10.0)
        self.assertAlmostEqual(aggregate["pp_tps"], 4100 / 3)
        self.assertAlmostEqual(aggregate["tg_tps"], 254 / 5)
        self.assertEqual(summarize([1.0, 3.0])["mean"], 2.0)

    def test_generation_uses_stream_end_when_rendered_text_stops_early(self) -> None:
        observation = {
            "new_prompt_tokens": 2048,
            "completion_tokens": 128,
            "request_start": 10.0,
            "first_output": 12.0,
            "last_output": 12.25,
            "stream_end": 18.0,
        }
        self.assertAlmostEqual(request_metrics(observation)["tg_tps"], 127 / 6)
        self.assertAlmostEqual(
            batch_metrics([observation], 10.0)["tg_tps"], 127 / 6
        )

    def test_vllm_metrics_parser(self) -> None:
        body = "\n".join(
            [
                'vllm:prefix_cache_queries_total{model_name="x"} 100',
                'vllm:prefix_cache_hits_total{model_name="x"} 64',
                'vllm:prompt_tokens_by_source_total{source="local_compute"} 36',
                'vllm:cache_config_info{block_size="64",enable_prefix_caching="True"} 1',
            ]
        )
        metrics = parse_vllm_metrics(body)
        self.assertEqual(metrics.block_size, 64)
        self.assertTrue(metrics.enabled)


    def test_disabled_prefix_cache_requires_explicit_profile_and_counts_all_work(self) -> None:
        def body(computed: int) -> str:
            return "\n".join([
                'vllm:prefix_cache_queries_total{model_name="x"} 0',
                'vllm:prefix_cache_hits_total{model_name="x"} 0',
                f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {computed}',
                'vllm:prompt_tokens_by_source_total{source="local_cache_hit"} 0',
                'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 0',
                'vllm:cache_config_info{block_size="1600",enable_prefix_caching="False"} 1',
            ])
        with self.assertRaisesRegex(BenchmarkError, "prefix caching is disabled"):
            parse_vllm_metrics(body(0))
        before = parse_vllm_metrics(body(16384), allow_disabled_prefix_caching=True)
        after = parse_vllm_metrics(body(34816), allow_disabled_prefix_caching=True)
        evidence = after.batch_evidence(before)
        self.assertFalse(evidence["prefix_caching_enabled"])
        self.assertEqual(evidence["delta"], {"queries": 18432, "hits": 0, "computed": 18432})
        self.assertEqual(evidence["lookup_delta"], {"queries": 0, "hits": 0, "computed": 18432})
        self.assertEqual(evidence["counter_basis"], "prompt-tokens-by-source")
        with self.assertRaisesRegex(BenchmarkError, "counters reset"):
            before.batch_evidence(after)

    def test_admitted_prompt_tokens_are_distinct_from_repeated_lookups(self) -> None:
        def snapshot(queries: int, computed: int, cached: int) -> VllmMetrics:
            return parse_vllm_metrics("\n".join([
                f'vllm:prefix_cache_queries_total{{model="x"}} {queries}',
                f'vllm:prefix_cache_hits_total{{model="x"}} {queries // 2}',
                f'vllm:prompt_tokens_by_source_total{{source="local_compute"}} {computed}',
                f'vllm:prompt_tokens_by_source_total{{source="local_cache_hit"}} {cached}',
                'vllm:prompt_tokens_by_source_total{source="external_kv_transfer"} 0',
                'vllm:cache_config_info{block_size="64",enable_prefix_caching="True"} 1',
            ]))
        before = snapshot(0, 0, 0)
        after = snapshot(1574912, 8192, 4096)
        evidence = after.batch_evidence(before)
        self.assertEqual(after.delta(before), {"queries": 12288, "hits": 4096, "computed": 8192})
        self.assertEqual(evidence["lookup_delta"]["queries"], 1574912)
        self.assertEqual(evidence["counter_basis"], "prompt-tokens-by-source")
        self.assertEqual(evidence["prompt_token_source_delta"]["local_cache_hit"], 4096)
        with self.assertRaisesRegex(BenchmarkError, "counters reset"):
            snapshot(1574913, 8192, 4095).delta(after)

    def test_older_metric_snapshots_keep_lookup_accounting(self) -> None:
        before = VllmMetrics(10, 4, 6, 64, True)
        after = VllmMetrics(20, 8, 12, 64, True)
        self.assertEqual(after.delta(before), {"queries": 10, "hits": 4, "computed": 6})
        self.assertNotIn("counter_basis", after.batch_evidence(before))


if __name__ == "__main__":
    unittest.main()
