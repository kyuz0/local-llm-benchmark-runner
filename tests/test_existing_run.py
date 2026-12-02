"""One point from a validated B70 Vulkan standard C1 curve."""

import pytest

from llm_benchmark_runner.workload.metrics import batch_metrics, summarize


def test_saved_64k_observations_reproduce_original_rates():
    batches = [
        (0.01929078200191725, 23.391000420000637, 38.545397399007925),
        (0.021744251003838144, 23.368053561003762, 38.521370606002165),
    ]
    rates = [
        batch_metrics([{
            "request_start": start,
            "first_output": first,
            "stream_end": end,
            "last_output": end,
            "new_prompt_tokens": 2048,
            "completion_tokens": 256,
        }], 0.0)
        for start, first, end in batches
    ]
    assert summarize(item["pp_tps"] for item in rates)["mean"] == pytest.approx(87.59802942365049)
    assert summarize(item["tg_tps"] for item in rates)["mean"] == pytest.approx(16.827399131573376)
