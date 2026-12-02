from __future__ import annotations

import statistics
from typing import Any, Iterable

from ..errors import BenchmarkError


def request_metrics(observation: dict[str, Any]) -> dict[str, float]:
    new_prompt = int(observation.get("followup_prompt_tokens", observation["new_prompt_tokens"]))
    completion = int(observation["completion_tokens"])
    start = float(observation["request_start"])
    first = float(observation["first_output"])
    # Completion usage counts generated tokens even when their rendered text is
    # empty or suppressed.  The stream completion therefore marks the final
    # generated-token boundary; the last non-empty text delta does not.
    end = float(observation.get("stream_end", observation["last_output"]))
    if new_prompt <= 0 or completion < 2 or not (start < first < end):
        raise BenchmarkError("invalid request timing or token counts")
    return {
        "pp_tps": new_prompt / (first - start),
        "tg_tps": (completion - 1) / (end - first),
    }


def batch_metrics(observations: list[dict[str, Any]], batch_start: float) -> dict[str, float]:
    if not observations:
        raise BenchmarkError("cannot calculate an empty batch")
    first = [float(item["first_output"]) for item in observations]
    end = [float(item.get("stream_end", item["last_output"])) for item in observations]
    pp_window = max(first) - batch_start
    tg_window = max(end) - min(first)
    if pp_window <= 0 or tg_window <= 0:
        raise BenchmarkError("invalid batch timing window")
    return {
        "pp_tps": sum(
            int(item.get("followup_prompt_tokens", item["new_prompt_tokens"]))
            for item in observations
        ) / pp_window,
        "tg_tps": sum(int(item["completion_tokens"]) - 1 for item in observations) / tg_window,
    }


def summarize(values: Iterable[float]) -> dict[str, float | None]:
    samples = [float(value) for value in values]
    if not samples:
        raise BenchmarkError("cannot summarize no samples")
    return {
        "mean": statistics.fmean(samples),
        "stddev": statistics.stdev(samples) if len(samples) > 1 else None,
    }
