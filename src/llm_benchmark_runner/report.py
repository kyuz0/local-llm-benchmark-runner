from __future__ import annotations

import math
import re
from pathlib import Path
from statistics import fmean

from .cache import POLICIES, record_cache
from .errors import BenchmarkError
from .runner import batch_path
from .storage import digest, read_json
from .workload.metrics import batch_metrics, request_metrics, summarize
from .workload.profiles import APPEND, OUTPUT, PROTOCOL, legacy_sampling


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BenchmarkError(message)


def verify_payload(directory, evidence, seen, settings, policy, repeat, depth, overhead, *, prime):
    request_hash = evidence["request_sha256"]
    require(bool(re.fullmatch(r"[a-f0-9]{64}", request_hash)), "invalid request hash")
    require(request_hash not in seen, "a request was reused")
    seen.add(request_hash)
    body = read_json(directory / "requests" / f"{request_hash}.json.gz")
    require(digest(body) == request_hash, "saved request does not match its hash")
    prompt = body.pop("prompt")
    max_tokens = policy.prime_output if prime else OUTPUT
    expected_input = depth + (policy.prime_extra_input if prime else APPEND)
    sampling = legacy_sampling(settings, repeat)
    sampling.update(drafter=settings["drafter"], top_k=settings["top_k"])
    expected = {
        "model": settings["model"], "max_tokens": max_tokens, "stream": not prime,
        **{key: value for key, value in sampling.items() if value is not None},
    }
    if not prime:
        expected["stream_options"] = {"include_usage": True}
    if settings["suppress_tokens"]:
        expected["logit_bias"] = {str(token): -100 for token in settings["suppress_tokens"]}
    require(body == expected, "saved request differs from the requested workload")
    require(
        evidence["prompt_tokens"] == expected_input and evidence["completion_tokens"] == max_tokens,
        "saved token counts differ from the workload",
    )
    if settings["prompt_format"] == "token-ids":
        require(
            isinstance(prompt, list) and all(type(token) is int and token >= 0 for token in prompt)
            and len(prompt) == expected_input - overhead,
            "saved token array has unexpected input tokens",
        )
    else:
        require(isinstance(prompt, str) and bool(prompt), "saved raw prompt is not text")
    return prompt


def verify_batch(directory, path, key, settings, qualifications, seen, *, phase="measured"):
    batch = read_json(path)
    concurrency, depth, repeat = key
    require(
        (batch["concurrency"], batch["depth"], batch["repeat"], batch["phase"])
        == (concurrency, depth, repeat, phase),
        "saved batch has the wrong concurrency, depth, repeat or phase",
    )
    stamp = batch["batch_start"]
    require(type(stamp) in (int, float) and math.isfinite(stamp), "invalid batch clock")
    require(len(batch["requests"]) == len(batch["primes"]) == concurrency, "saved batch has missing requests")
    policy = POLICIES[settings["adapter"]]
    overhead = qualifications[batch["epoch"]]["prompt_overhead"]
    for slot, (request, prime) in enumerate(zip(batch["requests"], batch["primes"])):
        prompt = verify_payload(directory, request, seen, settings, policy, repeat, depth, overhead, prime=False)
        require(request["slot"] == slot and request["token_events"] >= 1, "invalid lane or missing generation")
        require(
            all(math.isfinite(request[key]) for key in ("request_start", "first_output", "last_output", "stream_end"))
            and stamp <= request["request_start"] < request["first_output"]
            <= request["last_output"] < request["stream_end"],
            "request clocks are out of order",
        )
        if depth:
            require(isinstance(prime, dict), "saved batch is missing a history request")
            prefix = verify_payload(directory, prime, seen, settings, policy, repeat, depth, overhead, prime=True)
            ends_before_batch = 0 < prime["request_start"] < prime["stream_end"] <= stamp
            matches = prompt[:len(prefix)] == prefix
            require(ends_before_batch and matches, "timed request did not follow its matching history request")
        else:
            require(prime is None, "depth zero must skip the history request")

    requests = [dict(request) for request in batch["requests"]]
    for request in requests:
        for key in ("cached_depth_tokens", "new_prompt_tokens", "replayed_history_tokens",
                    "followup_prompt_tokens", "cache_evidence"):
            request.pop(key, None)
    metrics = record_cache(
        policy, requests, depth, batch["cache_metrics"],
        missing_cached_zero=settings["missing_cached_zero"],
    )
    require(requests == batch["requests"] and metrics == batch["cache_metrics"],
            "saved cache counts disagree with the server evidence")
    return {
        "repeat": repeat + 1,
        **batch_metrics(requests, stamp),
        "cache_metrics": metrics,
        "requests": [request_summary(request, stamp) for request in requests],
    }


def request_summary(request: dict, batch_start: float) -> dict:
    started = request["request_start"]
    return {
        "lane": request["slot"] + 1,
        "request_sha256": request["request_sha256"],
        "prompt_tokens": request["prompt_tokens"],
        "output_tokens": request["completion_tokens"],
        "cached_tokens": request["cached_depth_tokens"],
        "computed_prompt_tokens": request["new_prompt_tokens"],
        "replayed_history_tokens": request["replayed_history_tokens"],
        "tokens_credited_for_prefill": request.get("followup_prompt_tokens", request["new_prompt_tokens"]),
        "cache_evidence": request["cache_evidence"],
        "finish_reason": request["finish_reason"],
        "request_start_seconds_from_batch": started - batch_start,
        "first_token_seconds": request["first_output"] - started,
        "stream_end_seconds": request["stream_end"] - started,
        **request_metrics(request),
        "server_timings": request["response_extensions"].get("timings"),
    }


def report(directory: Path) -> dict:
    envelope = read_json(directory / "run.json")
    settings = envelope["settings"]
    require(digest(settings) == envelope["settings_sha256"], "run settings do not match their saved hash")
    if settings["schema_version"] == 2:
        from .coding_report import report_coding
        return report_coding(directory, settings)
    require(settings["schema_version"] == 1 and settings["protocol"] == PROTOCOL, "unsupported run format")
    qualifications = {path.stem: read_json(path) for path in (directory / "qualification").glob("*.json")}
    for qualification in qualifications.values():
        overhead = qualification["prompt_overhead"]
        require(
            qualification["status"] == "passed" and type(overhead) is int and overhead >= 0
            and [(p["local_tokens"], p["server_tokens"]) for p in qualification["probes"]]
            == [(n, n + overhead) for n in ((2048, 2304) if qualification.get("calibration_version") == 2 else (128, 256))],
            "endpoint qualification is inconsistent",
        )
    seen: set[str] = set()
    rows, pending = [], []
    batches = directory / "batches"
    checked_files = set()
    for concurrency in settings["concurrency"]:
        warmups = set()
        for path in batches.glob(f"c{concurrency}-warmup-*.json"):
            verify_batch(directory, path, (concurrency, 0, -1), settings, qualifications, seen, phase="warmup")
            warmups.add(read_json(path)["epoch"])
            checked_files.add(path)
        for depth in settings["depths"]:
            repeats = []
            for repeat in range(settings["repeats"]):
                key = (concurrency, depth, repeat)
                path = batch_path(batches, *key)
                if not path.exists():
                    pending.append({"concurrency": concurrency, "history_tokens": depth, "repeat": repeat + 1})
                    continue
                require(read_json(path)["epoch"] in warmups, "a measured batch has no matching warmup")
                repeats.append(verify_batch(directory, path, key, settings, qualifications, seen))
                checked_files.add(path)
            requests = [request for item in repeats for request in item["requests"]]
            rows.append({
                "concurrency": concurrency,
                "history_tokens": depth,
                "mean_cached_tokens": fmean(r["cached_tokens"] for r in requests) if requests else None,
                "mean_replayed_history_tokens": fmean(r["replayed_history_tokens"] for r in requests)
                if requests else None,
                "max_first_token_seconds": max((r["first_token_seconds"] for r in requests), default=None),
                "prefill_tokens_per_second": summarize(item["pp_tps"] for item in repeats) if repeats else None,
                "decode_tokens_per_second": summarize(item["tg_tps"] for item in repeats) if repeats else None,
                "repeats": repeats,
            })
    require(checked_files == set(batches.glob("*.json")), "run contains an unexpected batch")
    public_settings = {key: value for key, value in settings.items()
                       if key not in {"endpoint_sha256", "tokenizer_path", "schema_version"}}
    failure = directory / "last-error.json"
    return {
        "schema_version": 1,
        "status": "partial" if pending else "complete",
        "settings": public_settings,
        "planned_timed_requests": sum(settings["concurrency"]) * len(settings["depths"]) * settings["repeats"],
        "completed_timed_requests": sum(row["concurrency"] * len(row["repeats"]) for row in rows),
        "cache_evidence": sorted({request["cache_evidence"] for row in rows
                                  for batch in row["repeats"] for request in batch["requests"]}),
        "last_error": read_json(failure)["message"] if pending and failure.exists() else None,
        "missing_batches": pending,
        "rows": rows,
    }


def render_table(result: dict) -> str:
    if result["schema_version"] == 2:
        from .coding_report import coding_table
        return coding_table(result)
    def rate(summary):
        if summary is None:
            return "—"
        mean, spread = summary["mean"], summary["stddev"]
        return f"{mean:,.2f} ± {spread:,.2f}" if spread is not None else f"{mean:,.2f}"

    def count(value, *, decimals=1):
        return f"{value:,.{decimals}f}" if value is not None else "—"

    settings = result["settings"]
    lines = [
        f'{settings["model"]} · {settings["mode"]} · {settings["workload"]} · {settings["adapter"]}'
        f' · {settings["prompt_format"]}',
        f'{result["status"].capitalize()} · '
        f'{result["completed_timed_requests"]}/{result["planned_timed_requests"]} timed requests',
        "",
        f'{"Clients":>7} {"History":>9} {"Cached":>10} {"Replayed":>10} '
        f'{"Prefill tok/s":>21} {"Decode tok/s":>21} {"Max TTFT s":>11}',
    ]
    for row in result["rows"]:
        lines.append(
            f'{row["concurrency"]:>7} {row["history_tokens"]:>9,} '
            f'{count(row["mean_cached_tokens"]):>10} {count(row["mean_replayed_history_tokens"]):>10} '
            f'{rate(row["prefill_tokens_per_second"]):>21} {rate(row["decode_tokens_per_second"]):>21} '
            f'{count(row["max_first_token_seconds"], decimals=3):>11}'
        )
    lines += ["", "Rates are aggregate mean ± sample standard deviation. Cached and replayed tokens are per request."]
    if result["cache_evidence"]:
        lines.append("Cache evidence: " + ", ".join(result["cache_evidence"]) + ".")
    if result["last_error"]:
        lines.append(result["last_error"])
    return "\n".join(lines)
