"""Recompute v2 outputs from the immutable requests and checked batches."""

import math
import re
from collections import Counter
from statistics import fmean

from .cache import POLICIES
from .coding_run import assess, cache_account, filename, matrix, sample_options
from .errors import BenchmarkError
from .storage import digest, read_json
from .workload.coding import CODING, EXACT_APPEND_TOKENS, reference_vectors
from .workload.metrics import summarize


def check(ok, why):
    if not ok:
        raise BenchmarkError(why)


def checked(path, field):
    envelope = read_json(path)
    value = envelope[field]
    check(digest(value) == envelope["sha256"], f"saved {field} hash mismatch in {path.name}")
    return value


def read_payload(directory, row, settings, repeat, seen, overhead, prime):
    key = row["request_sha256"]
    check(
        isinstance(key, str) and re.fullmatch("[a-f0-9]{64}", key) and key not in seen,
        "invalid or duplicated coding request identity",
    )
    seen.add(key)
    payload = read_json(directory / "requests" / f"{key}.json.gz")
    check(digest(payload) == key, "saved coding request differs from its digest")
    prompt = payload.pop("prompt")
    sample = sample_options(settings, repeat)
    suppress = sample.pop("suppress_tokens")
    expected = {k: v for k, v in sample.items() if v is not None}
    count = POLICIES[settings["adapter"]].prime_output if prime else settings["output_tokens"]
    expected.update(model=settings["model"], max_tokens=count, stream=not prime)
    if suppress:
        expected["logit_bias"] = {str(i): -100 for i in suppress}
    if not prime:
        expected["stream_options"] = {"include_usage": True}
    if settings.get("generation_policy") != "fixed-output" and (stops := settings["renderer"]["stop"]):
        expected["stop"] = stops
    check(payload == expected, "saved coding request decoding configuration differs")
    if settings["prompt_format"] == "token-ids":
        check(
            isinstance(prompt, list)
            and len(prompt) + overhead == row["prompt_tokens"]
            and all(type(t) is int and t >= 0 for t in prompt),
            "saved coding prompt IDs disagree with usage",
        )
    else:
        check(isinstance(prompt, str) and prompt, "missing saved text prompt")
    return prompt


def summarize_batch(directory, batch, settings, quals, seen):
    clients, depth, repeat = batch["clients"], batch["depth_target"], batch["repeat"]
    q = quals.get(batch["epoch"])
    check(q is not None, "missing coding batch qualification")
    requests, histories, primes = batch["requests"], batch["history_tokens"], batch["primes"]
    check(len(requests) == len(histories) == len(primes) == clients, "coding batch has missing lanes")
    computed = [r.copy() for r in requests]
    metrics = cache_account(settings, computed, histories, batch["cache_metrics"])
    check(
        metrics == batch["cache_metrics"] and computed == requests,
        "coding cache counters differ from server evidence",
    )
    rows = []
    for slot, (r, h, p) in enumerate(zip(requests, histories, primes)):
        check(
            r["slot"] == slot and type(h) is int and 0 <= depth - h <= max(512, int(depth * 0.05)),
            "invalid coding history length or lane",
        )
        prompt = read_payload(directory, r, settings, repeat, seen, q["prompt_overhead"], False)
        check((p is not None) == bool(depth), "missing or unexpected coding prime")
        if p:
            prefix = read_payload(directory, p, settings, repeat, seen, q["prompt_overhead"], True)
            policy = POLICIES[settings["adapter"]]
            check(
                p["prompt_tokens"] == h + policy.prime_extra_input
                and p["completion_tokens"] == policy.prime_output
                and p["request_start"] < p["stream_end"] <= batch["batch_start"]
                and prompt[: len(prefix)] == prefix,
                "prime does not match history size, token prefix or barrier",
            )
        check(r["followup_prompt_tokens"] > 0, "empty coding append")
        if settings["workload"] in EXACT_APPEND_TOKENS:
            check(r["followup_prompt_tokens"] == EXACT_APPEND_TOKENS[settings["workload"]], "incorrect exact-append length")
        start, first, last, end = (
            r[k] for k in ("request_start", "first_output", "last_output", "stream_end")
        )
        n = r["completion_tokens"]
        if settings.get("generation_policy") == "fixed-output":
            check(n == settings["output_tokens"], "fixed-output count differs from the selected benchmark count")
        check(
            r["usage"]["completion_tokens"] == n
            and r["usage"]["prompt_tokens"] == r["prompt_tokens"]
            and r["usage"].get("prompt_tokens_details") == r["prompt_tokens_details"],
            "saved usage differs from the request evidence",
        )
        check(
            type(n) is int
            and 0 <= n <= settings["output_tokens"]
            and math.isfinite(start)
            and math.isfinite(end)
            and batch["batch_start"] <= start < end,
            "invalid coding output count or request clocks",
        )
        check(
            (first is None and last is None and r["stream_event_count"] == 0)
            or (
                first is not None
                and last is not None
                and start <= first <= last <= end
                and r["stream_event_count"] > 0
            ),
            "invalid first streamed output boundary",
        )
        events = r["events"]
        check(
            "".join(e["text"] for e in events) == r["content"]
            and all(start <= e["at"] <= end for e in events)
            and all(a["at"] <= b["at"] for a, b in zip(events, events[1:])),
            "saved output stream disagrees with content",
        )
        first_event = next((e for e in events if e["generation_event"]), None)
        burst = first_event.get("token_ids") if first_event else None
        first_count = len(burst) if burst else None
        check(first_count is None or first_count <= n, "invalid first SSE token count")
        remaining = max(0, n - (first_count if first_count is not None else 1))
        prime_seconds = p["stream_end"] - p["request_start"] if p else None
        prime_hits = (p["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") if p else None
        rows.append(
            {
                "lane": slot + 1,
                "request_sha256": r["request_sha256"],
                "history_tokens": h,
                "append_tokens": r["followup_prompt_tokens"],
                "prime_seconds": prime_seconds,
                "prime_cached_tokens": prime_hits,
                "cold_prime_tokens_per_second": p["prompt_tokens"] / prime_seconds
                if p and prime_hits == 0
                else None,
                "cached_tokens": r["cached_depth_tokens"],
                "cached_beyond_history_tokens": max(0, r["cached_depth_tokens"] - h),
                "computed_prompt_tokens": r["new_prompt_tokens"],
                "replayed_history_tokens": r["replayed_history_tokens"],
                "cache_evidence": r["cache_evidence"],
                "output_tokens": n,
                "finish_reason": r["finish_reason"],
                "first_token_seconds": first - start if first is not None else None,
                "turn_seconds": end - start,
                "pp_tps": r["followup_prompt_tokens"] / (first - start) if first and first > start else None,
                "tg_tps": remaining / (end - first) if remaining and first and end > first else None,
                "post_first_tokens": remaining,
                "first_event_tokens": first_count,
                "decode_basis": "first-event-token-ids"
                if first_count is not None
                else "one-token-first-event-estimate",
                "whole_turn_output_tokens_per_second": n / (end - start),
                "streamed_generation_events": r["stream_event_count"],
                "content": r["content"],
                "usage": r["usage"],
                "response_extensions": r["response_extensions"],
                "server_timings": r["response_extensions"].get("timings"),
                **assess(r, settings),
            }
        )
    # Aggregate post-first rates only when every lane has an observable first event.
    # A one-token reply adds no post-first token and remains in the batch.
    firsts = [r["first_output"] for r in requests]
    pp = tg = None
    if all(x is not None for x in firsts):
        pp = sum(r["followup_prompt_tokens"] for r in requests) / (max(firsts) - batch["batch_start"])
        total = sum(r["post_first_tokens"] for r in rows)
        if total:
            tg = total / (max(r["stream_end"] for r in requests) - min(firsts))
    return {"repeat": repeat + 1, "pp_tps": pp, "tg_tps": tg, "cache_metrics": metrics, "requests": rows}


def report_coding(directory, settings):
    check(
        settings["protocol"] == "model-rendered-coding-v2" and settings["workload"] in CODING,
        "unsupported v2 workload",
    )
    if settings["workload"] == "coding-append-8k-v2" or settings.get("generation_policy") == "fixed-output":
        from .execution_contract import validate_execution_contract
        validate_execution_contract(settings)
    quals = {p.stem: checked(p, "qualification") for p in (directory / "qualification").glob("*.json")}
    goldens = reference_vectors(
        settings["renderer"], require_prefix=settings.get("generation_policy") != "fixed-output"
    )
    for q in quals.values():
        expected = [
            {"prompt_tokens": len(g["token_ids"]) + q["prompt_overhead"], "sha256": digest(g["token_ids"])}
            for g in goldens
        ]
        check(
            q["goldens"] == expected
            and (settings.get("generation_policy") != "fixed-output" or q.get("golden_evidence") == "offline")
            and q["prompt_overhead"] == settings["renderer"].get("expected_prompt_overhead", 0),
            "invalid coding renderer qualification",
        )
    batches = directory / "batches"
    seen = set()
    checked_files = set()
    passed_warmups = set()
    failed_warmups = {}
    for path in batches.glob("warmup-*.json"):
        b = checked(path, "batch")
        check(
            b["phase"] == "warmup"
            and b["repeat"] == -1
            and b["case"] in settings["cases"]
            and (b["depth_target"] == 0 or b["depth_target"] in settings["depths"])
            and b["clients"] in settings["concurrency"]
            and path.name == f"warmup-c{b['clients']}-{b['epoch']}.json",
            "invalid coding warmup identity",
        )
        warm = summarize_batch(directory, b, settings, quals, seen)
        reasons = sorted({reason for r in warm["requests"] for reason in r["review_reasons"]})
        if reasons:
            failed_warmups[path.name] = reasons
        else:
            passed_warmups.add((b["epoch"], b["clients"]))
        checked_files.add(path)
    grouped = {}
    missing = []
    completed = 0
    planned = 0
    flags = Counter()
    reasons = Counter()
    flagged = 0
    decode_bases = Counter()
    capped = 0
    evidence = set()
    for c, d, case, r in matrix(settings):
        planned += c
        key = (c, d, case)
        repeats = grouped.setdefault(key, [])
        path = batches / filename(c, d, case, r)
        if not path.exists():
            missing.append(dict(concurrency=c, history_target=d, case=case, repeat=r + 1))
            continue
        b = checked(path, "batch")
        check(
            (b["clients"], b["depth_target"], b["case"], b["repeat"], b["phase"]) == (*key, r, "measured"),
            "measured coding batch does not match the plan",
        )
        check(
            (b["epoch"], c) in passed_warmups, "measured coding batch lacks a structurally qualified warm-up"
        )
        item = summarize_batch(directory, b, settings, quals, seen)
        repeats.append(item)
        completed += c
        for req in item["requests"]:
            flags[req["answer_status"]] += 1
            reasons.update(req["review_reasons"])
            flagged += bool(req["review_reasons"])
            basis = req["decode_basis"] if req["tg_tps"] is not None else "undefined-rate"
            decode_bases[basis] += 1
            capped += int(req["output_cap_reached"])
            evidence.add(req["cache_evidence"])
        checked_files.add(path)
    check(checked_files == set(batches.glob("*.json")), "unexpected coding batch file")
    rows = []

    def mean_rate(repeats, key):
        values = [r[key] for r in repeats if r[key] is not None]
        return summarize(values) if values else None

    for (c, d, case), repeats in grouped.items():
        rr = [r for b in repeats for r in b["requests"]]
        rows.append(
            {
                "concurrency": c,
                "history_target": d,
                "case": case,
                "repeats": repeats,
                "mean_history_tokens": fmean(r["history_tokens"] for r in rr) if rr else None,
                "mean_append_tokens": fmean(r["append_tokens"] for r in rr) if rr else None,
                "prefill_tokens_per_second": mean_rate(repeats, "pp_tps"),
                "decode_tokens_per_second": mean_rate(repeats, "tg_tps"),
                "measured_repeats": len(repeats),
                "decode_rate_repeats": sum(b["tg_tps"] is not None for b in repeats),
            }
        )
    failure = directory / "last-error.json"
    public = {k: v for k, v in settings.items() if k not in {"endpoint_sha256", "schema_version"}}
    return {
        "schema_version": 2,
        **({"generation_policy": settings["generation_policy"]} if "generation_policy" in settings else {}),
        "status": "partial" if missing else "complete",
        "settings": public,
        "planned_timed_requests": planned,
        "completed_timed_requests": completed,
        "missing_batches": missing,
        "cache_evidence": sorted(evidence),
        "answer_status_counts": dict(flags),
        "workload_status": "needs-review"
        if flagged or failed_warmups
        else "pending"
        if missing
        else "passed",
        "requests_requiring_review": flagged,
        "review_reason_counts": dict(reasons),
        "failed_warmups": failed_warmups,
        "decode_basis_counts": dict(decode_bases),
        "output_cap_reached_count": capped,
        "rows": rows,
        "last_error": read_json(failure)["message"] if missing and failure.exists() else None,
    }


def coding_table(result):
    summary = [
        f"{result['settings']['model']} · {result['settings']['mode']} · {result['settings']['workload']}",
        f"Measurements {result['status']} · {result['completed_timed_requests']}/{result['planned_timed_requests']} timed requests",
        f"Workload {result['workload_status']} · {result['requests_requiring_review']} measured replies require review; "
        f"{len(result['failed_warmups'])} failed warm-ups.",
        "Clients  Case       Target   History    Append      PP tok/s   Decode after first event (tok/s)",
    ]
    for row in result["rows"]:

        def number(val):
            return "—" if val is None else f"{val:,.2f}"

        pp, tg = row["prefill_tokens_per_second"], row["decode_tokens_per_second"]
        summary.append(
            f"{row['concurrency']:>7}  {row['case']:<9} {row['history_target']:>7,} "
            f"{number(row['mean_history_tokens']):>9} {number(row['mean_append_tokens']):>9} "
            f"{number(pp and pp['mean']):>13} {number(tg and tg['mean']):>12}"
        )
    bases = result["decode_basis_counts"]
    summary.append(
        f"Client-observed decode used a one-token first-event estimate for {bases.get('one-token-first-event-estimate', 0)} "
        f"requests and reported first-event token IDs for {bases.get('first-event-token-ids', 0)}. "
        f"{bases.get('undefined-rate', 0)} had no defined steady decode rate."
    )
    summary.append(
        f"{result['output_cap_reached_count']} replies reached the configured output length. "
        f"Answer status counts {result['answer_status_counts']}."
    )
    if result["last_error"]:
        summary.append(result["last_error"])
    return "\n".join(summary)
