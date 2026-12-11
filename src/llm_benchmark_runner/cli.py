from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

from .coding_run import CodingRunner
from .workload.coding import CASES, CODING, EXACT, EXACT_APPEND_TOKENS, load_profile, select_pack
from .cache import POLICIES
from .errors import BenchmarkError
from .report import render_table, report
from .runner import Runner
from .storage import digest, read_json, write_json
from .tokenization import TokenCounter
from .workload.profiles import APPEND, DEPTHS, OUTPUT, PROTOCOL, REPEATS, WORKLOADS, concurrency_levels
from .workload.trace import trace_identity


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Measure prompt processing and decode on a raw Completions server")
    commands = cli.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("probe", "check model, tokenizer, streaming and cache usage with one follow-up"),
        ("run", "measure the full history curve and save the requests and results"),
        ("fixture", "inspect rendered coding fixture lengths without contacting a server"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--base-url", required=name != "fixture", default="http://localhost", help="HTTP server base URL, with an optional /v1 suffix")
        command.add_argument("--model", required=True, help="exact model ID shown by GET /v1/models")
        command.add_argument("--tokenizer", type=Path, required=True, help="tokenizer.json for the served model")
        command.add_argument("--adapter", choices=POLICIES, required=True, help="server cache and streaming format")
        command.add_argument("--prompt-format", choices=("token-ids", "text"), help="default: text for Loom, token-ids for other adapters")
        command.add_argument("--workload", choices=[*EXACT_APPEND_TOKENS, *WORKLOADS, "legacy-standard", "legacy-speculative-production"], default="standard")
        command.add_argument("--context-root", type=Path, help="unpacked aiohttp 3.14.3 source or root of a custom pack")
        command.add_argument("--context-pack", type=Path, help="ordered manifest of frozen context files under --context-root")
        command.add_argument("--renderer-profile", type=Path, help="model template, independent golden IDs and decoding settings")
        command.add_argument("--cases", help="comma-separated coding case IDs: patch,test,diagnosis")
        command.add_argument("--depths", help="comma-separated history token targets, e.g. 8192,65536")
        command.add_argument("--repeats", type=int, help="coding repeats per case and depth")
        command.add_argument("--max-output-tokens", type=int, help="coding output cap including reasoning")
        command.add_argument("--seed", type=int, default=424242, help="paired coding sampling and fixture seed")
        command.add_argument("--api-key-env", help="environment variable containing the bearer token")
        command.add_argument("--timeout", type=int, default=3600, help="time limit in seconds per timed request")
        command.add_argument("--drafter", help="request drafter name, if the server uses this field")
        command.add_argument("--top-k", type=int, help="request top-k override")
        command.add_argument("--temperature", type=float, help="explicit legacy deployment temperature")
        command.add_argument("--fixture-set", help="pair fresh legacy request prompts across serving modes using this name")
        command.add_argument("--suppress-token", type=int, action="append", default=[])
        command.add_argument("--missing-cached-zero", action="store_true",
                             help="treat omitted cache usage as zero only on fresh requests")
        command.add_argument("--allow-disabled-cache", action="store_true",
                             help="accept vLLM counters when the server declares prefix caching disabled")
        if name in {"probe", "run"}:
            command.add_argument("--endpoint-identity", help="controller-owned logical endpoint identity across SSH forwards")
        if name == "run":
            command.add_argument("--ready-command-file", type=Path, help="JSON argv array to run after each warm-up and before timing")
            command.add_argument("--progress-file", type=Path, help="append structured progress events to this JSON-lines file")
            command.add_argument("--concurrency", default="1", help="positive count, comma-separated counts, or standard")
            command.add_argument("--mode", default="baseline", help="label for the served mode, e.g. MTP3")
            command.add_argument("--out", type=Path, required=True, help="new directory for local run evidence")
            command.add_argument("--resume", action="store_true", help="rerun only missing batches using the same settings")
    for name, help_text in (("validate", "check the saved workload and its measurements"),
                            ("report", "print a saved run as a table or JSON")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("directory", type=Path)
        if name == "report":
            command.add_argument("--format", choices=("table", "json"), default="table")
    return cli


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def resolve(args) -> tuple[dict, TokenCounter, str]:
    endpoint = args.base_url.rstrip("/")
    parts = urlsplit(endpoint)
    if (
        parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
        or parts.password is not None or parts.query or parts.fragment
    ):
        raise BenchmarkError("use a valid HTTP(S) base URL and pass credentials with --api-key-env")
    endpoint = endpoint if endpoint.endswith("/v1") else endpoint + "/v1"
    identity = getattr(args, "endpoint_identity", None)
    if identity is not None and not identity.strip():
        raise BenchmarkError("--endpoint-identity requires a nonempty controller-owned target ID")
    prompt_format = args.prompt_format or ("text" if args.adapter == "loom" else "token-ids")
    if args.adapter == "loom" and prompt_format != "text":
        raise BenchmarkError("the Loom raw endpoint requires --prompt-format text")
    if args.timeout < 1:
        raise BenchmarkError("--timeout must be a positive number of seconds")
    if args.allow_disabled_cache and args.adapter != "vllm":
        raise BenchmarkError("--allow-disabled-cache requires the vllm adapter")
    if any(token < 0 for token in args.suppress_token):
        raise BenchmarkError("suppressed token IDs must be nonnegative")
    args.workload = args.workload.removeprefix("legacy-")
    tokenizer = TokenCounter.load(args.tokenizer)
    settings = {
        "schema_version": 1, "protocol": PROTOCOL, "adapter": args.adapter,
        "model": args.model, "mode": getattr(args, "mode", "probe"), "workload": args.workload,
        "prompt_format": prompt_format, "trace": trace_identity(),
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "endpoint_sha256": digest(endpoint if identity is None else {"managed_endpoint": identity}),
        "concurrency": list(concurrency_levels(getattr(args, "concurrency", "1"))),
        "depths": list(DEPTHS), "followup_tokens": APPEND, "output_tokens": OUTPUT, "repeats": REPEATS,
        "fixture_set": "deepseek-v41-production-v1" if args.workload == "speculative-production" else "standard",
        "drafter": args.drafter, "top_k": args.top_k, "suppress_tokens": sorted(set(args.suppress_token)),
        "missing_cached_zero": args.missing_cached_zero, "allow_disabled_cache": args.allow_disabled_cache,
    }
    if args.depths is not None:
        depths = [int(n) for n in args.depths.split(",")]
        if not depths or min(depths) < 0 or depths != sorted(set(depths)):
            raise BenchmarkError("depths must be nonnegative, sorted and unique")
        settings["depths"] = depths
    if args.workload in CODING:
        if args.temperature is not None or args.fixture_set is not None:
            raise BenchmarkError("coding workloads take sampling from their renderer and pairing from --seed")
        profile = load_profile(args.renderer_profile, args.model, tokenizer, settings["tokenizer_sha256"])
        cases = args.cases.split(",") if args.cases else ["patch"]
        if not cases or len(set(cases)) != len(cases) or set(cases) - CASES["cases"].keys():
            raise BenchmarkError("choose distinct coding cases: patch,test,diagnosis")
        cap = args.max_output_tokens if args.max_output_tokens is not None else OUTPUT
        repeats = args.repeats if args.repeats is not None else REPEATS
        if type(cap) is not int or cap < 2 or repeats < 1:
            raise BenchmarkError("set a positive --max-output-tokens or profile budget and positive --repeats")
        args.context = select_pack(args.context_root, args.context_pack)
        settings.pop("trace")
        settings.update(schema_version=2, protocol="model-rendered-coding-v2", renderer=profile,
                        pack=args.context.identity, cases=cases, repeats=repeats,
                        output_tokens=cap, followup_tokens=EXACT_APPEND_TOKENS[args.workload], generation_policy="fixed-output",
                        fixture_set=args.context.identity["id"], seed=args.seed)
    else:
        if any(v is not None for v in (args.context_root, args.context_pack, args.renderer_profile, args.cases, args.repeats, args.max_output_tokens)) or args.seed != 424242:
            raise BenchmarkError("coding fixture options require a v2 coding workload")
        if settings["depths"][0] != 0:
            raise BenchmarkError("legacy curves start at depth zero")
        if args.workload == "speculative-production" and settings["depths"] != list(DEPTHS):
            raise BenchmarkError("speculative-production uses the full standard depth curve")
        if args.temperature is not None:
            if not math.isfinite(args.temperature) or args.temperature < 0:
                raise BenchmarkError("--temperature must be finite and nonnegative")
            settings["request_temperature"] = args.temperature
        if args.fixture_set is not None:
            if not args.fixture_set.strip():
                raise BenchmarkError("--fixture-set requires a nonempty name")
            settings.update(fixture_set=args.fixture_set, paired_fixtures=True)
    return settings, tokenizer, endpoint


def run(args) -> int:
    settings, tokenizer, endpoint = resolve(args)
    ready_command = None
    if args.ready_command_file:
        ready_command = read_json(args.ready_command_file)
        if not isinstance(ready_command, list) or not ready_command or not all(isinstance(arg, str) for arg in ready_command) or not ready_command[0]:
            raise BenchmarkError("--ready-command-file must contain a JSON argv array with an executable")
    directory = args.out.resolve()
    if not args.resume:
        try:
            directory.mkdir(parents=True)
        except FileExistsError as error:
            raise BenchmarkError("output directory already exists; use --resume or choose a new directory") from error
    with (directory / ".lock").open("a") as lock:
        if args.progress_file:
            args.progress_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BenchmarkError("this run directory is already in use") from error
        envelope = {"settings": settings, "settings_sha256": digest(settings)}
        manifest = directory / "run.json"
        if args.resume:
            if read_json(manifest) != envelope:
                raise BenchmarkError("resume settings differ from the original run")
            previous = report(directory)
            if previous.get("failed_warmups"):
                raise BenchmarkError("a saved coding warm-up needs review; inspect the response and start a new run with the corrected settings")
            if previous["status"] == "complete":
                if (directory / "result.json").exists():
                    check_export(directory, previous)
                    raise BenchmarkError("run is already complete; use report to read it")
                return finish(directory, previous)
        else:
            for child in ("requests", "batches", "qualification"):
                (directory / child).mkdir()
            write_json(manifest, envelope)
        runner = (CodingRunner if settings["schema_version"] == 2 else Runner)(
            settings=settings, endpoint=endpoint, api_key_env=args.api_key_env, timeout=args.timeout,
            tokenizer=tokenizer, directory=directory, progress=progress,
            ready_command=ready_command, progress_file=args.progress_file,
            **({"pack":args.context} if settings["schema_version"] == 2 else {}),
        )
        levels = tuple(settings["concurrency"])
        if args.endpoint_identity is not None:
            write_json(directory / f"transport-{runner.epoch}.json", {
                "epoch": runner.epoch, "endpoint": endpoint, "endpoint_identity": args.endpoint_identity,
            })
        total = sum(levels) * len(settings["depths"]) * settings["repeats"] * len(settings.get("cases", [None]))
        try:
            runner.emit("start", f"Measuring {total} timed requests across {len(settings['depths'])} history depths")
            asyncio.run(runner.run(levels))
        except KeyboardInterrupt:
            save_failure(directory, runner, "Run interrupted.")
            runner.emit("interrupted", f"Run interrupted. Saved measurements are in {directory}")
            return 130
        except (BenchmarkError, aiohttp.ClientError, OSError, ValueError) as error:
            reason = str(error) if isinstance(error, BenchmarkError) else "The request or local write failed."
            save_failure(directory, runner, reason)
            runner.emit("failed", f"Saved measurements are in {directory}. {reason}")
            raise error
        result = report(directory)
        status = finish(directory, result)
        runner.emit("complete" if not status else "needs-review", f"Workload: {result.get('workload_status', result['status'])}")
        return status


def save_failure(directory: Path, runner: Runner, reason: str) -> None:
    note = {"message": f"{runner.stage}. {reason}", "epoch": runner.epoch}
    write_json(directory / f"failure-{runner.epoch}.json", note)
    write_json(directory / "last-error.json", note)


def finish(directory: Path, result: dict) -> int:
    write_json(directory / "result.json", result)
    print(render_table(result))
    progress(f"JSON saved to {directory / 'result.json'}")
    return 0 if result["status"] == "complete" and result.get("workload_status") != "needs-review" else 1


def check_export(directory: Path, result: dict) -> None:
    export = directory / "result.json"
    if export.exists() and read_json(export) != result:
        raise BenchmarkError("result.json differs from the saved measurements")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "run":
            return run(args)
        if args.command == "fixture":
            settings, tokenizer, _ = resolve(args)
            if settings["schema_version"] != 2:
                raise BenchmarkError("fixture inspection requires a v2 coding workload")
            from .workload.coding import CodingFactory
            factory = CodingFactory(tokenizer, settings, settings["renderer"].get("expected_prompt_overhead", 0), POLICIES[args.adapter].prime_extra_input, args.context)
            for depth in settings["depths"]:
                for case in settings["cases"]:
                    identity = f"{settings['seed']}:paired:measured:{case}:c1:d{depth}:r0:s0"
                    f = factory.fixture(identity=identity, depth=depth, case=case)
                    print(json.dumps({"case": case, "target": depth, "history": f.depth,
                                      "append": f.measured.expected_server_tokens - f.depth,
                                      "timed_token_sha256": f.measured.token_sha256}))
            return 0
        if args.command == "probe":
            settings, tokenizer, endpoint = resolve(args)
            progress("Checking model, rendered prompt usage and cache accounting")
            runner = (CodingRunner if settings["schema_version"] == 2 else Runner)(settings=settings, endpoint=endpoint, api_key_env=args.api_key_env,
                            timeout=args.timeout, tokenizer=tokenizer, progress=progress,
                            **({"pack":args.context} if settings["schema_version"] == 2 else {}))
            result = asyncio.run(runner.probe())
            print(json.dumps(result, indent=2))
            return 1 if result.get("status") == "needs-review" else 0
        result = report(args.directory)
        if args.command == "report":
            print(json.dumps(result, indent=2) if args.format == "json" else render_table(result))
        elif result["status"] == "complete":
            check_export(args.directory, result)
            if result.get("workload_status") == "needs-review":
                progress(f'Measurements complete. Workload needs review for {result["requests_requiring_review"]} measured replies.')
                return 1
            print(f'Complete. Validated {result["completed_timed_requests"]} timed requests.')
        else:
            progress(f'Partial run. Validated {result["completed_timed_requests"]} of '
                     f'{result["planned_timed_requests"]} timed requests.')
        return 0 if result["status"] == "complete" else 1
    except (BenchmarkError, aiohttp.ClientError, OSError, ValueError, KeyError, TypeError) as error:
        progress(f"Error: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
