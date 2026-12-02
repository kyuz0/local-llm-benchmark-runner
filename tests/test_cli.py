from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

from aiohttp import web
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from llm_benchmark_runner.storage import read_json, write_json
from llm_benchmark_runner.tokenization import TokenCounter


MODEL = "test-model"
OVERHEAD = 1


class TestEndpoint:
    __test__ = False

    def __init__(self):
        self.prefixes = set()
        self.short_once = False
        self.lanes = 2
        self.prime_size = {}
        self.priming = set()
        self.requests = []

    async def models(self, _request):
        return web.json_response({"data": [{"id": MODEL, "context_length": 67840}]})

    async def completion(self, request):
        body = await request.json()
        self.requests.append(body)
        prompt = body["prompt"]
        count = (len(prompt.encode()) if isinstance(prompt, str) else len(prompt)) + OVERHEAD
        if not body["stream"]:
            if count >= 8192:
                current = self.prime_size.get(count, 0)
                self.prime_size[count] = current + 1
                self.priming.add(tuple(prompt))
                await asyncio.sleep(0.008 * (current % 2 + 1))
                self.priming.remove(tuple(prompt))
                self.prefixes.add(tuple(prompt))
            return web.json_response({"usage": {"prompt_tokens": count, "completion_tokens": body["max_tokens"]}})
        cached = max((len(prefix) + OVERHEAD for prefix in self.prefixes if tuple(prompt[:len(prefix)]) == prefix),
                     default=0)
        if count > 2048:
            assert cached == count - 2048
            assert self.prime_size[cached] % self.lanes == 0
            assert not self.priming
        output = 256
        if self.short_once and count > 2048:
            output = 255
            self.short_once = False
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"choices":[{"text":"","finish_reason":null}]}\n\n')
        await asyncio.sleep(0.001)
        await response.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}]}\n\n')
        final = {
            "choices": [],
            "usage": {"prompt_tokens": count, "completion_tokens": output,
                      "prompt_tokens_details": {"cached_tokens": cached}},
            "timings": {"cache_n": cached, "prompt_n": count - cached, "prompt_ms": 1.23},
        }
        await response.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
        return response


def write_tokenizer(path):
    vocab = {value: i for i, value in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.enable_truncation(max_length=4096)
    tokenizer.enable_padding(length=4096)
    tokenizer.save(str(path))


async def cli(*args, cwd):
    executable = Path(sys.executable).with_name("llm-benchmark-runner")
    command = [str(executable)] if executable.exists() else [sys.executable, "-m", "llm_benchmark_runner.cli"]
    process = await asyncio.create_subprocess_exec(
        *command, *map(str, args), cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    stdout, stderr = await process.communicate()
    return process.returncode, stdout.decode(), stderr.decode()


async def exercise(tmp_path):
    endpoint = TestEndpoint()
    endpoint.short_once = True
    app = web.Application()
    app.router.add_get("/v1/models", endpoint.models)
    app.router.add_post("/v1/completions", endpoint.completion)
    server = web.AppRunner(app)
    await server.setup()
    listener = web.TCPSite(server, "127.0.0.1", 0)
    await listener.start()
    try:
        tokenizer = tmp_path / "tokenizer.json"
        write_tokenizer(tokenizer)
        port = server.addresses[0][1]
        directory = tmp_path / "curve"
        options = ["--base-url", f"http://127.0.0.1:{port}", "--model", MODEL,
                   "--tokenizer", tokenizer, "--adapter", "llama-cpp", "--workload", "speculative-production"]

        endpoint.short_once = False
        endpoint.lanes = 1
        code, stdout, stderr = await cli("probe", *options, cwd=tmp_path)
        assert code == 0, stderr
        assert json.loads(stdout)["cached_tokens"] == 8192
        code, stdout, stderr = await cli("probe", *options, "--prompt-format", "text", cwd=tmp_path)
        assert code == 0, stderr
        assert json.loads(stdout)["cached_tokens"] == 8192
        assert isinstance(endpoint.requests[-1]["prompt"], str)
        endpoint.lanes = 2
        endpoint.prime_size.clear()
        endpoint.requests.clear()
        endpoint.short_once = True

        # A failed timed request leaves the four completed requests at depth zero.
        argv = ["run", *options, "--concurrency", "2", "--out", directory]
        code, _, stderr = await cli(*argv, cwd=tmp_path)
        assert code == 1 and "255" in stderr
        code, stdout, _ = await cli("report", directory, "--format", "json", cwd=tmp_path)
        partial = json.loads(stdout)
        assert code == 1 and partial["status"] == "partial"
        assert partial["completed_timed_requests"] == 4
        assert "history 8,192" in partial["last_error"] and "255" in partial["last_error"]
        original_zero = (directory / "batches/c2-d0-r0.json").read_bytes()
        assert len(list((directory / "qualification").glob("*.json"))) == 1

        # A directly addressed endpoint may not acquire a different URL or identity on resume.
        for target_args in (["--base-url", "http://127.0.0.1:1"], ["--endpoint-identity", "managed-A"]):
            code, _, stderr = await cli(*argv, "--resume", *target_args, cwd=tmp_path)
            assert code == 1 and "resume settings differ" in stderr

        code, stdout, stderr = await cli(*argv, "--resume", cwd=tmp_path)
        assert code == 0, stderr
        assert "Complete · 36/36 timed requests" in stdout
        assert (directory / "batches/c2-d0-r0.json").read_bytes() == original_zero
        assert len(list((directory / "qualification").glob("*.json"))) == 2
        code, _, stderr = await cli("validate", directory, cwd=tmp_path)
        assert code == 0, stderr
        code, stdout, stderr = await cli("report", directory, "--format", "json", cwd=tmp_path)
        assert code == 0, stderr
        saved = read_json(directory / "result.json")
        assert saved == json.loads(stdout)
        assert len(saved["rows"]) == 9
        assert all(row["mean_cached_tokens"] == row["history_tokens"] for row in saved["rows"])
        assert all(row["mean_replayed_history_tokens"] == 0 for row in saved["rows"])
        assert [r["server_timings"]["prompt_n"] for r in saved["rows"][-1]["repeats"][0]["requests"]] == [2048, 2048]
        assert all("127.0.0.1" not in line for line in stdout.splitlines())
        streams = [entry for entry in endpoint.requests if entry["stream"]]
        assert {entry["seed"] for entry in streams} == {424242, 424243}
        assert all((entry["temperature"], entry["top_p"], entry["min_p"], entry["ignore_eos"])
                   == (1, 1, 0.05, False) for entry in streams)

        result_path = directory / "result.json"
        write_json(result_path, {**saved, "completed_timed_requests": 7})
        code, _, stderr = await cli("validate", directory, cwd=tmp_path)
        assert code == 1 and "result.json differs" in stderr
        result_path.unlink()
        code, _, stderr = await cli(*argv, "--resume", cwd=tmp_path)
        assert code == 0, stderr
        assert read_json(result_path) == saved
        assert len(list((directory / "qualification").glob("*.json"))) == 2

        path = directory / "batches/c2-d65536-r1.json"
        corrupt = read_json(path)
        corrupt["requests"][0]["cached_depth_tokens"] = 0
        write_json(path, corrupt)
        code, _, stderr = await cli("validate", directory, cwd=tmp_path)
        assert code == 1 and "saved cache counts" in stderr
    finally:
        await server.cleanup()


def test_cli_saves_resumes_validates_and_reports(tmp_path):
    asyncio.run(exercise(tmp_path))


def test_managed_readiness_and_resume_after_forward_changes(tmp_path):
    asyncio.run(managed_readiness_and_resume(tmp_path))


async def managed_readiness_and_resume(tmp):
    endpoint = TestEndpoint()
    endpoint.lanes = 1
    app = web.Application()
    app.router.add_get("/v1/models", endpoint.models)
    app.router.add_post("/v1/completions", endpoint.completion)
    server = web.AppRunner(app)
    await server.setup()
    try:
        first = web.TCPSite(server, "127.0.0.1", 0)
        await first.start()
        url = f"http://127.0.0.1:{server.addresses[0][1]}"
        tokenizer = tmp / "tokenizer.json"
        write_tokenizer(tokenizer)
        run_dir = tmp / "managed run"
        command_file = tmp / "readiness command.json"
        progress_file = tmp / "events.jsonl"
        write_json(command_file, [sys.executable, "-c", "raise SystemExit(23)"])
        options = ["run", "--model", MODEL, "--tokenizer", tokenizer, "--adapter", "llama-cpp",
                   "--workload", "standard", "--out", run_dir, "--ready-command-file", command_file,
                   "--progress-file", progress_file, "--depths", "0,8192",
                   "--temperature", "1.0", "--top-k", "1", "--fixture-set", "pair-test"]
        code, _, stderr = await cli(*options, "--base-url", url, "--endpoint-identity", "owned-A", cwd=tmp)
        assert code == 1 and "readiness command exited with status 23" in stderr
        assert len([req for req in endpoint.requests if req["stream"]]) == 1
        assert not list((run_dir / "batches").glob("c1-d*.json"))
        assert len(list((run_dir / "batches").glob("c1-warmup-*.json"))) == 1
        assert "readiness" in read_json(run_dir / "last-error.json")["message"]
        events = [json.loads(line) for line in progress_file.read_text().splitlines()]
        assert [e["stage"] for e in events] == ["start", "qualification", "warmup", "post-warmup-readiness", "failed"]

        # Move the forward. Only the original logical identity is allowed to continue this run.
        other = web.TCPSite(server, "127.0.0.1", 0)
        await other.start()
        await first.stop()
        new_url = f"http://127.0.0.1:{server.addresses[0][1]}"
        assert url != new_url
        for identity_args in ([], ["--endpoint-identity", "owned-B"]):
            code, _, stderr = await cli(*options, "--base-url", new_url, *identity_args, "--resume", cwd=tmp)
            assert code == 1 and "resume settings differ" in stderr
        write_json(command_file, [sys.executable, "-c", "pass"])
        code, _, stderr = await cli(*options, "--base-url", new_url, "--endpoint-identity", "owned-A", "--resume", cwd=tmp)
        assert code == 0, stderr
        audits = [read_json(path) for path in run_dir.glob("transport-*.json")]
        assert {(r["endpoint_identity"], r["endpoint"]) for r in audits} == {
            ("owned-A", url + "/v1"), ("owned-A", new_url + "/v1"),
        }
        events = [json.loads(line) for line in progress_file.read_text().splitlines()]
        successful = [e for e in events if e["epoch"] == events[-1]["epoch"]]
        assert [e["stage"] for e in successful[:5]] == ["start", "qualification", "warmup", "post-warmup-readiness", "measurement"]
        assert successful[-1]["stage"] == "complete"
        assert all(e["concurrency"] == 1 for e in successful if e["stage"] == "measurement")
        public = (run_dir / "result.json").read_text()
        assert "owned-A" not in public and "127.0.0.1" not in public
        saved = read_json(run_dir / "result.json")
        assert saved["completed_timed_requests"] == saved["planned_timed_requests"] == 4
        assert [r["history_tokens"] for r in saved["rows"]] == [0,8192]
        assert saved["settings"]["repeats"] == 2
        assert all((r["temperature"], r["top_k"], r["ignore_eos"]) == (1.0, 1, True)
                   for r in endpoint.requests)
        raw = TokenCounter.load(tokenizer)
        def nonce(epoch):
            identifier = f"pair-test:c1:e{epoch}:measured:d0:r0:s0"
            return hashlib.sha256(identifier.encode()).hexdigest()[:16]
        def payloads(directory):
            result = read_json(directory / "result.json")
            return [read_json(directory / "requests" / (r["request_sha256"] + ".json.gz"))
                    for row in result["rows"] for batch in row["repeats"] for r in batch["requests"]]
        assert nonce(1) in raw.decode(payloads(run_dir)[0]["prompt"][:64])
        previous = None
        for mode in ("baseline", "mtp3"):
            fresh = tmp / mode
            code, _, stderr = await cli(*options, "--base-url", new_url, "--mode", mode, "--out", fresh, cwd=tmp)
            assert code == 0, stderr
            assert (await cli("validate", fresh, cwd=tmp))[0] == 0
            actual = payloads(fresh)
            assert nonce(0) in raw.decode(actual[0]["prompt"][:64])
            if previous is not None:
                assert actual == previous
            previous = actual
        code, _, stderr = await cli(*options, "--workload", "speculative-production",
                                    "--base-url", new_url, "--out", tmp / "invalid", cwd=tmp)
        assert code == 1 and "full standard depth curve" in stderr
    finally:
        await server.cleanup()
