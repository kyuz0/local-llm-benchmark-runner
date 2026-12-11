import asyncio
import hashlib
import json
import sys

import pytest
from aiohttp import web

from llm_benchmark_runner.coding_run import assess, cache_account
from llm_benchmark_runner.errors import BenchmarkError
from llm_benchmark_runner.storage import digest, read_json, write_json
from llm_benchmark_runner.tokenization import TokenCounter
from llm_benchmark_runner.workload.coding import CodingFactory, load_profile, select_pack
from test_cli import cli, write_tokenizer


TEMPLATE = "{% for m in messages %}{{m.role}}:{{m.content}}\n{% endfor %}{% if add_generation_prompt %}{% generation %}assistant:{% endgeneration %}{% endif %}"


def inputs(tmp):
    tok_path = tmp / "tokenizer.json"
    write_tokenizer(tok_path)
    tokenizer = TokenCounter.load(tok_path)
    template = tmp / "template.jinja"
    template.write_text(TEMPLATE)
    # Independently specified expected serialization for this synthetic renderer.
    text = "system:Reference.\nuser:Question.\nassistant:"
    ref = {
        "model": "fixture-model",
        "reference": "test fixture literal grammar",
        "thinking": "off",
        "template_path": template.name,
        "template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "golden": {
            "messages": [
                {"role": "system", "content": "Reference."},
                {"role": "user", "content": "Question."},
            ],
            "token_ids": tokenizer.encode(text),
        },
        "sampling": {"temperature": 0.8, "top_p": 0.95},
        "stop": ["<end>"],
        "max_output_tokens": 128,
    }
    hist = ref["golden"]["messages"] + [{"role": "assistant", "content": "Prior reply."}]
    full = hist + [{"role": "user", "content": "Follow up."}]
    htext = "system:Reference.\nuser:Question.\nassistant:Prior reply.\n"
    ref["goldens"] = [
        {"messages": hist, "add_generation_prompt": False, "token_ids": tokenizer.encode(htext)},
        {
            "messages": full,
            "add_generation_prompt": True,
            "token_ids": tokenizer.encode(htext + "user:Follow up.\nassistant:"),
        },
    ]
    profile = tmp / "profile.json"
    write_json(profile, ref)
    return tok_path, tokenizer, profile, ref


def test_renderer_evidence_and_fixture_shapes(tmp_path):
    tok, tokenizer, p, raw = inputs(tmp_path)
    profile = load_profile(p, "fixture-model", tokenizer, raw["tokenizer_sha256"])
    for style in ("coding-append-2k-v2", "coding-append-8k-v2"):
        factory = CodingFactory(tokenizer, {"renderer": profile, "workload": style}, 0, 0)
        expected_append = 8192 if style == "coding-append-8k-v2" else 2048
        for case in ("patch", "test", "diagnosis"):
            cold = factory.fixture(identity="same-nonce", depth=0, case=case)
            assert cold.setup is None and cold.depth == 0
            assert cold.measured.expected_server_tokens == expected_append
            fixtures = [factory.fixture(identity="same-nonce", depth=d, case=case) for d in (8192, 65536)]
            assert all(f.measured.tokens[: len(f.setup.tokens)] == f.setup.tokens for f in fixtures)
            terminals = [
                tokenizer.decode(list(f.measured.tokens)).split("What change should I review?")[-1]
                for f in fixtures
            ]
            assert terminals[0] == terminals[1] and terminals[0].endswith("assistant:")
            assert len(fixtures[0].setup.tokens) < len(fixtures[1].setup.tokens)
            assert all(
                len(f.measured.tokens) - len(f.setup.tokens) == expected_append
                for f in fixtures
            )
    raw["golden"]["token_ids"].pop()
    write_json(p, raw)
    with pytest.raises(BenchmarkError, match="golden token IDs"):
        load_profile(p, "fixture-model", tokenizer, raw["tokenizer_sha256"])


def test_custom_context_digest_capacity_and_duplicate_rejection(tmp_path):
    src = tmp_path / "reference.py"
    src.write_text("def example():\n    return 7\n")
    item = {"path": src.name, "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
    spec = {
        "id": "fixture",
        "source": "test",
        "revision": "1",
        "description": "Finite fixture",
        "files": [item],
    }
    manifest = tmp_path / "files.json"
    write_json(manifest, spec)
    pack = select_pack(tmp_path, manifest)
    assert pack.identity["source_file_count"] == 1
    _, tok, p, raw = inputs(tmp_path)
    profile = load_profile(p, "fixture-model", tok, raw["tokenizer_sha256"])
    with pytest.raises(BenchmarkError, match="distinct source cannot supply"):
        CodingFactory(tok, {"renderer": profile, "workload": "coding-append-2k-v2"}, 0, 0, pack).fixture(
            identity="x", depth=262144, case="patch"
        )
    src.write_text("changed")
    with pytest.raises(BenchmarkError, match="digest differs"):
        _ = select_pack(tmp_path, manifest).blocks
    src.write_text("def example():\n    return 7\n")
    write_json(manifest, dict(spec, files=[item, item]))
    with pytest.raises(BenchmarkError, match="duplicate"):
        _ = select_pack(tmp_path, manifest).blocks


def test_coding_overhit_recompute_and_rendering():
    for adapter, hit in (("gufo", 11), ("radiance", 7)):
        r = {"prompt_tokens": 25, "prompt_tokens_details": {"cached_tokens": hit}}
        cache_account({"adapter": adapter, "missing_cached_zero": False}, [r], [10], None)
        assert (r["new_prompt_tokens"], r["followup_prompt_tokens"]) == (25 - hit, 15)
    s = {"renderer": {"thinking": "high", "answer_marker": "<answer>"}, "output_tokens": 128}
    r = {
        "events": [{"text": "planning", "at": 3}, {"text": "<answer> yes", "at": 4}],
        "content": "planning<answer> yes",
        "request_start": 1,
        "completion_tokens": 10,
        "finish_reason": "stop",
    }
    assert assess(r, s)["first_visible_answer_seconds"] == 3
    assert assess(dict(r, content="thinking only"), s)["answer_status"] == "no-visible-answer"
    assert assess(dict(r, content="normal beginning" + "abc " * 70 + "<answer>done"), s)[
        "reasoning_tail_repetition"
    ]
    assert assess(dict(r, content="<answer>normal beginning" + " " * 512), s)["answer_tail_repetition"]
    assert assess(dict(r, content="thinking only", finish_reason="length"), s)["capped_before_answer_marker"]
    assert assess(dict(r, content="<answer>" + "abcd" * 60), s)["answer_status"] == "repeated-pattern"


def test_gufo_headerless_final_and_reopened_thoughts():
    # The role+thinking header and end-message token are preserved by this raw
    # dialect; the final text header is sometimes absent. Split both controls.
    start = "<|message_model|><|content_thinking|>"
    end = "<|end_message|>"
    header = "<|message_model|><|content_text|>"
    profile = {
        "thinking": "high",
        "answer_marker": header,
        "reasoning_spans": {"start": start, "end": end, "answer_after_end": True},
    }
    settings = {"renderer": profile, "output_tokens": 4096}
    pieces = [
        start[:10],
        start[10:] + "A" + " xy" * 40,
        end[:4],
        end[4:] + "  ",
        "Fix:",
        start + "recheck ",
        end,
        " done",
    ]
    row = {
        "request_start": 100.0,
        "content": "".join(pieces),
        "completion_tokens": 60,
        "finish_reason": "stop",
        "events": [{"text": text, "at": 101.0 + i} for i, text in enumerate(pieces)],
    }
    d = assess(row, settings)
    assert d["answer_status"] == "visible-ungraded" and d["visible_answer"] == "  Fix: done"
    assert d["first_visible_answer_seconds"] == 5 and d["reasoning_span_count"] == 2
    assert d["reasoning_tail_repetition"] and not d["answer_tail_repetition"]
    assert d["answer_channel_opened"] and not d["answer_marker_observed"]
    assert (
        assess(dict(row, content=end + "unclassified", events=[]), settings)["answer_status"]
        == "answer-channel-unknown"
    )
    assert assess(dict(row, content=start + "unfinished", events=[], finish_reason="length"), settings)[
        "capped_before_answer_marker"
    ]
    headed = assess(dict(row, content=start + "thought" + end + header + "final", events=[]), settings)
    assert headed["visible_answer"] == "final" and headed["answer_marker_observed"]


async def roundtrip(tmp, workload="coding-append-2k-v2"):
    append = 8192 if workload == "coding-append-8k-v2" else 2048
    tok, tokenizer, profile, _ = inputs(tmp)
    primed = set()
    seen = []
    fail_once = [True]
    gufo_dialect = []

    async def models(_):
        return web.json_response({"data": [{"id": "fixture-model", "context_length": 20000}]})

    async def completions(request):
        p = await request.json()
        ids = tuple(tokenizer.encode(p["prompt"]) if isinstance(p["prompt"], str) else p["prompt"])
        assert len(ids) >= 2048  # Includes calibration, priming and excluded warm-ups.
        if not p["stream"]:
            primed.add(ids)
            return web.json_response(
                {"usage": {"prompt_tokens": len(ids), "completion_tokens": p["max_tokens"]}}
            )
        assert p["ignore_eos"] is True and p["temperature"] == 0.8 and "stop" not in p
        assert p["max_tokens"] == 256 and len(ids) >= 2048
        if fail_once[0] and len(seen) == 4:
            fail_once[0] = False
            return web.Response(status=503)
        hit = max((len(h) for h in primed if ids[: len(h)] == h), default=0)
        k = len(seen) % 3
        pieces, n = ([("  ",)], 3) if k == 0 else ([("short answer",)], 1) if k == 1 else ([], 0)
        if len(seen) in (0, 1, 4, 5, 6):
            pieces, n = [("short answer",)], 1
        if gufo_dialect:
            pieces, n = [(text,) for text in gufo_dialect], 12
        n = p["max_tokens"]
        seen.append(n)
        res = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await res.prepare(request)
        for (v,) in pieces:
            await res.write(
                ("data: " + json.dumps({"choices": [{"text": v, "finish_reason": None}]}) + "\n\n").encode()
            )
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": n,
            "prompt_tokens_details": {"cached_tokens": hit},
        }
        await res.write(
            (
                "data: "
                + json.dumps({"choices": [{"text": "", "finish_reason": "stop"}], "usage": usage})
                + "\n\ndata: [DONE]\n\n"
            ).encode()
        )
        return res

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/completions", completions)
    server = web.AppRunner(app)
    await server.setup()
    try:
        await web.TCPSite(server, "127.0.0.1", 0).start()
        out = tmp / "run"
        opts = [
            "--workload", workload,
            "--model",
            "fixture-model",
            "--tokenizer",
            tok,
            "--renderer-profile",
            profile,
            "--adapter",
            "llama-cpp",
            "--depths",
            "8192",
            "--cases",
            "patch",
            "--repeats",
            "2",
            "--concurrency",
            "2",
            "--out",
            out,
            "--base-url",
            f"http://127.0.0.1:{server.addresses[0][1]}",
        ]
        code, _, err = await cli("run", *opts, cwd=tmp)
        assert code == 1 and "503" in err, err
        code, body, _ = await cli("report", out, "--format", "json", cwd=tmp)
        assert code == 1 and json.loads(body)["completed_timed_requests"] == 2
        code, _, err = await cli("run", *opts, "--resume", cwd=tmp)
        assert code == 1, err
        assert (await cli("validate", out, cwd=tmp))[0] == 1
        code, body, _ = await cli("report", out, "--format", "json", cwd=tmp)
        assert code == 0 and json.loads(body)["workload_status"] == "needs-review"

        result = read_json(out / "result.json")
        assert sum(result["decode_basis_counts"].values()) == 4 and result["output_cap_reached_count"] == 4
        assert result["schema_version"] == 2 and sum(result["answer_status_counts"].values()) == 4
        assert result["settings"]["generation_policy"] == "fixed-output"
        assert all(q["append_tokens"] == append and q["output_tokens"] == 256
                   for row in result["rows"] for rep in row["repeats"] for q in rep["requests"])
        assert (
            "blank" in result["answer_status_counts"] and "visible-ungraded" in result["answer_status_counts"]
        )
        assert result["rows"][0]["repeats"][0]["requests"][0]["tg_tps"] is None
        # Fixed-output speed evidence does not require a finished coding answer.
        # Preserve channel telemetry and the independent post-warm-up readiness gate.
        gufo_dialect.extend(
            ["<|message_model|><|content_thinking|>", "Plan.", "<|end_message|>", "Code here."]
        )
        raw = read_json(profile)
        raw.update(thinking="high", answer_marker="<answer>")
        write_json(profile, raw)
        base = [
            "--workload", workload,
            "--model",
            "fixture-model",
            "--tokenizer",
            tok,
            "--renderer-profile",
            profile,
            "--adapter",
            "llama-cpp",
            "--depths",
            "8192",
            "--cases",
            "patch",
            "--base-url",
            opts[-1],
        ]
        code, body, _ = await cli("probe", *base, cwd=tmp)
        assert code == 0 and json.loads(body)["status"] == "passed"
        assert json.loads(body)["review_reasons"] == []
        review = tmp / "review"
        ready_file = tmp / "ready command.json"
        write_json(ready_file, [sys.executable, "-c", "raise SystemExit(23)"])
        progress_file = tmp / "controller" / "coding-progress.jsonl"
        events_args = ["--ready-command-file", ready_file, "--progress-file", progress_file]
        code, _, err = await cli("run", *base, "--out", review, *events_args, cwd=tmp)
        assert (
            code == 1 and "status 23" in err and not list((review / "batches").glob("c1-d*.json"))
        )
        code, body, _ = await cli("report", review, "--format", "json", cwd=tmp)
        assert code == 1 and json.loads(body)["missing_batches"]
        assert "post-warmup-readiness" in progress_file.read_text()
        raw["reasoning_spans"] = {
            "start": "<|message_model|><|content_thinking|>",
            "end": "<|end_message|>",
            "answer_after_end": True,
        }
        write_json(profile, raw)
        code, body, err = await cli("probe", *base, cwd=tmp)
        assert code == 0, err
        qualified = json.loads(body)
        assert qualified["status"] == "passed" and qualified["visible_answer"] == "Code here."
        assert qualified["request_start"] < qualified["stream_end"]
        # Loom accepts rendered text and reports the exact retained prefix.
        loom = ["loom" if x == "llama-cpp" else x for x in base]
        code, body, err = await cli("probe", *loom, cwd=tmp)
        assert code == 0, err
        observed = json.loads(body)
        assert observed["cached_tokens"] == observed["history_tokens"]
        assert observed["finish_reason"] == "stop" and observed["visible_answer"] == "Code here."
        with_fresh_depth = ["0,8192" if arg == "8192" else arg for arg in base]
        code, body, err = await cli("probe", *with_fresh_depth, cwd=tmp)
        assert code == 0 and json.loads(body)["history_tokens"] > 0, err
        just_fresh = ["0" if arg == "8192" else arg for arg in base]
        code, body, err = await cli("probe", *just_fresh, cwd=tmp)
        assert code == 0 and json.loads(body)["history_tokens"] == 0, err
        code, _, err = await cli("probe", *loom, "--prompt-format", "token-ids", cwd=tmp)
        assert code == 1 and "requires --prompt-format text" in err
        clean = tmp / "clean"
        code, _, err = await cli("run", *base, "--repeats", "1", "--out", clean, *events_args, cwd=tmp)
        assert code == 1 and "readiness command exited with status 23" in err
        assert not list((clean / "batches").glob("c1-d*.json"))
        write_json(ready_file, [sys.executable, "-c", "pass"])
        code, _, err = await cli("run", *base, "--repeats", "1", "--out", clean, *events_args, "--resume", cwd=tmp)
        assert code == 0, err
        events = [json.loads(line) for line in progress_file.read_text().splitlines()]
        current = [e for e in events if e["epoch"] == events[-1]["epoch"]]
        assert [e["stage"] for e in current] == ["start", "qualification", "warmup", "post-warmup-readiness", "measurement", "complete"]
        assert (current[4]["depth"], current[4]["case"], current[4]["repeat"]) == (8192, "patch", 1)
        assert (await cli("validate", clean, cwd=tmp))[0] == 0
        assert read_json(clean / "result.json")["workload_status"] == "passed"
        for warm in (clean / "batches").glob("warmup-c*.json"):
            assert read_json(warm)["batch"]["depth_target"] == 0
        path = out / "batches/c2-d8192-patch-r0.json"
        b = read_json(path)
        b["batch"]["requests"][0]["content"] = "tampered"
        write_json(path, b)
        assert (await cli("validate", out, cwd=tmp))[0] == 1
        b["sha256"] = digest(b["batch"])
        write_json(path, b)
        code, _, err = await cli("validate", out, cwd=tmp)
        assert code == 1 and "output stream disagrees" in err
    finally:
        await server.cleanup()


def test_fixed_2k_coding_resume_and_fixed_output(tmp_path):
    asyncio.run(roundtrip(tmp_path))


def test_fixed2k_accepts_default_rendering_that_revises_a_prior_delimiter(tmp_path):
    from llm_benchmark_runner.workload.coding import reference_vectors
    tok, tokenizer, profile_path, raw = inputs(tmp_path)
    template = r"{% for m in messages %}{{m.role}}:{{m.content}}{% if m.role == 'assistant' %}{{'|continued|' if add_generation_prompt else '|finished|'}}{% endif %}{{ '\n' }}{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
    (tmp_path / raw["template_path"]).write_text(template)
    raw["template_sha256"] = hashlib.sha256(template.encode()).hexdigest()
    prior = "system:Reference.\nuser:Question.\nassistant:Prior reply.|finished|\n"
    extended = "system:Reference.\nuser:Question.\nassistant:Prior reply.|continued|\nuser:Follow up.\nassistant:"
    raw["goldens"][0]["token_ids"] = tokenizer.encode(prior)
    raw["goldens"][1]["token_ids"] = tokenizer.encode(extended)
    write_json(profile_path, raw)
    profile = load_profile(profile_path, "fixture-model", tokenizer, raw["tokenizer_sha256"])
    # Historical natural-turn validation keeps its original cross-render contract.
    with pytest.raises(BenchmarkError, match="prior assistant turn"):
        reference_vectors(profile, require_prefix=True)
    factory = CodingFactory(tokenizer, {"renderer": profile, "workload": "coding-append-2k-v2"}, 0, 0)
    for depth in (0, 8192, 65536):
        fixture = factory.fixture(identity="engine-default-rendering", depth=depth, case="patch")
        if depth == 0:
            assert fixture.setup is None and len(fixture.measured.tokens) == 2048
        else:
            assert fixture.measured.tokens[:len(fixture.setup.tokens)] == fixture.setup.tokens
            assert len(fixture.measured.tokens) - len(fixture.setup.tokens) == 2048
    # Every independent rendering is still checked exactly.
    raw["goldens"][1]["token_ids"].pop()
    write_json(profile_path, raw)
    with pytest.raises(BenchmarkError, match="golden token IDs"):
        load_profile(profile_path, "fixture-model", tokenizer, raw["tokenizer_sha256"])


def test_explicit_8k_coding_resume_and_fixed_output(tmp_path):
    asyncio.run(roundtrip(tmp_path, 'coding-append-8k-v2'))


def test_existing_2k_fixtures_keep_their_token_identities(tmp_path):
    tok, counter, p, raw = inputs(tmp_path)
    profile = load_profile(p, "fixture-model", counter, raw["tokenizer_sha256"])
    factory = CodingFactory(counter, {"renderer": profile, "workload": "coding-append-2k-v2"}, 0, 0)
    expected = {'0': {'depth': 0, 'tokens_sha256': 'eecea0070a4aa48cf2bef8229b3bc133c349febed578823f8f5affcaca57140e', 'setup_sha256': None}, '8192': {'depth': 8039, 'tokens_sha256': '26e566a0d6bbe1a057d699c583bace9be105d5a4e50d02e767ec52160445ef60', 'setup_sha256': '1a190be23585b158157042398ff4bdeae43375d6332046aadac6e66dcf10bfdd'}, '65536': {'depth': 65433, 'tokens_sha256': '135981575b7e9e819efd82ee441b90b283a31deb56510e6c364105eea4c08e4d', 'setup_sha256': 'a1818163106ba3163cae9804f3103b7ef9451dd9fae85d7fd30701ff1a8cb8b4'}}
    for depth, original in expected.items():
        fixture = factory.fixture(identity="fixed2k-preservation", depth=int(depth), case="patch")
        assert fixture.depth == original["depth"]
        assert digest(fixture.measured.tokens) == original["tokens_sha256"]
        assert (digest(fixture.setup.tokens) if fixture.setup else None) == original["setup_sha256"]
