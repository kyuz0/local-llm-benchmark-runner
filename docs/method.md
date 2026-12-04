# Fixed-length raw trace workloads

This page describes schema v1 and the legacy profiles. The default `standard` uses the fixed2K/256contract below. The explicitly selected [rendered Python workload](coding.md) uses fixed2K input and defaults to256generated tokens.

Each client gets a prompt made from a recorded coding-agent session. It contains source code, patches, commands, and terminal output. The runner uses the selected model's tokenizer. It sends token IDs by default. With `--prompt-format text`, it checks that decoding and encoding the text gives exactly the same IDs. Raw Completions send the prompt without adding a chat template.

At each history depth above zero, the runner sends the history first so the server can cache it. This request normally generates one token. The runner discards that token and sends the exact same history with 2,048 more tokens. At depth zero, it sends just the 2,048-token prompt. The first 64 tokens distinguish each client's history, each repeat and each attempt. This keeps one client from accidentally reusing another client's history.

With multiple clients, the runner waits until every history request finishes before sending the timed follow-ups together. Each request opens a fresh HTTP connection. The same history may still be in the server's cache. The nine depths are 0 through 65,536 in steps of 8,192. At each concurrency, the runner excludes one depth-zero warm-up batch, then measures two batches per depth.

## Choose a server and profile

The runner checks the model ID and uses 2,048- and2,304-token requests to find any fixed prompt overhead. A tokenizer that maps text to different tokens can change the workload even if their counts match. Get the tokenizer from the publisher of the exact model or the original model revision the conversion used.

The server must support streaming and return final usage for the full prompt and generated output. The standard profile uses temperature 0 and requests `ignore_eos=true`. The run requires exactly 256 output tokens, counted by the server. A generated token can have no visible text. The server's finish reason is recorded, while the token count determines whether the output length is correct.

Use `--workload speculative-production` for a sampled comparison. It sets temperature 1, top-p 1, min-p 0.05, and seed 424242 for repeat one and 424243 for repeat two. It allows the server to stop at EOS and still requires 256 output tokens. Use the same profile, adapter, tokenizer, and concurrency for both baseline and speculative runs. The coding trace gives speculation code-like text to predict. The tool measures delivery speed. It does not grade code or run the commands in the trace.

| Adapter | Cache evidence |
| --- | --- |
| `llama-cpp`, `maya` | Per-request cache usage must match the history length at positive depths. |
| `loom` | Qualified natural-EOS raw Completions build with exact per-request cached-token counts; use text prompts. The native chat endpoint alone is insufficient. |
| `dwarfstar` | The history request asks for zero output tokens. The follow-up must report the full history as cached. |
| `maya-glm` | The history request includes the first token of the unchanged extension. The follow-up must report the target history depth as cached. |
| `gufo` | The server can cache one extra token if priming generates the extension’s first token. Qwen4 can restore a four-token-aligned checkpoint when native component-cache counts confirm the replayed history and computed input. |
| `radiance`, `affinity` | The server can restore part of the history or none of it. The result records the actual counts. |
| `strix` | Uses native cache fields when the server sends them. The runner skips the policy event that precedes generation. |
| `vllm` | Reads exclusive `/metrics` counters for prompt queries, cache hits and tokens computed. Also checks each lane's reported cache use when available. |

Pick the adapter that matches the endpoint and run `probe`. A server that supports chat can still lack the raw Completions features this workload requires. For servers that omit the cache count on fresh requests, `--missing-cached-zero` accepts that omission only at depth zero. Use it only if the server's API defines that behavior. On vLLM, use `--allow-disabled-cache` only when intentionally measuring a compatible endpoint with prefix caching disabled.

## Read the results

Use the agreed raw `standard` depth grid using `--depths 0,8192,...`, and an explicit deployment sampling setting using `--temperature` and `--top-k`. Both raw workloads still measure two repeats and 256 generated tokens. `speculative-production` uses all nine standard depths. Use the same `--fixture-set NAME` on fresh runs to send byte-identical corresponding prompts across modes. A resumed attempt keeps completed batches and uses a fresh isolation nonce for missing work.

**Effective prefill** divides the useful new prompt tokens by time to first token. That time includes sending the request, waiting for scheduling, finding or restoring the cache, processing the prompt, generating the first token, and receiving it. When the server reports partial reuse, replaying history adds time while the rate credits the follow-up. For adapters with an exact or block-aligned cache contract, the rate uses the reported newly computed tokens. The report shows the token count credited to each request.

**Decode** divides the 255 tokens after the first by the time from the first generated-token event to the end of the stream.

For an aggregate batch, add the credited tokens across clients. For prefill, divide by the time from the batch start to the last client's first token. The batch clock also includes the client's work to build and save the timed requests before sending them. The per-request clock starts after that work. For decode, divide by the time from the earliest first token to the last stream end. The table shows the mean and sample standard deviation across two batches. JSON also shows each request's own rate and first-token delay. Dividing the aggregate rate by the client count cannot recover those individual timings.

## Compare with a native benchmark

A native benchmark measures an engine's own workload and clock. This runner measures the response seen by an HTTP client after cached history. Match prompt length, token source, cache reuse, batching, speculation and timing boundaries before comparing their rates.

Server timings, when available, remain in each request's `server_timings`. Client prefill includes request delivery, scheduling, cache handling, prompt computation, the first decode step and delivery of the first generated-token event. A concurrent batch has its own timing window. These clocks do not isolate network time. Keep client location and connection type consistent when comparing configurations.

## Saved results

`result.json` follows the [result schema](result.schema.json). It has no endpoint URL or authentication settings. The model and mode names come from the command line, and server timing fields come from the server. Review them before sharing. The other run files are local evidence for validation and resume. They store the timed request payloads and may contain a private served model name.

## Trace attribution

The packaged trace is a normalized row from NVIDIA's [SWE-Hero OpenHands trajectories](https://huggingface.co/datasets/nvidia/SWE-Hero-openhands-trajectories/tree/150bc119e52c647216fce285fd801f16b6fd745b), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The row comes from an [aiohttp](https://github.com/aio-libs/aiohttp) task. See the [source revision, row, and edits](../src/llm_benchmark_runner/data/coding-agent-v1.provenance.json).
