# Local LLM Benchmark Runner

Measure prompt processing and token generation on a prestarted OpenAI-compatible raw Completions server. Browse published results at [local-llm-benchmarks.dev](https://local-llm-benchmarks.dev).

The runner sends requests and saves local results. It does not start, reconfigure or stop servers, or publish results to the website.

## Setup

You need Python 3.11+, `uv`, the exact served model ID from `GET /v1/models`, its `tokenizer.json`, and a supported cache adapter. Coding workloads also need a [renderer profile](docs/coding.md#renderer-profile): the model's template, independent reference token IDs, explicit sampling/thinking settings and output budget.

```sh
uv sync --locked
curl http://127.0.0.1:8000/v1/models
uv run llm-benchmark-runner --help
```

Choose the adapter for your server: `llama-cpp`, `vllm`, `gufo`, `dwarfstar`, `radiance`, `affinity`, `maya`, `maya-glm`, `strix` or `loom`. A chat endpoint alone is insufficient. [Adapter and cache requirements](docs/method.md#choose-a-server-and-profile)

## Run

Replace `MODEL`, `tokenizer.json` and `profile.json` with the selected model's values. This example measures one Python patch case at all nine standard history depths, with two repeats: **18 timed requests at C1**, plus initial endpoint/template checks and an excluded warm-up.

```sh
uv run llm-benchmark-runner fixture --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --renderer-profile profile.json --cases patch
uv run llm-benchmark-runner probe --base-url http://127.0.0.1:8000/v1 --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --renderer-profile profile.json --cases patch --depths 8192
uv run llm-benchmark-runner run --base-url http://127.0.0.1:8000/v1 --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --renderer-profile profile.json --cases patch --concurrency 1 --out runs/coding
uv run llm-benchmark-runner validate runs/coding
uv run llm-benchmark-runner report runs/coding --format json
```

`fixture` checks rendering and lengths offline. `probe` checks the actual model, streaming response and cache reuse. For authentication, pass only the environment-variable name with `--api-key-env BENCHMARK_API_KEY`.

- The default `coding-turn-v2` measures natural coding follow-ups. Cases are `patch`, `test` and `diagnosis`; omitting `--cases` selects all three, giving 54 timed requests at C1.
- `--workload coding-append-2k-v2` fixes the new prompt section to 2,048 tokens. Both workloads default to history targets 0–65,536 in 8,192-token steps and two repeats.
- `--depths`, `--repeats`, `--concurrency` and `--max-output-tokens` set the intended scope. `--concurrency standard` selects C1/C4/C8/C16. For larger histories, use a [finite source pack](docs/coding.md#larger-context-packs).
- Sampling and thinking come from the renderer profile. An explicit `--top-k` overrides its top-k. All emitted reasoning counts toward the output budget and measured generation.
- `--mode` labels the server's existing mode; it does not enable speculative decoding. Compare modes with the same model, workload, renderer, scope and sampling.

## Read or resume a run

After an interruption, repeat the original `run` command with `--resume`. Only missing batches are measured; completed evidence is retained. A failed coding warm-up needs inspection and a corrected new run rather than automatic retries.

`report` distinguishes missing measurements from a complete workload that needs output review. Blank, repetitive or capped replies remain saved; `run` and `validate` return nonzero for them. This is structural review, not a code-correctness score. Do not rerun a complete flagged dataset as though it were unfinished.

Runs contain prompts, generated text, endpoint receipts and local paths. Review files before sharing them. [Coding method and saved results](docs/coding.md)

## Legacy measurements and automation

Use explicit `--workload standard` or `--workload speculative-production` to reproduce fixed-length raw-trace measurements. `legacy-standard` and `legacy-speculative-production` are aliases. [Legacy method](docs/method.md)

Campaign software can call this CLI using optional [readiness, progress and endpoint-identity controls](docs/automation.md). The standalone runner remains independent of any fleet, launcher or website.
