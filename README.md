# Local LLM Benchmark Runner

Measure prompt processing and token generation on a prestarted OpenAI-compatible raw Completions server. Browse published results at [local-llm-benchmarks.dev](https://local-llm-benchmarks.dev).

## Setup

You need Python 3.11+, `uv`, the exact served model ID from `GET /v1/models`, its `tokenizer.json`, and a supported cache adapter. Coding workloads also need a [renderer profile](docs/coding.md#renderer-profile): the model's template, independent reference token IDs, explicit sampling/thinking settings and output budget.

```sh
uv sync --locked
curl http://127.0.0.1:8000/v1/models
uv run llm-benchmark-runner --help
```

Choose the adapter for your server: `llama-cpp`, `vllm`, `gufo`, `dwarfstar`, `radiance`, `affinity`, `maya`, `maya-glm`, `strix` or `loom`. [Adapter and cache requirements](docs/method.md#choose-a-server-and-profile)

## Run

The default `standard` measures 2,048 new input tokens and 256 generated tokens at nine history depths from 0 to 65,536, with two repeats: **18 timed requests at C1**.

```sh
uv run llm-benchmark-runner run --base-url http://127.0.0.1:8000/v1 --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --out runs/standard
```

For the model-rendered Python function fix, select `coding-append-2k-v2` and a renderer profile. It also uses 2,048 new input tokens and defaults to 256 generated tokens; `patch` is the default case.

```sh
uv run llm-benchmark-runner fixture --workload coding-append-2k-v2 --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --renderer-profile profile.json --cases patch
uv run llm-benchmark-runner probe --workload coding-append-2k-v2 --base-url http://127.0.0.1:8000/v1 --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --renderer-profile profile.json --cases patch --depths 8192
uv run llm-benchmark-runner run --workload coding-append-2k-v2 --base-url http://127.0.0.1:8000/v1 --model MODEL --tokenizer tokenizer.json --adapter llama-cpp --renderer-profile profile.json --cases patch --concurrency 1 --out runs/coding
uv run llm-benchmark-runner validate runs/coding
uv run llm-benchmark-runner report runs/coding --format json
```

For an explicit larger-input comparison, select `--workload coding-append-8k-v2`. It uses exactly 8,192 new input tokens at every depth, including warm-up, and retains the default 256 generated tokens. It has a separate saved-run and result identity; the default standard and 2K coding workloads remain unchanged.

`fixture` checks rendering and lengths offline. `probe` checks the actual model, streaming response and cache reuse. For authentication, pass only the environment-variable name with `--api-key-env BENCHMARK_API_KEY`.

- Variable-length coding follow-ups are not executable. New and resumed runs validate their timed input size before measurement.
- `coding-append-2k-v2` fixes the new prompt section to 2,048 tokens, including depth zero. Select `--cases patch`, `test` or `diagnosis` explicitly to change the case set. All three cases give 54 timed requests at C1.
- `--depths`, `--repeats`, `--concurrency` and `--max-output-tokens` set the intended scope. `--concurrency standard` selects C1/C4/C8/C16. For larger histories, use a [finite source pack](docs/coding.md#larger-context-packs).
- Sampling and thinking come from the renderer profile. An explicit `--top-k` overrides its top-k. All emitted reasoning counts toward measured generation. Coding speed runs generate the selected count with EOS suppressed; `--max-output-tokens` explicitly changes the default 256. A renderer profile's serving budget does not select the benchmark size.
- Use `--mode` to label the server configuration. Compare modes with the same model, workload, renderer, scope and sampling.

## Read or resume a run

After an interruption, repeat the original `run` command with `--resume`. Only missing batches are measured; completed evidence is retained. A failed coding warm-up needs inspection and a corrected new run rather than automatic retries.

`report` distinguishes missing measurements from a complete workload that needs output review. Blank or repetitive replies remain saved and require review. Reaching the selected fixed output length is expected and does not require a completed coding answer. This is structural review, not a code-correctness score. Do not rerun a complete flagged dataset as though it were unfinished.

Runs contain prompts, generated text, endpoint receipts and local paths. Review files before sharing them. [Coding method and saved results](docs/coding.md)

## Automation

[Automation options](docs/automation.md) cover readiness checks, progress events and endpoint identities.
