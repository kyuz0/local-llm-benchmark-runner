# Run a benchmark

Standard requests use 2,048 new input tokens and 256 generated tokens, nine0–65536depths, two repeats and C1 unless the user explicitly chooses other settings. The fixed2K Python patch is `coding-append-2k-v2`; `patch` is its default case. Variable `coding-turn-v2` execution is retired. Tiny performance measurements require an explicit user request; never select them implicitly or infer output length from model-owner serving allowances.

Read [README.md](README.md) for commands, [docs/coding.md](docs/coding.md) for coding workloads and [docs/method.md](docs/method.md) for explicit legacy measurements.

1. Resolve the user's endpoint, exact served model (`GET /v1/models`), tokenizer, adapter, workload, renderer profile, cases, depths, repeats and concurrency. Keep sampling/thinking intentional; do not silently change them or replace coding with a legacy raw continuation. Pass credentials by environment-variable name only.
2. Run `fixture` offline with the selected coding settings. The renderer needs independent reference token IDs; do not generate its expected vectors with this runner. Check actual prompt lengths and reserve room for the output budget.
3. Run `probe` with the same adapter, renderer, sampling and prompt format. Use an 8K positive depth for a cache check. Inspect the reply, actual history, cache counts and review status. vLLM needs exclusive metrics; a chat-only API is insufficient.
4. Run the agreed scope. The standard curve has nine targets from 0 to 65,536, two repeats and one excluded warm-up per concurrency. C1 gives 18 timed requests per case or 54 for all three. C1/C4/C8/C16 gives 522 per case or 1,566 for all three. Preserve the agreed scope.
5. Run `validate`, then `report` as a table or JSON. Report both PP and TG, actual token/cache counts, measurement completeness, output-review status and the saved directory. Generated code is not graded for correctness.
6. For a partial interruption, use the original command plus `--resume`. Keep partial evidence. A complete `needs-review` workload can exit nonzero; inspect its saved replies rather than rerunning it. A failed coding warm-up requires inspection and a corrected new run.

Use the operator's prestarted server. Do not launch, restart, reconfigure, clear or stop it. `--mode` is a label; verify server-side speculative settings separately. Coding speed output has a fixed selected count, default256; explicit output-count overrides remain available. Do not chase complete coding answers for a throughput benchmark. Preserve flags, null rates and all emitted reasoning.

Keep prompts, output, endpoint receipts and local paths private unless sharing is requested and the selected files have been reviewed. Never include machine-specific hosts, addresses, credentials or personal setup in public documentation. [Automation options](docs/automation.md) are optional; ordinary users do not need a campaign controller.

# Change the code

Run `uv run --locked pytest -q`; CLI tests open local HTTP listeners. Preserve measurement formulas, saved-run compatibility and exact request/cache evidence. Check the installed command outside the checkout when changing packaged files. Keep instructions short, runnable and consistent with `--help`.
