# Calling the runner from other tools

A launcher or campaign controller can invoke the CLI while keeping its own server lifecycle. Pass arguments as an argv list, keep the run directory, and use the original settings with `--resume`. The runner never starts or changes the model server.

Optional `run` controls:

| Option | Behavior |
| --- | --- |
| `--progress-file PATH` | Append JSON-lines events with attempt epoch, stage and message. Measurement events include concurrency, depth, repeat and coding case. |
| `--ready-command-file PATH` | Read a JSON argv array, execute it after each successful excluded warm-up, and wait for success before timing requests. The command runs with the caller's permissions and environment. |
| `--endpoint-identity ID` | Use a stable logical target ID when a controlled transport URL can change between attempts. All other resume settings still have to match. Without this option, the original URL must match. |

A readiness file can contain `["python3", "check_readiness.py"]`. It must finish successfully; a failure preserves completed evidence. Cancel the runner to interrupt a waiting check. A resumed attempt performs a new excluded warm-up and readiness check.

Each attempt using an endpoint identity saves its effective URL in a local transport receipt. Keep that receipt private. Progress files are operational output, not benchmark results.

A controller must stop and await its measurement client before cleaning up an owned server. It must leave externally owned servers untouched. Keep controller-specific host discovery, SSH and cleanup logic outside this package.
