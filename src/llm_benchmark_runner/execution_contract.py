"""Executable benchmark transaction contracts, independent of saved-report readers."""
from .errors import BenchmarkError

RETIRED = "coding-turn-v2"
EXACT = "coding-append-2k-v2"
EXACT8 = "coding-append-8k-v2"
EXACT_APPEND_TOKENS = {EXACT: 2048, EXACT8: 8192}


def validate_execution_contract(settings):
    workload = settings.get("workload")
    if workload == RETIRED:
        raise BenchmarkError("Variable-length coding follow-ups are retired; use standard or coding-append-2k-v2.")
    if workload not in {"standard", "speculative-production", *EXACT_APPEND_TOKENS}:
        raise BenchmarkError("Select a supported fixed-size benchmark workload.")
    expected = EXACT_APPEND_TOKENS.get(workload, 2048)
    if settings.get("followup_tokens") != expected:
        raise BenchmarkError(f"Timed benchmarks require exactly {expected} new prompt tokens for {workload}.")
    if workload in EXACT_APPEND_TOKENS:
        if settings.get("generation_policy") != "fixed-output":
            raise BenchmarkError("Create a new fixed-output coding run; natural-output jobs cannot resume.")
        if type(settings.get("output_tokens")) is not int or settings["output_tokens"] < 2:
            raise BenchmarkError("Select at least two generated tokens; the default is 256.")
    if workload not in EXACT_APPEND_TOKENS:
        if settings.get("output_tokens") != 256 or settings.get("renderer"):
            raise BenchmarkError("The standard raw contract requires 256 output tokens and no renderer overrides.")


def validate_fixture_append(fixture, expected=2048):
    if expected not in (2048, 8192) or fixture.measured.expected_server_tokens - fixture.depth != expected:
        raise BenchmarkError(f"Timed fixture does not contain exactly {expected} new server prompt tokens.")
