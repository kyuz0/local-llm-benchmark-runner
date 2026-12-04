"""Executable benchmark transaction contracts, independent of saved-report readers."""
from .errors import BenchmarkError

RETIRED = "coding-turn-v2"
EXACT = "coding-append-2k-v2"


def validate_execution_contract(settings):
    workload = settings.get("workload")
    if workload == RETIRED:
        raise BenchmarkError("Variable-length coding follow-ups are retired; use standard or coding-append-2k-v2.")
    if workload not in {"standard", "speculative-production", EXACT}:
        raise BenchmarkError("Select a supported fixed-2048-token benchmark workload.")
    if settings.get("followup_tokens") != 2048:
        raise BenchmarkError("Timed benchmarks require exactly 2048 new prompt tokens.")
    if workload == EXACT:
        if settings.get("generation_policy") != "fixed-output":
            raise BenchmarkError("Create a new fixed-output coding run; natural-output jobs cannot resume.")
        if type(settings.get("output_tokens")) is not int or settings["output_tokens"] < 2:
            raise BenchmarkError("Select at least two generated tokens; the default is 256.")
    if workload != EXACT:
        if settings.get("output_tokens") != 256 or settings.get("renderer"):
            raise BenchmarkError("The standard raw contract requires 256 output tokens and no renderer overrides.")


def validate_fixture_append(fixture):
    if fixture.measured.expected_server_tokens - fixture.depth != 2048:
        raise BenchmarkError("Timed fixture does not contain exactly 2048 new server prompt tokens.")
