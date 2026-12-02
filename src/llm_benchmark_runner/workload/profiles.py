from dataclasses import dataclass

from ..errors import BenchmarkError


DEPTHS = tuple(range(0, 65537, 8192))
STANDARD_CONCURRENCY = (1, 4, 8, 16)
APPEND = 2048
OUTPUT = 256
REPEATS = 2
REQUIRED_CONTEXT = DEPTHS[-1] + APPEND + OUTPUT
PROTOCOL = "deterministic-prime-extend-completions-v1"


@dataclass(frozen=True)
class Workload:
    name: str
    temperature: float
    ignore_eos: bool
    top_p: float | None = None
    min_p: float | None = None
    seeds: tuple[int, ...] = ()

    def sampling(self, repeat: int) -> dict:
        return {
            "temperature": self.temperature,
            "ignore_eos": self.ignore_eos,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "seed": self.seeds[max(0, repeat)] if self.seeds else None,
        }


WORKLOADS = {
    "standard": Workload("standard", 0, True),
    "speculative-production": Workload(
        "speculative-production", 1.0, False, 1.0, 0.05, (424242, 424243)
    ),
}


def legacy_sampling(settings: dict, repeat: int) -> dict:
    sampling = WORKLOADS[settings["workload"]].sampling(repeat)
    if "request_temperature" in settings:
        sampling["temperature"] = settings["request_temperature"]
    return sampling


def concurrency_levels(value: str) -> tuple[int, ...]:
    if value == "standard":
        return STANDARD_CONCURRENCY
    try:
        levels = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise BenchmarkError("use a positive concurrency, comma-separated levels, or standard") from error
    if not levels or min(levels) < 1 or len(set(levels)) != len(levels):
        raise BenchmarkError("concurrency levels must be positive and unique")
    return levels
