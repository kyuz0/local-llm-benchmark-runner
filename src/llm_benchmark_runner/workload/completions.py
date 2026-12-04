from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import aiohttp

from ..errors import BenchmarkError
from ..http import HttpClient
from ..tokenization import TokenCounter
from .trace import fixture_token


NONCE_TOKENS = 64


def _token_hash(tokens: Sequence[int]) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(4, "little", signed=False))
    return digest.hexdigest()


@dataclass(frozen=True)
class CompletionPrompt:
    tokens: tuple[int, ...]
    expected_server_tokens: int
    token_sha256: str
    corpus_offset: int

    @property
    def local_tokens(self) -> int:
        return len(self.tokens)

    def evidence(self, prompt_format: str = "token-ids") -> dict[str, Any]:
        return {
            "local_tokens": self.local_tokens,
            "expected_server_tokens": self.expected_server_tokens,
            "token_sha256": self.token_sha256,
            "corpus_offset": self.corpus_offset,
            "prompt_format": prompt_format,
        }


@dataclass(frozen=True)
class CompletionFixture:
    identity: str
    depth: int
    setup: CompletionPrompt | None
    measured: CompletionPrompt


class CompletionFixtureFactory:
    """Build exact token-array prompts from the pinned coding-agent corpus."""

    def __init__(
        self,
        *,
        tokenizer: TokenCounter,
        corpus_path: Path,
        pp: int,
        max_depth: int,
        prompt_overhead: int,
        setup_prefix_extra_tokens: int = 0,
    ) -> None:
        self.tokenizer = tokenizer
        self.pp = int(pp)
        self.max_depth = int(max_depth)
        self.prompt_overhead = int(prompt_overhead)
        self.setup_prefix_extra_tokens = int(setup_prefix_extra_tokens)
        if self.prompt_overhead < 0 or self.prompt_overhead >= self.pp:
            raise BenchmarkError(
                f"invalid Completion token-array overhead: {self.prompt_overhead}"
            )
        if self.max_depth and self.max_depth - self.prompt_overhead <= NONCE_TOKENS:
            raise BenchmarkError("positive depth is too small for the fixture nonce")
        try:
            source = corpus_path.read_text(encoding="utf-8")
        except OSError as error:
            raise BenchmarkError(f"cannot read Completion prompt corpus: {error}") from error
        if not source:
            raise BenchmarkError("Completion prompt corpus is empty")
        required = self.max_depth - self.prompt_overhead - NONCE_TOKENS + self.pp
        material = source
        previous_count = 0
        while True:
            tokens = tokenizer.encode(material)
            if len(tokens) >= required:
                self.corpus_tokens = tokens
                break
            if len(tokens) <= previous_count:
                raise BenchmarkError("tokenizer did not produce more tokens when the prompt grew")
            previous_count = len(tokens)
            material = f"{material}\n{source}"

    def _header(self, identity: str) -> list[int]:
        nonce = fixture_token(identity)
        for padding in range(NONCE_TOKENS * 4):
            tokens = self.tokenizer.encode(
                f"LLMSPEED_{nonce}{' x' * padding}\n"
            )
            if len(tokens) == NONCE_TOKENS:
                return tokens
        raise BenchmarkError("could not construct a fixed-token fixture nonce")

    @staticmethod
    def _prompt(
        tokens: list[int], *, expected_server_tokens: int, corpus_offset: int = 0
    ) -> CompletionPrompt:
        return CompletionPrompt(
            tokens=tuple(tokens),
            expected_server_tokens=int(expected_server_tokens),
            token_sha256=_token_hash(tokens),
            corpus_offset=corpus_offset,
        )

    def fixture(self, *, identity: str, depth: int) -> CompletionFixture:
        depth = int(depth)
        if depth < 0 or depth > self.max_depth:
            raise BenchmarkError(f"invalid Completion depth: {depth}")
        header = self._header(identity)
        if depth == 0:
            body_count = self.pp - self.prompt_overhead - NONCE_TOKENS
            measured_tokens = [*header, *self.corpus_tokens[:body_count]]
            measured = self._prompt(
                measured_tokens, expected_server_tokens=self.pp
            )
            return CompletionFixture(identity, depth, None, measured)

        base_count = depth - self.prompt_overhead - NONCE_TOKENS
        setup_tokens = [*header, *self.corpus_tokens[:base_count]]
        measured_tokens = [
            *setup_tokens,
            *self.corpus_tokens[base_count : base_count + self.pp],
        ]
        # The measured prompt remains identical. GLM snapshots before its last
        # input token, so its untimed prime includes the first extension token.
        setup_tokens = measured_tokens[:len(setup_tokens) + self.setup_prefix_extra_tokens]
        setup = self._prompt(
            setup_tokens, expected_server_tokens=depth + self.setup_prefix_extra_tokens
        )
        measured = self._prompt(
            measured_tokens, expected_server_tokens=depth + self.pp
        )
        if measured.tokens[: len(setup.tokens)] != setup.tokens:
            raise BenchmarkError("Completion token array does not extend its setup")
        return CompletionFixture(identity, depth, setup, measured)


def completion_payload(
    *, model: str, prompt: CompletionPrompt, max_tokens: int, stream: bool,
    prompt_format: str = "token-ids", tokenizer: TokenCounter | None = None,
    drafter: str | None = None, temperature: float = 0,
    top_p: float | None = None, min_p: float | None = None,
    seed: int | None = None,
    ignore_eos: bool = True,
    top_k: int | None = None, suppress_tokens: Sequence[int] = (),
) -> dict[str, Any]:
    if prompt_format == "token-ids":
        prompt_value: list[int] | str = list(prompt.tokens)
    elif prompt_format == "text":
        if tokenizer is None:
            raise BenchmarkError("text Completion prompts require a pinned tokenizer")
        prompt_value = tokenizer.decode(list(prompt.tokens))
        if tokenizer.encode(prompt_value) != list(prompt.tokens):
            raise BenchmarkError("text Completion prompt does not round-trip to the exact token sequence")
    else:
        raise BenchmarkError(f"unsupported Completion prompt format: {prompt_format}")
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt_value,
        "max_tokens": int(max_tokens),
        "temperature": temperature,
        "ignore_eos": ignore_eos,
        "stream": bool(stream),
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if drafter is not None:
        payload["drafter"] = drafter
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p
    if seed is not None:
        payload["seed"] = seed
    if top_k is not None:
        payload["top_k"] = top_k
    if suppress_tokens:
        payload["logit_bias"] = {str(token): -100 for token in suppress_tokens}
    return payload


async def qualify_token_prompts(
    *,
    client: HttpClient,
    session: aiohttp.ClientSession,
    model: str,
    tokenizer: TokenCounter,
    corpus_path: Path,
    prompt_format: str = "token-ids",
    drafter: str | None = None,
    temperature: float = 0,
    top_p: float | None = None,
    min_p: float | None = None,
    seed: int | None = None,
    ignore_eos: bool = True,
    top_k: int | None = None,
    suppress_tokens: Sequence[int] = (),
) -> dict[str, Any]:
    try:
        source = corpus_path.read_text(encoding="utf-8")
    except OSError as error:
        raise BenchmarkError(f"cannot read Completion prompt corpus: {error}") from error
    corpus_tokens = tokenizer.encode(source)
    if len(corpus_tokens) < 4352:
        raise BenchmarkError("Completion prompt corpus is too small for qualification")
    overheads: list[int] = []
    evidence: list[dict[str, Any]] = []
    for index, count in enumerate((2048, 2304)):
        tokens = corpus_tokens[index * 2048 : index * 2048 + count]
        if len(tokens) != count:
            raise BenchmarkError("qualification corpus cannot supply the required non-tiny probes")
        prompt = CompletionFixtureFactory._prompt(
            tokens, expected_server_tokens=count
        )
        response, _, _ = await client.post_completion_json(
            session,
            completion_payload(
                model=model, prompt=prompt, max_tokens=1, stream=False,
                prompt_format=prompt_format, tokenizer=tokenizer, drafter=drafter,
                temperature=temperature, top_p=top_p, min_p=min_p, seed=seed,
                ignore_eos=ignore_eos,
                top_k=top_k,
                suppress_tokens=suppress_tokens,
            ),
        )
        usage = response.get("usage") or {}
        server_tokens = usage.get("prompt_tokens")
        if not isinstance(server_tokens, int):
            raise BenchmarkError("token-array qualification omitted usage.prompt_tokens")
        if usage.get("completion_tokens") != 1:
            raise BenchmarkError("token-array qualification did not return one token")
        overheads.append(server_tokens - count)
        evidence.append(
            {
                "probe": index,
                "local_tokens": count,
                "server_tokens": server_tokens,
                "token_sha256": prompt.token_sha256,
            }
        )
    if len(set(overheads)) != 1 or overheads[0] < 0:
        raise BenchmarkError(
            f"Completion token-array overhead is not fixed: {overheads}"
        )
    return {
        "status": "passed", "calibration_version": 2,
        "prompt_format": prompt_format,
        "prompt_overhead": overheads[0],
        "probes": evidence,
    }
