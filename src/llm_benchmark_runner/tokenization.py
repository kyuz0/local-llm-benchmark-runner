from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from .errors import BenchmarkError


@dataclass(frozen=True)
class TokenCounter:
    identifier: str
    path: Path
    _tokenizer: Tokenizer

    @classmethod
    def load(cls, path: Path) -> "TokenCounter":
        identifier = path.name
        if not path.is_file():
            raise BenchmarkError(f"tokenizer file does not exist: {path}")
        try:
            tokenizer = Tokenizer.from_file(str(path))
            tokenizer.no_truncation()
            tokenizer.no_padding()
        except Exception as error:
            raise BenchmarkError(f"cannot load pinned tokenizer {identifier}: {error}") from error
        return cls(identifier=identifier, path=path, _tokenizer=tokenizer)

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, tokens: list[int]) -> str:
        return self._tokenizer.decode(tokens, skip_special_tokens=False)
