"""Tokenizer protocol + CharTokenizer (Phase 4 BPETokenizer drop-in seam)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

UNIFIED_ASCII_VOCAB: tuple[str, ...] = ("\t", "\n", *(chr(c) for c in range(32, 127)))


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal tokenizer protocol decoupling SpringPCSeqLM from character-level encoding.

    Phase 3 ships ``CharTokenizer`` (exact TinyShakespeare V=65 & 4-Domain V=97 ASCII parity).
    Phase 4 drops in ``BPETokenizer`` implementing this exact 3-member protocol with zero
    changes to ``SpringPCSeqLM``, ``FrozenQREmbeddings``, or ``CausalBigramContextSignature``.
    """

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


class CharTokenizer:
    """Deterministic character-level tokenizer supporting arbitrary or unified V=97 ASCII."""

    def __init__(self, chars: Sequence[str] = UNIFIED_ASCII_VOCAB) -> None:
        self._itos: tuple[str, ...] = tuple(chars)
        self._stoi: dict[str, int] = {ch: i for i, ch in enumerate(self._itos)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(sorted(set(text)))

    @classmethod
    def unified_ascii_97(cls) -> CharTokenizer:
        return cls(UNIFIED_ASCII_VOCAB)

    @property
    def vocab_size(self) -> int:
        return len(self._itos)

    @property
    def itos(self) -> tuple[str, ...]:
        return self._itos

    @property
    def stoi(self) -> dict[str, int]:
        return self._stoi

    def encode(self, text: str) -> list[int]:
        fallback = self._stoi.get(" ", 0)
        return [self._stoi.get(ch, fallback) for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        n = len(self._itos)
        return "".join(self._itos[int(i)] for i in ids if 0 <= int(i) < n)
