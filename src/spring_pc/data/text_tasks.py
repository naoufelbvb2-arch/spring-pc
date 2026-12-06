"""Unified Language Modeling datasets (TinyShakespeare & Frozen 4-Domain V=97 ASCII)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import torch
from torch import Tensor

from spring_pc.lm.tokenizer import UNIFIED_ASCII_VOCAB, CharTokenizer, Tokenizer

TINY_SHAKESPEARE_URL: str = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
WIKITEXT2_TRAIN_URL: str = (
    "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
)
WIKITEXT2_VALID_URL: str = (
    "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt"
)

DOMAIN_NAMES: tuple[str, ...] = (
    "D1_Shakespeare",
    "D2_PythonCode",
    "D3_WikiProse",
    "D4_StructuredJSON",
)

DOMAIN_PROMPTS: dict[str, str] = {
    "D1_Shakespeare": "ROMEO:\nO, she doth teach the ",
    "D2_PythonCode": "def compute_local_spring(w, w0):\n    ",
    "D3_WikiProse": "The history of scientific discovery ",
    "D4_StructuredJSON": '{"record_id": 1042, "status": "',
}

_ASCII_SET: frozenset[str] = frozenset(UNIFIED_ASCII_VOCAB)


def sanitize_printable_ascii(text: str) -> str:
    """Normalize punctuation/newlines and filter strictly to unified V=97 ASCII characters."""
    replacements = {
        "\r\n": "\n",
        "\r": "\n",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u2026": "...",
        "\u00a0": " ",
    }
    out = text
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return "".join(ch for ch in out if ch in _ASCII_SET)


@dataclass
class TokenStreamDataset:
    """Contiguous train/val token stream paired with any ``Tokenizer`` (Char or Phase 4 BPE)."""

    tokenizer: Tokenizer
    train_ids: Tensor
    val_ids: Tensor
    source_path: Path

    @torch.no_grad()
    def sample_batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        *,
        device: torch.device,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor]:
        """Draw a deterministic ``(x, y)`` batch of shape ``[B, seq_len]``."""
        data = self.train_ids if split == "train" else self.val_ids
        max_start = int(data.numel()) - seq_len - 1
        if max_start <= 0:
            raise ValueError(
                f"Split {split!r} length {data.numel()} too small for seq_len={seq_len}"
            )
        starts = torch.randint(0, max_start, (batch_size,), generator=generator)
        offsets = torch.arange(seq_len, dtype=torch.long)
        idx_x = starts.unsqueeze(1) + offsets.unsqueeze(0)
        x = data[idx_x].to(device=device, non_blocking=False)
        y = data[idx_x + 1].to(device=device, non_blocking=False)
        return x, y


@dataclass
class ContinualDomainCorpus:
    """Ordered 4-domain continual language benchmark sharing a single ``Tokenizer``."""

    tokenizer: Tokenizer
    domains: dict[str, TokenStreamDataset]
    domain_order: tuple[str, ...] = DOMAIN_NAMES


def ensure_tiny_shakespeare(data_dir: str | Path = "data/text") -> Path:
    """Return path to cached TinyShakespeare corpus (~1.1 MB), auto-downloading if absent."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "tinyshakespeare.txt"
    if not target.exists() or target.stat().st_size < 100_000:
        urlretrieve(TINY_SHAKESPEARE_URL, str(target))  # noqa: S310
    return target


def load_char_dataset(
    text_path: str | Path | None = None,
    *,
    data_dir: str | Path = "data/text",
    val_fraction: float = 0.10,
    tokenizer: Tokenizer | None = None,
) -> TokenStreamDataset:
    """Load a character or BPE corpus into deterministic contiguous train/val tensors."""
    path = Path(text_path) if text_path is not None else ensure_tiny_shakespeare(data_dir)
    text = path.read_text(encoding="utf-8")
    tok: Tokenizer = tokenizer if tokenizer is not None else CharTokenizer.from_text(text)
    all_ids = torch.tensor(tok.encode(text), dtype=torch.long)
    split_idx = int(len(all_ids) * (1.0 - val_fraction))
    return TokenStreamDataset(
        tokenizer=tok,
        train_ids=all_ids[:split_idx].contiguous(),
        val_ids=all_ids[split_idx:].contiguous(),
        source_path=path,
    )


def _build_shakespeare_split(raw_dir: Path, train_chars: int, val_chars: int) -> tuple[str, str]:
    path = ensure_tiny_shakespeare(raw_dir)
    raw = sanitize_printable_ascii(path.read_text(encoding="utf-8"))
    tr = raw[:train_chars]
    va_start = min(len(raw) - val_chars, max(train_chars + 10_000, int(len(raw) * 0.85)))
    va = raw[va_start : va_start + val_chars]
    return tr, va


def _build_python_split(repo_root: Path, train_chars: int, val_chars: int) -> tuple[str, str]:
    parts: list[str] = []
    for folder in ("src", "tests", "scripts"):
        root = repo_root / folder
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            body = sanitize_printable_ascii(py_file.read_text(encoding="utf-8"))
            parts.append(f"# --- module: {rel} ---\n{body}\n\n")
    full = "".join(parts)
    if len(full) < train_chars + val_chars:
        raise RuntimeError(
            f"Python corpus too small ({len(full)} chars < {train_chars + val_chars})"
        )
    return full[:train_chars], full[train_chars : train_chars + val_chars]


def _clean_wikitext_lines(raw: str) -> str:
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        s = stripped.replace("<unk>", "")
        while "  " in s:
            s = s.replace("  ", " ")
        s = (
            s.replace(" @-@ ", "-")
            .replace(" @.@ ", ".")
            .replace(" @,@ ", ",")
            .replace(" , ", ", ")
            .replace(" . ", ". ")
            .replace(" ; ", "; ")
            .replace(" : ", ": ")
            .replace(" ? ", "? ")
            .replace(" ! ", "! ")
            .replace(" ( ", " (")
            .replace(" ) ", ") ")
            .replace(" 's ", "'s ")
            .replace(" n't ", "n't ")
            .replace(" .", ".")
            .replace(" ,", ",")
            .strip()
        )
        if len(s) >= 12:
            cleaned_lines.append(s)
    return sanitize_printable_ascii("\n".join(cleaned_lines) + "\n")


def _build_wikiprose_split(
    raw_dir: Path,
    repo_root: Path,
    train_chars: int,
    val_chars: int,
) -> tuple[str, str]:
    wiki_tr = raw_dir / "wikitext2_train_raw.txt"
    wiki_va = raw_dir / "wikitext2_valid_raw.txt"
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not wiki_tr.exists() or wiki_tr.stat().st_size < 100_000:
            urlretrieve(WIKITEXT2_TRAIN_URL, str(wiki_tr))  # noqa: S310
        if not wiki_va.exists() or wiki_va.stat().st_size < 50_000:
            urlretrieve(WIKITEXT2_VALID_URL, str(wiki_va))  # noqa: S310
        tr_clean = _clean_wikitext_lines(wiki_tr.read_text(encoding="utf-8"))
        va_clean = _clean_wikitext_lines(wiki_va.read_text(encoding="utf-8"))
        if len(tr_clean) >= train_chars and len(va_clean) >= val_chars:
            return tr_clean[:train_chars], va_clean[:val_chars]
    except OSError:
        pass

    paper_dir = repo_root / "paper"
    md_parts = [
        sanitize_printable_ascii(p.read_text(encoding="utf-8"))
        for p in sorted(paper_dir.glob("*.md"))
    ]
    joined = "\n\n".join(md_parts) if md_parts else "Spring-PC continual language modeling prose.\n"
    while len(joined) < train_chars + val_chars:
        joined = joined + "\n\n" + joined
    return joined[:train_chars], joined[train_chars : train_chars + val_chars]


def _generate_json_records(num_chars: int, *, seed: int) -> str:
    """Deterministically generate realistic multi-line & compact JSON records with arithmetic."""
    rng = random.Random(seed)
    categories = ("sensor", "telemetry", "ledger", "inventory", "experiment", "schedule", "audit")
    statuses = ("active", "pending", "verified", "archived", "synced", "queued")
    regions = ("us-east", "us-west", "eu-central", "ap-south", "ca-central")
    tag_pool = (
        "alpha", "beta", "prod", "gpu", "cpu", "local", "elastic",
        "sparse", "causal", "cached", "stream", "batch", "low-mem",
    )
    chunks: list[str] = []
    total_len = 0
    rec_id = 1000 + (seed % 900)
    while total_len < num_chars:
        a = rng.randint(1, 95)
        b = rng.randint(1, 95)
        op = rng.choice(("+", "-", "*"))
        val = a + b if op == "+" else (a - b if op == "-" else a * b)
        score = round(rng.uniform(0.10, 0.999), 3)
        lat_ms = round(rng.uniform(1.2, 240.5), 1)
        tags = rng.sample(tag_pool, rng.randint(2, 4))
        rec = {
            "id": rec_id,
            "category": rng.choice(categories),
            "status": rng.choice(statuses),
            "region": rng.choice(regions),
            "ok": rng.choice((True, False)),
            "note": None if rng.random() < 0.3 else f"run-{rec_id % 97}",
            "expr": f"{a} {op} {b} = {val}",
            "metrics": {
                "score": score,
                "latency_ms": lat_ms,
                "count": rng.randint(1, 512),
                "delta": round(rng.uniform(-5.0, 5.0), 2),
            },
            "tags": tags,
        }
        line = (
            json.dumps(rec, separators=(", ", ": ")) + "\n"
            if rec_id % 2 == 0
            else json.dumps(rec, indent=2) + "\n"
        )
        chunks.append(line)
        total_len += len(line)
        rec_id += 1
    return sanitize_printable_ascii("".join(chunks))[:num_chars]


def ensure_continual_4dom_files(
    out_dir: str | Path = "data/text/continual_4dom",
    *,
    raw_dir: str | Path = "data/text",
    repo_root: str | Path | None = None,
    train_chars: int = 480_000,
    val_chars: int = 50_000,
) -> dict[str, tuple[Path, Path]]:
    """Create (if absent) and return frozen train/val `.txt` file paths for all 4 domains."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    raw_root = Path(raw_dir)
    repo = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]

    file_map: dict[str, tuple[Path, Path]] = {
        "D1_Shakespeare": (root / "d1_shakespeare_train.txt", root / "d1_shakespeare_val.txt"),
        "D2_PythonCode": (root / "d2_python_train.txt", root / "d2_python_val.txt"),
        "D3_WikiProse": (root / "d3_prose_train.txt", root / "d3_prose_val.txt"),
        "D4_StructuredJSON": (root / "d4_json_train.txt", root / "d4_json_val.txt"),
    }

    if not all(tr.exists() and va.exists() for tr, va in file_map.values()):
        tr1, va1 = _build_shakespeare_split(raw_root, train_chars, val_chars)
        file_map["D1_Shakespeare"][0].write_text(tr1, encoding="utf-8")
        file_map["D1_Shakespeare"][1].write_text(va1, encoding="utf-8")

        tr2, va2 = _build_python_split(repo, train_chars, val_chars)
        file_map["D2_PythonCode"][0].write_text(tr2, encoding="utf-8")
        file_map["D2_PythonCode"][1].write_text(va2, encoding="utf-8")

        tr3, va3 = _build_wikiprose_split(raw_root, repo, train_chars, val_chars)
        file_map["D3_WikiProse"][0].write_text(tr3, encoding="utf-8")
        file_map["D3_WikiProse"][1].write_text(va3, encoding="utf-8")

        tr4 = _generate_json_records(train_chars, seed=20260401)
        va4 = _generate_json_records(val_chars, seed=20260499)
        file_map["D4_StructuredJSON"][0].write_text(tr4, encoding="utf-8")
        file_map["D4_StructuredJSON"][1].write_text(va4, encoding="utf-8")

    return file_map


def load_continual_4dom_corpus(
    data_dir: str | Path = "data/text/continual_4dom",
    *,
    raw_dir: str | Path = "data/text",
    repo_root: str | Path | None = None,
    train_chars: int = 480_000,
    val_chars: int = 50_000,
    tokenizer: Tokenizer | None = None,
) -> ContinualDomainCorpus:
    """Load the frozen 4-domain continual language suite using the unified V=97 ASCII tokenizer."""
    file_map = ensure_continual_4dom_files(
        out_dir=data_dir,
        raw_dir=raw_dir,
        repo_root=repo_root,
        train_chars=train_chars,
        val_chars=val_chars,
    )
    tok: Tokenizer = tokenizer if tokenizer is not None else CharTokenizer.unified_ascii_97()
    domains: dict[str, TokenStreamDataset] = {}
    for name in DOMAIN_NAMES:
        tr_path, va_path = file_map[name]
        tr_text = tr_path.read_text(encoding="utf-8")
        va_text = va_path.read_text(encoding="utf-8")
        domains[name] = TokenStreamDataset(
            tokenizer=tok,
            train_ids=torch.tensor(tok.encode(tr_text), dtype=torch.long),
            val_ids=torch.tensor(tok.encode(va_text), dtype=torch.long),
            source_path=tr_path,
        )
    return ContinualDomainCorpus(tokenizer=tok, domains=domains, domain_order=DOMAIN_NAMES)
