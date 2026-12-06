"""Isolated offline Backprop + AdamW reference baseline & PC-vs-BP alignment oracle for LM.

SOLE PERMITTED EXCEPTION FOR ``torch.autograd`` AND ``torch.optim`` FOR CAUSAL LMs.
Used exclusively for:
1. Exact Jacobian & PC-vs-BP gradient cosine alignment diagnostics across ``T = 1, 2, 4, 8``.
2. The ``Ref_Backprop_AdamW`` gold-standard baseline in Phase 3 benchmarks.
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from spring_pc.config.lm import LMModelConfig
from spring_pc.lm.head import ce_nats_to_bpc, ce_nats_to_ppl
from spring_pc.lm.model import SpringPCSeqLM
from spring_pc.utils.seeding import make_generator, resolve_device, sample_uniform, seed_everything
from spring_pc.utils.telemetry import get_peak_vram_mb, reset_peak_vram


class _RefRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1.0e-5) -> None:
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d_model, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + self.eps)
        return (x * inv_rms) * self.g


class _RefCausalAttnBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int,
        eps: float,
        *,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.eps = eps
        self.use_qk_norm = use_qk_norm
        self.norm = _RefRMSNorm(d_model, eps=eps)
        self.W_Q = nn.Parameter(torch.empty(d_model, d_model))
        self.W_K = nn.Parameter(torch.empty(d_model, d_model))
        self.W_V = nn.Parameter(torch.empty(d_model, d_model))
        self.W_O = nn.Parameter(torch.empty(d_model, d_model))
        mask = torch.triu(torch.ones((max_seq_len, max_seq_len), dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        u = self.norm(x)
        q = (u @ self.W_Q.T).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = (u @ self.W_K.T).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = (u @ self.W_V.T).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_qk_norm:
            q = q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + self.eps)
            k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + self.eps)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        causal_mask: Tensor = self.causal_mask  # type: ignore[assignment]
        scores = scores.masked_fill(
            causal_mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0), float("-inf")
        )
        attn = torch.softmax(scores, dim=-1)
        o = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out: Tensor = x + (o @ self.W_O.T)
        return out


class _RefResidualFFNBlock(nn.Module):
    def __init__(self, d_model: int, d_ffn: int, eps: float) -> None:
        super().__init__()
        self.norm = _RefRMSNorm(d_model, eps=eps)
        self.W_up = nn.Parameter(torch.empty(d_ffn, d_model))
        self.b_up = nn.Parameter(torch.zeros(d_ffn))
        self.W_down = nn.Parameter(torch.empty(d_model, d_ffn))
        self.b_down = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor) -> Tensor:
        u = self.norm(x)
        h = F.silu(u @ self.W_up.T + self.b_up)
        return x + (h @ self.W_down.T + self.b_down)


class BackpropSeqLM(nn.Module):
    """Exact PyTorch ``autograd`` twin of ``SpringPCSeqLM`` for alignment & AdamW baselines."""

    def __init__(self, config: LMModelConfig) -> None:
        super().__init__()
        self.config = config
        arch = config.arch
        self.register_buffer(
            "E_tok", torch.zeros((arch.vocab_size, arch.d_model), dtype=torch.float32)
        )
        self.register_buffer(
            "E_pos", torch.zeros((arch.seq_len, arch.d_model), dtype=torch.float32)
        )
        self.attn_blocks = nn.ModuleList(
            [
                _RefCausalAttnBlock(
                    arch.d_model,
                    arch.n_heads,
                    arch.seq_len,
                    arch.rms_norm_eps,
                    use_qk_norm=arch.use_qk_norm,
                )
                for _ in range(arch.n_blocks)
            ]
        )
        self.ffn_blocks = nn.ModuleList(
            [
                _RefResidualFFNBlock(arch.d_model, arch.d_ffn, arch.rms_norm_eps)
                for _ in range(arch.n_blocks)
            ]
        )
        self.head_norm = _RefRMSNorm(arch.d_model, eps=arch.rms_norm_eps)
        self.W_lm = nn.Parameter(torch.empty(arch.vocab_size, arch.d_model))
        self.b_lm = nn.Parameter(torch.zeros(arch.vocab_size))

    @classmethod
    def from_pc_model(cls, pc_model: SpringPCSeqLM) -> BackpropSeqLM:
        """Create a bit-identical ``BackpropSeqLM`` initialized from ``pc_model`` weights."""
        ref = cls(pc_model.config).to(device=pc_model.device)
        weights = pc_model.export_weights_f32()
        with torch.no_grad():
            ref.E_tok.copy_(weights["embeddings.E_tok"])  # type: ignore[operator]
            ref.E_pos.copy_(weights["embeddings.E_pos"])  # type: ignore[operator]
            for b_idx in range(pc_model.config.arch.n_blocks):
                a_prefix = f"Block{b_idx + 1}_Attn"
                f_prefix = f"Block{b_idx + 1}_FFN"
                attn: _RefCausalAttnBlock = ref.attn_blocks[b_idx]  # type: ignore[assignment]
                ffn: _RefResidualFFNBlock = ref.ffn_blocks[b_idx]  # type: ignore[assignment]
                attn.norm.g.copy_(weights[f"{a_prefix}.norm.g"])
                attn.W_Q.copy_(weights[f"{a_prefix}.W_Q"])
                attn.W_K.copy_(weights[f"{a_prefix}.W_K"])
                attn.W_V.copy_(weights[f"{a_prefix}.W_V"])
                attn.W_O.copy_(weights[f"{a_prefix}.W_O"])
                ffn.norm.g.copy_(weights[f"{f_prefix}.norm.g"])
                ffn.W_up.copy_(weights[f"{f_prefix}.W_up"])
                ffn.b_up.copy_(weights[f"{f_prefix}.b_up"])
                ffn.W_down.copy_(weights[f"{f_prefix}.W_down"])
                ffn.b_down.copy_(weights[f"{f_prefix}.b_down"])
            ref.head_norm.g.copy_(weights["LM_Head.norm.g"])
            ref.W_lm.copy_(weights["LM_Head.W_lm"])
            ref.b_lm.copy_(weights["LM_Head.b_lm"])
        return ref

    def named_pc_params(self) -> dict[str, nn.Parameter]:
        """Map exact ``SpringPCSeqLM`` parameter names to ``nn.Parameter`` instances."""
        mapping: dict[str, nn.Parameter] = {}
        for b_idx in range(self.config.arch.n_blocks):
            a_prefix = f"Block{b_idx + 1}_Attn"
            f_prefix = f"Block{b_idx + 1}_FFN"
            attn: _RefCausalAttnBlock = self.attn_blocks[b_idx]  # type: ignore[assignment]
            ffn: _RefResidualFFNBlock = self.ffn_blocks[b_idx]  # type: ignore[assignment]
            mapping[f"{a_prefix}.norm.g"] = attn.norm.g
            mapping[f"{a_prefix}.W_Q"] = attn.W_Q
            mapping[f"{a_prefix}.W_K"] = attn.W_K
            mapping[f"{a_prefix}.W_V"] = attn.W_V
            mapping[f"{a_prefix}.W_O"] = attn.W_O
            mapping[f"{f_prefix}.norm.g"] = ffn.norm.g
            mapping[f"{f_prefix}.W_up"] = ffn.W_up
            mapping[f"{f_prefix}.b_up"] = ffn.b_up
            mapping[f"{f_prefix}.W_down"] = ffn.W_down
            mapping[f"{f_prefix}.b_down"] = ffn.b_down
        mapping["LM_Head.norm.g"] = self.head_norm.g
        mapping["LM_Head.W_lm"] = self.W_lm
        mapping["LM_Head.b_lm"] = self.b_lm
        return mapping

    def forward(self, token_ids: Tensor) -> Tensor:
        seq_len = int(token_ids.shape[1])
        e_tok: Tensor = self.E_tok  # type: ignore[assignment]
        e_pos: Tensor = self.E_pos  # type: ignore[assignment]
        x = e_tok[token_ids] + e_pos[:seq_len].unsqueeze(0)
        for b_idx in range(self.config.arch.n_blocks):
            x = self.attn_blocks[b_idx](x)
            x = self.ffn_blocks[b_idx](x)
        u: Tensor = self.head_norm(x)
        logits: Tensor = u @ self.W_lm.T + self.b_lm
        return logits

    @property
    def resident_bytes_with_adamw(self) -> int:
        """Exact resident bytes: fp32 params (4B) + AdamW m,v (8B) + frozen embeddings."""
        trainable_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
        adamw_total = trainable_bytes * 3
        e_tok: Tensor = self.E_tok  # type: ignore[assignment]
        e_pos: Tensor = self.E_pos  # type: ignore[assignment]
        frozen_bytes = e_tok.numel() * e_tok.element_size() + e_pos.numel() * e_pos.element_size()
        return int(adamw_total + frozen_bytes)

    @torch.no_grad()
    def evaluate_batch(self, token_ids: Tensor, targets: Tensor) -> tuple[float, float, float]:
        logits = self.forward(token_ids)
        loss = F.cross_entropy(
            logits.reshape(-1, self.config.arch.vocab_size), targets.reshape(-1)
        )
        ce_nats = float(loss.item())
        return ce_nats, ce_nats_to_bpc(ce_nats), ce_nats_to_ppl(ce_nats)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.8,
        top_k: int | None = None,
        seed: int = 42,
    ) -> Tensor:
        dev = resolve_device(self.W_lm.device)
        seq = (
            prompt_ids.unsqueeze(0) if prompt_ids.ndim == 1 else prompt_ids
        ).to(device=dev, dtype=torch.long)
        gen = make_generator(seed, device="cpu")
        for _ in range(max_new_tokens):
            ctx = seq[:, -self.config.arch.seq_len :]
            logits = self.forward(ctx)[:, -1, :]
            if temperature <= 0.0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                scaled = logits / float(temperature)
                if top_k is not None and 0 < top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    scaled = torch.where(
                        scaled < vals[:, -1:], torch.full_like(scaled, float("-inf")), scaled
                    )
                probs_cpu = torch.softmax(scaled.detach().cpu(), dim=-1)
                cdf_cpu = torch.cumsum(probs_cpu, dim=-1)
                cdf_cpu[:, -1] = 1.0
                u_cpu = sample_uniform(
                    (seq.shape[0], 1),
                    dtype=torch.float32,
                    device=torch.device("cpu"),
                    generator=gen,
                )
                next_tok = (
                    torch.searchsorted(cdf_cpu, u_cpu, right=True)
                    .clamp(max=self.config.arch.vocab_size - 1)
                    .to(device=dev)
                )
            seq = torch.cat([seq, next_tok], dim=1)
        return seq


def measure_seq_pc_bp_alignment(
    pc_model: SpringPCSeqLM,
    token_ids: Tensor,
    targets: Tensor,
    *,
    T_values: Sequence[int] = (1, 2, 4, 8),
) -> dict[int, dict[str, float]]:
    """Measure PC-vs-BP gradient cosine alignment per subblock across ``T_values``."""
    ref = BackpropSeqLM.from_pc_model(pc_model)
    ref.zero_grad(set_to_none=True)
    logits = ref(token_ids)
    loss = F.cross_entropy(logits.reshape(-1, pc_model.config.arch.vocab_size), targets.reshape(-1))
    loss.backward()  # type: ignore[no-untyped-call]

    bp_neg_grads: dict[str, Tensor] = {}
    for name, param in ref.named_pc_params().items():
        assert param.grad is not None, f"Missing autograd gradient for {name}"
        bp_neg_grads[name] = (-param.grad.detach()).clone()

    groups: list[str] = [*pc_model.subblock_names, "LM_Head"]
    results: dict[int, dict[str, float]] = {}

    for t_val in T_values:
        pc_forces, _ = pc_model.compute_local_forces(token_ids, targets, T_relax=t_val)
        group_cos: dict[str, float] = {}
        for grp in groups:
            pc_vecs: list[Tensor] = []
            bp_vecs: list[Tensor] = []
            for pname, bp_g in bp_neg_grads.items():
                if pname.startswith(f"{grp}."):
                    pc_vecs.append(pc_forces[pname].reshape(-1))
                    bp_vecs.append(bp_g.reshape(-1))
            pc_cat = torch.cat(pc_vecs)
            bp_cat = torch.cat(bp_vecs)
            denom = float(
                (torch.linalg.vector_norm(pc_cat) * torch.linalg.vector_norm(bp_cat)).item()
            )
            group_cos[grp] = (
                float(torch.dot(pc_cat, bp_cat).item()) / denom if denom > 1e-18 else 0.0
            )
            for pname, bp_g in bp_neg_grads.items():
                if pname.startswith(f"{grp}."):
                    pf = pc_forces[pname].reshape(-1)
                    bg = bp_g.reshape(-1)
                    d = float((torch.linalg.vector_norm(pf) * torch.linalg.vector_norm(bg)).item())
                    group_cos[pname] = (
                        float(torch.dot(pf, bg).item()) / d if d > 1e-18 else 0.0
                    )
        results[t_val] = group_cos

    return results


class BackpropLMTrainer:
    """Isolated AdamW trainer for ``Ref_Backprop_AdamW`` keeping autograd out of runners."""

    def __init__(
        self,
        model: BackpropSeqLM,
        *,
        lr: float = 0.003,
        weight_decay: float = 0.01,
        grad_clip_norm: float = 1.0,
    ) -> None:
        self.model = model
        self.grad_clip_norm = grad_clip_norm
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    def train_step(self, token_ids: Tensor, targets: Tensor) -> tuple[float, float]:
        """Run one standard Backprop + AdamW step; returns ``(ce_nats, bpc)``."""
        self.optimizer.zero_grad(set_to_none=True)
        logits = self.model(token_ids)
        loss = F.cross_entropy(
            logits.reshape(-1, self.model.config.arch.vocab_size),
            targets.reshape(-1),
        )
        loss.backward()  # type: ignore[no-untyped-call]
        if self.grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()
        ce = float(loss.item())
        return ce, ce_nats_to_bpc(ce)


def benchmark_adamw_optimizer_step(
    n_params: int = 1_000_000,
    *,
    device: torch.device | str = "auto",
    warmup: int = 20,
    iters: int = 100,
) -> dict[str, float]:
    """Microbenchmark pure PyTorch ``AdamW (12.0 B/param)`` step latency & effective GB/s."""
    dev = resolve_device(device)
    param = nn.Parameter(torch.randn((n_params,), dtype=torch.float32, device=dev) * 0.02)
    grad = torch.randn((n_params,), dtype=torch.float32, device=dev) * 0.01
    opt = torch.optim.AdamW([param], lr=0.003, weight_decay=0.01)

    for _ in range(warmup):
        param.grad = grad
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        param.grad = grad
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = max(time.perf_counter() - t0, 1.0e-9)

    ms_per_step = (elapsed / float(max(1, iters))) * 1000.0
    # AdamW fp32 HBM traffic: read W(4)+g(4)+m(4)+v(4)=16B, write W(4)+m(4)+v(4)=12B => 28 B/p
    bytes_per_step = 28.0 * float(n_params)
    eff_gb_s = (bytes_per_step * float(iters)) / (elapsed * 1.0e9)
    return {
        "n_params": float(n_params),
        "bytes_per_param": 12.0,
        "hbm_bytes_per_param_step": 28.0,
        "ms_per_step": ms_per_step,
        "effective_gb_s": eff_gb_s,
    }


def benchmark_backprop_lm_throughput(
    model_cfg: LMModelConfig,
    *,
    batch_size: int = 16,
    device: torch.device | str = "auto",
    warmup: int = 10,
    iters: int = 40,
    lr: float = 0.003,
    weight_decay: float = 0.01,
    seed: int = 42,
) -> dict[str, float]:
    """Measure end-to-end ``Ref_Backprop_AdamW`` throughput (steps/s) and Peak VRAM (MB)."""
    dev = resolve_device(device)
    seed_everything(seed)
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    reset_peak_vram(dev)

    model = BackpropSeqLM(model_cfg).to(device=dev)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                p.zero_()
        model.head_norm.g.fill_(1.0)
        for blk_a in model.attn_blocks:
            assert isinstance(blk_a, _RefCausalAttnBlock)
            blk_a.norm.g.fill_(1.0)
        for blk_f in model.ffn_blocks:
            assert isinstance(blk_f, _RefResidualFFNBlock)
            blk_f.norm.g.fill_(1.0)
        e_tok: Tensor = model.E_tok  # type: ignore[assignment]
        e_pos: Tensor = model.E_pos  # type: ignore[assignment]
        e_tok.normal_(0.0, 0.02)
        e_pos.normal_(0.0, 0.02)

    trainer = BackpropLMTrainer(model, lr=lr, weight_decay=weight_decay)
    gen = make_generator(seed + 13, device="cpu")
    shape = (batch_size, model_cfg.arch.seq_len)
    xb = torch.randint(0, model_cfg.arch.vocab_size, shape, generator=gen).to(dev)
    yb = torch.randint(0, model_cfg.arch.vocab_size, shape, generator=gen).to(dev)

    for _ in range(warmup):
        trainer.train_step(xb, yb)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        trainer.train_step(xb, yb)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = max(time.perf_counter() - t0, 1.0e-9)

    n_params = sum(p.numel() for p in model.parameters())
    peak_vram = get_peak_vram_mb(dev)
    steps_per_sec = float(iters) / elapsed
    ms_per_step = (elapsed / float(max(1, iters))) * 1000.0
    return {
        "trainable_params": float(n_params),
        "bytes_per_param": 12.0,
        "steps_per_sec": steps_per_sec,
        "ms_per_step": ms_per_step,
        "peak_vram_mb": peak_vram,
    }

