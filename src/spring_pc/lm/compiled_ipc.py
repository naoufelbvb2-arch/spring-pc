"""Pure-tensor zero-graph-break functional Gauss-Seidel iPC & Phase B graphs for torch.compile.

Strictly zero-autograd. Every loop over ``n_blocks``, ``T_relax``, and parameter tensors has
static Python trip counts so ``torch.compile(mode="reduce-overhead", fullgraph=True)`` captures
the entire ``T = 2`` Transformer relaxation + analytical force extraction in a single CUDA Graph
with zero graph breaks and zero GPU->CPU synchronizations.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from spring_pc.backends.fast_eager import (
    compute_zscore_delta_lambda_nosync,
    log_dequantize_lambda_nosync,
    log_quantize_lambda_monotonic_sr_nosync,
    stochastic_round_fp16_nosync,
)
from spring_pc.backends.triton_kernels import triton_rms_spring_step_op


def _rmsnorm_fwd(x: Tensor, gain: Tensor, eps: float) -> tuple[Tensor, Tensor, Tensor]:
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    x_hat = x * inv_rms
    return x_hat * gain, x_hat, inv_rms


def _rmsnorm_pb(
    dy: Tensor, x_hat: Tensor, inv_rms: Tensor, gain: Tensor, *, compute_g: bool
) -> tuple[Tensor, Tensor | None]:
    dy_g = dy * gain
    dot_mean = (dy_g * x_hat).mean(dim=-1, keepdim=True)
    dx = inv_rms * (dy_g - x_hat * dot_mean)
    if not compute_g:
        return dx, None
    count = float(max(1, dy.numel() // max(1, int(dy.shape[-1]))))
    g_gain = (dy * x_hat).sum(dim=(0, 1)) / count
    return dx, g_gain


def _attn_fwd(
    x: Tensor,
    g_norm: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    causal_mask: Tensor,
    *,
    n_heads: int,
    head_dim: int,
    d_model: int,
    scale: float,
    eps: float,
    use_qk_norm: bool,
    use_fused_qkv: bool,
) -> tuple[Tensor, tuple[Any, ...]]:
    bsz, seq_len, _ = x.shape
    u, x_hat, inv_rms = _rmsnorm_fwd(x, g_norm, eps)
    if use_fused_qkv:
        w_qkv = torch.cat((w_q, w_k, w_v), dim=0)
        qf, kf, vf = (u @ w_qkv.T).chunk(3, dim=-1)
    else:
        qf = u @ w_q.T
        kf = u @ w_k.T
        vf = u @ w_v.T

    q = qf.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    k = kf.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    v = vf.view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)

    q_inv: Tensor | None = None
    k_inv: Tensor | None = None
    if use_qk_norm:
        q_inv = torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + eps)
        q = q * q_inv
        k_inv = torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + eps)
        k = k * k_inv

    scores = (q @ k.transpose(-2, -1)) * scale
    m = causal_mask[:seq_len, :seq_len].unsqueeze(0).unsqueeze(0)
    scores = scores.masked_fill(m, float("-inf"))
    attn = torch.softmax(scores, dim=-1).masked_fill(m, 0.0)
    o_flat = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
    mu = x + (o_flat @ w_o.T)
    return mu, (u, x_hat, inv_rms, q, k, v, attn, o_flat, q_inv, k_inv)


def _attn_pb(
    d_mu: Tensor,
    cache: tuple[Any, ...],
    g_norm: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    *,
    n_heads: int,
    head_dim: int,
    d_model: int,
    scale: float,
    use_qk_norm: bool,
    use_fused_qkv: bool,
    compute_forces: bool,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    u, x_hat, inv_rms, q, k, v, attn, o_flat, q_inv, k_inv = cache
    bsz, seq_len, _ = d_mu.shape
    inv_bs = 1.0 / float(max(1, bsz * seq_len))

    d_o = (d_mu @ w_o).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    d_a = d_o @ v.transpose(-2, -1)
    d_v = attn.transpose(-2, -1) @ d_o
    d_z = attn * (d_a - (attn * d_a).sum(dim=-1, keepdim=True))
    d_q = (d_z @ k) * scale
    d_k = (d_z.transpose(-2, -1) @ q) * scale
    if use_qk_norm:
        d_q = q_inv * (d_q - q * (d_q * q).mean(dim=-1, keepdim=True))
        d_k = k_inv * (d_k - k * (d_k * k).mean(dim=-1, keepdim=True))

    d_qf = d_q.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
    d_kf = d_k.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
    d_vf = d_v.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)

    if use_fused_qkv:
        w_qkv = torch.cat((w_q, w_k, w_v), dim=0)
        d_qkv = torch.cat((d_qf, d_kf, d_vf), dim=-1)
        d_u = d_qkv @ w_qkv
        if compute_forces:
            u_2d = u.reshape(-1, d_model)
            f_qkv = (d_qkv.reshape(-1, 3 * d_model).T @ u_2d) * inv_bs
            f_q, f_k, f_v = f_qkv.chunk(3, dim=0)
            f_o = (d_mu.reshape(-1, d_model).T @ o_flat.reshape(-1, d_model)) * inv_bs
    else:
        d_u = (d_qf @ w_q) + (d_kf @ w_k) + (d_vf @ w_v)
        if compute_forces:
            u_2d = u.reshape(-1, d_model)
            f_q = (d_qf.reshape(-1, d_model).T @ u_2d) * inv_bs
            f_k = (d_kf.reshape(-1, d_model).T @ u_2d) * inv_bs
            f_v = (d_vf.reshape(-1, d_model).T @ u_2d) * inv_bs
            f_o = (d_mu.reshape(-1, d_model).T @ o_flat.reshape(-1, d_model)) * inv_bs

    d_x_norm, f_g = _rmsnorm_pb(d_u, x_hat, inv_rms, g_norm, compute_g=compute_forces)
    if compute_forces:
        assert f_g is not None
        return d_mu + d_x_norm, (f_g, f_q, f_k, f_v, f_o)
    return d_mu + d_x_norm, ()


def _ffn_fwd(
    x: Tensor,
    g_norm: Tensor,
    w_up: Tensor,
    b_up: Tensor,
    w_down: Tensor,
    b_down: Tensor,
    gate: Tensor | None,
    *,
    eps: float,
) -> tuple[Tensor, tuple[Any, ...]]:
    u, x_hat, inv_rms = _rmsnorm_fwd(x, g_norm, eps)
    z = u @ w_up.T + b_up
    h = z * torch.sigmoid(z)
    if gate is not None:
        h = h * gate
    mu = x + (h @ w_down.T + b_down)
    return mu, (u, x_hat, inv_rms, z, h, gate)


def _ffn_pb(
    d_mu: Tensor,
    cache: tuple[Any, ...],
    g_norm: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    d_model: int,
    d_ffn: int,
    compute_forces: bool,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    u, x_hat, inv_rms, z, h, gate = cache
    bsz, seq_len, _ = d_mu.shape
    inv_bs = 1.0 / float(max(1, bsz * seq_len))

    d_h = d_mu @ w_down
    if gate is not None:
        d_h = d_h * gate
    sig = torch.sigmoid(z)
    silu_p = sig * (1.0 + z * (1.0 - sig))
    d_z = d_h * silu_p
    d_u = d_z @ w_up
    d_x_norm, f_g = _rmsnorm_pb(d_u, x_hat, inv_rms, g_norm, compute_g=compute_forces)

    if compute_forces:
        assert f_g is not None
        d_mu_2d = d_mu.reshape(-1, d_model)
        d_z_2d = d_z.reshape(-1, d_ffn)
        f_down = (d_mu_2d.T @ h.reshape(-1, d_ffn)) * inv_bs
        f_bdown = d_mu_2d.sum(dim=0) * inv_bs
        f_up = (d_z_2d.T @ u.reshape(-1, d_model)) * inv_bs
        f_bup = d_z_2d.sum(dim=0) * inv_bs
        return d_mu + d_x_norm, (f_g, f_up, f_bup, f_down, f_bdown)
    return d_mu + d_x_norm, ()


def _head_fwd(
    x: Tensor,
    g_norm: Tensor,
    w_lm: Tensor,
    b_lm: Tensor,
    readout_gate: Tensor | None,
    b_read: Tensor | None,
    *,
    eps: float,
) -> tuple[Tensor, tuple[Any, ...]]:
    u, x_hat, inv_rms = _rmsnorm_fwd(x, g_norm, eps)
    logits = u @ w_lm.T + b_lm
    if readout_gate is not None and b_read is not None:
        logits = logits + (readout_gate @ b_read)
    return logits, (u, x_hat, inv_rms, readout_gate)


def _output_err_and_ce(logits: Tensor, targets: Tensor, beta_ce: float) -> tuple[Tensor, Tensor]:
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    y_idx = targets.unsqueeze(-1)
    ce_t = -log_probs.gather(-1, y_idx).mean()
    eps_out = -probs
    eps_out.scatter_(-1, y_idx, 1.0 - probs.gather(-1, y_idx))
    if beta_ce != 1.0:
        eps_out = eps_out * beta_ce
    return eps_out, ce_t


def _head_pb(
    eps_out: Tensor,
    cache: tuple[Any, ...],
    g_norm: Tensor,
    w_lm: Tensor,
    *,
    d_model: int,
    vocab_size: int,
    has_readout: bool,
    compute_forces: bool,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    u, x_hat, inv_rms, readout_gate = cache
    bsz, seq_len, _ = eps_out.shape
    inv_bs = 1.0 / float(max(1, bsz * seq_len))
    d_x, f_g = _rmsnorm_pb(eps_out @ w_lm, x_hat, inv_rms, g_norm, compute_g=compute_forces)
    if not compute_forces:
        return d_x, ()
    assert f_g is not None
    eps_2d = eps_out.reshape(-1, vocab_size)
    f_wlm = (eps_2d.T @ u.reshape(-1, d_model)) * inv_bs
    f_blm = eps_2d.sum(dim=0) * inv_bs
    if has_readout and readout_gate is not None:
        g_2d = readout_gate.reshape(-1, readout_gate.shape[-1])
        f_bread = (g_2d.T @ eps_2d) * inv_bs
        return d_x, (f_g, f_wlm, f_blm, f_bread)
    return d_x, (f_g, f_wlm, f_blm)


def make_pure_ipc_forces_fn(
    *,
    n_blocks: int,
    d_model: int,
    n_heads: int,
    d_ffn: int,
    vocab_size: int,
    rms_norm_eps: float,
    use_qk_norm: bool,
    use_fused_qkv: bool,
    T_relax: int,
    eta_x: float,
    beta_ce: float,
    node_step_damping: bool,
    has_ffn_gates: bool,
    has_readout: bool,
) -> Any:
    """Create a pure-tensor zero-graph-break iPC relaxation + local force extractor."""
    head_dim = d_model // n_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    num_sub = 2 * n_blocks

    @torch.no_grad()
    def _pure_ipc_step(
        token_ids: Tensor,
        targets: Tensor,
        e_tok: Tensor,
        e_pos: Tensor,
        causal_mask: Tensor,
        raw_weights: tuple[Tensor, ...],
        ffn_gates: tuple[Tensor, ...],
        readout_gate: Tensor | None,
    ) -> tuple[
        tuple[Tensor, ...],
        Tensor,
        Tensor,
        Tensor,
        tuple[Tensor, ...],
        tuple[Tensor, ...],
        tuple[Tensor, ...],
    ]:
        # Cast resident fp16/fp32 buffers inside the fused graph (zero extra HBM round-trips!)
        ws = [w.to(dtype=torch.float32) for w in raw_weights]
        # Layout matches SpringPCSeqLM._params order:
        # per block b: [attn.g, W_Q, W_K, W_V, W_O, ffn.g, W_up, b_up, W_down, b_down] (10 tensors)
        # head: [head.g, W_lm, b_lm] (+ [B_read] if has_readout)
        head_off = 10 * n_blocks
        g_head, w_lm, b_lm = ws[head_off], ws[head_off + 1], ws[head_off + 2]
        b_read: Tensor | None = ws[head_off + 3] if has_readout else None

        seq_len = int(token_ids.shape[1])
        x0 = e_tok[token_ids] + e_pos[:seq_len].unsqueeze(0)

        xs: list[Tensor] = [x0]
        mus: list[Tensor] = []
        caches: list[tuple[Any, ...]] = []

        for b in range(n_blocks):
            o = 10 * b
            mu_a, c_a = _attn_fwd(
                xs[-1],
                ws[o],
                ws[o + 1],
                ws[o + 2],
                ws[o + 3],
                ws[o + 4],
                causal_mask,
                n_heads=n_heads,
                head_dim=head_dim,
                d_model=d_model,
                scale=scale,
                eps=rms_norm_eps,
                use_qk_norm=use_qk_norm,
                use_fused_qkv=use_fused_qkv,
            )
            mus.append(mu_a)
            caches.append(c_a)
            xs.append(mu_a.clone())

            fg: Tensor | None = ffn_gates[b] if has_ffn_gates else None
            mu_f, c_f = _ffn_fwd(
                xs[-1],
                ws[o + 5],
                ws[o + 6],
                ws[o + 7],
                ws[o + 8],
                ws[o + 9],
                fg,
                eps=rms_norm_eps,
            )
            mus.append(mu_f)
            caches.append(c_f)
            xs.append(mu_f.clone())

        logits, head_cache = _head_fwd(
            xs[-1], g_head, w_lm, b_lm, readout_gate, b_read, eps=rms_norm_eps
        )
        eps_out, init_ce_t = _output_err_and_ce(logits, targets, beta_ce)
        ce_t = init_ce_t
        epsilons: list[Tensor] = [torch.zeros_like(m) for m in mus]

        for _ in range(T_relax):
            for k in range(num_sub, 0, -1):
                if k == num_sub:
                    delta_x, _ = _head_pb(
                        eps_out,
                        head_cache,
                        g_head,
                        w_lm,
                        d_model=d_model,
                        vocab_size=vocab_size,
                        has_readout=has_readout,
                        compute_forces=False,
                    )
                else:
                    b_i = k // 2
                    o = 10 * b_i
                    if k % 2 == 0:
                        delta_x, _ = _attn_pb(
                            epsilons[k],
                            caches[k],
                            ws[o],
                            ws[o + 1],
                            ws[o + 2],
                            ws[o + 3],
                            ws[o + 4],
                            n_heads=n_heads,
                            head_dim=head_dim,
                            d_model=d_model,
                            scale=scale,
                            use_qk_norm=use_qk_norm,
                            use_fused_qkv=use_fused_qkv,
                            compute_forces=False,
                        )
                    else:
                        delta_x, _ = _ffn_pb(
                            epsilons[k],
                            caches[k],
                            ws[o + 5],
                            ws[o + 6],
                            ws[o + 8],
                            d_model=d_model,
                            d_ffn=d_ffn,
                            compute_forces=False,
                        )
                if node_step_damping:
                    dx_rms = torch.sqrt((delta_x * delta_x).mean())
                    step_k = (eta_x / (1.0 + dx_rms)) * (delta_x - epsilons[k - 1])
                else:
                    step_k = eta_x * (delta_x - epsilons[k - 1])
                xs[k] = xs[k] + step_k
                epsilons[k - 1] = epsilons[k - 1] + step_k

            for idx in range(1, num_sub):
                mu_old = mus[idx]
                b_i = idx // 2
                o = 10 * b_i
                if idx % 2 == 0:
                    mu_new, c_new = _attn_fwd(
                        xs[idx],
                        ws[o],
                        ws[o + 1],
                        ws[o + 2],
                        ws[o + 3],
                        ws[o + 4],
                        causal_mask,
                        n_heads=n_heads,
                        head_dim=head_dim,
                        d_model=d_model,
                        scale=scale,
                        eps=rms_norm_eps,
                        use_qk_norm=use_qk_norm,
                        use_fused_qkv=use_fused_qkv,
                    )
                else:
                    fg_i: Tensor | None = ffn_gates[b_i] if has_ffn_gates else None
                    mu_new, c_new = _ffn_fwd(
                        xs[idx],
                        ws[o + 5],
                        ws[o + 6],
                        ws[o + 7],
                        ws[o + 8],
                        ws[o + 9],
                        fg_i,
                        eps=rms_norm_eps,
                    )
                mus[idx] = mu_new
                caches[idx] = c_new
                epsilons[idx] = epsilons[idx] - (mu_new - mu_old)

            logits, head_cache = _head_fwd(
                xs[-1], g_head, w_lm, b_lm, readout_gate, b_read, eps=rms_norm_eps
            )
            eps_out, ce_t = _output_err_and_ce(logits, targets, beta_ce)

        # Final local parameter forces in exact SpringPCSeqLM._params order
        forces_out: list[Tensor] = []
        ffn_us: list[Tensor] = []
        ffn_hs: list[Tensor] = []
        ffn_eps: list[Tensor] = []
        for b in range(n_blocks):
            o = 10 * b
            _, fa = _attn_pb(
                epsilons[2 * b],
                caches[2 * b],
                ws[o],
                ws[o + 1],
                ws[o + 2],
                ws[o + 3],
                ws[o + 4],
                n_heads=n_heads,
                head_dim=head_dim,
                d_model=d_model,
                scale=scale,
                use_qk_norm=use_qk_norm,
                use_fused_qkv=use_fused_qkv,
                compute_forces=True,
            )
            forces_out.extend(fa)
            _, ff = _ffn_pb(
                epsilons[2 * b + 1],
                caches[2 * b + 1],
                ws[o + 5],
                ws[o + 6],
                ws[o + 8],
                d_model=d_model,
                d_ffn=d_ffn,
                compute_forces=True,
            )
            forces_out.extend(ff)
            ffn_us.append(caches[2 * b + 1][0])
            ffn_hs.append(caches[2 * b + 1][4])
            ffn_eps.append(epsilons[2 * b + 1])

        _, fh = _head_pb(
            eps_out,
            head_cache,
            g_head,
            w_lm,
            d_model=d_model,
            vocab_size=vocab_size,
            has_readout=has_readout,
            compute_forces=True,
        )
        forces_out.extend(fh)

        return (
            tuple(forces_out),
            init_ce_t,
            ce_t,
            eps_out,
            tuple(ffn_us),
            tuple(ffn_hs),
            tuple(ffn_eps),
        )

    return _pure_ipc_step


def make_whole_model_phase_b_fns(
    *,
    n_params: int,
    is_2d_flags: tuple[bool, ...],
    eta_w: float,
    rho_v: float,
    eps_v: float,
    eta_min: float,
    eta_max: float,
    weight_decay: float,
    spring_eta_mult: float,
    lambda_max: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
) -> tuple[Any, Any]:
    """Build static whole-model compiled Phase B graphs (plastic-only vs. with-consolidation).

    Having two distinct compiled graphs guarantees ZERO Dynamo recompilations across
    ``G_mat == 0`` and ``G_mat > 0`` regimes while fusing all ``n_params`` updates!
    """
    spring_eta = spring_eta_mult * eta_w

    def _rms_eta(
        v_t: Tensor,
        step_t: Tensor,
        g_f32: Tensor,
        mask: Tensor | None,
        act_denom: Tensor | None,
        skip_t: Tensor | None,
    ) -> Tensor:
        g_sq = g_f32 * g_f32
        if act_denom is not None:
            g_sum = (g_sq * mask).sum() if mask is not None else g_sq.sum()
            mean_sq = torch.where(
                act_denom > 0.0, g_sum / act_denom.clamp(min=1.0e-12), torch.zeros_like(g_sum)
            )
        elif mask is not None:
            cnt = mask.sum()
            mean_sq = torch.where(
                cnt > 0.0, (g_sq * mask).sum() / cnt.clamp(min=1.0), torch.zeros_like(cnt)
            )
        else:
            mean_sq = g_sq.mean()

        if skip_t is not None:
            new_step = torch.where(skip_t, step_t, step_t + 1.0)
            new_v = torch.where(skip_t, v_t, rho_v * v_t + (1.0 - rho_v) * mean_sq)
        else:
            new_step = step_t + 1.0
            new_v = rho_v * v_t + (1.0 - rho_v) * mean_sq
        step_t.copy_(new_step)
        v_t.copy_(new_v)

        bias_corr = (1.0 - torch.pow(rho_v, new_step.clamp(min=1.0))).clamp(min=1.0e-12)
        v_hat = (new_v / bias_corr).clamp(min=0.0)
        raw_eta = eta_w / (torch.sqrt(v_hat) + eps_v)
        eta_t = torch.where(new_step > 0.5, raw_eta, torch.full_like(raw_eta, eta_w))
        return eta_t.clamp(min=eta_min, max=eta_max)

    @torch.no_grad()
    def step_plastic_only(
        w_list: tuple[Tensor, ...],
        w0_list: tuple[Tensor, ...],
        q_list: tuple[Tensor, ...],
        v_list: tuple[Tensor, ...],
        step_list: tuple[Tensor, ...],
        forces: tuple[Tensor, ...],
        masks: tuple[Tensor | None, ...],
        act_denoms: tuple[Tensor | None, ...],
        skips: tuple[Tensor | None, ...],
    ) -> None:
        for i in range(n_params):
            w_fp16 = w_list[i]
            w0_fp16 = w0_list[i]
            q_u8 = q_list[i]
            g_f32 = forces[i].to(dtype=torch.float32)
            mask = masks[i]
            eta_t = _rms_eta(v_list[i], step_list[i], g_f32, mask, act_denoms[i], skips[i])

            w_old = w_fp16.to(dtype=torch.float32)
            w0_old = w0_fp16.to(dtype=torch.float32)
            lam_old = log_dequantize_lambda_nosync(q_u8, lambda_max=lambda_max)
            decay = eta_w * weight_decay if (weight_decay > 0.0 and is_2d_flags[i]) else 0.0
            w_base = w_old * (1.0 - decay) if decay > 0.0 else w_old
            w_cand = (w_base + eta_t * g_f32 + spring_eta * lam_old * w0_old) / (
                1.0 + spring_eta * lam_old
            )
            w_cand_fp16 = stochastic_round_fp16_nosync(w_cand)
            frozen = q_u8 == 255
            if mask is not None:
                frozen = frozen | (mask <= 0.5)
            w_fp16.copy_(torch.where(frozen, w_fp16, w_cand_fp16))

    @torch.no_grad()
    def step_with_consolidation(
        w_list: tuple[Tensor, ...],
        w0_list: tuple[Tensor, ...],
        q_list: tuple[Tensor, ...],
        v_list: tuple[Tensor, ...],
        step_list: tuple[Tensor, ...],
        forces: tuple[Tensor, ...],
        masks: tuple[Tensor | None, ...],
        act_denoms: tuple[Tensor | None, ...],
        skips: tuple[Tensor | None, ...],
        g_scales_t: Tensor,
    ) -> None:
        for i in range(n_params):
            w_fp16 = w_list[i]
            w0_fp16 = w0_list[i]
            q_u8 = q_list[i]
            g_f32 = forces[i].to(dtype=torch.float32)
            mask = masks[i]
            eta_t = _rms_eta(v_list[i], step_list[i], g_f32, mask, act_denoms[i], skips[i])

            w_old = w_fp16.to(dtype=torch.float32)
            w0_old = w0_fp16.to(dtype=torch.float32)
            lam_old = log_dequantize_lambda_nosync(q_u8, lambda_max=lambda_max)
            decay = eta_w * weight_decay if (weight_decay > 0.0 and is_2d_flags[i]) else 0.0
            w_base = w_old * (1.0 - decay) if decay > 0.0 else w_old
            w_cand = (w_base + eta_t * g_f32 + spring_eta * lam_old * w0_old) / (
                1.0 + spring_eta * lam_old
            )
            w_cand_fp16 = stochastic_round_fp16_nosync(w_cand)
            frozen = q_u8 == 255
            if mask is not None:
                frozen = frozen | (mask <= 0.5)
            w_fp16.copy_(torch.where(frozen, w_fp16, w_cand_fp16))

            gs = g_scales_t[i]
            dl = compute_zscore_delta_lambda_nosync(
                g_f32.abs(),
                lam_old,
                g_mat_scale=gs,
                lambda_max=lambda_max,
                tau_z0=tau_z0,
                c_tau=c_tau,
                z_eps=z_eps,
                mask=mask,
            )
            active = (q_u8 < 255) & (dl > 0.0)
            if mask is not None:
                active = active & (mask > 0.5)
            lam_new = (lam_old + torch.where(active, dl, torch.zeros_like(dl))).clamp(
                max=lambda_max
            )
            eff_dl = lam_new - lam_old
            k_denom = torch.where(lam_new > 0.0, lam_new, torch.ones_like(lam_new))
            alpha = torch.where(
                active & (lam_new > 0.0), eff_dl / k_denom, torch.zeros_like(lam_new)
            )
            w_new_f32 = w_fp16.to(dtype=torch.float32)
            w0_cand_fp16 = stochastic_round_fp16_nosync(
                (1.0 - alpha) * w0_old + alpha * w_new_f32
            )
            w0_fp16.copy_(torch.where(active, w0_cand_fp16, w0_fp16))
            q_next = log_quantize_lambda_monotonic_sr_nosync(
                lam_new, q_u8, lambda_max=lambda_max
            )
            q_u8.copy_(torch.where(active, q_next, q_u8))

    return step_plastic_only, step_with_consolidation


def make_whole_model_triton_phase_b_fns(
    *,
    n_params: int,
    is_2d_flags: tuple[bool, ...],
    eta_w: float,
    rho_v: float,
    eps_v: float,
    eta_min: float,
    eta_max: float,
    weight_decay: float,
    spring_eta_mult: float,
    lambda_max: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
) -> tuple[Any, Any]:
    """Build zero-graph-break whole-model compiled Triton Phase B graphs (plastic & consolidate).

    Calls the registered ``spring_pc::triton_rms_spring_step`` custom_op inside a static Python
    loop over all ``n_params`` tensors and increments a static GPU ``seed_counter_t`` in-place,
    enabling single CUDA Graph replay of all fused RMS + 5.0 B/p Triton kernels with 0 graph
    breaks and minimal Peak VRAM.
    """
    spring_eta = spring_eta_mult * eta_w
    decays = tuple(
        eta_w * weight_decay if (weight_decay > 0.0 and is_2d_flags[i]) else 0.0
        for i in range(n_params)
    )
    salts = tuple(((i + 1) * 2654435761) & 0x7FFFFFFF for i in range(n_params))

    @torch.no_grad()
    def triton_step_plastic_only(
        w_list: tuple[Tensor, ...],
        w0_list: tuple[Tensor, ...],
        q_list: tuple[Tensor, ...],
        v_list: tuple[Tensor, ...],
        step_list: tuple[Tensor, ...],
        forces: tuple[Tensor, ...],
        masks: tuple[Tensor | None, ...],
        act_denoms: tuple[Tensor | None, ...],
        skips_f32: tuple[Tensor | None, ...],
        seed_counter_t: Tensor,
    ) -> None:
        seed_counter_t.add_(1)
        for i in range(n_params):
            triton_rms_spring_step_op(
                w_list[i],
                w0_list[i],
                q_list[i],
                forces[i],
                v_list[i],
                step_list[i],
                seed_counter_t,
                masks[i],
                act_denoms[i],
                skips_f32[i],
                None,
                eta_w,
                rho_v,
                eps_v,
                eta_min,
                eta_max,
                spring_eta,
                lambda_max,
                decays[i],
                tau_z0,
                c_tau,
                z_eps,
                salts[i],
                True,
                False,
            )

    @torch.no_grad()
    def triton_step_with_consolidation(
        w_list: tuple[Tensor, ...],
        w0_list: tuple[Tensor, ...],
        q_list: tuple[Tensor, ...],
        v_list: tuple[Tensor, ...],
        step_list: tuple[Tensor, ...],
        forces: tuple[Tensor, ...],
        masks: tuple[Tensor | None, ...],
        act_denoms: tuple[Tensor | None, ...],
        skips_f32: tuple[Tensor | None, ...],
        g_scales_t: Tensor,
        seed_counter_t: Tensor,
    ) -> None:
        seed_counter_t.add_(1)
        for i in range(n_params):
            triton_rms_spring_step_op(
                w_list[i],
                w0_list[i],
                q_list[i],
                forces[i],
                v_list[i],
                step_list[i],
                seed_counter_t,
                masks[i],
                act_denoms[i],
                skips_f32[i],
                g_scales_t[i],
                eta_w,
                rho_v,
                eps_v,
                eta_min,
                eta_max,
                spring_eta,
                lambda_max,
                decays[i],
                tau_z0,
                c_tau,
                z_eps,
                salts[i],
                True,
                True,
            )

    return triton_step_plastic_only, triton_step_with_consolidation
