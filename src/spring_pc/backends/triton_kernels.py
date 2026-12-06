"""Optional fused Triton 5.0 B/param Tri-State Spring kernels (Stage 2.1: zero-spill + 1KB LUT).

Key Stage 2.1 GPU systems optimizations:
1. ``BLOCK_SIZE = 256, num_warps = 4`` (2 elements/thread -> eliminates local-memory register
   spilling on Turing/Ada GPUs).
2. Precomputed ``256``-entry ``float32`` Log-uint8 lookup table (exact ``1 KB`` L1-resident LUT),
   replacing per-element ``tl.exp`` + branch decoding with a single L1 load.
3. Persistent 64-CTA 2-stage reduction with ZERO global atomics and ZERO ``fp32`` Lambda HBM
   materialization, optionally fusing ``LayerwiseRMS`` directly in registers.
4. Odd-sanitized runtime seeds / GPU ``seed_counter_t`` tensor -> guarantees ZERO spurious
   Triton ``% 16`` / ``== 1`` JIT recompilations inside hot loops or CUDA Graphs.
5. ``torch.library.custom_op("spring_pc::triton_rms_spring_step")`` registration so
   ``torch.compile(mode="reduce-overhead", fullgraph=True)`` captures the entire whole-model
   ``triton_compiled`` Phase B loop with 0 graph breaks!
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

TRITON_AVAILABLE: bool = False
triton: Any = None
tl: Any = None

try:
    import triton as _triton  # type: ignore[import-not-found]
    import triton.language as _tl  # type: ignore[import-not-found]

    triton = _triton
    tl = _tl
    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


_LOG_LUT_CACHE: dict[tuple[int, float], Tensor] = {}
_TRITON_SCRATCH: dict[int, tuple[Tensor, Tensor]] = {}
_MAX_REDUCE_TILES: int = 64


def _safe_seed_int(seed: int) -> int:
    """Force seed to be odd and >= 3 so Triton NEVER specializes on ``== 1`` or ``% 16 == 0``."""
    return (int(seed) & 0x7FFFFFFC) | 3


def _get_log_lut(lambda_max: float, dev: torch.device) -> Tensor:
    """Return L1-resident 1 KB ``float32[256]`` exact Log-uint8 decode LUT on ``dev``."""
    dev_idx = dev.index if dev.index is not None else 0
    key = (dev_idx, float(lambda_max))
    lut = _LOG_LUT_CACHE.get(key)
    if lut is None:
        q = torch.arange(256, dtype=torch.float64)
        vals = torch.expm1((q / 255.0) * math.log1p(float(lambda_max)))
        vals[0] = 0.0
        vals[255] = float(lambda_max)
        lut = vals.to(device=dev, dtype=torch.float32).contiguous()
        _LOG_LUT_CACHE[key] = lut
    return lut


def _get_triton_scratch(dev: torch.device) -> tuple[Tensor, Tensor]:
    """Return static-address zero-allocation GPU scratch ``(partials[64, 6], stats[5])``."""
    dev_idx = dev.index if dev.index is not None else 0
    bufs = _TRITON_SCRATCH.get(dev_idx)
    if bufs is None:
        bufs = (
            torch.empty((_MAX_REDUCE_TILES, 6), dtype=torch.float32, device=dev),
            torch.empty((5,), dtype=torch.float32, device=dev),
        )
        _TRITON_SCRATCH[dev_idx] = bufs
    return bufs


if TRITON_AVAILABLE:

    @triton.jit
    def _sr_fp16_reg(x32, seed, offsets):  # type: ignore[no-untyped-def]
        """Exact unbiased IEEE-754 ``float32 -> float16`` stochastic rounding in SRAM registers."""
        x = tl.minimum(tl.maximum(x32, -65504.0), 65504.0)
        y16 = x.to(tl.float16)
        y32 = y16.to(tl.float32)

        # Unsigned 16-bit IEEE-754 bit pattern via signed int16 bitcast (universal Triton 2.x/3.x)
        b = y16.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        up_b = tl.where(
            y32 == 0.0,
            1,
            tl.where(y32 > 0.0, tl.minimum(b + 1, 0x7BFF), b - 1),
        )
        dn_b = tl.where(
            y32 == 0.0,
            0x8001,
            tl.where(y32 > 0.0, b - 1, tl.minimum(b + 1, 0xFBFF)),
        )
        lo_b = tl.where(x < y32, dn_b, b)
        hi_b = tl.where(x > y32, up_b, b)

        lo16 = lo_b.to(tl.int16).to(tl.float16, bitcast=True)
        hi16 = hi_b.to(tl.int16).to(tl.float16, bitcast=True)
        lo32 = lo16.to(tl.float32)
        hi32 = hi16.to(tl.float32)
        span = hi32 - lo32
        p_hi = tl.where(span > 0.0, (x - lo32) / tl.maximum(span, 1.0e-30), 0.0)
        u = tl.rand(seed, offsets)
        return tl.where(u < p_hi, hi16, lo16)

    @triton.jit  # type: ignore[untyped-decorator]
    def _triton_reduce_partials_kernel(  # type: ignore[no-untyped-def]
        g_ptr,
        lam_q_ptr,
        lut_ptr,
        mask_ptr,
        partials_ptr,
        n_elements,
        n_tiles,
        DO_CONSOLIDATE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Persistent zero-atomic grid-stride reduction for RMS + Z-score + Lambda mean.

        Writes 6 scalars per CTA to ``partials[pid, 0..5] =
        [sum_g2, sum_lam, sum_mask, sum_abs, sum_pos, max_abs]`` with ZERO global atomics.
        """
        pid = tl.program_id(0)
        acc_g2 = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc_lam = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc_mask = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc_abs = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc_pos = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        acc_max = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        step = n_tiles * BLOCK_SIZE
        for start in range(pid * BLOCK_SIZE, n_elements, step):
            offsets = start + tl.arange(0, BLOCK_SIZE)
            in_bounds = offsets < n_elements
            g_val = tl.load(g_ptr + offsets, mask=in_bounds, other=0.0).to(tl.float32)
            if HAS_MASK:
                m_val = tl.load(mask_ptr + offsets, mask=in_bounds, other=0.0)
                valid = in_bounds & (m_val > 0.5)
                acc_mask += valid.to(tl.float32)
            else:
                valid = in_bounds

            g_v = tl.where(valid, g_val, 0.0)
            acc_g2 += g_v * g_v

            if DO_CONSOLIDATE:
                q_i32 = tl.load(lam_q_ptr + offsets, mask=in_bounds, other=0).to(tl.int32)
                lam = tl.load(lut_ptr + q_i32)
                abs_g = tl.abs(g_v)
                acc_lam += tl.where(valid, lam, 0.0)
                acc_abs += abs_g
                acc_pos += (abs_g > 0.0).to(tl.float32)
                acc_max = tl.maximum(acc_max, abs_g)

        row = pid * 6
        tl.store(partials_ptr + row + 0, tl.sum(acc_g2, axis=0))
        if HAS_MASK:
            tl.store(partials_ptr + row + 2, tl.sum(acc_mask, axis=0))
        if DO_CONSOLIDATE:
            tl.store(partials_ptr + row + 1, tl.sum(acc_lam, axis=0))
            tl.store(partials_ptr + row + 3, tl.sum(acc_abs, axis=0))
            tl.store(partials_ptr + row + 4, tl.sum(acc_pos, axis=0))
            tl.store(partials_ptr + row + 5, tl.max(acc_max, axis=0))

    @triton.jit  # type: ignore[untyped-decorator]
    def _triton_finalize_rms_and_stats_kernel(  # type: ignore[no-untyped-def]
        partials_ptr,
        stats_ptr,
        rms_v_ptr,
        rms_step_ptr,
        act_denom_ptr,
        skip_rms_ptr,
        n_tiles,
        n_elements_f32,
        eta_w,
        rho_v,
        log_rho_v,
        eps_v,
        eta_min,
        eta_max,
        lambda_max,
        tau_z0,
        c_tau,
        z_eps,
        COMPUTE_RMS: tl.constexpr,
        DO_CONSOLIDATE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_ACT_DENOM: tl.constexpr,
        HAS_SKIP_RMS: tl.constexpr,
        N_TILES_PAD: tl.constexpr,
    ):
        """Single-block (< 3 us) final reduction writing ``stats[0..4]`` & updating RMS in-place."""
        t_idx = tl.arange(0, N_TILES_PAD)
        t_valid = t_idx < n_tiles

        tot_g2 = tl.sum(tl.load(partials_ptr + t_idx * 6 + 0, mask=t_valid, other=0.0), axis=0)
        if HAS_MASK:  # noqa: SIM108
            tot_mask = tl.sum(
                tl.load(partials_ptr + t_idx * 6 + 2, mask=t_valid, other=0.0), axis=0
            )
        else:
            tot_mask = n_elements_f32

        if COMPUTE_RMS:
            if HAS_ACT_DENOM:
                act_d = tl.load(act_denom_ptr)
                mean_sq = tl.where(act_d > 0.0, tot_g2 / tl.maximum(act_d, 1.0e-12), 0.0)
            elif HAS_MASK:
                mean_sq = tl.where(tot_mask > 0.0, tot_g2 / tl.maximum(tot_mask, 1.0), 0.0)
            else:
                mean_sq = tot_g2 / n_elements_f32

            v_old = tl.load(rms_v_ptr)
            st_old = tl.load(rms_step_ptr)
            if HAS_SKIP_RMS:
                skip = tl.load(skip_rms_ptr) > 0.5
                new_step = tl.where(skip, st_old, st_old + 1.0)
                new_v = tl.where(skip, v_old, rho_v * v_old + (1.0 - rho_v) * mean_sq)
            else:
                new_step = st_old + 1.0
                new_v = rho_v * v_old + (1.0 - rho_v) * mean_sq

            tl.store(rms_step_ptr, new_step)
            tl.store(rms_v_ptr, new_v)

            bias_corr = tl.maximum(1.0 - tl.exp(log_rho_v * tl.maximum(new_step, 1.0)), 1.0e-12)
            v_hat = tl.maximum(new_v / bias_corr, 0.0)
            raw_eta = eta_w / (tl.sqrt(v_hat) + eps_v)
            eta_sel = tl.where(new_step > 0.5, raw_eta, eta_w)
            eta_eff = tl.minimum(tl.maximum(eta_sel, eta_min), eta_max)
            tl.store(stats_ptr + 0, eta_eff)

        if DO_CONSOLIDATE:
            tot_lam = tl.sum(tl.load(partials_ptr + t_idx * 6 + 1, mask=t_valid, other=0.0), axis=0)
            tot_abs = tl.sum(tl.load(partials_ptr + t_idx * 6 + 3, mask=t_valid, other=0.0), axis=0)
            tot_pos = tl.maximum(
                tl.sum(tl.load(partials_ptr + t_idx * 6 + 4, mask=t_valid, other=0.0), axis=0),
                1.0,
            )
            max_val = tl.max(tl.load(partials_ptr + t_idx * 6 + 5, mask=t_valid, other=0.0), axis=0)

            m_cnt = tl.maximum(tot_mask, 1.0)
            fill_ratio = tot_lam / (m_cnt * lambda_max)
            tau_eff = tau_z0 + c_tau * fill_ratio

            has_sig = (max_val > 1.0e-30).to(tl.float32)
            inv_max_g = has_sig / tl.maximum(max_val, 1.0e-30)
            mu_pos = (tot_abs * inv_max_g) / tot_pos
            e_x2 = (tot_g2 * inv_max_g * inv_max_g) / tot_pos
            var_pos = tl.maximum(e_x2 - mu_pos * mu_pos, 0.0)
            inv_sigma = has_sig / (tl.sqrt(var_pos + z_eps) + z_eps)

            tl.store(stats_ptr + 1, inv_max_g)
            tl.store(stats_ptr + 2, mu_pos)
            tl.store(stats_ptr + 3, inv_sigma)
            tl.store(stats_ptr + 4, tau_eff)

    @triton.jit  # type: ignore[untyped-decorator]
    def _triton_tri_state_spring_step_kernel(  # type: ignore[no-untyped-def]
        w_ptr,
        w0_ptr,
        lam_q_ptr,
        g_ptr,
        lut_ptr,
        mask_ptr,
        eta_eff_ptr,
        stats_ptr,
        g_mat_scale_ptr,
        seed_ptr,
        n_elements,
        eta_eff_scalar,
        spring_eta,
        lambda_max,
        inv_log1p_255,
        decoupled_decay,
        g_mat_scale_scalar,
        seed_w,
        seed_w0,
        seed_lam,
        param_salt,
        IS_ETA_TENSOR: tl.constexpr,
        IS_GMAT_TENSOR: tl.constexpr,
        IS_SEED_TENSOR: tl.constexpr,
        FREEZE_AT_CEILING: tl.constexpr,
        DO_CONSOLIDATE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Zero-spill (BLOCK_SIZE=256, 2 elems/thread) 1 KB L1-LUT fused 5.0 B/p Spring kernel."""
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        in_bounds = offsets < n_elements

        # Single coalesced HBM read of 5.0 B/p state + fp32 local force
        w_fp16 = tl.load(w_ptr + offsets, mask=in_bounds, other=0.0)
        w0_fp16 = tl.load(w0_ptr + offsets, mask=in_bounds, other=0.0)
        q_u8 = tl.load(lam_q_ptr + offsets, mask=in_bounds, other=0)
        g = tl.load(g_ptr + offsets, mask=in_bounds, other=0.0).to(tl.float32)

        if IS_ETA_TENSOR:  # noqa: SIM108
            eta_eff = tl.load(eta_eff_ptr)
        else:
            eta_eff = eta_eff_scalar

        if IS_SEED_TENSOR:
            base_s = tl.load(seed_ptr).to(tl.int32)
            sw = ((base_s * 7919) ^ param_salt) & 0x7FFFFFFF
            sw0 = (sw ^ 0x517CC1B7) & 0x7FFFFFFF
            slam = (sw ^ 0x2F6E2B1) & 0x7FFFFFFF
        else:
            sw = seed_w
            sw0 = seed_w0
            slam = seed_lam

        w_old = w_fp16.to(tl.float32)
        w0_old = w0_fp16.to(tl.float32)
        q_i32 = q_u8.to(tl.int32)

        # 1. Exact Log-uint8 decode via 1 KB L1-cached LUT (zero tl.exp, zero branches!)
        lam_old = tl.load(lut_ptr + q_i32)

        # 2. Semi-implicit fast stretch + decoupled decay + unbiased IEEE-754 fp16 SR
        w_base = w_old * (1.0 - decoupled_decay)
        denom = 1.0 + spring_eta * lam_old
        w_cand_f32 = (w_base + eta_eff * g + spring_eta * lam_old * w0_old) / denom
        w_cand_fp16 = _sr_fp16_reg(w_cand_f32, sw, offsets)

        if FREEZE_AT_CEILING:  # noqa: SIM108
            frozen = q_i32 == 255
        else:
            frozen = offsets < 0  # all False

        if HAS_MASK:
            m_val = tl.load(mask_ptr + offsets, mask=in_bounds, other=0.0)
            frozen = frozen | (m_val <= 0.5)

        w_out_fp16 = tl.where(frozen, w_fp16, w_cand_fp16)
        tl.store(w_ptr + offsets, w_out_fp16, mask=in_bounds)

        # 3. Optional fused Z-score + Kalman W0 + Fix #23 Monotonic Log-uint8 SR
        if DO_CONSOLIDATE:
            if IS_GMAT_TENSOR:  # noqa: SIM108
                g_mat_val = tl.load(g_mat_scale_ptr)
            else:
                g_mat_val = g_mat_scale_scalar

            inv_max_g = tl.load(stats_ptr + 1)
            mu_pos = tl.load(stats_ptr + 2)
            inv_sigma = tl.load(stats_ptr + 3)
            tau_eff = tl.load(stats_ptr + 4)

            abs_g = tl.abs(g)
            if HAS_MASK:
                abs_g = tl.where(m_val > 0.5, abs_g, 0.0)

            z = (abs_g * inv_max_g - mu_pos) * inv_sigma
            dl = tl.maximum(z - tau_eff, 0.0) * g_mat_val
            active = (q_i32 < 255) & (dl > 0.0)
            if HAS_MASK:
                active = active & (m_val > 0.5)

            lam_new = tl.minimum(lam_old + tl.where(active, dl, 0.0), lambda_max)
            eff_dl = lam_new - lam_old
            alpha = tl.where(
                active & (lam_new > 0.0),
                eff_dl / tl.maximum(lam_new, 1.0e-30),
                0.0,
            )

            w_new_f32 = w_out_fp16.to(tl.float32)
            w0_cand_f32 = (1.0 - alpha) * w0_old + alpha * w_new_f32
            w0_cand_fp16 = _sr_fp16_reg(w0_cand_f32, sw0, offsets)
            w0_out_fp16 = tl.where(active, w0_cand_fp16, w0_fp16)

            q_cont = tl.minimum(
                tl.maximum(tl.log(1.0 + lam_new) * inv_log1p_255, 0.0),
                255.0,
            )
            q_low = tl.floor(q_cont)
            frac = tl.minimum(tl.maximum(q_cont - q_low, 0.0), 1.0)
            u_lam = tl.rand(slam, offsets)
            q_sr = tl.minimum(
                tl.maximum(q_low.to(tl.int32) + (u_lam < frac).to(tl.int32), 0),
                255,
            )
            q_sr = tl.where(lam_new <= 0.0, 0, tl.where(lam_new >= lambda_max, 255, q_sr))
            q_mono = tl.maximum(q_i32, q_sr)
            q_out_u8 = tl.where(active, q_mono, q_i32).to(tl.uint8)

            tl.store(w0_ptr + offsets, w0_out_fp16, mask=in_bounds)
            tl.store(lam_q_ptr + offsets, q_out_u8, mask=in_bounds)


@torch.no_grad()
def triton_tri_state_spring_step(
    W_fp16: Tensor,
    W0_fp16: Tensor,
    Lambda_q: Tensor,
    g_W: Tensor,
    *,
    eta_eff: float | Tensor,
    spring_eta: float,
    lambda_max: float = 100.0,
    decoupled_decay: float = 0.0,
    freeze_at_ceiling: bool = True,
    g_mat_scale: float = 0.0,
    tau_z0: float = 1.75,
    c_tau: float = 1.5,
    z_eps: float = 1.0e-12,
    mask: Tensor | None = None,
    seed_w: int = 0,
    seed_w0: int = 1,
    seed_lam: int = 2,
) -> None:
    """Launch the zero-spill 1 KB-LUT fused Triton ``5.0 B/param`` Tri-State Spring kernel."""
    if not TRITON_AVAILABLE or not W_fp16.is_cuda:
        raise RuntimeError("triton_tri_state_spring_step requires CUDA and Triton installed")

    n_elem = int(W_fp16.numel())
    if n_elem == 0:
        return

    dev = W_fp16.device
    w_flat = W_fp16.view(-1)
    w0_flat = W0_fp16.view(-1)
    q_flat = Lambda_q.view(-1)
    g_flat = g_W.to(device=dev, dtype=torch.float32).contiguous().view(-1)
    lut = _get_log_lut(lambda_max, dev)

    is_eta_tensor = isinstance(eta_eff, Tensor)
    if isinstance(eta_eff, Tensor):
        eta_t = eta_eff.to(device=dev, dtype=torch.float32).contiguous().view(-1)
        eta_scalar = 0.0
    else:
        eta_t = g_flat
        eta_scalar = float(eta_eff)

    has_mask = mask is not None
    m_flat = (
        mask.to(device=dev, dtype=torch.float32).contiguous().view(-1)
        if mask is not None
        else g_flat
    )

    log1p_lmax = math.log1p(lambda_max)
    inv_log1p_255 = 255.0 / log1p_lmax

    do_consolidate = g_mat_scale > 0.0
    partials, stats = _get_triton_scratch(dev)
    if do_consolidate:
        red_block = 256
        n_tiles = min(_MAX_REDUCE_TILES, max(1, (n_elem + red_block - 1) // red_block))
        _triton_reduce_partials_kernel[(n_tiles,)](
            g_flat,
            q_flat,
            lut,
            m_flat,
            partials,
            n_elem,
            n_tiles,
            DO_CONSOLIDATE=True,
            HAS_MASK=has_mask,
            BLOCK_SIZE=red_block,
            num_warps=4,
        )
        _triton_finalize_rms_and_stats_kernel[(1,)](
            partials,
            stats,
            g_flat,
            g_flat,
            g_flat,
            g_flat,
            n_tiles,
            float(max(1, n_elem)),
            0.0,
            0.99,
            math.log(0.99),
            1.0e-18,
            1.0e-4,
            1.0e12,
            float(lambda_max),
            float(tau_z0),
            float(c_tau),
            float(z_eps),
            COMPUTE_RMS=False,
            DO_CONSOLIDATE=True,
            HAS_MASK=has_mask,
            HAS_ACT_DENOM=False,
            HAS_SKIP_RMS=False,
            N_TILES_PAD=_MAX_REDUCE_TILES,
            num_warps=2,
        )

    block = 256
    grid = ((n_elem + block - 1) // block,)
    _triton_tri_state_spring_step_kernel[grid](
        w_flat,
        w0_flat,
        q_flat,
        g_flat,
        lut,
        m_flat,
        eta_t,
        stats,
        g_flat,
        g_flat,
        n_elem,
        float(eta_scalar),
        float(spring_eta),
        float(lambda_max),
        float(inv_log1p_255),
        float(decoupled_decay),
        float(g_mat_scale),
        _safe_seed_int(seed_w),
        _safe_seed_int(seed_w0),
        _safe_seed_int(seed_lam),
        3,
        IS_ETA_TENSOR=is_eta_tensor,
        IS_GMAT_TENSOR=False,
        IS_SEED_TENSOR=False,
        FREEZE_AT_CEILING=bool(freeze_at_ceiling),
        DO_CONSOLIDATE=bool(do_consolidate),
        HAS_MASK=has_mask,
        BLOCK_SIZE=block,
        num_warps=4,
    )


@torch.library.custom_op(
    "spring_pc::triton_rms_spring_step",
    mutates_args=("W_fp16", "W0_fp16", "Lambda_q", "rms_v", "rms_step"),
)
def triton_rms_spring_step_op(
    W_fp16: Tensor,
    W0_fp16: Tensor,
    Lambda_q: Tensor,
    g_W: Tensor,
    rms_v: Tensor,
    rms_step: Tensor,
    seed_t: Tensor,
    mask: Tensor | None,
    act_denom: Tensor | None,
    skip_rms: Tensor | None,
    g_mat_scale_t: Tensor | None,
    eta_w: float,
    rho_v: float,
    eps_v: float,
    eta_min: float,
    eta_max: float,
    spring_eta: float,
    lambda_max: float,
    decoupled_decay: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
    param_salt: int,
    freeze_at_ceiling: bool,
    do_consolidate: bool,
) -> None:
    """Fused LayerwiseRMS + 5.0 B/p Triton Spring custom_op (0 Dynamo graph breaks, CUDA Graph)."""
    if not TRITON_AVAILABLE or not W_fp16.is_cuda:
        raise RuntimeError("spring_pc::triton_rms_spring_step requires CUDA and Triton installed")

    n_elem = int(W_fp16.numel())
    if n_elem == 0:
        return

    dev = W_fp16.device
    w_flat = W_fp16.view(-1)
    w0_flat = W0_fp16.view(-1)
    q_flat = Lambda_q.view(-1)
    g_flat = g_W.to(device=dev, dtype=torch.float32).contiguous().view(-1)
    lut = _get_log_lut(lambda_max, dev)

    has_mask = mask is not None
    m_flat = (
        mask.to(device=dev, dtype=torch.float32).contiguous().view(-1)
        if mask is not None
        else g_flat
    )
    has_act = act_denom is not None
    act_ptr = act_denom if act_denom is not None else g_flat
    has_skip = skip_rms is not None
    skip_ptr = (
        skip_rms.to(device=dev, dtype=torch.float32) if skip_rms is not None else g_flat
    )
    has_gmat = g_mat_scale_t is not None
    gmat_ptr = g_mat_scale_t if g_mat_scale_t is not None else g_flat

    partials, stats = _get_triton_scratch(dev)
    red_block = 256
    n_tiles = min(_MAX_REDUCE_TILES, max(1, (n_elem + red_block - 1) // red_block))

    _triton_reduce_partials_kernel[(n_tiles,)](
        g_flat,
        q_flat,
        lut,
        m_flat,
        partials,
        n_elem,
        n_tiles,
        DO_CONSOLIDATE=bool(do_consolidate),
        HAS_MASK=has_mask,
        BLOCK_SIZE=red_block,
        num_warps=4,
    )
    _triton_finalize_rms_and_stats_kernel[(1,)](
        partials,
        stats,
        rms_v,
        rms_step,
        act_ptr,
        skip_ptr,
        n_tiles,
        float(max(1, n_elem)),
        float(eta_w),
        float(rho_v),
        math.log(max(rho_v, 1.0e-12)),
        float(eps_v),
        float(eta_min),
        float(eta_max),
        float(lambda_max),
        float(tau_z0),
        float(c_tau),
        float(z_eps),
        COMPUTE_RMS=True,
        DO_CONSOLIDATE=bool(do_consolidate),
        HAS_MASK=has_mask,
        HAS_ACT_DENOM=has_act,
        HAS_SKIP_RMS=has_skip,
        N_TILES_PAD=_MAX_REDUCE_TILES,
        num_warps=2,
    )

    log1p_lmax = math.log1p(lambda_max)
    inv_log1p_255 = 255.0 / log1p_lmax
    block = 256
    grid = ((n_elem + block - 1) // block,)
    _triton_tri_state_spring_step_kernel[grid](
        w_flat,
        w0_flat,
        q_flat,
        g_flat,
        lut,
        m_flat,
        stats,
        stats,
        gmat_ptr,
        seed_t,
        n_elem,
        0.0,
        float(spring_eta),
        float(lambda_max),
        float(inv_log1p_255),
        float(decoupled_decay),
        0.0,
        3,
        5,
        7,
        _safe_seed_int(param_salt),
        IS_ETA_TENSOR=True,
        IS_GMAT_TENSOR=has_gmat,
        IS_SEED_TENSOR=True,
        FREEZE_AT_CEILING=bool(freeze_at_ceiling),
        DO_CONSOLIDATE=bool(do_consolidate),
        HAS_MASK=has_mask,
        BLOCK_SIZE=block,
        num_warps=4,
    )


@triton_rms_spring_step_op.register_fake
def _triton_rms_spring_step_fake(
    W_fp16: Tensor,
    W0_fp16: Tensor,
    Lambda_q: Tensor,
    g_W: Tensor,
    rms_v: Tensor,
    rms_step: Tensor,
    seed_t: Tensor,
    mask: Tensor | None,
    act_denom: Tensor | None,
    skip_rms: Tensor | None,
    g_mat_scale_t: Tensor | None,
    eta_w: float,
    rho_v: float,
    eps_v: float,
    eta_min: float,
    eta_max: float,
    spring_eta: float,
    lambda_max: float,
    decoupled_decay: float,
    tau_z0: float,
    c_tau: float,
    z_eps: float,
    param_salt: int,
    freeze_at_ceiling: bool,
    do_consolidate: bool,
) -> None:
    return None
