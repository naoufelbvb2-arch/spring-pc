"""SpringPCSeqLM: Unified Phase 3 (v4.0) Zero-Autograd Continual Causal Transformer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from spring_pc.backends.base import SpringBackend, get_backend, is_triton_available
from spring_pc.backends.compiled import compile_if_supported, mark_cudagraph_step_begin
from spring_pc.config.lm import LMModelConfig, LMPresetName
from spring_pc.dendritic.context import CausalBigramContextSignature
from spring_pc.dendritic.gate_bank import DendriticGateBank
from spring_pc.dendritic.imprinting import FFNImprint
from spring_pc.dendritic.neurogenesis import AwakeningEvent, BlackoutNeurogenesisController
from spring_pc.dendritic.rigidity import compute_conservative_rigidity
from spring_pc.lm.attention import CausalSelfAttention
from spring_pc.lm.compiled_ipc import (
    make_pure_ipc_forces_fn,
    make_whole_model_phase_b_fns,
    make_whole_model_triton_phase_b_fns,
)
from spring_pc.lm.embeddings import FrozenQREmbeddings
from spring_pc.lm.ffn import ResidualFFN, ResidualFFNCache
from spring_pc.lm.head import CausalLMHead, DendriticReadoutAdapter, ce_nats_to_bpc, ce_nats_to_ppl
from spring_pc.lm.ipc import GaussSeidelIPCEngine, IPCRelaxationResult, LMSubBlock
from spring_pc.plasticity.policies import AdaptiveKalmanPolicy, OracleEWCPolicy
from spring_pc.synapse.rms import LayerwiseRMS
from spring_pc.synapse.tri_state import TriStateParam
from spring_pc.utils.seeding import make_generator, resolve_device, sample_uniform


@dataclass
class SeqStepMetrics:
    """Per-step telemetry returned by ``SpringPCSeqLM.train_step``."""

    init_ce_nats: float
    init_bpc: float
    relaxed_ce_nats: float
    energy_trace: list[float]
    maturity_gates: dict[str, float] | None = None
    awakening_events: list[AwakeningEvent] | None = None
    readout_event: AwakeningEvent | None = None


class DendriticFFNAdapter:
    """Composition of ``DendriticGateBank``, ``BlackoutNeurogenesisController``, ``FFNImprint``."""

    def __init__(
        self,
        block_name: str,
        d_ffn: int,
        d_ctx: int,
        *,
        alpha_init: float = 0.25,
        k_wake: int = 64,
        gamma_d: float = 12.0,
        tau_min: float = 0.25,
        tau_max: float = 0.90,
        tau_margin: float = 1.75,
        tau_ema_alpha: float = 0.05,
        tau_min_steps: int = 15,
        eta_p: float = 0.05,
        tau_lock: float = 0.22,
        blackout_k_min: float = 26.0,
        T_probe_blackout: int = 5,
        T_cool: int = 60,
        occ_threshold: float = 0.50,
        ctx_warmup_pos: int = 16,
        active_rf_top_k: int = 8,
        imprint_target_mu: float = 1.0,
        sigma_jit: float = 0.05,
        lambda_max: float = 100.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.block_name = block_name
        self.d_ffn = d_ffn
        self.d_ctx = d_ctx
        self.ctx_warmup_pos = ctx_warmup_pos
        self.active_rf_top_k = active_rf_top_k
        self.lambda_max = lambda_max
        self.device = resolve_device(device)

        n_init = max(1, min(d_ffn, round(d_ffn * alpha_init)))
        self.bank = DendriticGateBank(
            d_ffn,
            d_ctx,
            gamma_d=gamma_d,
            tau_d=tau_min,
            eta_p=eta_p,
            tau_lock=tau_lock,
            adaptive_threshold=True,
            tau_margin=tau_margin,
            tau_min=tau_min,
            tau_max=tau_max,
            tau_ema_alpha=tau_ema_alpha,
            tau_min_steps=tau_min_steps,
            device=self.device,
        )
        self.controller = BlackoutNeurogenesisController(
            module_name=block_name,
            capacity=d_ffn,
            key_dim=d_ctx,
            n_init=n_init,
            k_wake=k_wake,
            bank=self.bank,
            blackout_k_min=blackout_k_min,
            T_probe_blackout=T_probe_blackout,
            T_cool=T_cool,
            occ_threshold=occ_threshold,
            blackout_only=True,
            device=self.device,
        )
        self._imprinter = FFNImprint(imprint_target_mu=imprint_target_mu, sigma_jit=sigma_jit)
        self._batch_u_ctx: Tensor | None = None
        self._batch_sim: Tensor | None = None
        self._cached_rigidity: Tensor | None = None
        self.last_eff_active_rms: float = float(n_init)
        self.last_active_t16: float = float(n_init)
        self.last_eff_active_rms_t: Tensor = torch.tensor(
            float(n_init), dtype=torch.float32, device=self.device
        )
        self.last_active_t16_t: Tensor = torch.tensor(
            float(n_init), dtype=torch.float32, device=self.device
        )

    def invalidate_rigidity_cache(self) -> None:
        self._cached_rigidity = None

    @torch.no_grad()
    def initialize_ffn_weights(self, ffn: ResidualFFN) -> None:
        dorm = self.controller.dormant_indices
        if dorm.numel() > 0:
            ffn.W_up.zero_slice(dim=0, indices=dorm)
            ffn.b_up.zero_slice(dim=0, indices=dorm)
            ffn.W_down.zero_slice(dim=1, indices=dorm)

    @torch.no_grad()
    def compute_rigidity(self, ffn: ResidualFFN, *, use_cache: bool = False) -> Tensor:
        if use_cache and self._cached_rigidity is not None:
            return self._cached_rigidity
        rig, _ = compute_conservative_rigidity(
            ffn.W_up.lambda_f32(),
            None,
            self.lambda_max,
            awake_mask=self.controller.awake_mask,
            top_k_in=self.active_rf_top_k,
            use_mean=True,
        )
        self._cached_rigidity = rig
        return rig

    @torch.no_grad()
    def compute_batch_gate(
        self, u_ctx: Tensor, ffn: ResidualFFN, *, zero_sync: bool = False
    ) -> Tensor:
        rig = self.compute_rigidity(ffn, use_cache=zero_sync)
        gate, sim = self.bank.compute_gate(
            u_ctx, rig, awake_mask=self.controller.awake_mask, zero_sync=zero_sync
        )
        self._batch_u_ctx = u_ctx.to(device=self.device, dtype=torch.float32)
        self._batch_sim = sim
        eff_t = (gate > 1e-3).float().mean(dim=(0, 1)).sum()
        s_len = int(gate.shape[1])
        t0 = self.ctx_warmup_pos if s_len > self.ctx_warmup_pos else 0
        act_t = gate[:, t0:, :].sum(dim=-1).mean()
        self.last_eff_active_rms_t.copy_(eff_t)
        self.last_active_t16_t.copy_(act_t)
        if not zero_sync:
            self.last_eff_active_rms = float(eff_t.item())
            self.last_active_t16 = float(act_t.item())
        return gate

    @torch.no_grad()
    def param_masks(self, ffn: ResidualFFN) -> dict[str, Tensor]:
        m = self.controller.awake_mask
        ones_d = torch.ones((ffn.d_model,), dtype=torch.float32, device=self.device)
        return {
            ffn.W_up.name: m.unsqueeze(1) * ones_d.unsqueeze(0),
            ffn.b_up.name: m,
            ffn.W_down.name: ones_d.unsqueeze(1) * m.unsqueeze(0),
        }

    @torch.no_grad()
    def post_step_update(
        self,
        ffn: ResidualFFN,
        cache: ResidualFFNCache | None,
        eps_ffn: Tensor,
        step: int,
        *,
        generator: torch.Generator | None = None,
        zero_sync: bool = False,
        rigidity_changed: bool = True,
        h_tensor: Tensor | None = None,
        u_tensor: Tensor | None = None,
    ) -> AwakeningEvent | None:
        if self._batch_u_ctx is None or self._batch_sim is None:
            return None
        u_ctx, sim = self._batch_u_ctx, self._batch_sim
        s_len = int(u_ctx.shape[1])
        t0 = self.ctx_warmup_pos if s_len > self.ctx_warmup_pos else 0

        h_src = h_tensor if h_tensor is not None else (cache.h if cache is not None else None)
        u_src = u_tensor if u_tensor is not None else (cache.u if cache is not None else None)
        if h_src is None or u_src is None:
            return None

        h_post = h_src[:, t0:, :].clamp(min=0.0) * self.controller.awake_mask.view(
            1, 1, self.d_ffn
        )
        w_flat = h_post.reshape(-1, self.d_ffn)
        u_flat = u_ctx[:, t0:, :].reshape(-1, self.d_ctx)
        sim_flat = sim[:, t0:, :].reshape(-1, self.d_ffn)
        self.controller.update_activity_ema(w_flat.mean(dim=0))

        if rigidity_changed:
            self.invalidate_rigidity_cache()
        rig = self.compute_rigidity(ffn, use_cache=zero_sync)
        self.bank.update_ema_and_keys(
            u_flat,
            sim_flat,
            w_flat,
            rig,
            awake_mask=self.controller.awake_mask,
            zero_center=True,
            allow_centroid_init=True,
            zero_sync=zero_sync,
        )

        if zero_sync and not self.controller.can_possibly_wake(step):
            return None
        act_t16 = float(self.last_active_t16_t.item()) if zero_sync else self.last_active_t16
        should_wake, spec_occ = self.controller.check_trigger(
            step=step, active_count=act_t16
        )
        if should_wake:
            dorm = self.controller.dormant_indices
            newborns = dorm[: min(self.controller.k_wake, int(dorm.numel()))]
            u_in_pool = u_src[:, t0:, :].reshape(-1, ffn.d_model)
            err_pool = torch.linalg.vector_norm(
                eps_ffn[:, t0:, :].reshape(-1, ffn.d_model), dim=1
            )
            awakened = self._imprinter.imprint(
                W_up=ffn.W_up,
                b_up=ffn.b_up,
                W_down=ffn.W_down,
                bank=self.bank,
                awake_mask=self.controller.awake_mask,
                act_ema=self.controller.act_ema,
                newborns=newborns,
                ctx_pool=u_flat,
                u_in_pool=u_in_pool,
                err_pool=err_pool,
                generator=generator,
            )
            if awakened:
                self.invalidate_rigidity_cache()
                return self.controller.record_wave(
                    step=step,
                    newborn_indices=awakened,
                    active_count=act_t16,
                    specialized_occupancy=spec_occ,
                )
        return None


class SpringPCSeqLM:
    """Zero-autograd Continual Causal Transformer LM (Spring-PC v4.0).

    Composes ``FrozenQREmbeddings``, ``CausalSelfAttention`` (QK-Norm), ``ResidualFFN``,
    ``CausalLMHead``, ``GaussSeidelIPCEngine`` ($T=2$), unified ``TriStateParam``
    (``12.0 B/p`` or ``5.0 B/p``), unified ``AdaptiveKalmanPolicy``, and unified
    ``DendriticFFNAdapter`` + ``DendriticReadoutAdapter``.
    """

    def __init__(
        self,
        config: LMModelConfig,
        *,
        seed: int = 42,
        device: torch.device | str = "auto",
    ) -> None:
        self.config = config
        self.device = resolve_device(device)
        self.global_step: int = 0
        self._init_gen = make_generator(seed, device="cpu")
        self._sr_gen = make_generator(seed + 99991, device="cpu")
        self._dev_sr_gen = make_generator(seed + 99991, device=self.device)
        self._seed_base: int = int(seed)

        arch = config.arch
        ipc = config.ipc
        plast = config.plasticity
        dend = config.dendritic
        read = config.readout
        self.backend: SpringBackend = get_backend(plast.backend, device=self.device)
        self._zero_sync: bool = self.backend.is_zero_sync

        self.embeddings = FrozenQREmbeddings(
            vocab_size=arch.vocab_size,
            d_model=arch.d_model,
            max_seq_len=arch.seq_len,
            trainable=arch.trainable_embeddings,
            orthonormal=arch.orthonormal_embeddings,
            lambda_max=plast.lambda_max,
            compressed=plast.compress_tri_state,
            backend=self.backend,
            device=self.device,
            generator=self._init_gen,
            sr_generator=self._sr_gen,
        )

        n_res = 2 * arch.n_blocks
        self.subblocks: list[LMSubBlock] = []
        self.subblock_names: list[str] = []
        for b_idx in range(arch.n_blocks):
            attn_name = f"Block{b_idx + 1}_Attn"
            ffn_name = f"Block{b_idx + 1}_FFN"
            self.subblocks.append(
                CausalSelfAttention(
                    attn_name,
                    d_model=arch.d_model,
                    n_heads=arch.n_heads,
                    max_seq_len=arch.seq_len,
                    n_residual_subblocks=n_res,
                    rms_norm_eps=arch.rms_norm_eps,
                    use_qk_norm=arch.use_qk_norm,
                    use_fused_qkv=arch.use_fused_qkv,
                    lambda_max=plast.lambda_max,
                    compressed=plast.compress_tri_state,
                    backend=self.backend,
                    device=self.device,
                    generator=self._init_gen,
                    sr_generator=self._sr_gen,
                )
            )
            self.subblock_names.append(attn_name)
            self.subblocks.append(
                ResidualFFN(
                    ffn_name,
                    d_model=arch.d_model,
                    d_ffn=arch.d_ffn,
                    n_residual_subblocks=n_res,
                    rms_norm_eps=arch.rms_norm_eps,
                    lambda_max=plast.lambda_max,
                    compressed=plast.compress_tri_state,
                    backend=self.backend,
                    device=self.device,
                    generator=self._init_gen,
                    sr_generator=self._sr_gen,
                )
            )
            self.subblock_names.append(ffn_name)

        self.lm_head = CausalLMHead(
            "LM_Head",
            d_model=arch.d_model,
            vocab_size=arch.vocab_size,
            rms_norm_eps=arch.rms_norm_eps,
            lambda_max=plast.lambda_max,
            compressed=plast.compress_tri_state,
            backend=self.backend,
            device=self.device,
            generator=self._init_gen,
            sr_generator=self._sr_gen,
        )
        self.engine = GaussSeidelIPCEngine(
            T_relax=ipc.T_relax,
            eta_x=ipc.eta_x,
            beta_ce=ipc.beta_ce,
            node_step_damping=ipc.node_step_damping,
            zero_sync=self._zero_sync,
        )
        self.rms = LayerwiseRMS(
            eta_w=ipc.eta_w,
            rho_v=ipc.rho_v,
            eps_v=ipc.eps_v,
            eta_min=ipc.eta_min,
            eta_max=ipc.eta_max,
        )

        # Optional Causal-Bigram Context Router + Dendritic-FFN + DendriticReadoutAdapter
        self.context_signature: CausalBigramContextSignature | None = None
        self.ffn_adapters: dict[int, DendriticFFNAdapter] = {}
        self.readout_adapter: DendriticReadoutAdapter | None = None

        if dend.enabled or read.enabled:
            self.context_signature = CausalBigramContextSignature(
                d_model=arch.d_model,
                d_ctx=dend.d_ctx,
                max_seq_len=arch.seq_len,
                alpha_c=dend.ctx_alpha,
                mode=dend.ctx_mode,
                seed=seed + 1337,
                device=self.device,
            )

        if dend.enabled:
            k_wake_ffn = int(dend.k_wake[0]) if isinstance(dend.k_wake, tuple) else int(dend.k_wake)
            k_min_ffn = (
                float(dend.blackout_k_min[0])
                if isinstance(dend.blackout_k_min, tuple)
                else float(dend.blackout_k_min)
            )
            top_k_ffn = (
                int(dend.active_rf_top_k[0])
                if isinstance(dend.active_rf_top_k, tuple)
                else (int(dend.active_rf_top_k) if dend.active_rf_top_k is not None else 8)
            )
            for idx, blk in enumerate(self.subblocks):
                if isinstance(blk, ResidualFFN):
                    adp = DendriticFFNAdapter(
                        block_name=blk.name,
                        d_ffn=arch.d_ffn,
                        d_ctx=dend.d_ctx,
                        alpha_init=dend.alpha_init,
                        k_wake=k_wake_ffn,
                        gamma_d=dend.gamma_d,
                        tau_min=dend.tau_min,
                        tau_max=dend.tau_max,
                        tau_margin=dend.tau_margin,
                        tau_ema_alpha=dend.tau_ema_alpha,
                        tau_min_steps=dend.tau_min_steps,
                        eta_p=dend.eta_p,
                        tau_lock=dend.tau_lock,
                        blackout_k_min=k_min_ffn,
                        T_probe_blackout=dend.T_probe_blackout,
                        T_cool=dend.T_cool,
                        occ_threshold=dend.occ_threshold,
                        ctx_warmup_pos=dend.ctx_warmup_pos,
                        active_rf_top_k=top_k_ffn,
                        imprint_target_mu=dend.imprint_target_mu or 1.0,
                        sigma_jit=dend.sigma_jit,
                        lambda_max=plast.lambda_max,
                        device=self.device,
                    )
                    adp.initialize_ffn_weights(blk)
                    self.ffn_adapters[idx] = adp

        if read.enabled:
            self.readout_adapter = DendriticReadoutAdapter(
                vocab_size=arch.vocab_size,
                d_ctx=dend.d_ctx,
                n_slots=read.n_slots,
                n_init=read.n_init,
                k_wake=read.k_wake,
                gamma_d=dend.gamma_d,
                tau_min=dend.tau_min,
                tau_max=dend.tau_max,
                tau_margin=read.tau_margin,
                tau_ema_alpha=dend.tau_ema_alpha,
                tau_min_steps=dend.tau_min_steps,
                eta_p=dend.eta_p,
                tau_lock=dend.tau_lock,
                blackout_k_min=read.blackout_k_min,
                T_probe_blackout=dend.T_probe_blackout,
                T_cool=dend.T_cool,
                occ_threshold=dend.occ_threshold,
                ctx_warmup_pos=dend.ctx_warmup_pos,
                active_rf_top_k=read.active_rf_top_k,
                sigma_jit=dend.sigma_jit,
                lambda_max=plast.lambda_max,
                compressed=plast.compress_tri_state,
                backend=self.backend,
                device=self.device,
                sr_generator=self._sr_gen,
            )

        self.plasticity_policy: AdaptiveKalmanPolicy | None = None
        if plast.enabled and plast.eta_lambda > 0.0:
            self.plasticity_policy = AdaptiveKalmanPolicy(
                eta_lambda=plast.eta_lambda,
                lambda_max=plast.lambda_max,
                lambda_f=plast.lambda_f,
                lambda_p=plast.lambda_p,
                tau_m=plast.tau_m,
                tau_z0=plast.tau_z0,
                c_tau=plast.c_tau,
                kappa_floor=0.0,
                eps=1.0e-12,
                positive_support_zscore=True,
                depth_invariant_max_norm=True,
                squash_tanh=False,
                strict_peak_floor=True,
                group_names=[*self.subblock_names, "LM_Head"],
                group_eta_mult={"LM_Head": plast.lm_head_eta_lambda_mult},
            )

        self._params: list[TriStateParam] = []
        self._params.extend(self.embeddings.trainable_params)
        for blk in self.subblocks:
            self._params.extend(blk.params)
        self._params.extend(self.lm_head.params)
        if self.readout_adapter is not None:
            self._params.append(self.readout_adapter.B_read)

        # Pre-allocate Zero-Sync GPU RMS states, param masks, and optional compiled graphs
        self._param_group_names: tuple[str, ...] = tuple(
            p.name.split(".", 1)[0] for p in self._params
        )
        self._cached_param_masks: dict[str, Tensor] = {}
        self._refresh_cached_param_masks()
        self._shared_causal_mask: Tensor = torch.triu(
            torch.ones((arch.seq_len, arch.seq_len), dtype=torch.bool, device=self.device),
            diagonal=1,
        )
        self._compiled_ipc_fn: Any = None
        self._compiled_ipc_active: bool = False
        self._compiled_pb_plastic: Any = None
        self._compiled_pb_consolidate: Any = None
        self._triton_pb_plastic: Any = None
        self._triton_pb_consolidate: Any = None
        self._g_scales_buf: Tensor = torch.zeros(
            (len(self._params),), dtype=torch.float32, device=self.device
        )
        self._seed_counter_t: Tensor = torch.tensor(
            int(seed & 0x3FFFFFFF), dtype=torch.int32, device=self.device
        )
        self._act_denom_bufs: dict[str, Tensor] = {}
        self._skip_bool_bufs: dict[str, Tensor] = {}
        self._skip_f32_bufs: dict[str, Tensor] = {}
        if self._zero_sync:
            for p in self._params:
                p.rms_state.v_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
                p.rms_state.step_tensor = torch.zeros((), dtype=torch.float32, device=self.device)
            for idx in self.ffn_adapters:
                blk = self.subblocks[idx]
                assert isinstance(blk, ResidualFFN)
                for pname in (blk.W_up.name, blk.b_up.name, blk.W_down.name):
                    self._act_denom_bufs[pname] = torch.zeros(
                        (), dtype=torch.float32, device=self.device
                    )
                    self._skip_bool_bufs[pname] = torch.zeros(
                        (), dtype=torch.bool, device=self.device
                    )
                    self._skip_f32_bufs[pname] = torch.zeros(
                        (), dtype=torch.float32, device=self.device
                    )
            if self.readout_adapter is not None:
                r_name = self.readout_adapter.B_read.name
                self._act_denom_bufs[r_name] = torch.zeros(
                    (), dtype=torch.float32, device=self.device
                )
                self._skip_bool_bufs[r_name] = torch.zeros(
                    (), dtype=torch.bool, device=self.device
                )
                self._skip_f32_bufs[r_name] = torch.zeros(
                    (), dtype=torch.float32, device=self.device
                )

        # Static-address tuples for zero-overhead CUDA Graph / Triton Phase B dispatch
        self._pb_w_tuple: tuple[Tensor, ...] = tuple(p.raw_tensors()[0] for p in self._params)
        self._pb_w0_tuple: tuple[Tensor, ...] = tuple(p.raw_tensors()[1] for p in self._params)
        self._pb_q_tuple: tuple[Tensor, ...] = tuple(p.raw_tensors()[2] for p in self._params)
        self._pb_v_tuple: tuple[Tensor, ...] = tuple(
            p.rms_state.v_tensor
            for p in self._params
            if p.rms_state.v_tensor is not None
        )
        self._pb_st_tuple: tuple[Tensor, ...] = tuple(
            p.rms_state.step_tensor
            for p in self._params
            if p.rms_state.step_tensor is not None
        )
        self._pb_masks_tuple: tuple[Tensor | None, ...] = tuple(
            self._cached_param_masks.get(p.name) for p in self._params
        )
        self._pb_denoms_tuple: tuple[Tensor | None, ...] = tuple(
            self._act_denom_bufs.get(p.name) for p in self._params
        )
        self._pb_skips_bool_tuple: tuple[Tensor | None, ...] = tuple(
            self._skip_bool_bufs.get(p.name) for p in self._params
        )
        self._pb_skips_f32_tuple: tuple[Tensor | None, ...] = tuple(
            self._skip_f32_bufs.get(p.name) for p in self._params
        )

        if self.backend.uses_compiled_ipc and not self.embeddings.trainable:
            self._init_compiled_graphs()
        elif (
            self.backend.name == "triton"
            and is_triton_available()
            and self.device.type == "cuda"
            and all(p.compressed for p in self._params)
        ):
            self._init_triton_phase_b(compile_graph=False)

    @torch.no_grad()
    def _refresh_cached_param_masks(self) -> None:
        fresh: dict[str, Tensor] = {}
        for idx, adp in self.ffn_adapters.items():
            blk = self.subblocks[idx]
            assert isinstance(blk, ResidualFFN)
            fresh.update(adp.param_masks(blk))
        if self.readout_adapter is not None:
            fresh[self.readout_adapter.B_read.name] = self.readout_adapter.param_mask()
        for k, v in fresh.items():
            if k in self._cached_param_masks:
                self._cached_param_masks[k].copy_(v)
            else:
                self._cached_param_masks[k] = v

    def _init_triton_phase_b(self, *, compile_graph: bool) -> None:
        ipc = self.config.ipc
        plast = self.config.plasticity
        tpb_p, tpb_c = make_whole_model_triton_phase_b_fns(
            n_params=len(self._params),
            is_2d_flags=tuple(len(p.shape) >= 2 for p in self._params),
            eta_w=ipc.eta_w,
            rho_v=ipc.rho_v,
            eps_v=ipc.eps_v,
            eta_min=ipc.eta_min,
            eta_max=ipc.eta_max,
            weight_decay=ipc.weight_decay,
            spring_eta_mult=25.0,
            lambda_max=plast.lambda_max,
            tau_z0=plast.tau_z0,
            c_tau=plast.c_tau,
            z_eps=1.0e-12,
        )
        if compile_graph:
            self._triton_pb_plastic, _ = compile_if_supported(
                tpb_p, device=self.device, mode="reduce-overhead", fullgraph=True
            )
            self._triton_pb_consolidate, _ = compile_if_supported(
                tpb_c, device=self.device, mode="reduce-overhead", fullgraph=True
            )
        else:
            self._triton_pb_plastic = tpb_p
            self._triton_pb_consolidate = tpb_c

    def _init_compiled_graphs(self) -> None:
        arch = self.config.arch
        ipc = self.config.ipc
        plast = self.config.plasticity
        pure_ipc = make_pure_ipc_forces_fn(
            n_blocks=arch.n_blocks,
            d_model=arch.d_model,
            n_heads=arch.n_heads,
            d_ffn=arch.d_ffn,
            vocab_size=arch.vocab_size,
            rms_norm_eps=arch.rms_norm_eps,
            use_qk_norm=arch.use_qk_norm,
            use_fused_qkv=arch.use_fused_qkv,
            T_relax=ipc.T_relax,
            eta_x=ipc.eta_x,
            beta_ce=ipc.beta_ce,
            node_step_damping=ipc.node_step_damping,
            has_ffn_gates=bool(self.ffn_adapters),
            has_readout=self.readout_adapter is not None,
        )
        self._compiled_ipc_fn, self._compiled_ipc_active = compile_if_supported(
            pure_ipc, device=self.device, mode="reduce-overhead", fullgraph=True
        )
        if self.backend.name == "compiled" and all(p.compressed for p in self._params):
            pb_p, pb_c = make_whole_model_phase_b_fns(
                n_params=len(self._params),
                is_2d_flags=tuple(len(p.shape) >= 2 for p in self._params),
                eta_w=ipc.eta_w,
                rho_v=ipc.rho_v,
                eps_v=ipc.eps_v,
                eta_min=ipc.eta_min,
                eta_max=ipc.eta_max,
                weight_decay=ipc.weight_decay,
                spring_eta_mult=25.0,
                lambda_max=plast.lambda_max,
                tau_z0=plast.tau_z0,
                c_tau=plast.c_tau,
                z_eps=1.0e-12,
            )
            self._compiled_pb_plastic, _ = compile_if_supported(
                pb_p, device=self.device, mode="reduce-overhead", fullgraph=True
            )
            self._compiled_pb_consolidate, _ = compile_if_supported(
                pb_c, device=self.device, mode="reduce-overhead", fullgraph=True
            )
        elif (
            self.backend.name == "triton_compiled"
            and is_triton_available()
            and self.device.type == "cuda"
            and all(p.compressed for p in self._params)
        ):
            self._init_triton_phase_b(compile_graph=True)

    @classmethod
    def from_preset(
        cls,
        preset: LMPresetName = "v4_continual",
        *,
        vocab_size: int = 97,
        seq_len: int = 64,
        n_blocks: int = 2,
        d_model: int = 128,
        n_heads: int = 4,
        d_ffn: int = 256,
        backend: str = "eager",
        use_fused_qkv: bool = False,
        seed: int = 42,
        device: torch.device | str = "auto",
    ) -> SpringPCSeqLM:
        """Canonical LM constructor (``v4_ipc_compressed``, ``v4_dense``, ``v4_continual``)."""
        cfg = LMModelConfig.from_preset(
            preset,
            vocab_size=vocab_size,
            seq_len=seq_len,
            n_blocks=n_blocks,
            d_model=d_model,
            n_heads=n_heads,
            d_ffn=d_ffn,
            backend=backend,
            use_fused_qkv=use_fused_qkv,
        )
        return cls(cfg, seed=seed, device=device)

    @property
    def params(self) -> list[TriStateParam]:
        return list(self._params)

    @property
    def trainable_param_count(self) -> int:
        return sum(p.numel for p in self._params)

    @property
    def trainable_tri_state_bytes(self) -> int:
        return sum(p.resident_bytes for p in self._params)

    @property
    def total_resident_bytes(self) -> int:
        extra = self.context_signature.frozen_bytes if self.context_signature is not None else 0
        return self.trainable_tri_state_bytes + self.embeddings.frozen_bytes + extra

    @property
    def resident_param_mb(self) -> float:
        return float(self.total_resident_bytes) / (1024.0 * 1024.0)

    @property
    def trainable_tri_state_mb(self) -> float:
        return float(self.trainable_tri_state_bytes) / (1024.0 * 1024.0)

    @property
    def bytes_per_trainable_param(self) -> float:
        return float(self.trainable_tri_state_bytes) / float(max(1, self.trainable_param_count))

    @torch.no_grad()
    def _compute_context_gates(
        self,
        token_ids: Tensor,
        *,
        override_ffn_gates: dict[int, Tensor] | None = None,
        override_readout_gate: Tensor | None = None,
    ) -> tuple[dict[int, Tensor] | None, Tensor | None]:
        need_ffn = override_ffn_gates is None and bool(self.ffn_adapters)
        need_read = override_readout_gate is None and (self.readout_adapter is not None)
        u_ctx: Tensor | None = None
        if (need_ffn or need_read) and self.context_signature is not None:
            u_ctx = self.context_signature.compute(token_ids, self.embeddings.token_table_f32)

        ffn_gates = override_ffn_gates
        if need_ffn and u_ctx is not None:
            computed: dict[int, Tensor] = {}
            for idx, adp in self.ffn_adapters.items():
                blk = self.subblocks[idx]
                assert isinstance(blk, ResidualFFN)
                computed[idx] = adp.compute_batch_gate(u_ctx, blk, zero_sync=self._zero_sync)
            ffn_gates = computed

        readout_gate = override_readout_gate
        if need_read and u_ctx is not None and self.readout_adapter is not None:
            readout_gate = self.readout_adapter.compute_batch_gate(
                u_ctx, zero_sync=self._zero_sync
            )
        return ffn_gates, readout_gate

    @torch.no_grad()
    def export_weights_f32(self) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {
            "embeddings.E_tok": self.embeddings.token_table_f32.detach().clone(),
            "embeddings.E_pos": self.embeddings.pos_table_f32.detach().clone(),
        }
        for p in self._params:
            state[p.name] = p.weight_f32().detach().clone()
        return state

    @torch.no_grad()
    def forward_init(
        self,
        token_ids: Tensor,
        *,
        ffn_gates: dict[int, Tensor] | None = None,
    ) -> Tensor:
        """Exact zero-relaxation (``T = 0``) causal forward pass returning logits ``[B, S, V]``."""
        x0 = self.embeddings.forward(token_ids)
        eff_gates, readout_gate = self._compute_context_gates(
            token_ids, override_ffn_gates=ffn_gates
        )
        r_param = self.readout_adapter.B_read if self.readout_adapter is not None else None
        _, _, _, logits, _ = self.engine.forward_init(
            x0,
            self.subblocks,
            self.lm_head,
            ffn_gates=eff_gates,
            readout_gate=readout_gate,
            readout_bias_param=r_param,
        )
        return logits

    @torch.no_grad()
    def compute_local_forces(
        self,
        token_ids: Tensor,
        targets: Tensor,
        *,
        T_relax: int | None = None,
        record_energy: bool = False,
        ffn_gates: dict[int, Tensor] | None = None,
    ) -> tuple[dict[str, Tensor], IPCRelaxationResult]:
        x0 = self.embeddings.forward(token_ids)
        eff_gates, readout_gate = self._compute_context_gates(
            token_ids, override_ffn_gates=ffn_gates
        )
        r_param = self.readout_adapter.B_read if self.readout_adapter is not None else None
        relax_res = self.engine.relax(
            x0,
            targets,
            self.subblocks,
            self.lm_head,
            T_relax=T_relax,
            record_energy=record_energy,
            ffn_gates=eff_gates,
            readout_gate=readout_gate,
            readout_bias_param=r_param,
        )
        forces: dict[str, Tensor] = {}
        _, head_forces = self.lm_head.pullback(
            relax_res.eps_out, relax_res.head_cache, compute_param_forces=True
        )
        forces.update(head_forces)

        delta_x0: Tensor | None = None
        for idx, block in enumerate(self.subblocks):
            dx, blk_forces = block.pullback(
                relax_res.epsilons[idx], relax_res.caches[idx], compute_param_forces=True
            )
            forces.update(blk_forces)
            if idx == 0:
                delta_x0 = dx
        if self.embeddings.trainable and delta_x0 is not None:
            forces.update(self.embeddings.token_force(token_ids, delta_x0))
        return forces, relax_res

    @torch.no_grad()
    def _train_step_zero_sync(
        self,
        token_ids: Tensor,
        targets: Tensor,
        *,
        record_energy: bool = False,
        ffn_gates: dict[int, Tensor] | None = None,
    ) -> SeqStepMetrics:
        """Accelerated Zero-Sync / Compiled / Triton train step (1 scalar CE sync + G_mat-Skip)."""
        tok_dev = token_ids.to(device=self.device, dtype=torch.long)
        tgt_dev = targets.to(device=self.device, dtype=torch.long)
        use_compiled_ipc = (
            self._compiled_ipc_fn is not None
            and not record_energy
            and ffn_gates is None
            and not self.embeddings.trainable
        )

        ffn_u_map: dict[int, Tensor] = {}
        ffn_h_map: dict[int, Tensor] = {}
        ffn_eps_map: dict[int, Tensor] = {}
        energy_trace: list[float] = []

        if use_compiled_ipc:
            eff_gates, readout_gate = self._compute_context_gates(tok_dev)
            ffn_gate_tuple: tuple[Tensor, ...] = (
                tuple(eff_gates[2 * b + 1] for b in range(self.config.arch.n_blocks))
                if eff_gates is not None
                else ()
            )
            raw_ws = tuple(p.raw_tensors()[0] for p in self._params)
            mark_cudagraph_step_begin()
            (
                forces_tuple,
                init_ce_t,
                relaxed_ce_t,
                eps_out,
                ffn_us,
                ffn_hs,
                ffn_eps,
            ) = self._compiled_ipc_fn(
                tok_dev,
                tgt_dev,
                self.embeddings.token_table_f32,
                self.embeddings.pos_table_f32,
                self._shared_causal_mask,
                raw_ws,
                ffn_gate_tuple,
                readout_gate,
            )
            init_ce_nats = float(init_ce_t.item())
            relaxed_ce_nats = init_ce_nats
            _ = relaxed_ce_t
            forces_by_idx = forces_tuple
            for b in range(self.config.arch.n_blocks):
                sub_idx = 2 * b + 1
                if sub_idx in self.ffn_adapters:
                    ffn_u_map[sub_idx] = ffn_us[b]
                    ffn_h_map[sub_idx] = ffn_hs[b]
                    ffn_eps_map[sub_idx] = ffn_eps[b]
            relax_caches: list[Any] | None = None
        else:
            forces_dict, relax_res = self.compute_local_forces(
                tok_dev, tgt_dev, record_energy=record_energy, ffn_gates=ffn_gates
            )
            init_ce_nats = relax_res.init_ce_nats
            relaxed_ce_nats = relax_res.ce_nats
            energy_trace = relax_res.energy_trace
            eps_out = relax_res.eps_out
            forces_by_idx = tuple(forces_dict[p.name] for p in self._params)
            relax_caches = relax_res.caches
            for sub_idx in self.ffn_adapters:
                ffn_eps_map[sub_idx] = relax_res.epsilons[sub_idx]

        # Single scalar G_mat update from init_ce_nats
        mat_gates: dict[str, float] | None = None
        any_consolidate = False
        if self.plasticity_policy is not None:
            group_errors = {
                name: init_ce_nats for name in (*self.subblock_names, "LM_Head")
            }
            mat_gates = self.plasticity_policy.step_maturity_gates(group_errors)
            any_consolidate = any(g > 0.0 for g in mat_gates.values())

        # Update static-address GPU active denominators & skip flags in-place (CUDA-Graph safe)
        for idx, adp in self.ffn_adapters.items():
            blk = self.subblocks[idx]
            assert isinstance(blk, ResidualFFN)
            eff_t = adp.last_eff_active_rms_t
            skip_t = eff_t < 1.0
            skip_f = skip_t.to(dtype=torch.float32)
            eff_dm = eff_t * float(blk.d_model)
            self._act_denom_bufs[blk.W_up.name].copy_(eff_dm)
            self._act_denom_bufs[blk.b_up.name].copy_(eff_t)
            self._act_denom_bufs[blk.W_down.name].copy_(eff_dm)
            for pname in (blk.W_up.name, blk.b_up.name, blk.W_down.name):
                self._skip_bool_bufs[pname].copy_(skip_t)
                self._skip_f32_bufs[pname].copy_(skip_f)
        if self.readout_adapter is not None:
            r_name = self.readout_adapter.B_read.name
            eff_r_t = self.readout_adapter.last_eff_active_rms_t
            skip_r = eff_r_t < 0.25
            self._act_denom_bufs[r_name].copy_(eff_r_t * float(self.config.arch.vocab_size))
            self._skip_bool_bufs[r_name].copy_(skip_r)
            self._skip_f32_bufs[r_name].copy_(skip_r.to(dtype=torch.float32))

        # Phase B: Dual static path (G_mat == 0 plastic-only vs G_mat > 0 consolidated)
        if self._triton_pb_plastic is not None and self._triton_pb_consolidate is not None:
            if not any_consolidate:
                self._triton_pb_plastic(
                    self._pb_w_tuple,
                    self._pb_w0_tuple,
                    self._pb_q_tuple,
                    self._pb_v_tuple,
                    self._pb_st_tuple,
                    forces_by_idx,
                    self._pb_masks_tuple,
                    self._pb_denoms_tuple,
                    self._pb_skips_f32_tuple,
                    self._seed_counter_t,
                )
            else:
                assert self.plasticity_policy is not None and mat_gates is not None
                g_scales_list = [
                    self.plasticity_policy.group_consolidation_scale(
                        self._param_group_names[i],
                        mat_gates.get(self._param_group_names[i], 0.0),
                    )
                    for i in range(len(self._params))
                ]
                self._g_scales_buf.copy_(
                    torch.tensor(g_scales_list, dtype=torch.float32, device=self.device)
                )
                self._triton_pb_consolidate(
                    self._pb_w_tuple,
                    self._pb_w0_tuple,
                    self._pb_q_tuple,
                    self._pb_v_tuple,
                    self._pb_st_tuple,
                    forces_by_idx,
                    self._pb_masks_tuple,
                    self._pb_denoms_tuple,
                    self._pb_skips_f32_tuple,
                    self._g_scales_buf,
                    self._seed_counter_t,
                )
        elif (
            self.backend.name == "compiled"
            and self._compiled_pb_plastic is not None
            and self._compiled_pb_consolidate is not None
        ):
            if not any_consolidate:
                self._compiled_pb_plastic(
                    self._pb_w_tuple,
                    self._pb_w0_tuple,
                    self._pb_q_tuple,
                    self._pb_v_tuple,
                    self._pb_st_tuple,
                    forces_by_idx,
                    self._pb_masks_tuple,
                    self._pb_denoms_tuple,
                    self._pb_skips_bool_tuple,
                )
            else:
                assert self.plasticity_policy is not None and mat_gates is not None
                g_scales_list = [
                    self.plasticity_policy.group_consolidation_scale(
                        self._param_group_names[i],
                        mat_gates.get(self._param_group_names[i], 0.0),
                    )
                    for i in range(len(self._params))
                ]
                self._g_scales_buf.copy_(
                    torch.tensor(g_scales_list, dtype=torch.float32, device=self.device)
                )
                self._compiled_pb_consolidate(
                    self._pb_w_tuple,
                    self._pb_w0_tuple,
                    self._pb_q_tuple,
                    self._pb_v_tuple,
                    self._pb_st_tuple,
                    forces_by_idx,
                    self._pb_masks_tuple,
                    self._pb_denoms_tuple,
                    self._pb_skips_bool_tuple,
                    self._g_scales_buf,
                )
        else:
            plast = self.config.plasticity
            step_seed_base = (
                self._seed_base * 1315423911 + self.global_step * 2654435761
            ) & 0x7FFFFFFF
            for i, p in enumerate(self._params):
                g_scale = 0.0
                if any_consolidate and self.plasticity_policy is not None and mat_gates is not None:
                    gname = self._param_group_names[i]
                    g_scale = self.plasticity_policy.group_consolidation_scale(
                        gname, mat_gates.get(gname, 0.0)
                    )
                act_denom = self._act_denom_bufs.get(p.name)
                skip_rms: Tensor | bool = self._skip_bool_bufs.get(p.name, False)
                sw = (step_seed_base + i * 7919) & 0x7FFFFFFF
                sw0 = (step_seed_base + i * 104729 + 17) & 0x7FFFFFFF
                slam = (step_seed_base + i * 224737 + 31) & 0x7FFFFFFF
                p.apply_fused_force_and_consolidate(
                    forces_by_idx[i],
                    self.rms,
                    weight_decay=self.config.ipc.weight_decay,
                    g_mat_scale=g_scale,
                    tau_z0=plast.tau_z0,
                    c_tau=plast.c_tau,
                    z_eps=1.0e-12,
                    mask=self._cached_param_masks.get(p.name),
                    active_denom=act_denom,
                    skip_rms=skip_rms,
                    seed_w=sw,
                    seed_w0=sw0,
                    seed_lam=slam,
                    generator=self._dev_sr_gen,
                )

        # Dendritic EMA + Rigidity-Cache (skipped when G_mat == 0!) + Rare Neurogenesis
        wake_events: list[AwakeningEvent] = []
        any_woke = False
        for idx, adp in self.ffn_adapters.items():
            blk = self.subblocks[idx]
            assert isinstance(blk, ResidualFFN)
            ev = adp.post_step_update(
                ffn=blk,
                cache=relax_caches[idx] if relax_caches is not None else None,
                eps_ffn=ffn_eps_map[idx],
                step=self.global_step,
                generator=self._sr_gen,
                zero_sync=True,
                rigidity_changed=any_consolidate,
                h_tensor=ffn_h_map.get(idx),
                u_tensor=ffn_u_map.get(idx),
            )
            if ev is not None:
                wake_events.append(ev)
                any_woke = True
                if self.plasticity_policy is not None:
                    self.plasticity_policy.reset_group_maturity(
                        blk.name, current_error=init_ce_nats
                    )

        readout_ev: AwakeningEvent | None = None
        if self.readout_adapter is not None:
            readout_ev = self.readout_adapter.post_step_update(
                eps_out=eps_out,
                step=self.global_step,
                generator=self._sr_gen,
                zero_sync=True,
                rigidity_changed=any_consolidate,
            )
            if readout_ev is not None:
                any_woke = True
                if self.plasticity_policy is not None:
                    self.plasticity_policy.reset_group_maturity(
                        "LM_Head", current_error=init_ce_nats
                    )

        if any_woke:
            self._refresh_cached_param_masks()

        return SeqStepMetrics(
            init_ce_nats=init_ce_nats,
            init_bpc=ce_nats_to_bpc(init_ce_nats),
            relaxed_ce_nats=relaxed_ce_nats,
            energy_trace=energy_trace,
            maturity_gates=mat_gates,
            awakening_events=wake_events if wake_events else None,
            readout_event=readout_ev,
        )

    @torch.no_grad()
    def train_step(
        self,
        token_ids: Tensor,
        targets: Tensor,
        *,
        record_energy: bool = False,
        ffn_gates: dict[int, Tensor] | None = None,
    ) -> SeqStepMetrics:
        """Execute one zero-autograd Gauss-Seidel iPC + RMS + Spring + Neurogenesis step."""
        self.global_step += 1
        if self._zero_sync:
            return self._train_step_zero_sync(
                token_ids, targets, record_energy=record_energy, ffn_gates=ffn_gates
            )
        forces, relax_res = self.compute_local_forces(
            token_ids, targets, record_energy=record_energy, ffn_gates=ffn_gates
        )

        param_masks: dict[str, Tensor] = {}
        active_denoms: dict[str, tuple[float | None, bool]] = {}
        for idx, adp in self.ffn_adapters.items():
            blk = self.subblocks[idx]
            assert isinstance(blk, ResidualFFN)
            param_masks.update(adp.param_masks(blk))
            eff_act = adp.last_eff_active_rms
            skip = eff_act < 1.0
            active_denoms[blk.W_up.name] = (eff_act * float(blk.d_model), skip)
            active_denoms[blk.b_up.name] = (eff_act, skip)
            active_denoms[blk.W_down.name] = (eff_act * float(blk.d_model), skip)
        if self.readout_adapter is not None:
            r_name = self.readout_adapter.B_read.name
            param_masks[r_name] = self.readout_adapter.param_mask()
            eff_r = self.readout_adapter.last_eff_active_rms
            active_denoms[r_name] = (eff_r * float(self.config.arch.vocab_size), eff_r < 0.25)

        for p in self._params:
            g_force = forces.get(p.name)
            if g_force is None:
                continue
            mask = param_masks.get(p.name)
            act_denom, skip_rms = active_denoms.get(p.name, (None, False))
            p.apply_force(
                g_force,
                self.rms,
                weight_decay=self.config.ipc.weight_decay,
                generator=self._sr_gen,
                mask=mask,
                active_denom=act_denom,
                skip_rms=skip_rms,
            )

        mat_gates: dict[str, float] | None = None
        if self.plasticity_policy is not None:
            if self.config.plasticity.global_ce_maturity:
                group_errors: dict[str, float] = {
                    name: relax_res.init_ce_nats for name in (*self.subblock_names, "LM_Head")
                }
            else:
                group_errors = {"LM_Head": relax_res.init_ce_nats}
                for idx, name in enumerate(self.subblock_names):
                    eps_k = relax_res.epsilons[idx]
                    x_k = relax_res.xs[idx + 1]
                    num = float((eps_k * eps_k).mean().item())
                    den = float((x_k * x_k).mean().item()) + 1e-8
                    group_errors[name] = math.sqrt(num / den)
            mat_gates = self.plasticity_policy.on_param_step(
                self._params,
                forces,
                group_errors,
                param_masks=param_masks if param_masks else None,
                generator=self._sr_gen,
            )

        wake_events: list[AwakeningEvent] = []
        for idx, adp in self.ffn_adapters.items():
            blk = self.subblocks[idx]
            assert isinstance(blk, ResidualFFN)
            ev = adp.post_step_update(
                ffn=blk,
                cache=relax_res.caches[idx],
                eps_ffn=relax_res.epsilons[idx],
                step=self.global_step,
                generator=self._sr_gen,
            )
            if ev is not None:
                wake_events.append(ev)
                if self.plasticity_policy is not None:
                    cur_e = (
                        relax_res.init_ce_nats
                        if self.config.plasticity.global_ce_maturity
                        else None
                    )
                    self.plasticity_policy.reset_group_maturity(blk.name, current_error=cur_e)

        readout_ev: AwakeningEvent | None = None
        if self.readout_adapter is not None:
            readout_ev = self.readout_adapter.post_step_update(
                eps_out=relax_res.eps_out,
                step=self.global_step,
                generator=self._sr_gen,
            )
            if readout_ev is not None and self.plasticity_policy is not None:
                self.plasticity_policy.reset_group_maturity(
                    "LM_Head", current_error=relax_res.init_ce_nats
                )

        return SeqStepMetrics(
            init_ce_nats=relax_res.init_ce_nats,
            init_bpc=ce_nats_to_bpc(relax_res.init_ce_nats),
            relaxed_ce_nats=relax_res.ce_nats,
            energy_trace=relax_res.energy_trace,
            maturity_gates=mat_gates,
            awakening_events=wake_events if wake_events else None,
            readout_event=readout_ev,
        )

    @torch.no_grad()
    def apply_oracle_ewc_consolidation(
        self,
        oracle: OracleEWCPolicy,
        eval_batches: list[tuple[Tensor, Tensor]],
    ) -> None:
        force_batches: list[dict[str, Tensor]] = []
        for xb, yb in eval_batches:
            forces, _ = self.compute_local_forces(xb, yb)
            force_batches.append(forces)
        oracle.on_domain_end(self._params, force_batches, generator=self._sr_gen)

    @torch.no_grad()
    def evaluate_batch(self, token_ids: Tensor, targets: Tensor) -> tuple[float, float, float]:
        logits = self.forward_init(token_ids)
        _, ce_nats = self.lm_head.output_error_and_loss(logits, targets, beta_ce=1.0)
        return ce_nats, ce_nats_to_bpc(ce_nats), ce_nats_to_ppl(ce_nats)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.8,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Exact zero-relaxation (``T = 0``) autoregressive generation."""
        seq = (
            prompt_ids.unsqueeze(0) if prompt_ids.ndim == 1 else prompt_ids
        ).to(device=self.device, dtype=torch.long)
        gen = generator if generator is not None else self._sr_gen
        for _ in range(max_new_tokens):
            logits = self.forward_init(seq[:, -self.config.arch.seq_len :])
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / float(temperature)
                if top_k is not None and 0 < top_k < scaled.shape[-1]:
                    vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                    scaled = torch.where(
                        scaled < vals[:, -1:].expand_as(scaled),
                        torch.full_like(scaled, float("-inf")),
                        scaled,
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
                    .to(device=self.device)
                )
            seq = torch.cat([seq, next_tok], dim=1)
        return seq

    def all_ffn_events(self) -> list[AwakeningEvent]:
        out: list[AwakeningEvent] = []
        for adp in self.ffn_adapters.values():
            out.extend(adp.controller.events)
        out.sort(key=lambda e: (e.step, e.module_name))
        return out

    @torch.no_grad()
    def ffn_survival_summary(self) -> tuple[int, int, float]:
        tot_sv = 0
        tot_nb = 0
        for adp in self.ffn_adapters.values():
            sv, nb, _ = adp.controller.finalize_survival_stats()
            tot_sv += sv
            tot_nb += nb
        pct = 100.0 * float(tot_sv) / float(tot_nb) if tot_nb > 0 else 100.0
        return tot_sv, tot_nb, pct

    def all_readout_events(self) -> list[AwakeningEvent]:
        return list(self.readout_adapter.controller.events) if self.readout_adapter else []

    @torch.no_grad()
    def readout_survival_summary(self) -> tuple[int, int, float]:
        if self.readout_adapter is None:
            return 0, 0, 100.0
        return self.readout_adapter.controller.finalize_survival_stats()

    @torch.no_grad()
    def flexibility_summary(self) -> dict[str, float]:
        tot_n = flex_n = ceil_n = 0
        lam_sum = 0.0
        for p in self._params:
            lam = p.lambda_f32()
            n = int(lam.numel())
            tot_n += n
            flex_n += int((lam < 1.0).sum().item())
            ceil_n += int((lam >= p.lambda_max - 1e-4).sum().item())
            lam_sum += float(lam.sum().item())
        return {
            "pct_flexible": 100.0 * float(flex_n) / float(max(1, tot_n)),
            "pct_ceiling": 100.0 * float(ceil_n) / float(max(1, tot_n)),
            "mean_lambda": lam_sum / float(max(1, tot_n)),
        }
