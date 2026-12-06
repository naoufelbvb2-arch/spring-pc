"""Quickstart: Zero-Autograd 5.0 B/param Continual Causal Transformer (Spring-PC v4.0)."""

from __future__ import annotations

import torch

from spring_pc import SpringPCSeqLM, resolve_device, seed_everything


def main() -> None:
    seed_everything(42)
    device = resolve_device("auto")
    model = SpringPCSeqLM.from_preset(
        "v4_continual",
        vocab_size=97,
        seq_len=32,
        n_blocks=2,
        d_model=64,
        n_heads=4,
        d_ffn=128,
        backend="auto",
        use_fused_qkv=True,
        seed=42,
        device=device,
    )
    assert abs(model.bytes_per_trainable_param - 5.0) < 1e-6

    x = torch.randint(0, 97, (4, 32), device=device)
    y = torch.randint(0, 97, (4, 32), device=device)

    ce_first = 0.0
    ce_last = 0.0
    for step in range(1, 11):
        m = model.train_step(x, y)
        if step == 1:
            ce_first = m.init_ce_nats
        ce_last = m.init_ce_nats

    prompt = torch.tensor([10, 20, 30, 40], dtype=torch.long, device=device)
    gen_ids = model.generate(prompt, max_new_tokens=16, temperature=0.8)
    print(
        f"Done on {device} | backend={model.backend.name} | "
        f"params={model.trainable_param_count:,} | state={model.bytes_per_trainable_param:.1f} B/p"
    )
    print(f"CE descent: {ce_first:.4f} -> {ce_last:.4f} nats | generated len={gen_ids.shape[1]}")


if __name__ == "__main__":
    main()
