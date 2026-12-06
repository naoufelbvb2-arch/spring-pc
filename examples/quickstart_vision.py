"""Quickstart: Zero-Autograd Continual Vision MLP (Spring-PC v3.0 Dendritic)."""

from __future__ import annotations

import torch

from spring_pc import SpringPCVision, resolve_device, seed_everything


def main() -> None:
    seed_everything(42)
    device = resolve_device("auto")
    model = SpringPCVision.from_preset(
        "v3_dendritic",
        dims=(64, 32, 16, 4),
        backend="auto",
        seed=42,
        device=device,
    )

    # Synthetic 2-task orthogonal domain shift
    x_t1 = torch.zeros((16, 64), device=device)
    x_t1[:, :32] = torch.rand((16, 32), device=device)
    y_t1 = torch.randint(0, 4, (16,), device=device)

    x_t2 = torch.zeros((16, 64), device=device)
    x_t2[:, 32:] = torch.rand((16, 32), device=device)
    y_t2 = torch.randint(0, 4, (16,), device=device)

    for step in range(1, 6):
        diag = model.train_step(x_t1, y_t1)
        if step in (1, 5):
            print(
                f"[Task 1 step {step}] F={diag.free_energy_total:.4f} awake={model.awake_counts()}"
            )

    for step in range(1, 6):
        diag = model.train_step(x_t2, y_t2)
        if step in (1, 5):
            print(
                f"[Task 2 step {step}] F={diag.free_energy_total:.4f} awake={model.awake_counts()}"
            )

    print(
        f"Done on {device} | backend={model.backend.name} | "
        f"state={model.bytes_per_trainable_param:.1f} B/param"
    )


if __name__ == "__main__":
    main()
