"""Quickstart: Compare Spring-PC Compute Backends (Phase B Kernel Microbenchmark)."""

from __future__ import annotations

import argparse

from spring_pc.benchmarks import configure_strict_fp32_determinism, run_kernel_microbenchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Spring-PC Phase B backend microbenchmark")
    parser.add_argument("--n-params", type=int, default=65_536, help="Number of parameters")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=10, help="Timed iterations")
    parser.add_argument("--device", type=str, default="auto", help="Target device (auto|cpu|cuda)")
    args = parser.parse_args()

    env = configure_strict_fp32_determinism()
    print(
        f"Host: {env['hardware_device']} | PyTorch {env['torch_version']} | "
        f"Triton={env['triton_version']} | auto_backend={env['resolved_auto_backend']}"
    )
    res = run_kernel_microbenchmark(
        n_params=args.n_params,
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
        include_adamw=True,
    )
    print(f"\n{'Kernel':32s} | {'B/p':>5s} | {'ms/step':>9s} | {'Eff GB/s':>9s} | {'vs Eager':>8s}")
    print("-" * 75)
    for name, row in res["kernels"].items():
        print(
            f"{name:32s} | {row['bytes_per_param']:5.1f} | {row['ms_per_step']:9.4f} | "
            f"{row['effective_gb_s']:9.2f} | {row['speedup_vs_eager']:7.2f}x"
        )


if __name__ == "__main__":
    main()
