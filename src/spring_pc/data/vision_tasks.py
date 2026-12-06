"""Unified Vision continual-learning task generators (Permuted/Split MNIST & Split-FashionMNIST)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torchvision.datasets import MNIST, FashionMNIST

from spring_pc.config.vision import InputNormType, VisionBenchmarkName
from spring_pc.utils.seeding import make_generator, resolve_device

MNIST_STANDARDIZE_MEAN: float = 0.1307
MNIST_STANDARDIZE_STD: float = 0.3081
MNIST_NUM_PIXELS: int = 784
MNIST_NUM_CLASSES: int = 10

SPLIT_CLASS_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
)


@dataclass(frozen=True)
class TaskDataset:
    """In-memory deterministic task split with flattened input tensors ``[N, 784]``."""

    task_id: int
    name: str
    train_x: Tensor
    train_y: Tensor
    test_x: Tensor
    test_y: Tensor
    active_classes: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)


@torch.no_grad()
def normalize_pixels(raw_pixels: Tensor, mode: InputNormType = "zero_preserving") -> Tensor:
    """Normalize raw uint8/float image tensors ``[N, ...]`` to flattened ``[N, 784]``."""
    flat = raw_pixels.reshape(raw_pixels.shape[0], -1).to(dtype=torch.float32) / 255.0
    if mode == "zero_preserving":
        return flat
    if mode == "standardize":
        return (flat - MNIST_STANDARDIZE_MEAN) / MNIST_STANDARDIZE_STD
    raise ValueError(f"Unsupported input_norm mode: {mode!r}")


@torch.no_grad()
def _load_torchvision_pair(
    dataset_cls: type[MNIST] | type[FashionMNIST],
    data_dir: str | Path,
    input_norm: InputNormType = "zero_preserving",
    *,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    root = str(Path(data_dir))
    train_ds = dataset_cls(root=root, train=True, download=True)
    test_ds = dataset_cls(root=root, train=False, download=True)

    train_x = normalize_pixels(train_ds.data, input_norm)
    train_y = train_ds.targets.to(dtype=torch.long)
    test_x = normalize_pixels(test_ds.data, input_norm)
    test_y = test_ds.targets.to(dtype=torch.long)

    if max_train_samples is not None:
        train_x = train_x[:max_train_samples]
        train_y = train_y[:max_train_samples]
    if max_test_samples is not None:
        test_x = test_x[:max_test_samples]
        test_y = test_y[:max_test_samples]

    return train_x, train_y, test_x, test_y


@torch.no_grad()
def load_raw_mnist_tensors(
    data_dir: str | Path,
    input_norm: InputNormType = "zero_preserving",
    *,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Load and normalize MNIST train/test tensors into memory once."""
    return _load_torchvision_pair(
        MNIST,
        data_dir,
        input_norm,
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
    )


@torch.no_grad()
def load_raw_fashion_mnist_tensors(
    data_dir: str | Path,
    input_norm: InputNormType = "zero_preserving",
    *,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Load and normalize FashionMNIST train/test tensors into memory once."""
    return _load_torchvision_pair(
        FashionMNIST,
        data_dir,
        input_norm,
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
    )


@torch.no_grad()
def build_permuted_mnist_tasks(
    num_tasks: int,
    *,
    data_dir: str | Path = "data",
    input_norm: InputNormType = "zero_preserving",
    permutation_seed: int = 10_000,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    raw_tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> list[TaskDataset]:
    """Generate ``num_tasks`` Permuted-MNIST tasks (Task 0 is identity permutation)."""
    if num_tasks < 1:
        raise ValueError(f"num_tasks must be >= 1, got {num_tasks}")

    train_x, train_y, test_x, test_y = (
        raw_tensors
        if raw_tensors is not None
        else load_raw_mnist_tensors(
            data_dir,
            input_norm,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
        )
    )
    num_features = int(train_x.shape[1])
    tasks: list[TaskDataset] = []
    for task_id in range(num_tasks):
        if task_id == 0:
            perm = torch.arange(num_features, dtype=torch.long)
        else:
            perm = torch.randperm(
                num_features, generator=make_generator(permutation_seed + task_id)
            )
        tasks.append(
            TaskDataset(
                task_id=task_id,
                name=f"PermutedMNIST_T{task_id + 1}",
                train_x=train_x[:, perm].contiguous(),
                train_y=train_y.clone(),
                test_x=test_x[:, perm].contiguous(),
                test_y=test_y.clone(),
                active_classes=tuple(range(MNIST_NUM_CLASSES)),
            )
        )
    return tasks


@torch.no_grad()
def _build_split_tasks(
    prefix: str,
    raw_tensors: tuple[Tensor, Tensor, Tensor, Tensor],
    num_tasks: int,
) -> list[TaskDataset]:
    if not (1 <= num_tasks <= len(SPLIT_CLASS_PAIRS)):
        raise ValueError(f"{prefix} num_tasks must be in 1..5, got {num_tasks}")
    train_x, train_y, test_x, test_y = raw_tensors
    tasks: list[TaskDataset] = []
    for task_id in range(num_tasks):
        c0, c1 = SPLIT_CLASS_PAIRS[task_id]
        tr_m = (train_y == c0) | (train_y == c1)
        te_m = (test_y == c0) | (test_y == c1)
        tasks.append(
            TaskDataset(
                task_id=task_id,
                name=f"{prefix}_T{task_id + 1}_{c0}_{c1}",
                train_x=train_x[tr_m].contiguous(),
                train_y=train_y[tr_m].contiguous(),
                test_x=test_x[te_m].contiguous(),
                test_y=test_y[te_m].contiguous(),
                active_classes=(c0, c1),
            )
        )
    return tasks


@torch.no_grad()
def build_split_mnist_tasks(
    num_tasks: int = 5,
    *,
    data_dir: str | Path = "data",
    input_norm: InputNormType = "zero_preserving",
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    raw_tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> list[TaskDataset]:
    """Generate 5-task sequential Split-MNIST ({0,1}..{8,9}) sharing a 10-way trunk."""
    tensors = (
        raw_tensors
        if raw_tensors is not None
        else load_raw_mnist_tensors(
            data_dir,
            input_norm,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
        )
    )
    return _build_split_tasks("SplitMNIST", tensors, num_tasks)


@torch.no_grad()
def build_split_fashion_mnist_tasks(
    num_tasks: int = 5,
    *,
    data_dir: str | Path = "data",
    input_norm: InputNormType = "zero_preserving",
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    raw_tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> list[TaskDataset]:
    """Generate 5-task sequential Split-FashionMNIST ({0,1}..{8,9}) sharing a 10-way trunk."""
    tensors = (
        raw_tensors
        if raw_tensors is not None
        else load_raw_fashion_mnist_tensors(
            data_dir,
            input_norm,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
        )
    )
    return _build_split_tasks("SplitFashionMNIST", tensors, num_tasks)


@torch.no_grad()
def build_vision_benchmark_tasks(
    benchmark: VisionBenchmarkName,
    num_tasks: int,
    *,
    data_dir: str | Path = "data",
    input_norm: InputNormType = "zero_preserving",
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    raw_tensors: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
) -> list[TaskDataset]:
    """Dispatch helper building Permuted-MNIST, Split-MNIST, or Split-FashionMNIST."""
    if benchmark == "permuted_mnist":
        return build_permuted_mnist_tasks(
            num_tasks,
            data_dir=data_dir,
            input_norm=input_norm,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
            raw_tensors=raw_tensors,
        )
    if benchmark == "split_mnist":
        return build_split_mnist_tasks(
            num_tasks,
            data_dir=data_dir,
            input_norm=input_norm,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
            raw_tensors=raw_tensors,
        )
    if benchmark == "split_fashion_mnist":
        return build_split_fashion_mnist_tasks(
            num_tasks,
            data_dir=data_dir,
            input_norm=input_norm,
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples,
            raw_tensors=raw_tensors,
        )
    raise ValueError(f"Unknown Vision benchmark: {benchmark!r}")


@torch.no_grad()
def iter_batches(
    x: Tensor,
    y: Tensor,
    batch_size: int,
    *,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield deterministic mini-batches ``(x_batch, y_batch)`` without autograd overhead."""
    n = int(x.shape[0])
    torch_device = resolve_device(device)
    if shuffle:
        if generator is not None and generator.device.type != "cpu":
            indices = torch.randperm(n, generator=generator, device=generator.device)
        else:
            indices = torch.randperm(n, generator=generator)
        if indices.device != x.device:
            indices = indices.to(x.device)
        for start in range(0, n, batch_size):
            idx = indices[start : start + batch_size]
            xb = x[idx]
            yb = y[idx]
            yield (
                xb if xb.device == torch_device else xb.to(torch_device),
                yb if yb.device == torch_device else yb.to(torch_device),
            )
    else:
        for start in range(0, n, batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            yield (
                xb if xb.device == torch_device else xb.to(torch_device),
                yb if yb.device == torch_device else yb.to(torch_device),
            )
