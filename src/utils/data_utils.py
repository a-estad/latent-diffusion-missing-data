from typing import Tuple

import torch
from torchvision import datasets, transforms


def get_mnist_transform() -> transforms.Compose:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x + torch.rand(x.shape) / 255),
        transforms.Lambda(lambda x: (x - 0.5) * 2.0),
        transforms.Lambda(lambda x: x.flatten())
    ])
    return transform


def apply_missing_mechanism(data: torch.Tensor, mechanism: str, missing_rate: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply missing data mechanism to generate mask."""
    if missing_rate < 0.0 or missing_rate > 1.0:
        raise ValueError("missing_rate must be between 0 and 1.")
    if mechanism == "none":
        return data, torch.ones_like(data)
    elif mechanism == "mcar":
        mask = (torch.rand_like(data) > missing_rate).float()
        return data * mask, mask
    else:
        raise ValueError(f"Unknown mechanism: {mechanism}")


def load_mnist_train(data_path: str, subset_size: int|None = None) -> torch.utils.data.Dataset:
    transform = get_mnist_transform()
    train_data = datasets.MNIST(data_path, train=True, download=True, transform=transform)
    if subset_size is not None:
        subset_indices = torch.randperm(len(train_data), dtype=torch.int64).tolist()[:subset_size]
        train_data = torch.utils.data.Subset(train_data, subset_indices)
    return train_data


def load_mnist_test(data_path: str, subset_size: int|None = None) -> torch.utils.data.Dataset:
    transform = get_mnist_transform()
    test_data = datasets.MNIST(data_path, train=False, download=True, transform=transform)
    if subset_size is not None:
        subset_indices = torch.randperm(len(test_data), dtype=torch.int64).tolist()[:subset_size]
        test_data = torch.utils.data.Subset(test_data, subset_indices)
    return test_data


def load_train_data(data_path: str, subset_size: int|None = None) -> torch.utils.data.Dataset:
    return load_mnist_train(data_path, subset_size=subset_size)


def load_test_data(data_path: str, subset_size: int|None = None) -> torch.utils.data.Dataset:
    return load_mnist_test(data_path, subset_size=subset_size)
