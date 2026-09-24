from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, Tuple
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from models.create_model import create_model
FORMAL_BATCH_SIZE = 32

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    classes: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    dataset_class: type
DATASET_SPECS: Dict[str, DatasetSpec] = {'CIFAR10': DatasetSpec('CIFAR10', 10, (0.4914, 0.4822, 0.4465), (0.247, 0.2435, 0.2616), datasets.CIFAR10), 'CIFAR100': DatasetSpec('CIFAR100', 100, (0.507, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), datasets.CIFAR100)}

def dataset_spec(name: str) -> DatasetSpec:
    try:
        return DATASET_SPECS[name]
    except KeyError as error:
        raise ValueError(f'unsupported formal dataset: {name}') from error

def build_test_loader(dataset_name: str, data_path: str, batch_size: int=FORMAL_BATCH_SIZE) -> DataLoader:
    spec = dataset_spec(dataset_name)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)])
    dataset = spec.dataset_class(data_path, train=False, download=False, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

def fixed_test_batches(loader: DataLoader, num_batches: int) -> Iterator[Tuple[int, int, int, torch.Tensor, torch.Tensor]]:
    if num_batches <= 0:
        raise ValueError('num_batches must be positive')
    yielded = 0
    for (batch_index, (images, targets)) in enumerate(loader):
        if batch_index >= num_batches:
            break
        sample_start = batch_index * loader.batch_size
        sample_end = sample_start + images.shape[0] - 1
        yield (batch_index, sample_start, sample_end, images, targets)
        yielded += 1
    if yielded != num_batches:
        raise RuntimeError(f'requested {num_batches} batches but dataset supplied {yielded}')

def model_args(model_name: str, heads: int=12) -> SimpleNamespace:
    return SimpleNamespace(model=model_name, sd=0.1, is_SPT=False, is_LSA=False, heads=heads, )

def assert_state_dict_compatible(model: nn.Module, state_dict: dict) -> None:
    expected = model.state_dict()
    expected_keys = set(expected)
    actual_keys = set(state_dict)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    shape_mismatches = [(key, tuple(expected[key].shape), tuple(state_dict[key].shape)) for key in sorted(expected_keys & actual_keys) if expected[key].shape != state_dict[key].shape]
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(f'state-dict compatibility assertion failed: missing={missing}, unexpected={unexpected}, shape_mismatches={shape_mismatches}')

def strict_load(model: nn.Module, state_dict: dict) -> None:
    assert_state_dict_compatible(model, state_dict)
    model.load_state_dict(state_dict, strict=True)
