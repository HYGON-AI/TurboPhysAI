"""The padding wrapper must respect the caller's DataLoader settings."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from turbo_physai.optimizations.models.alpamayo2 import padding_crop


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_padding_wrapper_respects_worker_count_supplied_by_trainer(workers):
    trainer = SimpleNamespace(args=SimpleNamespace(dataloader_num_workers=workers))
    dataset = TensorDataset(torch.arange(4))

    def build(current):
        return DataLoader(dataset, batch_size=1, num_workers=current.args.dataloader_num_workers)

    loader = padding_crop.train_dataloader_wrapper(build, {"trim_train_padding_multiple": 0})(trainer)
    assert loader.num_workers == workers
    assert trainer.args.dataloader_num_workers == workers
