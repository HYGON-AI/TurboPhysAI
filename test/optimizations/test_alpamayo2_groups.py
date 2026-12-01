from types import SimpleNamespace

from turbo_physai.optimizations.models.alpamayo2 import padding_crop


def test_padding_wrapper_preserves_requested_worker_count():
    trainer = SimpleNamespace(args=SimpleNamespace(dataloader_num_workers=4))
    loader = padding_crop.train_dataloader_wrapper(lambda obj: obj.args.dataloader_num_workers, {})
    assert loader(trainer) == 4
    assert trainer.args.dataloader_num_workers == 4
