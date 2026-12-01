# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only contracts for opt-in training padding cropping.

Oracles are installed HF Trainer/DataLoader, HF get_rope_index, the two-layer
HF decoder/checkpoint implementation, Turbo text_region/flash_metadata_wrapper
and the recipe next-token loss. Only vendor FA is replaced by CPU SDPA math.
No proposed crop implementation is reproduced as a reference.
"""

import copy
import importlib.util
import os
from pathlib import Path
import pickle
import sys
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from transformers import Trainer
from transformers.models.qwen3_vl import modeling_qwen3_vl as hf
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

from alpamayo2_sft.models.trainable_alpamayo2_super import TrainableAlpamayo2Super
from alpamayo2_sft.trainer import Alpamayo2SuperTrainer
from alpamayo2_super.models.utils import compute_next_token_loss
from turbo_physai.optimizations.models.alpamayo2 import loss_only_lm_head, qwen_regions as regions


HERE = Path(__file__).resolve().parent
PROTOTYPE_PATH = os.environ.get("ALPA_PADDING_CROP_CANDIDATE_PATH")
if PROTOTYPE_PATH:
    # Explicit prototype only. Never replace the canonical installed module;
    # a spawned worker loads this same private module from its inherited env.
    NAME = "_alpa_padding_crop_prototype"
    SPEC = importlib.util.spec_from_file_location(NAME, Path(PROTOTYPE_PATH))
    candidate = importlib.util.module_from_spec(SPEC)
    sys.modules[NAME] = candidate
    SPEC.loader.exec_module(candidate)
else:
    from turbo_physai.optimizations.models.alpamayo2 import padding_crop as candidate


@pytest.fixture(autouse=True)
def cpu_only():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch._dynamo.reset()
    yield
    assert not torch.cuda.is_initialized(), "CPU suite must not initialize HIP/CUDA"
    torch.set_num_threads(previous)


class TinyDataset(Dataset):
    """Top-level class also imports this module before collator unpickle in spawn."""
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return index


class BatchCollator:
    def __init__(self, batch):
        self.batch = batch
        self.calls = 0

    def __call__(self, samples):
        self.calls += 1
        return self.batch


class IdentityAccelerator:
    def prepare(self, loader):
        self.prepared = loader
        return loader


def batch_with_leftpad(length=6144, pads=(697,)):
    batch = len(pads)
    ids = torch.zeros(batch, length, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.zeros(batch, length, dtype=torch.bool)
    for row, pad in enumerate(pads):
        assert length - pad >= 10
        ids[row, pad:] = torch.arange(length - pad) % 12 + 3
        # A real vision-start marker followed by 4 merged image tokens.
        ids[row, pad + 1:pad + 6] = torch.tensor([27, 29, 29, 29, 29])
        mask[row, pad:] = 1
        labels[row, -3:] = True
    return {
        "tokenized_data": {
            "input_ids": ids, "attention_mask": mask,
            "pixel_values": torch.arange(batch * 16, dtype=torch.float32).reshape(-1, 8),
            "image_grid_thw": torch.tensor([[1, 4, 4]] * batch),
        },
        "traj_data": {"ego_history_xyz": torch.zeros(batch, 2, 3)},
        "labels_mask": labels,
    }


def make_trainer(batch):
    # Use actual classes/methods, bypassing only expensive Trainer/model setup.
    trainer = Alpamayo2SuperTrainer.__new__(Alpamayo2SuperTrainer)
    trainer.model = TrainableAlpamayo2Super.__new__(TrainableAlpamayo2Super)
    torch.nn.Module.__init__(trainer.model)
    trainer.model.training_stage = "vlm"
    trainer.model.config = SimpleNamespace(padding_side="left")
    trainer.model.vlm = torch.nn.Module()
    trainer.model.vlm.config = SimpleNamespace(model_type="qwen3_vl", use_cache=False)
    trainer.model.train()
    trainer.args = SimpleNamespace(
        dataloader_num_workers=1, dataloader_persistent_workers=False,
        dataloader_pin_memory=False, dataloader_drop_last=False,
        dataloader_prefetch_factor=2, remove_unused_columns=False,
        group_by_length=False, process_index=0, past_index=-1,
    )
    trainer.data_collator = BatchCollator(batch)
    trainer.train_dataset = TinyDataset()
    trainer._train_batch_size = 1
    trainer.accelerator = IdentityAccelerator()
    trainer.compute_loss_func = None
    trainer.label_smoother = None
    trainer.is_in_train = True
    trainer.compute_loss = MethodType(Trainer.compute_loss, trainer)
    return trainer


def loader_for(trainer, multiple=128, original=Trainer.get_train_dataloader):
    return candidate.train_dataloader_wrapper(
        original, {"trim_train_padding_multiple": multiple})(trainer)


def collate(batch, multiple=128):
    trainer = make_trainer(batch)
    loader = loader_for(trainer, multiple)
    return loader.collate_fn([0]), trainer, loader


@pytest.mark.parametrize("multiple", [0, None])
def test_disabled_keeps_original_collator_and_loader_settings(multiple):
    raw = batch_with_leftpad()
    trainer = make_trainer(raw)
    original_collator = trainer.data_collator
    args_before = vars(trainer.args).copy()
    loader = loader_for(trainer, multiple)
    assert loader is trainer.accelerator.prepared
    assert loader.collate_fn is original_collator
    assert loader.num_workers == 1 and loader.persistent_workers is False
    assert trainer.data_collator is original_collator
    assert vars(trainer.args) == args_before
    assert loader.collate_fn([0]) is raw


def test_default_without_option_is_unchanged():
    raw = batch_with_leftpad()
    trainer = make_trainer(raw)
    result = candidate.train_dataloader_wrapper(Trainer.get_train_dataloader, {})(trainer)
    assert result.collate_fn is trainer.data_collator
    assert result.collate_fn([0]) is raw


def test_training_loader_before_model_train_crops_without_changing_model_mode():
    # from_pretrained leaves the model in eval. HF builds the training loader
    # before _inner_training_loop calls model.train(); is_in_train is already True.
    raw = batch_with_leftpad()
    trainer = make_trainer(raw)
    trainer.model.eval()
    assert trainer.is_in_train is True and trainer.model.training is False
    old_collator = trainer.data_collator
    loader = loader_for(trainer, original=Trainer.get_train_dataloader)
    output = loader.collate_fn([0])
    assert trainer.model.training is False
    assert trainer.data_collator is old_collator
    assert output["labels_mask"].shape[-1] == 5504, "RED: training-loader eligibility depends on later model.train()"


@pytest.mark.parametrize("bad", [-1, True, 1.5, "128"])
def test_invalid_trim_option_is_rejected_before_mutation(bad):
    trainer = make_trainer(batch_with_leftpad())
    before = vars(trainer.args).copy()
    old_collator = trainer.data_collator
    with pytest.raises(ValueError, match="trim_train_padding_multiple"):
        loader_for(trainer, bad)
    assert trainer.data_collator is old_collator and vars(trainer.args) == before


def test_actual_6144_contract_crops_640_without_mutating_original_objects():
    raw = batch_with_leftpad()
    ids_before = raw["tokenized_data"]["input_ids"].clone()
    output, trainer, loader = collate(raw)
    assert loader is trainer.accelerator.prepared
    assert trainer.data_collator.batch is raw
    assert trainer.data_collator.calls == 1
    assert output["tokenized_data"]["input_ids"].shape == (1, 5504), "RED: no CPU prefix crop"
    assert output is not raw and output["tokenized_data"] is not raw["tokenized_data"]
    for key in ("input_ids", "attention_mask"):
        torch.testing.assert_close(output["tokenized_data"][key], raw["tokenized_data"][key][:, 640:])
    torch.testing.assert_close(output["labels_mask"], raw["labels_mask"][:, 640:])
    torch.testing.assert_close(raw["tokenized_data"]["input_ids"], ids_before)
    assert output["tokenized_data"]["attention_mask"][0].nonzero()[0].item() == 57
    assert output["tokenized_data"]["attention_mask"].sum().item() == 5447
    for key in ("pixel_values", "image_grid_thw"):
        assert output["tokenized_data"][key] is raw["tokenized_data"][key]
    assert output["traj_data"] is raw["traj_data"]
    assert set(output) == set(raw) and set(output["tokenized_data"]) == set(raw["tokenized_data"])


def test_per_batch_and_common_batch_prefix_are_not_cached_from_first_call():
    raw = batch_with_leftpad(512, (145, 273))
    trainer = make_trainer(raw)
    loader = loader_for(trainer)
    first = loader.collate_fn([0])
    trainer.data_collator.batch = batch_with_leftpad(512, (273, 401))
    second = loader.collate_fn([0])
    assert first["labels_mask"].shape == (2, 384), "RED: common prefix must crop128"
    assert second["labels_mask"].shape == (2, 256), "RED: recompute crop256 per batch"


@pytest.mark.parametrize("case", ["rightpad", "internal_zero", "nonbinary", "allpad",
    "short_prefix", "supervised_removed", "supervised_at_crop"])
def test_ineligible_batch_preserves_original_object(case):
    raw = batch_with_leftpad(384, (145,))
    tok = raw["tokenized_data"]
    if case == "rightpad":
        tok["attention_mask"] = tok["attention_mask"].flip(-1)
    elif case == "internal_zero":
        tok["attention_mask"][0, 200] = 0
    elif case == "nonbinary":
        tok["attention_mask"][0, 200] = 2
    elif case == "allpad":
        tok["attention_mask"].zero_()
    elif case == "short_prefix":
        raw = batch_with_leftpad(384, (17,))
    elif case == "supervised_removed":
        raw["labels_mask"][0, 64] = True
    elif case == "supervised_at_crop":
        raw["labels_mask"][0, 128] = True
    output, _, _ = collate(raw)
    assert output is raw


def test_original_exception_restores_args_and_collator():
    trainer = make_trainer(batch_with_leftpad())
    old_collator, old_args = trainer.data_collator, vars(trainer.args).copy()
    observed = []
    def raises(current):
        observed.append((current.args.dataloader_num_workers, current.data_collator))
        raise RuntimeError("original loader failure")
    with pytest.raises(RuntimeError, match="original loader failure"):
        loader_for(trainer, original=raises)
    assert trainer.data_collator is old_collator and vars(trainer.args) == old_args
    assert observed[0][0] == 1
    assert observed[0][1] is not old_collator, "RED: enabled temporary CPU callable absent"


def test_train_only_object_does_not_change_later_eval_collator():
    trainer = make_trainer(batch_with_leftpad())
    original = trainer.data_collator
    loader = loader_for(trainer)
    assert trainer.data_collator is original
    assert original([0])["labels_mask"].shape[-1] == 6144
    assert loader.collate_fn([0])["labels_mask"].shape[-1] == 5504, "RED: train object not cropped"


def test_pickle_and_real_spawn_worker_keep_cpu_contract():
    raw = batch_with_leftpad(384, (145,))
    trainer = make_trainer(raw)
    loader = loader_for(trainer)
    cloned = pickle.loads(pickle.dumps(loader.collate_fn))
    cloned_batch = cloned([0])
    loader.multiprocessing_context = "spawn"
    iterator = iter(loader)
    worker_batch = next(iterator)
    del iterator
    assert all(value.device.type == "cpu" for value in worker_batch["tokenized_data"].values())
    assert cloned_batch["labels_mask"].shape[-1] == 256, "RED: pickled CPU callable not cropped"
    assert worker_batch["labels_mask"].shape[-1] == 256


def test_real_collator_with_real_left_padding_tokenizer_then_train_wrapper(monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from alpamayo2_sft import processor
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, **{f"t{i}": i for i in range(2, 32)}},
                                 unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    tokenizer.padding_side = "left"
    real = processor.Alpamayo2SuperCollator.__new__(processor.Alpamayo2SuperCollator)
    real.max_length, real.pad_to_fixed_length = 384, True
    real.data_processor = SimpleNamespace(processor=SimpleNamespace(tokenizer=tokenizer))
    # Label selection is orthogonal to cropping; the production collator and
    # real HF tokenizer padding remain unmodified. Label only the final tokens.
    monkeypatch.setattr(processor, "get_assistant_mask", lambda tokenizer, tokens:
                        torch.arange(tokens.numel()) >= tokens.numel() - 3)
    sample = {"tokenized_data": {"input_ids": torch.full((1, 239), 3),
        "attention_mask": torch.ones(1, 239, dtype=torch.long),
        "pixel_values": torch.zeros(2, 8), "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "_label_components": ["future_traj"], "_generation_mode": False},
        "ego_history_xyz": torch.zeros(2, 3)}
    expected = real([sample])
    trainer = make_trainer(expected)
    trainer.data_collator = real
    result = loader_for(trainer).collate_fn([sample])
    assert expected["tokenized_data"]["attention_mask"][0].nonzero()[0].item() == 145
    assert result["labels_mask"].shape[-1] == 256, "RED: actual collator padded prefix retained"
    torch.testing.assert_close(result["tokenized_data"]["input_ids"], expected["tokenized_data"]["input_ids"][:, 128:])


def rope(tokens):
    owner = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2),
        image_token_id=29, video_token_id=28, vision_start_token_id=27))
    return hf.Qwen3VLModel.get_rope_index(owner, tokens["input_ids"], tokens["image_grid_thw"],
        None, attention_mask=tokens["attention_mask"])


def test_actual_hf_multimodal_rope_valid_positions_and_delta_contract():
    raw = batch_with_leftpad(384, (145, 173))
    output, _, _ = collate(raw)
    before, before_delta = rope(raw["tokenized_data"])
    after, after_delta = rope(output["tokenized_data"])
    for row in range(2):
        torch.testing.assert_close(after[:, row, output["tokenized_data"]["attention_mask"][row].bool()],
            before[:, row, raw["tokenized_data"]["attention_mask"][row].bool()], rtol=0, atol=0)
    # Delta is intentionally outside loss-only contract, NOT required equal.
    assert output["labels_mask"].shape[-1] == 256, "RED: real HF oracle passed; crop absent"
    torch.testing.assert_close(after_delta, before_delta + 128, rtol=0, atol=0)


def packed_math(q, k, v, attention_mask, query_length, is_causal, **kwargs):
    """Independent GQA SDPA with per-segment causal mask, including prefix K/V."""
    qf, kf, vf = (x.flatten(0, 1) for x in (q, k, v))
    qi, ki = torch.arange(qf.shape[0]), torch.arange(kf.shape[0])
    qs = torch.bucketize(qi, kwargs["cu_seq_lens_q"][1:], right=True)
    ks = torch.bucketize(ki, kwargs["cu_seq_lens_k"][1:], right=True)
    allowed = (qs[:, None] == ks[None, :]) & (qi[:, None] >= ki[None, :])
    result = F.scaled_dot_product_attention(qf.transpose(0, 1)[None], kf.transpose(0, 1)[None],
        vf.transpose(0, 1)[None], attn_mask=allowed[None, None], dropout_p=0.0,
        scale=kwargs.get("softmax_scale"), enable_gqa=True)
    return result[0].transpose(0, 1).reshape(q.shape)


ATTENTION = regions.flash_metadata_wrapper(packed_math, {})


def install_cpu_attention(monkeypatch):
    def adapter(module, q, k, v, attention_mask, dropout=0.0, scaling=None, **kwargs):
        result = ATTENTION(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None,
            q.shape[-2], True, softmax_scale=scaling, _alpamayo_fa_metadata=kwargs["_alpamayo_fa_metadata"])
        return result, None
    monkeypatch.setattr(hf, "eager_attention_forward", adapter)


def make_text_pair():
    torch.manual_seed(17)
    config = Qwen3VLTextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]})
    config._attn_implementation = "eager"
    model = hf.Qwen3VLTextModel(config).double().train()
    model.gradient_checkpointing_enable({"use_reentrant": False, "preserve_rng_state": True})
    return model, copy.deepcopy(model)


def text_forward(model, batch, features, region):
    tokens = batch["tokenized_data"]
    positions, delta = rope(tokens)
    x = model.embed_tokens(tokens["input_ids"])
    x.retain_grad()
    model._alpamayo_compiled_region = region
    result = regions.text_forward_wrapper(hf.Qwen3VLTextModel.forward, {})(model,
        inputs_embeds=x, attention_mask=tokens["attention_mask"], position_ids=positions,
        use_cache=False, visual_pos_masks=tokens["input_ids"] == 29,
        deepstack_visual_embeds=features)
    return result.last_hidden_state, x


@pytest.mark.parametrize("pads,fullgraph", [((17,), False), ((17, 25), False), ((17, 25), True)])
def test_actual_two_layer_checkpoint_text_loss_and_all_valid_gradients(monkeypatch, pads, fullgraph):
    install_cpu_attention(monkeypatch)
    raw = batch_with_leftpad(48, pads)
    output, _, _ = collate(raw, 8)
    reference, optimized = make_text_pair()
    initial_weights = {n: p.detach().clone() for n, p in reference.named_parameters()}
    ref_features = [torch.randn(4 * len(pads), 32, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    opt_features = [x.detach().clone().requires_grad_() for x in ref_features]
    head = torch.nn.Linear(32, 32, bias=False).double()
    other_head = copy.deepcopy(head)
    graphs = []
    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward
    opt_region = torch.compile(regions.text_region, backend=backend, fullgraph=True, dynamic=True) if fullgraph else regions.text_region
    expected, ref_x = text_forward(reference, raw, ref_features, regions.text_region)
    actual, opt_x = text_forward(optimized, output, opt_features, opt_region)
    ref_mask = raw["tokenized_data"]["attention_mask"].bool()
    opt_mask = output["tokenized_data"]["attention_mask"].bool()
    torch.testing.assert_close(actual[opt_mask], expected[ref_mask], rtol=2e-10, atol=2e-11)
    ref_labels = torch.where(raw["labels_mask"], raw["tokenized_data"]["input_ids"], -100)
    opt_labels = torch.where(output["labels_mask"], output["tokenized_data"]["input_ids"], -100)
    ref_loss = compute_next_token_loss(head(expected), ref_labels, raw["labels_mask"])
    opt_loss = compute_next_token_loss(other_head(actual), opt_labels, output["labels_mask"])
    torch.testing.assert_close(opt_loss, ref_loss, rtol=2e-10, atol=2e-11)
    ref_loss.backward()
    opt_loss.backward()
    torch.testing.assert_close(opt_x.grad[opt_mask], ref_x.grad[ref_mask], rtol=2e-8, atol=2e-9)
    assert torch.count_nonzero(ref_x.grad[~ref_mask]) == 0
    # Early valid tokens have no direct labels: this verifies causal prefix K/V
    # dependencies were retained, rather than comparing two suffix-only fakes.
    assert ref_x.grad[0, pads[0]:pads[0]+6].abs().sum() > 1e-10
    for (name, p), (other, q) in zip(reference.named_parameters(), optimized.named_parameters()):
        assert name == other and p.grad is not None and q.grad is not None
        torch.testing.assert_close(q.grad, p.grad, rtol=2e-8, atol=2e-9, msg=name)
        torch.testing.assert_close(p.detach(), initial_weights[name], rtol=0, atol=0)
        torch.testing.assert_close(q.detach(), initial_weights[name], rtol=0, atol=0)
    torch.testing.assert_close(other_head.weight.grad, head.weight.grad, rtol=2e-8, atol=2e-9)
    for a, b in zip(ref_features, opt_features):
        torch.testing.assert_close(b.grad, a.grad, rtol=2e-8, atol=2e-9)
    if fullgraph:
        assert len(graphs) == 1
        assert sum("tag_activation_checkpoint" in str(n.target) for n in graphs[0].graph.nodes) == 2
    assert output["labels_mask"].shape[-1] == 32, "RED: real loss/grad oracle passed; CPU crop absent"


def test_two_forwards_different_crop_before_checkpoint_backward(monkeypatch):
    install_cpu_attention(monkeypatch)
    reference, optimized = make_text_pair()
    head = torch.nn.Linear(32, 32, bias=False).double()
    other_head = copy.deepcopy(head)
    trainer = make_trainer(batch_with_leftpad(48, (17,)))
    loader = loader_for(trainer, 8)
    expected_losses, actual_losses, observed_lengths = [], [], []
    for pad in (17, 25):
        raw = batch_with_leftpad(48, (pad,))
        trainer.data_collator.batch = raw
        output = loader.collate_fn([0])
        observed_lengths.append(output["labels_mask"].shape[-1])
        a = [torch.randn(4, 32, dtype=torch.float64, requires_grad=True) for _ in range(2)]
        b = [x.detach().clone().requires_grad_() for x in a]
        expected, _ = text_forward(reference, raw, a, regions.text_region)
        actual, _ = text_forward(optimized, output, b, regions.text_region)
        lm = raw["labels_mask"]
        om = output["labels_mask"]
        expected_losses.append(compute_next_token_loss(head(expected),
            torch.where(lm, raw["tokenized_data"]["input_ids"], -100), lm))
        actual_losses.append(compute_next_token_loss(other_head(actual),
            torch.where(om, output["tokenized_data"]["input_ids"], -100), om))
    torch.testing.assert_close(torch.stack(actual_losses), torch.stack(expected_losses), rtol=2e-10, atol=2e-11)
    sum(expected_losses).backward()
    sum(actual_losses).backward()
    for (name, a), (_, b) in zip(reference.named_parameters(), optimized.named_parameters()):
        assert a.grad is not None and b.grad is not None
        torch.testing.assert_close(b.grad, a.grad, rtol=2e-8, atol=2e-9, msg=name)
    torch.testing.assert_close(other_head.weight.grad, head.weight.grad, rtol=2e-8, atol=2e-9)
    assert observed_lengths == [32, 24], "RED: no distinct per-call crop metadata"


class RecordingVLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_vl", use_cache=False)
        self.keeps = []

    def forward(self, input_ids, logits_to_keep, use_cache, **kwargs):
        assert use_cache is False
        self.keeps.append(logits_to_keep)
        return SimpleNamespace(logits=F.one_hot(input_ids[:, -logits_to_keep:], 32).double())


def test_actual_production_loss_only_wrapper_still_requests_133_rows(monkeypatch):
    from alpamayo2_sft.models import trainable_alpamayo2_super as recipe_model
    # Trajectory encoding is unchanged and outside this crop contract. Keep
    # the actual production loss-only wrapper and actual recipe loss function.
    monkeypatch.setattr(recipe_model, "fuse_traj_tokens", lambda h, f, ids, data, config: ids)
    raw = batch_with_leftpad()
    raw["labels_mask"].zero_()
    raw["labels_mask"][:, -132:] = True
    trainer = make_trainer(raw)
    trainer.model.vlm = RecordingVLM()
    trainer.model.history_traj_tokenizer = None
    trainer.model.future_traj_tokenizer = None
    trainer.model.config.traj_ids = {"future_id0": 40, "future_start": 51, "future_end": 52}
    trainer.model.config.future_vocab_size = 10
    trainer.model.config.loss_weights = {"future_traj": 1.0, "others": 1.0}
    trainer.model.config.logit_cap = 0.0
    output = loader_for(trainer).collate_fn([0])
    def forbidden(*a, **kw):
        raise AssertionError("expected actual loss-only path")
    forward = loss_only_lm_head.forward_wrapper(forbidden, {})
    expected = forward(trainer.model, **raw)
    actual = forward(trainer.model, **output)
    assert trainer.model.vlm.keeps == [133, 133]
    assert expected.logits is None and actual.logits is None
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    assert output["labels_mask"].shape[-1] == 5504, "RED: production keep133 oracle passed; crop absent"
