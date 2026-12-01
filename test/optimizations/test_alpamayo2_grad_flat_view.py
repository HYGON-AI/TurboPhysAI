"""CPU oracle tests against the installed, pinned DeepSpeed implementation.

No engine, distributed process group, HCU/GPU, or native compilation is used.
The Stage-1 no-op failed four cat-elimination assertions before implementation.
"""

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch._utils import _flatten_dense_tensors
from torch.utils._python_dispatch import TorchDispatchMode
import deepspeed.runtime.zero.stage3 as stage3


HERE = Path(__file__).resolve().parent
if os.environ.get("ALPA_GRAD_FLAT_VIEW_CANDIDATE_PATH"):
    MODULE_PATH = Path(os.environ["ALPA_GRAD_FLAT_VIEW_CANDIDATE_PATH"])
else:
    package = importlib.util.find_spec("turbo_physai")
    if package is None or not package.submodule_search_locations:
        raise RuntimeError("TurboPhysAI package not found; set ALPA_GRAD_FLAT_VIEW_CANDIDATE_PATH")
    MODULE_PATH = Path(next(iter(package.submodule_search_locations))) / "optimizations/models/alpamayo2/grad_flat_view.py"
MANIFEST_PATH = Path(os.environ.get("ALPA_GRAD_FLAT_VIEW_SOURCE_MANIFEST",
                                    str(HERE / "alpamayo2_grad_flat_view_source_manifest.json")))
spec = importlib.util.spec_from_file_location("grad_flat_view_candidate", MODULE_PATH)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
DS = stage3.DeepSpeedZeroOptimizer_Stage3
ORIGINAL = DS._prepare_fp32_grad_for_sub_group
WRAPPED = candidate.prepare_fp32_grad_wrapper(ORIGINAL, {})


class CatCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.name == "aten::cat":
            self.count += 1
        return func(*args, **(kwargs or {}))


class Accelerator:
    def __init__(self, asynchronous=False):
        self.asynchronous = asynchronous
        self.stream = object()

    def is_synchronized_device(self):
        return not self.asynchronous

    def on_accelerator(self, tensor):
        return self.asynchronous

    def current_stream(self):
        return self.stream


class Fixture:
    """Only lifecycle context is synthetic; all tensor operations are real Torch."""
    def __init__(self, source_dtype=torch.bfloat16, master_dtype=torch.float32):
        self.backing = torch.arange(36, dtype=torch.float32).to(source_dtype).add_(1)
        # Both the owning pool and each subgroup begin at nonzero storage offsets.
        self.grad_partitions_flat_buffer = self.backing.narrow(0, 3, 30)
        # Actual Stage3/init_z3 use an int-keyed dict, unlike master groups.
        self.averaged_gradients = {
            0: [self.grad_partitions_flat_buffer.narrow(0, 2, 3),
                self.grad_partitions_flat_buffer.narrow(0, 5, 4)],
            1: [self.grad_partitions_flat_buffer.narrow(0, 14, 2),
                self.grad_partitions_flat_buffer.narrow(0, 16, 5)],
        }
        self.saved_views = [list(group) for group in self.averaged_gradients.values()]
        self.fp32_partitioned_groups_flat = [
            torch.nn.Parameter(torch.linspace(0.5, 1.5, 7, dtype=master_dtype))
            for _ in self.averaged_gradients
        ]
        self.fp16_groups = [
            [torch.nn.Parameter(torch.zeros_like(g)) for g in group]
            for group in self.averaged_gradients.values()
        ]
        for group in self.fp16_groups:
            for param in group:
                param.grad = torch.ones_like(param)
        self.flatten = _flatten_dense_tensors
        self.offload_optimizer = False
        self.swap_optimizer = False
        self.gradient_accumulation_steps = 1
        self.gradient_accumulation_dtype = source_dtype
        self.dtype = torch.bfloat16
        self.loss_scale = 8.0
        self.clip_grad = 0.25
        self.micro_step_id = 5
        self._epilogue_ran_this_backward = True
        self.events = []

    def _get_sub_group_process_group(self, subgroup):
        return ("synthetic-process-group", subgroup)

    def zero_grad(self, *args, **kwargs):
        self.events.append(("zero_grad", args, kwargs.copy()))
        return DS.zero_grad(self, *args, **kwargs)

    def _swappable_optimizer_subgroup(self, subgroup):
        return self.swap_optimizer


def run_prepare(method, optimizer, subgroup=0):
    with CatCounter() as counter:
        result = method(optimizer, subgroup)
    return result, counter.count


class GradFlatViewTests(unittest.TestCase):
    def setUp(self):
        self.accelerator = Accelerator()
        self.addCleanup(patch.stopall)
        patch.object(stage3, "get_accelerator", lambda: self.accelerator).start()
        patch.object(stage3.dist, "get_rank", lambda group=None: 0).start()
        patch.object(stage3, "see_memory_usage", lambda *args, **kwargs: None).start()

    def assert_equal_tensor(self, left, right):
        self.assertEqual(left.dtype, right.dtype)
        self.assertEqual(left.shape, right.shape)
        self.assertTrue(torch.equal(left, right), (left, right))

    def assert_same_result(self, oracle, subject, subgroup=0):
        self.assert_equal_tensor(oracle.backing, subject.backing)
        self.assert_equal_tensor(oracle.fp32_partitioned_groups_flat[subgroup].grad,
                                 subject.fp32_partitioned_groups_flat[subgroup].grad)
        self.assertEqual(oracle.events, subject.events)
        self.assertIsNone(subject.averaged_gradients[subgroup])
        self.assertEqual(subject.micro_step_id, 0)
        self.assertFalse(subject._epilogue_ran_this_backward)
        self.assertTrue(all(p.grad is None for group in subject.fp16_groups for p in group))

    def test_oracle_source_matches_captured_methods(self):
        manifest = json.loads(MANIFEST_PATH.read_text())
        source_path = Path(inspect.getsourcefile(stage3)).resolve()
        self.assertEqual(source_path, Path(stage3.__file__).resolve())
        self.assertEqual(source_path.parts[-4:], ("deepspeed", "runtime", "zero", "stage3.py"))
        self.assertEqual(hashlib.sha256(source_path.read_bytes()).hexdigest(), manifest["source_sha256"])
        self.assertEqual(DS.__module__, stage3.__name__)
        self.assertEqual(Path(inspect.getsourcefile(DS)).resolve(), source_path)
        self.assertIs(stage3._flatten_dense_tensors, _flatten_dense_tensors)

    def test_eligible_bf16_to_fp32_eliminates_cat_and_preserves_output(self):
        oracle, subject = Fixture(), Fixture()
        original_before = subject.backing.clone()
        result, original_cats = run_prepare(ORIGINAL, oracle)
        candidate_result, candidate_cats = run_prepare(WRAPPED, subject)
        self.assertIsNone(result)
        self.assertIsNone(candidate_result)
        self.assertEqual(original_cats, 1, "oracle must exercise a real BF16 cat")
        self.assert_same_result(oracle, subject)
        self.assert_equal_tensor(original_before, subject.backing)
        grad = subject.fp32_partitioned_groups_flat[0].grad
        self.assertEqual(grad.dtype, torch.float32)
        self.assertNotEqual(grad.untyped_storage().data_ptr(),
                            subject.backing.untyped_storage().data_ptr())
        self.assertEqual(candidate_cats, 0, "RED: eligible BF16 cat still present")

    def test_multisubgroup_nonzero_pool_and_subgroup_offsets(self):
        oracle, subject = Fixture(), Fixture()
        total_cats = 0
        self.assertGreater(subject.grad_partitions_flat_buffer.storage_offset(), 0)
        for subgroup in (1, 0):
            untouched = subject.saved_views[1 - subgroup][0].clone()
            run_prepare(ORIGINAL, oracle, subgroup)
            _, count = run_prepare(WRAPPED, subject, subgroup)
            total_cats += count
            self.assert_same_result(oracle, subject, subgroup)
            self.assert_equal_tensor(untouched, subject.saved_views[1 - subgroup][0])
        self.assertEqual(total_cats, 0, "RED: both eligible subgroups still concatenate")

    def test_two_steps_clip_unscale_adamw_and_unused_raw_grad(self):
        oracle, subject = Fixture(), Fixture()
        optimizers = [torch.optim.AdamW(x.fp32_partitioned_groups_flat, lr=0.03,
                                       weight_decay=0.1, foreach=False) for x in (oracle, subject)]
        total_candidate_cats = 0
        for step in range(2):
            for fixture in (oracle, subject):
                if step:
                    # Simulate native no-write for one unused parameter partition.
                    fixture.saved_views[0][0].copy_(torch.tensor([7, -3, 2], dtype=torch.bfloat16))
                    fixture.averaged_gradients = {i: list(g) for i, g in enumerate(fixture.saved_views)}
                before = fixture.backing.clone()
                fixture._expected_raw = before
            for subgroup in (0, 1):
                run_prepare(ORIGINAL, oracle, subgroup)
                _, count = run_prepare(WRAPPED, subject, subgroup)
                total_candidate_cats += count
                self.assert_same_result(oracle, subject, subgroup)
                for fixture in (oracle, subject):
                    DS.unscale_and_clip_grads(fixture, subgroup, torch.tensor(90.0))
                    self.assert_equal_tensor(fixture.backing, fixture._expected_raw)
                self.assert_equal_tensor(oracle.fp32_partitioned_groups_flat[subgroup].grad,
                                         subject.fp32_partitioned_groups_flat[subgroup].grad)
            for fixture, optimizer in zip((oracle, subject), optimizers):
                optimizer.step()
                self.assert_equal_tensor(fixture.backing, fixture._expected_raw)
                for subgroup in (0, 1):
                    DS._release_sub_group(fixture, subgroup, set())
                    self.assertIsNone(fixture.fp32_partitioned_groups_flat[subgroup].grad)
            for left, right in zip(oracle.fp32_partitioned_groups_flat,
                                   subject.fp32_partitioned_groups_flat):
                self.assert_equal_tensor(left, right)
                for key in optimizers[0].state[left]:
                    self.assert_equal_tensor(optimizers[0].state[left][key], optimizers[1].state[right][key])
            # Previously written but now unused slots must stay raw, never scaled.
            self.assert_equal_tensor(oracle.saved_views[0][1], subject.saved_views[0][1])
        self.assertEqual(total_candidate_cats, 0, "RED: eligible two-step cats still present")

    def test_async_record_stream_order_cleanup_and_source_identity(self):
        self.accelerator = Accelerator(asynchronous=True)
        observed = []
        def record_stream(tensor, stream):
            observed.append((tensor, stream))
        with patch.object(torch.Tensor, "record_stream", record_stream):
            oracle, subject = Fixture(), Fixture()
            run_prepare(ORIGINAL, oracle)
            expected = list(observed)
            observed.clear()
            _, cats = run_prepare(WRAPPED, subject)
        self.assert_same_result(oracle, subject)
        expected_tensors = [p for group in oracle.fp16_groups for p in group]
        # Model .grad tensors were released; compare shapes/order then exact raw views.
        self.assertEqual([tuple(t.shape) for t, _ in expected], [tuple(t.shape) for t, _ in observed])
        self.assertEqual(len(expected), len(expected_tensors) + 2)
        self.assertIs(observed[-2][0], subject.saved_views[0][0])
        self.assertIs(observed[-1][0], subject.saved_views[0][1])
        self.assertTrue(all(stream is self.accelerator.stream for _, stream in observed))
        self.assertEqual(cats, 0, "RED: async eligible cat still present")

    def test_zero_grad_return_and_arguments_preserved(self):
        subject = Fixture()
        self.assertIsNone(WRAPPED(subject, 0))
        self.assertEqual(subject.events, [("zero_grad", (), {"set_to_none": True})])

    def test_fallback_contracts_match_actual_original(self):
        def gap(f):
            f.averaged_gradients[0][1] = f.grad_partitions_flat_buffer.narrow(0, 6, 4)
        def reversed_order(f):
            f.averaged_gradients[0].reverse()
        def separate_storage(f):
            f.averaged_gradients[0][1] = f.averaged_gradients[0][1].clone()
        def frozen_zero(f):
            f.averaged_gradients[0][1] = torch.zeros_like(f.averaged_gradients[0][1])
        def noncontiguous(f):
            f.averaged_gradients[0][1] = f.grad_partitions_flat_buffer.narrow(0, 5, 8)[::2]
        def multidimensional(f):
            f.averaged_gradients[0][1] = f.averaged_gradients[0][1].view(2, 2)
        def outside_pool(f):
            f.grad_partitions_flat_buffer = f.backing.narrow(0, 8, 20)
        def offload(f):
            f.offload_optimizer = True
        def swap(f):
            f.swap_optimizer = True
        def ga2(f):
            f.gradient_accumulation_steps = 2
        def custom_flatten(f):
            f.flatten = lambda values: _flatten_dense_tensors(values)
        cases = {
            "gap": (Fixture, gap), "reordered": (Fixture, reversed_order),
            "separate_storage": (Fixture, separate_storage), "frozen_zero": (Fixture, frozen_zero),
            "noncontiguous": (Fixture, noncontiguous), "two_dimensional": (Fixture, multidimensional),
            "outside_pool": (Fixture, outside_pool), "offload": (Fixture, offload),
            "swap": (Fixture, swap), "ga2": (Fixture, ga2), "custom_flatten": (Fixture, custom_flatten),
            "fp32_same_dtype": (lambda: Fixture(torch.float32, torch.float32), lambda f: None),
            "bf16_same_dtype": (lambda: Fixture(torch.bfloat16, torch.bfloat16), lambda f: None),
            "fp16_source": (lambda: Fixture(torch.float16, torch.float32), lambda f: None),
            "fp64_master": (lambda: Fixture(torch.bfloat16, torch.float64), lambda f: None),
        }
        for name, (factory, mutate) in cases.items():
            with self.subTest(case=name):
                oracle, subject = factory(), factory()
                mutate(oracle)
                mutate(subject)
                _, oracle_cats = run_prepare(ORIGINAL, oracle)
                _, candidate_cats = run_prepare(WRAPPED, subject)
                self.assert_same_result(oracle, subject)
                self.assertEqual(oracle_cats, 1)
                self.assertEqual(candidate_cats, oracle_cats, "ineligible input must delegate")

    def test_wrong_total_numel_preserves_original_failure_and_cleanup(self):
        for method in (ORIGINAL, WRAPPED):
            subject = Fixture()
            subject.fp32_partitioned_groups_flat[0] = torch.nn.Parameter(torch.ones(8))
            with self.assertRaisesRegex(AssertionError, "different number of elements"):
                method(subject, 0)
            self.assertIsNone(subject.fp32_partitioned_groups_flat[0].grad)
            self.assertIsNotNone(subject.averaged_gradients[0])
            self.assertEqual(subject.events, [])

    def test_empty_and_missing_gradients_preserve_original_exception(self):
        for value in ([], None):
            errors = []
            for method in (ORIGINAL, WRAPPED):
                subject = Fixture()
                subject.averaged_gradients[0] = value
                try:
                    method(subject, 0)
                except Exception as error:
                    errors.append((type(error), str(error)))
                else:
                    self.fail("actual original should reject malformed gradients")
                self.assertEqual(subject.events, [])
            self.assertEqual(errors[0], errors[1])

    def test_original_return_exception_and_signature_delegation(self):
        token = object()
        seen = []
        def original(optimizer, sub_group_id):
            seen.append((optimizer, sub_group_id))
            return token
        optimizer = object()
        wrapped = candidate.prepare_fp32_grad_wrapper(original, {})
        self.assertIs(wrapped(optimizer, sub_group_id=4), token)
        self.assertEqual(seen, [(optimizer, 4)])
        self.assertEqual(inspect.signature(wrapped), inspect.signature(original))
        def failing(optimizer, sub_group_id):
            raise RuntimeError("original-failure")
        with self.assertRaisesRegex(RuntimeError, "original-failure"):
            candidate.prepare_fp32_grad_wrapper(failing, {})(optimizer, 4)

    def test_fast_and_fallback_calls_remain_observable(self):
        before = dict(candidate.STATS)
        _, cats = run_prepare(WRAPPED, Fixture(), 1)
        self.assertEqual(cats, 0)
        self.assertEqual(candidate.STATS["fast_calls"] - before["fast_calls"], 1)
        self.assertEqual(candidate.STATS["fallback_calls"] - before["fallback_calls"], 0)
        run_prepare(WRAPPED, Fixture(torch.float32, torch.float32), 1)
        self.assertEqual(candidate.STATS["fallback_calls"] - before["fallback_calls"], 1)

    def test_additional_ineligible_pool_and_view_boundaries_delegate(self):
        def overlap(f):
            f.averaged_gradients[0][1] = f.grad_partitions_flat_buffer.narrow(0, 4, 4)
        def before_pool(f):
            f.averaged_gradients[0] = [f.backing.narrow(0, 1, 3), f.backing.narrow(0, 4, 4)]
        def pool_2d(f):
            f.grad_partitions_flat_buffer = f.grad_partitions_flat_buffer.view(5, 6)
        def pool_noncontiguous(f):
            f.grad_partitions_flat_buffer = f.backing[::2]
        def empty_view(f):
            f.averaged_gradients[0] = [f.grad_partitions_flat_buffer.narrow(0, 2, 0),
                                       f.grad_partitions_flat_buffer.narrow(0, 2, 7)]
        def source_requires_grad(f):
            f.averaged_gradients[0][0] = f.averaged_gradients[0][0].detach().requires_grad_()
        def pool_requires_grad(f):
            f.grad_partitions_flat_buffer.requires_grad_()
        def missing_pool(f):
            del f.grad_partitions_flat_buffer
        for mutate in (overlap, before_pool, pool_2d, pool_noncontiguous, empty_view,
                       source_requires_grad, pool_requires_grad, missing_pool):
            with self.subTest(case=mutate.__name__):
                oracle, subject = Fixture(), Fixture()
                mutate(oracle)
                mutate(subject)
                run_prepare(ORIGINAL, oracle)
                _, count = run_prepare(WRAPPED, subject)
                self.assert_same_result(oracle, subject)
                self.assertEqual(count, 1, "ineligible storage/layout must delegate to original")

    def test_group_declares_only_prepare_target_and_compile_dependency(self):
        import ast
        tree = ast.parse(Path(importlib.util.find_spec("turbo_physai.optimizations.models.alpamayo2.catalog").origin).read_text())
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "GRAD_FLAT_VIEW" for t in node.targets))
        call = assignment.value
        self.assertEqual(call.func.id, "group")
        self.assertEqual(ast.literal_eval(call.args[0]), "alpamayo2.grad_flat_view")
        self.assertEqual(len(call.args), 2)
        wrap_kwargs = {item.arg: ast.literal_eval(item.value) for item in call.args[1].keywords}
        self.assertEqual(wrap_kwargs, {
            "target": "deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._prepare_fp32_grad_for_sub_group",
            "replacement": "turbo_physai.optimizations.models.alpamayo2.grad_flat_view.prepare_fp32_grad_wrapper",
        })
        self.assertEqual({item.arg: ast.literal_eval(item.value) for item in call.keywords},
                         {"depends_on": ("alpamayo2.zero3_module_compile",)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
