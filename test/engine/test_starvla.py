# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
import importlib
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from turbo_physai.cli import _resolve_run_configs
from turbo_physai.engine.config.loader import load_optimization_config
from turbo_physai.optimizations.common.starvla import catalog as shared, checks
from turbo_physai.optimizations.models.starvla_oft import catalog as oft, prefetch as oft_impl
from turbo_physai.optimizations.models.starvla_groot import catalog as groot, prefetch as groot_impl
from turbo_physai.optimizations.models.starvla_pi_v3 import catalog as pi, prefetch as pi_impl
from turbo_physai.optimizations.models.starvla_pi_v3.compile import pi_init_wrapper


class StarVLADeclarations(unittest.TestCase):
    def test_catalog_light_import(self):
        subprocess.run([sys.executable, "-c",
            "import sys; from turbo_physai.optimizations.models.starvla_oft import catalog; "
            "from turbo_physai.optimizations.models.starvla_groot import catalog; "
            "from turbo_physai.optimizations.models.starvla_pi_v3 import catalog; "
            "assert 'torch' not in sys.modules; assert 'starVLA' not in sys.modules"], check=True)

    def test_model_recipes_select_only_their_own_prefetch_targets(self):
        shared_groups = {g.definition.group_id for g in
                         (shared.DETERMINISM, shared.FA2, shared.ROTPOS, shared.POSITION_CACHE)}
        for model, group, framework, consumer_count in (
            ("starvla_oft", oft.CPU_PREFETCH, "QwenOFT", 1),
            ("starvla_groot", groot.CPU_PREFETCH, "QwenGR00T", 1),
            ("starvla_pi_v3", pi.CPU_PREFETCH, "QwenPI_v3", 2),
        ):
            with self.subTest(model=model):
                path, runtime = _resolve_run_configs(model, None, None)
                self.assertEqual(runtime.read_bytes(), (Path(shared.__file__).parent /
                                 "configs/runtime.yaml").read_bytes())
                config = load_optimization_config(path)
                recipe = load_optimization_config(path.with_name("recipe.yaml"))
                groups = {entry.id for entry in config.optimization_groups if entry.enabled}
                expected = shared_groups | {group.definition.group_id}
                if model == "starvla_pi_v3":
                    expected.add(pi.PI_ADALN.definition.group_id)
                self.assertEqual(groups, expected)
                self.assertEqual(groups, {g.id for g in recipe.optimization_groups if g.enabled})
                self.assertEqual({g.id for g in config.optimization_groups if g.accuracy_only},
                                 {"starvla.reproducibility.determinism"})
                consumers = [spec.target for spec in group.specs if ".VLM4A." in spec.target]
                self.assertEqual(len(consumers), consumer_count)
                self.assertTrue(all(f".VLM4A.{framework}." in target for target in consumers))
                self.assertEqual(len(group.specs), consumer_count + 3)
                for spec in group.specs:
                    module, name = spec.replacement.rsplit(".", 1)
                    self.assertTrue(callable(getattr(importlib.import_module(module), name)))

    def test_python_groups_rely_on_engine_source_checks(self):
        for group in (shared.ROTPOS, shared.POSITION_CACHE, oft.CPU_PREFETCH,
                      groot.CPU_PREFETCH, pi.CPU_PREFETCH, pi.PI_ADALN):
            with self.subTest(group=group.definition.group_id):
                self.assertIsNone(group.definition.compatibility_check)
                self.assertTrue(all(spec.collect_target_hash for spec in group.specs))

    def test_fa2_group_checks_device_and_wheel_exports(self):
        self.assertEqual(shared.FA2.definition.compatibility_check,
                         checks.__name__ + ".flash_attention_2")
        context = NS(package_version=lambda name: "4.57.1")
        utils = NS(is_flash_attn_2_available=lambda: True)
        wheel = NS(flash_attn_func=object, flash_attn_varlen_func=object)
        padding = NS(pad_input=object, unpad_input=object)
        with patch.dict(sys.modules, {"transformers.utils": utils, "flash_attn": wheel,
                                      "flash_attn.bert_padding": padding}):
            self.assertTrue(checks.flash_attention_2(context).compatible)
            with patch.object(utils, "is_flash_attn_2_available", return_value=False):
                self.assertFalse(checks.flash_attention_2(context).compatible)
            with patch.dict(sys.modules, {"flash_attn.bert_padding": None}):
                self.assertFalse(checks.flash_attention_2(context).compatible)
            del wheel.flash_attn_varlen_func
            self.assertFalse(checks.flash_attention_2(context).compatible)

    def test_runtime_separates_environment_from_group_selection(self):
        from turbo_physai.runtime import load_runtime_config, prepare_environment
        path = Path(shared.__file__).parent / "configs/runtime.yaml"
        runtime = load_runtime_config(path)
        with patch.dict("os.environ", {"HIPBLASLT_ALLOW_TF32": "1"}, clear=True):
            environment = prepare_environment(runtime)
            accuracy_environment = prepare_environment(runtime, accuracy_mode=True)
        self.assertFalse(runtime.numa_auto)
        self.assertEqual(accuracy_environment["MIOPEN_PRECISION_FP32_FP32_FP32_TF32_FP32"], "0")
        self.assertNotIn("FLASH_ATTENTION_DETERMINISTIC", environment)
        self.assertEqual(accuracy_environment["FLASH_ATTENTION_DETERMINISTIC"], "1")
        self.assertEqual(accuracy_environment["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
        self.assertEqual(environment["MIOPEN_PRECISION_FP32_FP32_FP32_TF32_FP32"], "1")
        self.assertNotIn("HIPBLASLT_ALLOW_TF32", environment)

    def test_compile_factory_is_lazy_and_scoped(self):
        calls = []
        def init(self):
            self.action_model = NS(model=NS(transformer_blocks=[
                NS(norm1=NS(compile=lambda **kw: calls.append(kw)))]))
        wrapped = pi_init_wrapper(init, {})
        self.assertEqual(calls, [])
        wrapped(NS())
        self.assertEqual(calls, [dict(backend="inductor", mode="default",
                                     fullgraph=False, dynamic=False)])
        with self.assertRaises(ValueError):
            pi_init_wrapper(init, {"unknown": True})

    def test_compile_global_disable_returns_original(self):
        calls = []
        def init(self):
            calls.append("init")
        with patch.dict("os.environ", {"TURBO_PHYSAI_DISABLE_TORCH_COMPILE": "1"}):
            wrapped = pi_init_wrapper(init, {})
            self.assertIs(wrapped, init)
            wrapped(NS())
        self.assertEqual(calls, ["init"])

    def test_prompt_preparation(self):
        captured = []
        model = NS(qwen_vl_interface=NS(build_qwenvl_inputs=lambda **kw: captured.append(kw)),
                   add_discretized_state_to_instruction=lambda langs, states: ["STATE " + x for x in langs],
                   action_token="X", chunk_len=2)
        examples = [dict(image=["image"], lang="move", state=[1])]
        oft_impl.prepare_oft(model, examples)
        self.assertEqual(captured[-1]["instructions"],
                         ["STATE move Please predict the next 2 robot actions: <action>XX<action>."])
        pi_impl.prepare_pi(model, examples)
        self.assertEqual(captured[-1]["instructions"], ["STATE move"])
        groot_impl.prepare_groot(model, examples)
        self.assertEqual(captured[-1]["instructions"], ["move"])
        self.assertTrue(all(x["move_to_device"] is False for x in captured))

    def test_prefetch_rejects_mismatched_framework_before_reading_batches(self):
        trainer = FakeTrainer()
        trainer.model.config.framework.name = "QwenGR00T"
        with self.assertRaisesRegex(ValueError, "QwenOFT received QwenGR00T"):
            oft_impl.train(trainer)
        self.assertEqual(trainer.index, 0)


class FakeTrainer:
    def __init__(self, fail=False, steps=3):
        self.config = NS(trainer=NS(max_train_steps=steps, eval_interval=2, save_interval=100))
        self.completed_steps = 0
        self.model = NS(config=NS(framework=NS(name="QwenOFT")))
        self.accelerator = NS(unwrap_model=lambda x: x, gradient_accumulation_steps=1,
                              is_local_main_process=False, sync_gradients=True)
        self.index = 0
        self.seen = []
        self.finalized = False
        self.fail = fail
    def _log_training_config(self): pass
    def _create_data_iterators(self): pass
    def _get_next_batch(self):
        self.index += 1
        return self.index
    def _train_step(self, batch, prepared_qwen_inputs=None):
        if self.fail:
            raise RuntimeError("training error")
        assert prepared_qwen_inputs == batch * 10
        self.seen.append(("train", batch))
        return {}
    def eval_action_model(self, metrics):
        self.seen.append(("eval", self._get_next_batch()))
        return metrics
    def _log_metrics(self, metrics): pass
    def _save_checkpoint(self): pass
    def _finalize_training(self): self.finalized = True


class StarVLAPrefetch(unittest.TestCase):
    def test_order_across_eval(self):
        for module, framework, prepare in (
            (oft_impl, "QwenOFT", "prepare_oft"),
            (groot_impl, "QwenGR00T", "prepare_groot"),
            (pi_impl, "QwenPI_v3", "prepare_pi"),
        ):
            with self.subTest(framework=framework):
                trainer = FakeTrainer()
                trainer.model.config.framework.name = framework
                with patch.object(module, prepare, side_effect=lambda model, x: x * 10):
                    module.train(trainer)
                self.assertEqual(trainer.seen, [("train", 1), ("train", 2), ("eval", 3), ("train", 4)])
                self.assertEqual(trainer.index, 4)
                self.assertTrue(trainer.finalized)

    def test_training_exception_shuts_down_worker(self):
        trainer = FakeTrainer(fail=True)
        with patch.object(oft_impl, "prepare_oft", side_effect=lambda model, x: x * 10):
            with self.assertRaisesRegex(RuntimeError, "training error"):
                oft_impl.train(trainer)
        self.assertFalse(trainer.finalized)
        self.assertFalse(any(t.name.startswith("qwen-input-prefetch") for t in threading.enumerate()))

    def test_preparation_exception_shuts_down_worker(self):
        with patch.object(oft_impl, "prepare_oft", side_effect=RuntimeError("prepare error")):
            with self.assertRaisesRegex(RuntimeError, "prepare error"):
                oft_impl.train(FakeTrainer())
        self.assertFalse(any(t.name.startswith("qwen-input-prefetch") for t in threading.enumerate()))

    def test_ga_rejected(self):
        trainer = FakeTrainer()
        trainer.accelerator.gradient_accumulation_steps = 2
        with patch.object(trainer, "_create_data_iterators") as create_iterators:
            with self.assertRaisesRegex(ValueError, "gradient_accumulation_steps=1"):
                oft_impl.train(trainer)
            create_iterators.assert_not_called()
        self.assertEqual(trainer.index, 0)

    def test_completed_run_does_not_consume(self):
        trainer = FakeTrainer(steps=0)
        with patch.object(oft_impl, "prepare_oft", side_effect=lambda model, x: x * 10):
            oft_impl.train(trainer)
        self.assertEqual(trainer.index, 0)


if __name__ == "__main__":
    unittest.main()
