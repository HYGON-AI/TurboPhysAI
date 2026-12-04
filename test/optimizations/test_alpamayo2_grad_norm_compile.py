"""Compare with the deployed Stage3 norm and clipped AdamW updates on CPU."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import turbo_physai.optimizations.models.alpamayo2.grad_norm_compile as candidate


class Accelerator:
    @staticmethod
    def device_name():
        return 'cpu'


def reference_method():
    import importlib.util
    spec = importlib.util.find_spec('deepspeed')
    if spec is None:
        pytest.skip('requires the model README DeepSpeed installation')
    source = (Path(spec.origin).parent/'runtime/zero/stage3.py').read_text()
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef)
               and x.name == 'DeepSpeedZeroOptimizer_Stage3')
    method = copy.deepcopy(next(x for x in cls.body if isinstance(x, ast.FunctionDef)
                                and x.name == 'get_grad_norm_direct'))
    method.decorator_list = []
    namespace = dict(torch=torch, inf=float('inf'), get_norm_dtype=lambda: torch.float64,
                     get_accelerator=Accelerator,
                     is_model_parallel_parameter=lambda p: getattr(p, 'model_parallel', False),
                     dist=SimpleNamespace(ReduceOp=SimpleNamespace(SUM='sum', MAX='max'),
                                          all_reduce=lambda *a, **k: None))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 'deployed_stage3_norm_reference', 'exec'), namespace)
    return namespace['get_grad_norm_direct']


class OptimizerContext:
    device = 'cpu'
    model_parallel_rank = 0

    def _assert_same_partition_group(self, params):
        assert params

    def _get_param_partition_group(self, param):
        return None

    def _model_parallel_all_reduce(self, **kwargs):
        return None

    def _autoep_expert_parallel_group(self, params):
        return None


@pytest.fixture(scope='module')
def norm_graphs():
    # Keep coverage instrumentation in tests, outside the production callable.
    import torch._inductor
    stats = {'captures': [], 'norm_executions': 0}
    original_compile = torch._inductor.compile
    patch = pytest.MonkeyPatch()
    def compile_graph(gm, example_inputs):
        norms = sum(node.op == 'call_method' and node.target == 'norm'
                    or node.op == 'call_function' and 'vector_norm' in str(node.target)
                    for node in gm.graph.nodes)
        executable = original_compile(gm, example_inputs)
        stats['captures'].append(norms)
        def execute(*args):
            stats['norm_executions'] += norms
            return executable(*args)
        return execute
    patch.setattr(torch._inductor, 'compile', compile_graph)
    yield stats
    patch.undo()


@pytest.fixture(scope='module')
def methods(norm_graphs):
    torch.set_num_threads(1)
    original = reference_method()
    return original, candidate.compile_grad_norm(original, {})


def inputs():
    generator = torch.Generator().manual_seed(42)
    grads = [torch.randn(n, generator=generator) for n in (17, 129, 513)]
    return grads, [SimpleNamespace(model_parallel=False) for _ in grads]


def test_heavy_norm_computation_actually_runs_in_compiled_graph(methods, norm_graphs):
    _, compiled = methods
    grads, params = inputs()
    compiled(OptimizerContext(), grads, params)
    assert norm_graphs['norm_executions'] >= len(grads)


@pytest.mark.parametrize('kind', ['normal', 'zero', 'nan', 'inf'])
def test_original_norm_values_dtype_and_nonfinite_behavior(methods, kind):
    original, compiled = methods
    grads, params = inputs()
    if kind == 'zero': grads = [torch.zeros_like(g) for g in grads]
    if kind in ('nan', 'inf'): grads[0][0] = float(kind)
    expected = original(OptimizerContext(), grads, params)
    actual = compiled(OptimizerContext(), grads, params)
    assert actual.dtype == expected.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    if kind in ('nan', 'inf'): assert actual.item() == -1


def test_three_clipped_adamw_updates_preserve_gradients_weights_and_states(methods):
    original, compiled = methods
    grads, params = inputs()
    a = torch.nn.Parameter(torch.linspace(-1, 1, sum(g.numel() for g in grads)))
    b = torch.nn.Parameter(a.detach().clone())
    opt_a = torch.optim.AdamW([a], lr=1e-3, weight_decay=0.01, foreach=False)
    opt_b = torch.optim.AdamW([b], lr=1e-3, weight_decay=0.01, foreach=False)
    for step in range(3):
        values = [g * (step+1) for g in grads]
        na = original(OptimizerContext(), values, params)
        nb = compiled(OptimizerContext(), values, params)
        assert na > 0.7 and nb > 0.7
        a.grad = torch.cat(values) * (1 / torch.clamp((na+1e-6)/0.7, min=1))
        b.grad = torch.cat(values) * (1 / torch.clamp((nb+1e-6)/0.7, min=1))
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        opt_a.step()
        opt_b.step()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for key in ('exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(opt_a.state[a][key], opt_b.state[b][key], rtol=0, atol=0)


def test_no_recompile_for_same_gradient_shapes(methods, norm_graphs):
    _, compiled = methods
    grads, params = inputs()
    compiled(OptimizerContext(), grads, params)
    count = len(norm_graphs['captures'])
    compiled(OptimizerContext(), grads, params)
    assert len(norm_graphs['captures']) == count


def test_deployed_deepspeed_method_and_helper_functions(monkeypatch, norm_graphs):
    import deepspeed.runtime.zero.stage3 as stage3

    if stage3.get_accelerator().device_name() != 'cpu':
        pytest.skip('this integration check runs with GPU visibility disabled')
    monkeypatch.setattr(stage3.dist, 'all_reduce', lambda *args, **kwargs: None)
    original = stage3.DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct
    compiled = candidate.compile_grad_norm(original, {})
    grads, params = inputs()
    expected = original(OptimizerContext(), grads, params)
    before = norm_graphs['norm_executions']
    actual = compiled(OptimizerContext(), grads, params)
    assert norm_graphs['norm_executions']-before >= len(grads)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_disable_torch_compile_calls_original_without_creating_compiled_wrapper(monkeypatch):
    monkeypatch.setenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE', '1')

    def forbidden_compile(*args, **kwargs):
        pytest.fail('torch.compile must not be called while disabled')

    monkeypatch.setattr(torch, 'compile', forbidden_compile)
    gradients = [torch.tensor([3.0, 4.0])]
    params = [object()]
    optimizer = SimpleNamespace(model_parallel_rank=0)
    calls = []

    def original(opt, grads, weights, norm_type=2):
        calls.append((opt, grads, weights, norm_type))
        return torch.tensor(5.0)

    wrapped = candidate.compile_grad_norm(original, {})
    torch.testing.assert_close(wrapped(optimizer, gradients, params), torch.tensor(5.0))
    assert calls == [(optimizer, gradients, params, 2)]


def test_disable_torch_compile_applies_after_wrapper_is_created(monkeypatch):
    monkeypatch.delenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE', raising=False)
    calls = []

    def original(optimizer, gradients, params, norm_type=2):
        calls.append(norm_type)
        return torch.tensor(5.0)

    def fake_compile(fn, **kwargs):
        def forbidden_execution(*args, **kwargs):
            pytest.fail('compiled path must not execute while disabled')
        return forbidden_execution

    monkeypatch.setattr(torch, 'compile', fake_compile)
    wrapped = candidate.compile_grad_norm(original, {})
    monkeypatch.setenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE', '1')
    result = wrapped(SimpleNamespace(model_parallel_rank=0), [torch.tensor([3.0, 4.0])], [object()])
    torch.testing.assert_close(result, torch.tensor(5.0))
    assert calls == [2]


def test_compile_resumes_after_env_cleared(monkeypatch):
    monkeypatch.setenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE', '1')
    compile_calls = []

    def original(optimizer, gradients, params, norm_type=2):
        return torch.tensor(5.0)

    def fake_compile(fn, **kwargs):
        compile_calls.append(True)

        def execute(optimizer, gradients, params, norm_type):
            return fn(optimizer, gradients, params, norm_type)

        return execute

    monkeypatch.setattr(torch, 'compile', fake_compile)
    wrapped = candidate.compile_grad_norm(original, {})
    args = (SimpleNamespace(model_parallel_rank=0), [torch.tensor([3.0, 4.0])], [object()])
    torch.testing.assert_close(wrapped(*args), torch.tensor(5.0))
    assert compile_calls == []
    monkeypatch.delenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE')
    torch.testing.assert_close(wrapped(*args), torch.tensor(5.0))
    assert compile_calls == [True]


def test_disable_torch_compile_bypasses_existing_compiled_wrapper(monkeypatch):
    monkeypatch.delenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE', raising=False)
    compiled_calls = []
    original_calls = []

    def original(optimizer, gradients, params, norm_type=2):
        original_calls.append(True)
        return torch.tensor(5.0)

    def fake_compile(fn, **kwargs):
        def execute(optimizer, gradients, params, norm_type):
            compiled_calls.append(True)
            return fn(optimizer, gradients, params, norm_type)
        return execute

    monkeypatch.setattr(torch, 'compile', fake_compile)
    wrapped = candidate.compile_grad_norm(original, {})
    args = (SimpleNamespace(model_parallel_rank=0), [torch.tensor([3.0, 4.0])], [object()])
    torch.testing.assert_close(wrapped(*args), torch.tensor(5.0))
    monkeypatch.setenv('TURBO_PHYSAI_DISABLE_TORCH_COMPILE', '1')
    torch.testing.assert_close(wrapped(*args), torch.tensor(5.0))
    assert compiled_calls == [True]
    assert original_calls == [True, True]
