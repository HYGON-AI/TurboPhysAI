from pathlib import Path

import pytest
import yaml
import turbo_physai
from turbo_physai.optimizations.models.alpamayo2 import catalog


@pytest.mark.parametrize(('name', 'group_id'), [
    ('GRAD_NORM_COMPILE', 'alpamayo2.grad_norm_compile'),
    ('GRAD_FLAT_VIEW', 'alpamayo2.grad_flat_view'),
    ('REMOVE_REDUNDANT_PARAM_GATHER', 'alpamayo2.remove_redundant_param_gather'),
])
def test_group_is_declared_in_catalog(name, group_id):
    assert getattr(catalog, name).group_id == group_id


@pytest.mark.parametrize('name', ['GRAD_NORM_COMPILE', 'GRAD_FLAT_VIEW'])
def test_gradient_helpers_do_not_require_module_compile(name):
    assert getattr(catalog, name).definition.depends_on == ()


def test_recipe_uses_catalog_and_does_not_enable_experimental_group():
    path = Path(turbo_physai.__file__).parent / 'optimizations/models/alpamayo2/configs/recipe.yaml'
    recipe = yaml.safe_load(path.read_text())
    modules = recipe['optimization_modules']
    assert 'turbo_physai.optimizations.models.alpamayo2.catalog' in modules
    assert not any(m in modules for m in (
        'turbo_physai.optimizations.models.alpamayo2.grad_norm_compile',
        'turbo_physai.optimizations.models.alpamayo2.grad_flat_view',
        'turbo_physai.optimizations.models.alpamayo2.remove_redundant_param_gather',
    ))
    assert not hasattr(catalog, 'LAST_TEXT_MLP_SUFFIX')
