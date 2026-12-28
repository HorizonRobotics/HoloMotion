import pytest
import torch

from holomotion.src.models.layers.ops.fp32_grouped_mm import make_group_plan
from holomotion.src.models.layers.ops.fp32_grouped_mm import grouped_linear


def test_plan_preserves_empty_and_nonempty_expert_offsets():
    p = make_group_plan(torch.tensor([0, 2, 2, 2, 6, 6], dtype=torch.int32), experts=6, rows=6)
    assert p.indices == (1, 4)
    assert p.starts == (0, 2)
    assert p.counts == (2, 4)
    assert p.experts == 6 and p.rows == 6


@pytest.mark.parametrize('offsets,rows', [([2, 1], 1), ([0, 1], 2), ([1, 3], 2)])
def test_plan_rejects_invalid_pointer_ranges(offsets, rows):
    with pytest.raises(ValueError):
        make_group_plan(torch.tensor(offsets, dtype=torch.int32), experts=2, rows=rows)


def test_plan_can_represent_all_empty_experts():
    p = make_group_plan(torch.zeros(1024, dtype=torch.int32), experts=1024, rows=0)
    assert p.indices == p.starts == p.counts == ()


def test_cuda_backend_rejects_cpu_before_any_cublas_call():
    with pytest.raises(ValueError, match='CUDA FP32'):
        grouped_linear(torch.zeros(2, 16), torch.zeros(2, 16, 16), offs=torch.tensor([1, 2], dtype=torch.int32))
