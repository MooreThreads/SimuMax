"""Compatibility exports for split MoE runtime leaf modules.

New MoE runtime behavior should live in the responsibility-specific modules:
router, permutation, dispatch trace helpers, or grouped linear runtime.
"""

from simumax.core.transformer.moe_dispatch_runtime import (
    MoERuntimeTraceMixin,
    memory_bound_stage_time,
    record_permutation_forward_runtime,
    record_unpermutation_forward_runtime,
    split_memory_bound_stage_time,
)
from simumax.core.transformer.moe_group_linear_runtime import (
    GroupLinearCol,
    GroupLinearRow,
    _serial_group_linear_forward,
)
from simumax.core.transformer.moe_permutation_runtime import (
    Permutation,
    UnPermutation,
    _as_input_output_info,
)
from simumax.core.transformer.moe_router_runtime import Router


__all__ = [
    "GroupLinearCol",
    "GroupLinearRow",
    "MoERuntimeTraceMixin",
    "Permutation",
    "Router",
    "UnPermutation",
    "memory_bound_stage_time",
    "record_permutation_forward_runtime",
    "record_unpermutation_forward_runtime",
    "split_memory_bound_stage_time",
]
