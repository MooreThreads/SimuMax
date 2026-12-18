"""Default info aggregation helpers for SimuMax modules."""

from copy import deepcopy
import json
import os

from simumax.core import module_tree
from simumax.core.config import TMP_PATH
from simumax.core.recompute import (
    apply_recompute_replay_compute_info,
    apply_recompute_replay_cost_info,
)
from simumax.core.tensor_cost import assert_tensor_modeling_coverage
from simumax.core.utils import get_point_name


def compute_activation_info(module):
    children = module_tree.forward_order_modules(module)
    if not children:
        module._comp_leaf_act_info_impl()
        assert_tensor_modeling_coverage(module, "activation")
        module._act_info_with_recomp = deepcopy(module._act_info)
        return module

    for child in children:
        module._act_info.activation_mem_cache += child._act_info.activation_mem_cache
    return module


def compute_model_info(module):
    children = list(getattr(module, "children_ordered_module", None) or [])
    if children:
        for child in children:
            module._model_info = module._model_info + child.get_model_info()
        return module

    module._comp_leaf_model_info_impl()
    return module


def compute_compute_info(module):
    children = module_tree.forward_order_modules(module)
    if children:
        for child in children:
            module._compute_info = module._compute_info + child.get_compute_info()
        return module

    module._comp_leaf_flops_info()
    module._comp_leaf_mem_accessed_info()
    assert_tensor_modeling_coverage(module, "compute")
    module._comp_leaf_intra_net_info()
    apply_recompute_replay_compute_info(module)
    return module


def _write_cost_debug_record(module):
    if not (
        module.path_debug_context
        and module.path_debug_context.target_point is not None
    ):
        return

    path = get_point_name(parent=module.parent, current=module.current, sep=" -> ")
    if path not in module.path_debug_context.target_point:
        return

    file_path = f"{TMP_PATH}/cost_log.json"
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            try:
                existing_data = json.load(file)
            except json.JSONDecodeError:
                existing_data = {}
    else:
        existing_data = {}
    existing_data.update(
        {
            path: {
                "cost_F": module._cost_info.fwd_compute_time,
                "cost_B": module._cost_info.bwd_grad_act_time,
                "cost_W": module._cost_info.bwd_grad_w_time,
                "recompute_F": module._cost_info.recompute_compute_time,
                "net_F": module._cost_info.fwd_net_time,
                "net_B": module._cost_info.bwd_net_time,
            }
        }
    )
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(existing_data, file, indent=4, ensure_ascii=False)


def compute_cost_info(module):
    children = module_tree.forward_order_modules(module)
    if children:
        for child in children:
            module._cost_info = module._cost_info + child.get_cost_info()
    else:
        compute_leaf_cost_info(module)

    _write_cost_debug_record(module)
    return module


def compute_leaf_cost_info(
    module,
    *,
    fwd_op="default",
    bwd_grad_act_op=None,
    bwd_grad_w_op=None,
    enable_recompute=None,
):
    if bwd_grad_act_op is None:
        bwd_grad_act_op = fwd_op
    if bwd_grad_w_op is None:
        bwd_grad_w_op = bwd_grad_act_op
    if enable_recompute is None:
        enable_recompute = getattr(module, "enable_recompute", False)

    return default_cost_info_impl(
        module,
        fwd_op=fwd_op,
        bwd_grad_act_op=bwd_grad_act_op,
        bwd_grad_w_op=bwd_grad_w_op,
        enable_recompute=enable_recompute,
    )


def default_cost_info_impl(
    module,
    *,
    fwd_op="default",
    bwd_grad_act_op="default",
    bwd_grad_w_op="default",
    enable_recompute=False,
):
    def compute_details(op_name, stage, flops, accessed_mem):
        compute_details = module.system.compute_op_accuracy_time(
            op_name,
            flops,
            shape_desc=module.get_input_shapes_desc(stage),
            reture_detail=True,
        )
        io_details = module.system.compute_mem_access_time(
            op_name,
            accessed_mem,
            reture_detail=True,
        )
        end2end_time = module.compute_end2end_time(
            compute_time=compute_details["compute_only_time"],
            mem_time=io_details["io_time"],
        )
        module.set_details(stage, compute_details, io_details)
        return end2end_time

    module._cost_info.fwd_compute_time = compute_details(
        fwd_op,
        "fwd",
        module._compute_info.fwd_flops,
        module._compute_info.fwd_accessed_mem,
    )
    module._cost_info.bwd_grad_act_time = compute_details(
        bwd_grad_act_op,
        "bwd_grad_act",
        module._compute_info.bwd_grad_act_flops,
        module._compute_info.bwd_grad_act_accessed_mem,
    )
    module._cost_info.bwd_grad_w_time = compute_details(
        bwd_grad_w_op,
        "bwd_grad_w",
        module._compute_info.bwd_grad_w_flops,
        module._compute_info.bwd_grad_w_accessed_mem,
    )

    apply_recompute_replay_cost_info(module)
    return module
