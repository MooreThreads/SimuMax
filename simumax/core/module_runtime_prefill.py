"""Runtime-prefill helpers for forward-driven modules."""

from copy import deepcopy

from simumax.core import module_tree
from simumax.core.runtime import module_forward_context
from simumax.core.runtime_lowering import RuntimeRecordLowerer
from simumax.core.utils import format_scope_microbatch_tag


def prefill_appended_layers(module, args, com_buff=None):
    for layer in module.simu_layers:
        layer.prefill(args, module.call_stk, com_buff=com_buff)


def prefill_leaf_atom(
    module,
    args,
    call_stk="",
    com_buff=None,
    specific_name=None,
    skip_if_zero=False,
    enabled=True,
):
    module.call_stk = call_stk + module.call_stk
    if not enabled:
        return
    module._append_leaf_atom_layer(
        specific_name=specific_name,
        skip_if_zero=skip_if_zero,
    )
    prefill_appended_layers(module, args, com_buff=com_buff)


def runtime_prefill_input_info(module):
    if module.runtime_prefill_input_info is None:
        return None
    return deepcopy(module.runtime_prefill_input_info)


def ensure_runtime_prefill_records(module):
    if module_tree.forward_runtime_records(module) or not module.forward_driven_leaf:
        return
    if module.input_info is None:
        input_info = runtime_prefill_input_info(module)
        if input_info is None:
            return
        module.set_input_state_info(input_info)
    with module_forward_context(module):
        output_info = module._call_forward(
            module.input_info,
            forward_args=module._runtime_forward_args,
            forward_kwargs=module._runtime_forward_kwargs,
        )
    if module.output_info_ is None:
        module.output_info_ = module._normalize_forward_output_info(output_info)


def prefill_runtime_records(module, args, com_buff=None):
    ensure_runtime_prefill_records(module)
    RuntimeRecordLowerer(module, args, com_buff=com_buff).prefill()
    if (module.specific_name == "SelfAttention"
            and module.strategy.offload_moe_act_d2h_at_attention_start):
        from simumax.core.simu_models import AttentionStartOffloadModel

        marker = AttentionStartOffloadModel(args.rank)
        marker.prefill(args, module.call_stk)
        module.simu_layers.insert(0, marker)


def prepare_runtime_prefill(module):
    if not module.runtime_prefill_prepare_status or module.status_ready:
        return
    module.set_first_last_recompute_status()
    module.set_leaf_full_name(module.full_name)
    module.status_ready = True


def runtime_prefill_call_stk(module, args, call_stk):
    prefix = call_stk
    if module.runtime_prefill_rank_scope:
        prefix = f"rank{args.rank}-{format_scope_microbatch_tag(args)}{prefix}"
    return f"{prefix}{module.call_stk}{module.runtime_prefill_call_stk_suffix}"


def prefill(module, args, call_stk="", com_buff=None):
    prepare_runtime_prefill(module)
    module.call_stk = module._runtime_prefill_call_stk(args, call_stk)
    prefill_runtime_records(module, args, com_buff=com_buff)
