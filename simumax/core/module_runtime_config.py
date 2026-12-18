"""Forward-runtime configuration helpers for SimuMax modules."""

from simumax.core import module_tree
from simumax.core.runtime import canonical_stream_name, record_atom
from simumax.core import saved_tensor

_UNSET = object()


def _is_unset(value, external_unset=_UNSET):
    return value is _UNSET or (
        external_unset is not _UNSET and value is external_unset
    )


def configure_runtime_prefill(
    module,
    *,
    prepare_status=None,
    rank_scope=None,
    input_info=None,
    input_info_unset=None,
    call_stk_suffix=None,
):
    if prepare_status is not None:
        module.runtime_prefill_prepare_status = bool(prepare_status)
    if rank_scope is not None:
        module.runtime_prefill_rank_scope = bool(rank_scope)
    if input_info is not input_info_unset:
        module.runtime_prefill_input_info = input_info
    if call_stk_suffix is not None:
        module.runtime_prefill_call_stk_suffix = str(call_stk_suffix)
    return module


def enable_forward_runtime(
    module,
    *,
    input_info=None,
    input_info_unset=None,
    prepare_status=None,
    rank_scope=None,
    call_stk_suffix=None,
):
    module.forward_driven_leaf = True
    configure_runtime_prefill(
        module,
        prepare_status=prepare_status,
        rank_scope=rank_scope,
        input_info=input_info,
        input_info_unset=input_info_unset,
        call_stk_suffix=call_stk_suffix,
    )
    return module


def configure_runtime_leaf_atom(
    module,
    *,
    name=_UNSET,
    name_unset=_UNSET,
    config_unset=_UNSET,
    skip_if_zero=None,
    enabled=None,
    fwd_cost=_UNSET,
    bwd_cost=_UNSET,
    recompute_cost=_UNSET,
    fwd_cost_attr=_UNSET,
    bwd_cost_attr=_UNSET,
    recompute_cost_attr=_UNSET,
):
    name_is_unset = _is_unset(name, name_unset)
    if not name_is_unset:
        module.runtime_leaf_atom_name = name
    if skip_if_zero is not None:
        module.runtime_leaf_atom_skip_if_zero = bool(skip_if_zero)
    if enabled is not None:
        module.runtime_leaf_atom_enabled = bool(enabled)
    if not _is_unset(fwd_cost, config_unset):
        module.runtime_leaf_atom_fwd_cost = fwd_cost
    if not _is_unset(bwd_cost, config_unset):
        module.runtime_leaf_atom_bwd_cost = bwd_cost
    if not _is_unset(recompute_cost, config_unset):
        module.runtime_leaf_atom_recompute_cost = recompute_cost
    if not _is_unset(fwd_cost_attr, config_unset):
        module.runtime_leaf_atom_fwd_cost_attr = fwd_cost_attr
    if not _is_unset(bwd_cost_attr, config_unset):
        module.runtime_leaf_atom_bwd_cost_attr = bwd_cost_attr
    if not _is_unset(recompute_cost_attr, config_unset):
        module.runtime_leaf_atom_recompute_cost_attr = recompute_cost_attr
    return module


def _runtime_state_target(module, target_attr):
    return getattr(module, target_attr, module)


def _configure_bool_state(module, target_attr, state_attr, enabled):
    target = _runtime_state_target(module, target_attr)
    setattr(target, state_attr, bool(enabled))
    return module


def _configure_runtime_state_target(module, target_attr, target):
    setattr(module, target_attr, target)
    return module


def configure_saved_input_already_saved(module, enabled=True, *, owner="runtime"):
    target = _runtime_state_target(module, "runtime_saved_input_target")
    if enabled:
        saved_tensor.mark_activation_input_already_saved(
            target,
            owner=owner,
            lifetime="module",
            dedup_key=f"{owner}:{id(target)}",
        )
    else:
        saved_tensor.clear_activation_input_already_saved(
            target,
            owner=owner,
        )
    return module


def configure_saved_input_already_saved_target(module, target):
    return _configure_runtime_state_target(
        module,
        "runtime_saved_input_target",
        target,
    )


def configure_cached_outputs(module, enabled=True):
    return _configure_bool_state(
        module,
        "runtime_cached_outputs_target",
        "cache_outputs",
        enabled,
    )


def configure_cached_outputs_target(module, target):
    return _configure_runtime_state_target(
        module,
        "runtime_cached_outputs_target",
        target,
    )


def configure_offload_inputs(module, enabled=True):
    return _configure_bool_state(
        module,
        "runtime_offload_inputs_target",
        "offload_inputs",
        enabled,
    )


def configure_offload_inputs_target(module, target):
    return _configure_runtime_state_target(
        module,
        "runtime_offload_inputs_target",
        target,
    )


def build_runtime_lowerings(module, args):
    lowerings = []
    activation_checkpoint = getattr(
        module,
        "activation_checkpoint",
        None,
    )
    if activation_checkpoint is not None:
        lowerings.extend(activation_checkpoint.build_lowerings(args))
    fine_grained_activation_offloading = getattr(
        module,
        "fine_grained_activation_offloading",
        None,
    )
    if fine_grained_activation_offloading is not None:
        lowerings.extend(fine_grained_activation_offloading.build_lowerings(args))
    return lowerings


def runtime_job_stream(module):
    return canonical_stream_name(module_tree.module_runtime_stream(module))


def apply_runtime_stream_to_job(job, stream):
    stream = canonical_stream_name(stream)
    if stream == "comp" or job is None:
        return job
    apply_runtime_stream = getattr(job, "apply_runtime_stream", None)
    if apply_runtime_stream is not None:
        apply_runtime_stream(stream)
    return job


def append_leaf_atom_layer(module, specific_name=None, skip_if_zero=False):
    from simumax.core.simu_models import AtomModel

    bwd_cost = module._cost_info.bwd_grad_act_time + module._cost_info.bwd_grad_w_time
    if skip_if_zero and not module._cost_info.fwd_compute_time and not bwd_cost:
        return None
    layer = AtomModel(
        fwd_cost=module._cost_info.fwd_compute_time,
        bwd_cost=bwd_cost,
        specific_name=specific_name or "",
    )
    module.simu_layers.append(layer)
    return layer


def runtime_leaf_atom_enabled(module):
    return bool(getattr(module, "runtime_leaf_atom_enabled", True))


def runtime_leaf_atom_name(module):
    return getattr(module, "runtime_leaf_atom_name", None)


def runtime_leaf_atom_skip_if_zero(module):
    return bool(getattr(module, "runtime_leaf_atom_skip_if_zero", False))


def record_default_runtime_leaf_atom(module):
    record_atom(
        fwd_cost=getattr(module, "runtime_leaf_atom_fwd_cost", 0.0),
        bwd_cost=getattr(module, "runtime_leaf_atom_bwd_cost", 0.0),
        recompute_cost=getattr(module, "runtime_leaf_atom_recompute_cost", None),
        fwd_cost_attr=getattr(
            module,
            "runtime_leaf_atom_fwd_cost_attr",
            "fwd_compute_time",
        ),
        bwd_cost_attr=getattr(
            module,
            "runtime_leaf_atom_bwd_cost_attr",
            ("bwd_grad_act_time", "bwd_grad_w_time"),
        ),
        recompute_cost_attr=getattr(
            module,
            "runtime_leaf_atom_recompute_cost_attr",
            None,
        ),
        name=module._runtime_leaf_atom_name(),
        skip_if_zero=module._runtime_leaf_atom_skip_if_zero(),
        enabled=module._runtime_leaf_atom_enabled(),
    )
