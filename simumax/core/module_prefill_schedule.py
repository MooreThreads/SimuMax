"""Prefill and recompute scheduling helpers for SimuMax modules."""

from simumax.core import module_runtime_config
from simumax.core import module_tree
from simumax.core.model_struct import RecomputeStatus
from simumax.core.runtime_jobs import prefill_runtime_job


def prefill_fwd(module, fwd_queue_cls):
    stream = (
        module_runtime_config.runtime_job_stream(module)
        if module.is_leaf_module
        else "comp"
    )
    fwd = fwd_queue_cls(
        call_stk=module.call_stk,
        mem_profile=(
            module.build_simu_mem_profile(phase="fwd")
            if module.is_leaf_module
            else None
        ),
        stream=stream,
    )
    for layer in module.simu_layers:
        job = layer.prefill_fwd()
        if module.is_leaf_module:
            module_runtime_config.apply_runtime_stream_to_job(job, stream)
        fwd.append(job)
    return fwd


def prefill_recompute_fwd(module, fwd_queue_cls, recompute_cost_override=None):
    stream = (
        module_runtime_config.runtime_job_stream(module)
        if module.is_leaf_module
        else "comp"
    )
    fwd = fwd_queue_cls(
        call_stk=module.call_stk,
        mem_profile=(
            module.build_simu_mem_profile(phase="recompute_fwd")
            if module.is_leaf_module
            else None
        ),
        phase="recompute_fwd",
        stream=stream,
    )
    recompute_cost = (
        module._cost_info.recompute_compute_time
        if module.is_leaf_module
        else recompute_cost_override
    )
    for layer in module.simu_layers:
        job = layer.prefill_recompute_fwd(recompute_cost)
        if module.is_leaf_module:
            module_runtime_config.apply_runtime_stream_to_job(job, stream)
        fwd.append(job)
    return fwd


def use_block_recompute_schedule(module):
    if module.is_leaf_module or not module.enable_block_recompute_schedule:
        return False
    nodes = get_all_leaf_modules(module) if module.status_ready else module.simu_layers
    return any(
        uses_segment_recompute(node)
        or getattr(node, "recompute_bwd_pre_jobs", None)
        or getattr(node, "recompute_bwd_post_jobs", None)
        or getattr(node, "recompute_discard_output_bwd_jobs", None)
        for node in nodes
    )


def uses_segment_recompute(node):
    return bool(
        getattr(node, "enable_recompute", False)
        and getattr(node, "megatron_checkpoint_body_leaf", False)
        and not getattr(node, "megatron_defer_recompute_to_trigger", False)
    )


def is_megatron_region_recompute_leaf(node):
    return bool(
        getattr(node, "enable_recompute", False)
        and (
            getattr(node, "megatron_checkpoint_body_leaf", False)
            or getattr(node, "megatron_discard_body_leaf", False)
        )
    )


def is_recompute_transparent_leaf(node):
    return bool(getattr(node, "recompute_transparent", False))


def append_checkpoint_segment(module, bwd, segment, recompute_block_cls):
    if not segment:
        return
    recompute_jobs = []
    discard_output_bwd_jobs = []
    post_recompute_bwd_jobs = []
    for layer in segment:
        if not uses_segment_recompute(layer):
            continue
        for job in getattr(layer, "recompute_discard_output_bwd_jobs", []) or []:
            discard_output_bwd_jobs.append(prefill_runtime_job(job, "prefill_bwd"))
        for job in getattr(layer, "recompute_fwd_pre_jobs", []) or []:
            recompute_jobs.append(prefill_runtime_job(job, "prefill_recompute_fwd"))
        recompute_jobs.append(layer.prefill_recompute_fwd())

    bwd_jobs = []
    replay_prerequisites = []
    for layer in segment:
        if not uses_segment_recompute(layer):
            continue
        target_bwd_jobs = bwd_jobs
        for job in getattr(layer, "recompute_bwd_post_jobs", []) or []:
            target_bwd_jobs.append(prefill_runtime_job(job, "prefill_bwd"))
        target_bwd_jobs.append(layer.prefill_bwd())
        for job in getattr(layer, "recompute_bwd_pre_jobs", []) or []:
            # A gradient hook on the checkpoint output runs before its replay.
            # Restore discarded MLA Q/K/V before a normal FA checkpoint uses
            # them, rather than inside the checkpoint's already replayed BWD.
            if (layer is segment[-1]
                    and getattr(getattr(job, "region", None), "kind", None) == "discard"):
                replay_prerequisites.append(prefill_runtime_job(job, "prefill_bwd"))
            else:
                target_bwd_jobs.append(prefill_runtime_job(job, "prefill_bwd"))
    bwd.append(
        recompute_block_cls(
            call_stk=module.call_stk,
            fwd_jobs=recompute_jobs,
            bwd_jobs=bwd_jobs,
            post_recompute_bwd_jobs=post_recompute_bwd_jobs,
            discard_output_bwd_jobs=discard_output_bwd_jobs,
        )
    )
    # BwdStk reverses entries; the hooks must run before the replay block.
    for job in replay_prerequisites:
        bwd.append(job)


def prefill_bwd(module, bwd_stack_cls, recompute_block_cls):
    from simumax.core.gemm_backward import split_backward_enabled

    if use_block_recompute_schedule(module):
        bwd = bwd_stack_cls(call_stk=module.call_stk)
        nodes = (
            get_all_leaf_modules(module)
            if module.status_ready
            else module.simu_layers
        )
        checkpoint_segment = []
        for node in nodes:
            if uses_segment_recompute(node):
                if (
                    checkpoint_segment
                    and getattr(
                        node,
                        "recompute_status",
                        RecomputeStatus.MIDDLE,
                    )
                    == RecomputeStatus.FIRST
                ):
                    append_checkpoint_segment(
                        module,
                        bwd,
                        checkpoint_segment,
                        recompute_block_cls,
                    )
                    checkpoint_segment = []
                checkpoint_segment.append(node)
                if (
                    getattr(node, "recompute_status", RecomputeStatus.MIDDLE)
                    == RecomputeStatus.LAST
                ):
                    append_checkpoint_segment(
                        module,
                        bwd,
                        checkpoint_segment,
                        recompute_block_cls,
                    )
                    checkpoint_segment = []
                continue

            append_checkpoint_segment(
                module,
                bwd,
                checkpoint_segment,
                recompute_block_cls,
            )
            checkpoint_segment = []
            for job in getattr(node, "recompute_bwd_post_jobs", []) or []:
                bwd.append(prefill_runtime_job(job, "prefill_bwd"))
            bwd.append(node.prefill_bwd())
            for job in getattr(node, "recompute_bwd_pre_jobs", []) or []:
                bwd.append(prefill_runtime_job(job, "prefill_bwd"))

        append_checkpoint_segment(
            module,
            bwd,
            checkpoint_segment,
            recompute_block_cls,
        )
        return bwd

    stream = (
        module_runtime_config.runtime_job_stream(module)
        if module.is_leaf_module
        else "comp"
    )
    bwd = bwd_stack_cls(
        call_stk=module.call_stk,
        mem_profile=(
            module.build_simu_mem_profile(phase="bwd")
            if module.is_leaf_module and not split_backward_enabled(module)
            else None
        ),
        stream=stream,
    )
    for layer in module.simu_layers:
        job = layer.prefill_bwd()
        if module.is_leaf_module:
            module_runtime_config.apply_runtime_stream_to_job(job, stream)
        bwd.append(job)
    return bwd


def get_all_leaf_modules(module):
    assert module.status_ready, (
        f"{module.__class__.__name__} is not ready yet, "
        "please run set_first_last_recompute_status() first"
    )
    return module.all_leaf_nodes


def set_first_last_recompute_status(module):
    module.pre_enable_recompute = False
    module.p_recom_m = None
    module.all_recompute_nodes = []
    module.all_leaf_nodes = []

    def dfs(current_module):
        ordered = module_tree.module_children(current_module)
        if current_module.is_leaf_module or len(ordered) == 0:
            if is_recompute_transparent_leaf(current_module):
                return
            current_module.call_idx = len(module.all_leaf_nodes)
            module.all_leaf_nodes.append(current_module)

            if is_megatron_region_recompute_leaf(current_module):
                current_module.recompute_status = RecomputeStatus.MIDDLE
                module.all_recompute_nodes.append(current_module)

            if (
                current_module.enable_recompute
                and getattr(current_module, "megatron_discard_body_leaf", False)
            ):
                idx = int(getattr(current_module, "megatron_discard_body_index", 0))
                size = int(getattr(current_module, "megatron_discard_body_size", 1))
                if idx == 0:
                    current_module.recompute_status = RecomputeStatus.FIRST
                elif idx == size - 1:
                    current_module.recompute_status = RecomputeStatus.LAST
                else:
                    current_module.recompute_status = RecomputeStatus.MIDDLE
                module.pre_enable_recompute = False
                module.p_recom_m = None
                return

            if (
                current_module.enable_recompute
                and getattr(current_module, "megatron_checkpoint_body_leaf", False)
            ):
                idx = int(getattr(current_module, "megatron_checkpoint_body_index", 0))
                size = int(
                    getattr(current_module, "megatron_checkpoint_body_size", 1)
                )
                if idx == 0:
                    current_module.recompute_status = RecomputeStatus.FIRST
                elif idx == size - 1:
                    current_module.recompute_status = RecomputeStatus.LAST
                else:
                    current_module.recompute_status = RecomputeStatus.MIDDLE
                module.pre_enable_recompute = idx != size - 1
                module.p_recom_m = (
                    current_module if module.pre_enable_recompute else None
                )
                return

            current_module.recompute_status = RecomputeStatus.NO_RECOMPUTE
            return

        for child in ordered:
            dfs(child)

    dfs(module)
