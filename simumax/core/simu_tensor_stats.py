"""Tensor Stats observation-iteration memory events (no timing calibration)."""
from simumax.core.tensor_stats_memory import tensor_stats_forward_hook_bytes


def configure_hidden_hooks(models, enabled):
    from simumax.core.transformer.language_model_analysis import _tensor_stats_forward_probes
    for model in models:
        leaves = model.get_all_leaf_modules()
        for leaf in leaves:
            leaf._simu_tensor_stats_hook = None
        if not enabled or not model.strategy.tensor_stats_hidden_states:
            continue
        sm = None
        if model.strategy.tensor_stats_mode == "fused":
            sm = model.system.accelerator.multiprocessor_count
            if type(sm) is not int or sm <= 0:
                raise ValueError("fused simulator Tensor Stats requires positive SM count")
        probes = _tensor_stats_forward_probes(model, leaves)
        if model.strategy.moe_dispatcher_policy == 'deepep':
            from simumax.core.transformer.language_model_analysis import iter_module_tree
            for owner in iter_module_tree(model):
                fc2 = getattr(owner, 'group_linear2', None)
                combine = getattr(owner, 'unpermutation', None)
                if id(fc2) in probes and combine is not None and any(leaf is combine for leaf in leaves):
                    del probes[id(fc2)]
                    combine.get_act_info().fwd_hook_live_bytes = fc2.get_act_info().fwd_hook_live_bytes
                    probes[id(combine)] = ('routed_experts', False)
        for leaf in leaves:
            hook = probes.get(id(leaf))
            if hook is not None:
                leaf._simu_tensor_stats_hook = (*hook, sm)


def attach_hidden_hook_profile(module, profile):
    hook = getattr(module, "_simu_tensor_stats_hook", None)
    if hook is None:
        return profile
    from simumax.core.transformer.language_model_analysis import (
        PeakPoint, _record_tensor_stats_forward_peak, _record_tensor_stats_attention_input_peak,
    )
    name, _, sm = hook
    result_bytes = 16 if sm is None else 0
    if name == 'routed_experts':
        output = module.input_info.tensors[0]
        workspace = tensor_stats_forward_hook_bytes(output.numel(), output.dtype, sm)
        profile.tensor_stats_pre = [dict(name=name, workspace_bytes=workspace,
            temporary_bytes=output.mem_size + workspace + module.get_act_info().fwd_hook_live_bytes,
            result_bytes=result_bytes)]
        return profile
    for phase in ("fwd", "recompute_fwd"):
        allocated = profile.cache_size_bytes if profile.phase_allocates_cache(phase) else 0
        point = PeakPoint()
        _record_tensor_stats_forward_peak(module, 0, allocated, point, hook,
                                         retained_bytes=module.get_act_info().fwd_hook_live_bytes)
        profile.tensor_stats_post[phase] = [dict(
            name=name, temporary_bytes=max(0, int(point.tensor_stats_fwd_peak_mem)-allocated),
            workspace_bytes=point.tensor_stats_fwd_workspace,
            result_bytes=result_bytes,
        )]
    if name == "core_attention":
        point = PeakPoint()
        _record_tensor_stats_attention_input_peak(module, 0, point, sm)
        live = point.tensor_stats_fwd_peak_mem-point.tensor_stats_fwd_workspace
        tensors = module.input_info.tensors
        if len(tensors) == 3:
            sizes = [t.numel() for t in tensors]
        else:
            batch, seq = tensors[0].shape[:2]
            sizes = [batch*seq*module.head_num*module.head_size,
                     batch*seq*module.kv_head_num*module.head_size,
                     batch*seq*module.kv_head_num*module.v_head_dim]
        profile.tensor_stats_pre = [dict(
            name=f"attention_input_{name}", temporary_bytes=int(live)+tensor_stats_forward_hook_bytes(n, tensors[0].dtype, sm),
            workspace_bytes=tensor_stats_forward_hook_bytes(n, tensors[0].dtype, sm),
            result_bytes=result_bytes,
        ) for name, n in zip('qkv', sizes)]
    return profile


def eager_parameter_bytes(count):
    return count * 52, count * 20


def hidden_result_bytes(models):
    from simumax.core.transformer.language_model_analysis import _tensor_stats_forward_probes
    count = 0
    for model in models:
        if getattr(getattr(model, "strategy", None), "tensor_stats_hidden_states", False):
            probes = _tensor_stats_forward_probes(model, model.get_all_leaf_modules())
            count += sum(4 if name == 'core_attention' else 1 for name, _ in probes.values())
    return count * 16


def metric_buffer_bytes(model):
    slots = model.layer_num + (model.mtp_num_layers or 0) + 2
    router = (model.expert_num or 0) + 6 + 3
    attention = 4 + 8
    logits = 3 * 8 + 4
    return slots * (router * 4 + attention) + logits


class TensorStatsMemoryJob:
    """Zero-duration observation event; explicitly uncalibrated timing."""
    def __init__(self, name, workspace=0, snapshot=0, action=None, result_bytes=0):
        self.result_bytes = result_bytes
        self.name, self.workspace = name, int(workspace)
        self.snapshot, self.action = int(snapshot), action
        self.finished = False

    def step(self, t, ctx):
        if self.finished:
            return True, None
        tracker = getattr(ctx, 'memory_tracker', None)
        if tracker is not None:
            from simumax.core.simu_memory import OpMemoryProfile
            rank, ts = ctx.current_rank, max(t['comp'], t['comm'])
            profile = OpMemoryProfile(op_name='tensor_stats.'+self.name,
                cache_size_bytes=self.snapshot, cache_token_key_override='tensor_stats.adam_snapshot')
            if self.action == 'allocate':
                tracker._allocate_cached_token(rank, ts, profile, 'tensor_stats_optimizer', self.snapshot)
            phase = 'before_forward' if self.name == 'parameters' else 'optimizer'
            tracker._tensor_stats_events(rank, ts, profile, phase,
                [dict(name=self.name, temporary_bytes=self.workspace, result_bytes=self.result_bytes)])
            if self.action == 'free':
                tracker._free_cached_token(rank, ts, profile, 'tensor_stats_optimizer')
        self.finished = True
        return True, None


def attach_iteration_jobs(training_job, optimizer_job, detail):
    """Place snapshots across optimizer sync, never across training activations."""
    from simumax.core.runtime_jobs import FwdQue
    count = detail.get('eager_result_count', 0)
    packing, results = eager_parameter_bytes(count)
    training_job.insert(0, FwdQue(call_stk='tensor_stats.parameters', que=[
        TensorStatsMemoryJob('parameters', max(packing, detail['parameter_workspace_bytes']),
                             result_bytes=results)]))
    snapshot = detail['adam_snapshot_bytes']
    optimizer_job.que.insert(0, TensorStatsMemoryJob('adam_snapshot', snapshot=snapshot, action='allocate'))
    # The current optimizer trace has an aggregate compute atom. Sample Muon
    # recorder workspace at optimizer entry; do not claim per-param timing.
    optimizer_job.que.insert(1, TensorStatsMemoryJob('muon_updates', detail['muon_update_workspace_bytes']))
    optimizer_job.que.append(TensorStatsMemoryJob('gradients_and_adam_updates',
        max(detail['gradient_workspace_bytes'], detail['adam_update_workspace_bytes']-snapshot)))
    optimizer_job.que.append(TensorStatsMemoryJob('snapshot_release', snapshot=snapshot, action='free'))
