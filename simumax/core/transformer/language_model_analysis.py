"""Analysis helpers for language model memory and performance metadata."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import List

from simumax.core.module_base import MetaModule
from simumax.core.config import SIMU_DEBUG
from simumax.core.linear_base import LinearBase
from simumax.core.megatron_runtime import MegatronOffloadRuntimeLayout, offload_saved_tensor_info
from simumax.core.model_struct import InputOutputInfo, RecomputeStatus
from simumax.core.tensor import TensorSize
from simumax.core.tensor_stats_memory import tensor_stats_forward_hook_bytes
from simumax.core.saved_tensor import saved_tensor_specs
from simumax.core.transformer.language_model_runtime import (
    prepare_model_recompute_status,
    register_model_runtime_finalizer,
)


@dataclass
class PeakPoint:
    fwd_peak_path: str = None
    fwd_peak_mem: float = 0.

    bwd_peak_path: str = None
    bwd_peak_mem: float = 0.

    recomp_fwd_peak_path: str = None
    recomp_fwd_peak_mem: float = 0.

    recomp_bwd_peak_path: str = None
    recomp_bwd_peak_mem: float = 0.

    forward_activation_mem_cache: float = 0.
    tensor_stats_fwd_peak_mem: float = 0.
    tensor_stats_fwd_peak_path: str | None = None
    tensor_stats_fwd_workspace: int = 0
    tensor_stats_recompute_peak_mem: float = 0.
    tensor_stats_recompute_peak_path: str | None = None
    tensor_stats_recompute_workspace: int = 0
    offload_cache_released_bytes: float = 0.
    offload_cache_restored_bytes: float = 0.
    offload_cache_saved_bytes_peak: float = 0.
    offload_forward_pending_bytes_peak: int = 0
    offload_forward_pending_at_chunk_end: int = 0
    cur_stage: str = "forward"

    def set_peak(self, path, mem, stage: str):
        self.set_stage(stage)
        if self.cur_stage == "forward":
            self.fwd_peak_path = path
            self.fwd_peak_mem = mem
        elif self.cur_stage == "backward":
            self.bwd_peak_path = path
            self.bwd_peak_mem = mem
        elif self.cur_stage == "recompute_forward":
            self.recomp_fwd_peak_path = path
            self.recomp_fwd_peak_mem = mem
        elif self.cur_stage == "recompute_backward":
            self.recomp_bwd_peak_path = path
            self.recomp_bwd_peak_mem = mem

    def update_peak(self, path, mem, stage: str):
        if mem >= self.peak_mem:
            self.set_peak(path, mem, stage)

    def set_stage(self, stage):
        assert stage in ["forward", "backward", "recompute_forward", "recompute_backward"]
        self.cur_stage = stage

    def set_forward_mem_cache(self, mem_cache):
        self.forward_activation_mem_cache = mem_cache

    @property
    def activation_mem_cache(self):
        return self.forward_activation_mem_cache

    @property
    def peak_mem(self):
        return max(self.fwd_peak_mem, self.bwd_peak_mem, self.recomp_fwd_peak_mem, self.recomp_bwd_peak_mem)

    @property
    def peak_stage(self):
        if self.peak_mem == self.fwd_peak_mem:
            return "forward"
        elif self.peak_mem == self.bwd_peak_mem:
            return "backward"
        elif self.peak_mem == self.recomp_fwd_peak_mem:
            return "recompute_forward"
        else:
            return "recompute_backward"

    @property
    def peak_path(self):
        if self.peak_mem == self.fwd_peak_mem:
            return self.fwd_peak_path
        elif self.peak_mem == self.bwd_peak_mem:
            return self.bwd_peak_path
        elif self.peak_mem == self.recomp_fwd_peak_mem:
            return self.recomp_fwd_peak_path
        else:
            return self.recomp_bwd_peak_path

    def to_dict(self):
        data_dict = asdict(self)
        data_dict["activation_mem_cache"] = self.activation_mem_cache
        data_dict["peak_stage"] = self.peak_stage
        data_dict["peak_path"] = self.peak_path
        data_dict["peak_mem"] = self.peak_mem
        del data_dict["cur_stage"]
        del data_dict["forward_activation_mem_cache"]
        return data_dict

    def __repr__(self):
        return f"PeakPoint(path={self.peak_path}, peak_mem={self.peak_mem/1024/1024/1024:.4f} GB, peak_stage={self.peak_stage})"


def iter_module_tree(model):
    yield from MegatronOffloadRuntimeLayout.iter_module_tree(model)


def _attention_start_ids(model, leaf_nodes):
    scheduled = {id(leaf) for leaf in leaf_nodes}
    starts = set()
    for module in iter_module_tree(model):
        if getattr(module, 'specific_name', None) != 'SelfAttention':
            continue
        if id(module) in scheduled:
            starts.add(id(module))
            continue
        for child in iter_module_tree(module):
            if id(child) in scheduled:
                starts.add(id(child))
                break
    return starts


def _tensor_stats_forward_probes(model, leaf_nodes):
    leaves = {id(module) for module in leaf_nodes}
    probes = {}
    for owner in iter_module_tree(model):
        for name in (
            "embedding", "layernorm", "layernorm_input", "pre_mlp_layernorm", "core_attention",
            "linear_out_proj", "linear_out", "linear_qkv", "linear_fc1",
            "router", "group_linear1", "group_linear2",
        ):
            module = getattr(owner, name, None)
            if id(module) in leaves:
                swiglu = name in ("linear_fc1", "group_linear1") and model.model_config.use_swiglu
                probes[id(module)] = (name, swiglu)
        if owner is model:
            for head in getattr(model, "mtp_linear_out", ()):
                if id(head) in leaves:
                    probes[id(head)] = ("mtp_linear_out", False)
    return probes


def _record_tensor_stats_forward_peak(
    module, cache_before, cache_after, peak_point, stats_hook, *, retained_bytes=0,
):
    name, swiglu, multiprocessor_count = stats_hook
    output = module.output_info
    if isinstance(output, InputOutputInfo) and output:
        output = output[0]
    if not isinstance(output, TensorSize):
        return
    workspace = tensor_stats_forward_hook_bytes(
        output.numel(), output.dtype, multiprocessor_count, swiglu=swiglu,
    )
    # Linear autograd saves its input, not its output. Both allocations are
    # live during the output hook; taking max(cache_after, before + output)
    # incorrectly discards newly saved input whenever the output is larger.
    if isinstance(module, LinearBase):
        live = max(cache_before, cache_after) + output.mem_size
    else:
        live = max(cache_after, cache_before + output.mem_size)
    peak = live + retained_bytes + workspace
    if peak > peak_point.tensor_stats_fwd_peak_mem:
        peak_point.tensor_stats_fwd_peak_mem = peak
        peak_point.tensor_stats_fwd_peak_path = f"{name}: {module.current_full_module_path}"
        peak_point.tensor_stats_fwd_workspace = workspace


def _record_tensor_stats_attention_input_peak(module, cache_before, peak_point, multiprocessor_count):
    """Q/K/V pre-hooks run sequentially, before FA output or LSE exists."""
    tensors = module.input_info.tensors
    if len(tensors) == 3:
        sizes = [tensor.numel() for tensor in tensors]
    else:
        batch, seq = tensors[0].shape[:2]
        sizes = [batch * seq * module.head_num * module.head_size,
                 batch * seq * module.kv_head_num * module.head_size,
                 batch * seq * module.kv_head_num * module.v_head_dim]
    sizes = [int(size) for size in sizes]
    dtype = tensors[0].dtype
    input_bytes = sum(sizes) * module.element_size
    # Discarded checkpoint outputs still exist during these pre-hooks, even
    # though their long-lived input cache is marked as already saved.
    owned = [spec for spec in saved_tensor_specs(module, role="input")
             if spec.save_policy == "already_saved" and spec.owner != "megatron_discard_output"]
    if owned:
        by_key = {}
        for i, spec in enumerate(owned):
            key = spec.dedup_key if spec.dedup_key is not None else ("anonymous", i)
            by_key[key] = max(by_key.get(key, 0), spec.size_bytes)
        known = sum(by_key.values())
        input_bytes -= min(input_bytes, known) if known else input_bytes
    workspaces = [tensor_stats_forward_hook_bytes(size, dtype, multiprocessor_count) for size in sizes]
    index = max(range(3), key=workspaces.__getitem__)
    peak = cache_before + input_bytes + workspaces[index]
    if peak > peak_point.tensor_stats_fwd_peak_mem:
        peak_point.tensor_stats_fwd_peak_mem = peak
        peak_point.tensor_stats_fwd_peak_path = (
            f"attention_input_{'qkv'[index]}: {module.current_full_module_path}"
        )
        peak_point.tensor_stats_fwd_workspace = workspaces[index]


def fine_grained_offload_memory_specs(model):
    # Perf memory is a chunk-local static estimate. Runtime-dependent
    # skip/cancel decisions such as first-front-backward kept-on-GPU groups are
    # modeled precisely by the simulator memory tracker, not by this
    # declaration-level peak estimate.
    if not getattr(model.strategy, "enable_offload_module_overlap", False):
        return []
    if not getattr(model.strategy, "fine_grained_activation_offloading", False):
        return []
    enabled_groups = set(getattr(model.strategy, "offload_modules", None) or [])
    if not enabled_groups:
        return []

    specs = []
    runtime_groups = MegatronOffloadRuntimeLayout.declared_groups(
        model,
        enabled_group_names=enabled_groups,
    )
    last_same_name_group_keys = MegatronOffloadRuntimeLayout.last_same_name_group_keys(
        runtime_groups
    )
    for module in iter_module_tree(model):
        offloader = getattr(module, "fine_grained_activation_offloading", None)
        groups = getattr(offloader, "_groups", {}) if offloader is not None else {}
        for group in groups.values():
            group_name = group.group_name
            if group_name not in enabled_groups:
                continue
            source_module = group.group_start_module
            source_cache_module = getattr(group, "source_cache_module", None) or source_module
            commit_module = group.group_commit_module
            if source_module is None or source_cache_module is None or commit_module is None:
                continue
            info = offload_saved_tensor_info(group)
            offload_bytes = info["bytes"]
            if not info["enabled"]:
                continue
            source_profile = source_cache_module.build_simu_mem_profile(
                phase="fwd",
                include_checkpoint_extra=False,
            )
            if (
                source_profile is None
                or int(source_profile.cache_size_bytes) <= 0
                or source_profile.cache_alloc_phase != "fwd"
            ):
                continue
            cache_size_bytes = int(source_profile.cache_size_bytes)
            if offload_bytes != cache_size_bytes:
                raise NotImplementedError(
                    f"{group_name} offload memory currently supports whole-token "
                    f"offload only, got offload_bytes={offload_bytes}, "
                    f"cache_size_bytes={cache_size_bytes}"
                )
            specs.append(
                {
                    "group_name": group_name,
                    "owner_module": module,
                    "source_module": source_cache_module,
                    "start_module": source_module,
                    "consumer_module": (group.tensor_pop_module
                                        if getattr(group, "explicit_consumer_wait", False)
                                        else source_cache_module),
                    "commit_module": commit_module,
                    "bytes": cache_size_bytes,
                    "last_same_name_in_chunk": (
                        MegatronOffloadRuntimeLayout.group_layout_key(group)
                        in last_same_name_group_keys
                    ),
                    "released": False,
                    "restored": False,
                }
            )
    return specs


def comp_fwd_activations(
    model,
    enable_recompute,
    compute_nodes: List[MetaModule],
    global_cache_mem: int = 0,
    peak_point: PeakPoint = None,
    stage: str = "forward",
    offload_memory_ctx=None,
    tensor_stats_hooks=None,
):
    assert stage in ["forward", "recompute_forward"]
    hook_point = peak_point if stage == "forward" else PeakPoint()
    if not compute_nodes:
        peak_point.update_peak(f"{model.full_name}: empty", global_cache_mem, stage)
        if stage == "forward":
            peak_point.set_forward_mem_cache(global_cache_mem)
        return global_cache_mem
    for m in compute_nodes:
        assert m.is_leaf_module, f"{m.current_full_module_path} is not a leaf module"
        if stage == "recompute_forward" and offload_memory_ctx is not None:
            global_cache_mem = offload_memory_ctx["restore"](m, global_cache_mem)
        act_info = m.get_act_info()
        cache_before = global_cache_mem
        pending_bytes = 0
        if stage == "forward" and offload_memory_ctx is not None:
            pending_bytes = offload_memory_ctx.get("pending_before", lambda _: 0)(m)
        if tensor_stats_hooks and id(m) in tensor_stats_hooks:
            hook_name, _, multiprocessor_count = tensor_stats_hooks[id(m)]
            if hook_name == "core_attention":
                _record_tensor_stats_attention_input_peak(m, cache_before + pending_bytes, hook_point, multiprocessor_count)
        cur_peak_mem = global_cache_mem + pending_bytes + act_info.fwd_peak_mem_no_cache
        peak_point.update_peak(f"{m.full_name}: {m.current_full_module_path}", cur_peak_mem, stage)

        # update global cache size
        if enable_recompute and m.enable_recompute:
            if stage == "recompute_forward" and m.recompute_status != RecomputeStatus.FIRST:
                act_info.cache_for_bwd_mem = act_info.total_activation_mem_cache
                global_cache_mem += act_info.cache_for_bwd_mem
            elif stage == "forward" and m.recompute_status == RecomputeStatus.FIRST:
                act_info.cache_for_bwd_mem = (
                    m.effective_checkpoint_input_cache_mem()
                    if not m.offload_inputs
                    else 0
                )
                act_info.cache_for_bwd_mem += int(
                    getattr(m, "checkpoint_extra_input_cache_bytes", 0)
                )
                global_cache_mem += act_info.cache_for_bwd_mem

        else:
            act_info.cache_for_bwd_mem = m.forward_activation_cache_mem()
            global_cache_mem += act_info.cache_for_bwd_mem

        if stage == "forward" and enable_recompute:
            # if m.recompute_status in [RecomputeStatus.FIRST, RecomputeStatus.LAST, RecomputeStatus.MIDDLE, RecomputeStatus.NO_RECOMPUTE]:
            if m.recompute_status in [RecomputeStatus.FIRST, RecomputeStatus.LAST]:
                if SIMU_DEBUG:
                    print(f"Find {m.recompute_status} node: {m.full_name}")
        if tensor_stats_hooks and id(m) in tensor_stats_hooks:
            _record_tensor_stats_forward_peak(
                m, cache_before, global_cache_mem, hook_point, tensor_stats_hooks[id(m)],
                retained_bytes=act_info.fwd_hook_live_bytes + pending_bytes,
            )
        if stage == "forward" and offload_memory_ctx is not None:
            global_cache_mem = offload_memory_ctx["release"](m, global_cache_mem)
    peak_point.update_peak(f"{m.full_name}: {m.current_full_module_path}", global_cache_mem, stage)

    if stage == "forward":
        peak_point.set_forward_mem_cache(global_cache_mem)
    elif hook_point.tensor_stats_fwd_peak_mem > peak_point.tensor_stats_recompute_peak_mem:
        peak_point.tensor_stats_recompute_peak_mem = hook_point.tensor_stats_fwd_peak_mem
        peak_point.tensor_stats_recompute_peak_path = hook_point.tensor_stats_fwd_peak_path
        peak_point.tensor_stats_recompute_workspace = hook_point.tensor_stats_fwd_workspace

    assert peak_point.peak_mem >= global_cache_mem
    return global_cache_mem


def comp_bwd_only_activations(
    nodes: List[MetaModule],
    global_cache_mem: int = 0,
    peak_point: PeakPoint = None,
    stage="backward",
    offload_memory_ctx=None,
):
    assert stage in ["backward", "recompute_backward"]

    for m in nodes[::-1]:
        assert m.is_leaf_module, f"{m.current_full_module_path} is not a leaf module"
        if offload_memory_ctx is not None:
            global_cache_mem = offload_memory_ctx["restore"](m, global_cache_mem)
        act_info = m.get_act_info()
        cur_peak_mem = global_cache_mem + act_info.bwd_peak_mem_no_cache
        peak_point.update_peak(f"{m.full_name}: {m.current_full_module_path}", cur_peak_mem, stage)

        global_cache_mem -= act_info.cache_for_bwd_mem

        act_info.cache_for_bwd_mem = 0

        if offload_memory_ctx is not None and "after_backward" in offload_memory_ctx:
            global_cache_mem = offload_memory_ctx["after_backward"](m, global_cache_mem)

    return global_cache_mem


def comp_bwd_activations(
    model,
    enable_recompute,
    global_cache_mem: int = 0,
    peak_point: PeakPoint = None,
    offload_memory_ctx=None,
    tensor_stats_hooks=None,
):
    leaf_modules = model.get_all_leaf_modules()
    wait_recompute_nodes: List[MetaModule] = []
    discard_regions_by_trigger = {}
    for leaf in leaf_modules:
        for region in getattr(leaf, "megatron_discard_recompute_regions", []) or []:
            discard_regions_by_trigger.setdefault(id(leaf), []).append(region)
    replayed_discard_regions = set()

    def replay_discard_regions(trigger_leaf, current_cache_mem):
        for region in discard_regions_by_trigger.get(id(trigger_leaf), []):
            if id(region) in replayed_discard_regions:
                continue
            # The recomputed graph remains alive until its own backward.
            # Merely sampling each replay op's transient peak drops its saved
            # intermediates from the consumer's backward window.
            current_cache_mem = comp_fwd_activations(
                model, enable_recompute, region.leaves, current_cache_mem,
                peak_point, stage="recompute_forward",
                offload_memory_ctx=offload_memory_ctx,
                tensor_stats_hooks=tensor_stats_hooks,
            )
            replayed_discard_regions.add(id(region))
        return current_cache_mem

    i = len(leaf_modules)-1
    prepare_recompute_ready = False
    while i >= 0:
        m = leaf_modules[i]
        assert m.is_leaf_module, f"{m.current_full_module_path} is not a leaf module"
        global_cache_mem = replay_discard_regions(m, global_cache_mem)
        if (
            enable_recompute and model._uses_segment_recompute(m) and
            not m.is_recompute_forward_finished and
            not prepare_recompute_ready
        ):
            wait_recompute_nodes.append(m)
            if m.recompute_status == RecomputeStatus.FIRST:
                prepare_recompute_ready = True
            i -= 1
        elif len(wait_recompute_nodes) > 0:
            wait_recompute_nodes = wait_recompute_nodes[::-1]
            global_cache_mem = comp_fwd_activations(
                model,
                enable_recompute,
                wait_recompute_nodes,
                global_cache_mem,
                peak_point,
                stage="recompute_forward",
                offload_memory_ctx=offload_memory_ctx,
                tensor_stats_hooks=tensor_stats_hooks,
            )
            global_cache_mem = comp_bwd_only_activations(
                wait_recompute_nodes,
                global_cache_mem,
                peak_point,
                stage="recompute_backward",
                offload_memory_ctx=offload_memory_ctx,
            )
            for m_ in wait_recompute_nodes:
                m_.is_recompute_forward_finished = True
            wait_recompute_nodes = []
            prepare_recompute_ready = False
        else:
            if offload_memory_ctx is not None:
                global_cache_mem = offload_memory_ctx["restore"](m, global_cache_mem)
            act_info = m.get_act_info()
            cur_peak_mem = global_cache_mem + act_info.bwd_peak_mem_no_cache
            peak_point.update_peak(f"{m.full_name}: {m.current_full_module_path}", cur_peak_mem, "backward")

            global_cache_mem -= act_info.cache_for_bwd_mem
            act_info.cache_for_bwd_mem = 0
            if offload_memory_ctx is not None and "after_backward" in offload_memory_ctx:
                global_cache_mem = offload_memory_ctx["after_backward"](m, global_cache_mem)
            i -= 1

    if len(wait_recompute_nodes) > 0:
        wait_recompute_nodes = wait_recompute_nodes[::-1]
        global_cache_mem = comp_fwd_activations(
            model,
            enable_recompute,
            wait_recompute_nodes,
            global_cache_mem,
            peak_point,
            stage="recompute_forward",
            offload_memory_ctx=offload_memory_ctx,
            tensor_stats_hooks=tensor_stats_hooks,
        )
        global_cache_mem = comp_bwd_only_activations(
            wait_recompute_nodes,
            global_cache_mem,
            peak_point,
            stage="recompute_backward",
            offload_memory_ctx=offload_memory_ctx,
        )

    assert peak_point.peak_mem >= global_cache_mem

    return global_cache_mem


def compute_model_activations(model):
    leaf_nodes = model.get_all_leaf_modules()
    peak_point = PeakPoint()
    enable_recompute = model.strategy.enable_recompute
    tensor_stats_hooks = None
    if model.strategy.tensor_stats_hidden_states:
        multiprocessor_count = None
        if model.strategy.tensor_stats_mode == "fused":
            multiprocessor_count = model.system.accelerator.multiprocessor_count
            if type(multiprocessor_count) is not int or multiprocessor_count <= 0:
                raise ValueError("fused Tensor Stats requires a positive accelerator.multiprocessor_count")
        tensor_stats_hooks = {
            module_id: (name, swiglu, multiprocessor_count)
            for module_id, (name, swiglu) in _tensor_stats_forward_probes(model, leaf_nodes).items()
        }
    offload_specs = fine_grained_offload_memory_specs(model)
    offload_release_by_commit = defaultdict(list)
    offload_restore_by_source = defaultdict(list)
    for spec in offload_specs:
        offload_release_by_commit[id(spec["commit_module"])].append(spec)
        offload_restore_by_source[id(spec["consumer_module"])].append(spec)
    offload_live_saved_mem = 0
    offload_prefetch_after_source = defaultdict(list)
    pending_forward = {}
    pending_launch_before = set()
    pending_launch_after = set()
    defer_activation = getattr(model.strategy, 'offload_moe_act_d2h_at_attention_start', False)
    attention_starts = _attention_start_ids(model, leaf_nodes) if defer_activation else set()
    deferred_forward = False
    # The all2all handler starts the earlier layer's same-name reload after
    # the current group's backward. DeepEP instead anchors its prefetch to
    # communication completion, and must not use this boundary.
    if model.strategy.moe_dispatcher_policy == "all2all":
        later_source_by_name = {}
        for spec in reversed(offload_specs):
            name = spec["group_name"]
            if name in later_source_by_name:
                offload_prefetch_after_source[id(later_source_by_name[name])].append(spec)
            start = spec.get("start_module", spec["source_module"])
            if not start.is_leaf_module:
                start = start.get_all_leaf_modules()[0]
            later_source_by_name[name] = start

    elif (model.strategy.moe_dispatcher_policy == "deepep"
          and getattr(model.strategy, "offload_deepep_no_overlap", False)):
        deferred_forward = True
        # Archived Megatron record_deepep_completion(): combine.backward
        # (dispatch) bootstraps its layer, then prefetches the earlier FC1;
        # dispatch.backward (combine) prefetches the earlier activation.
        # This chunk-local pass deliberately does not invent the next
        # microbatch's forward-completion or pending-D2H state.
        owner_specs = {}
        for spec in offload_specs:
            owner = spec["owner_module"]
            owner_specs.setdefault(id(owner), (owner, []))[1].append(spec)
        earlier_by_name = {}
        for owner, specs in owner_specs.values():
            combine = owner.unpermutation
            dispatch = owner.permutation
            if not combine.is_leaf_module or not dispatch.is_leaf_module:
                raise NotImplementedError("DeepEP static prefetch requires leaf communication boundaries")
            offload_prefetch_after_source[id(combine)].extend(reversed(specs))
            if not defer_activation:
                pending_launch_after.add(id(combine))
            for spec in specs:
                if spec["group_name"] == "expert_fc1":
                    start = spec.get("start_module", spec["source_module"])
                    if not start.is_leaf_module:
                        start = start.get_all_leaf_modules()[0]
                    pending_launch_before.add(id(start))
            for name, boundary in (("expert_fc1", combine), ("moe_act", dispatch)):
                if name in earlier_by_name:
                    offload_prefetch_after_source[id(boundary)].append(earlier_by_name[name])
            for spec in specs:
                earlier_by_name[spec["group_name"]] = spec

    def release_offload_cache(module, current_cache_mem):
        nonlocal offload_live_saved_mem
        for spec in offload_release_by_commit.get(id(module), []):
            if spec["released"]:
                continue
            source_act_info = spec["source_module"].get_act_info()
            size = int(spec["bytes"])
            if int(source_act_info.cache_for_bwd_mem) < size:
                raise RuntimeError(
                    f"{spec['group_name']} offload expected at least source cache {size}, "
                    f"got {source_act_info.cache_for_bwd_mem} at group_commit.forward"
                )
            source_act_info.cache_for_bwd_mem -= size
            current_cache_mem -= size
            offload_live_saved_mem += size
            peak_point.offload_cache_released_bytes += size
            peak_point.offload_cache_saved_bytes_peak = max(
                peak_point.offload_cache_saved_bytes_peak,
                offload_live_saved_mem,
            )
            spec["released"] = True
            if deferred_forward:
                pending_forward[spec["group_name"]] = size
        if id(module) in pending_launch_after:
            pending_forward.pop("moe_act", None)
        peak_point.offload_forward_pending_bytes_peak = max(
            peak_point.offload_forward_pending_bytes_peak, sum(pending_forward.values())
        )
        return current_cache_mem

    def pending_before(module):
        # FC1 D2H starts at the next expert entry. Keep this source as a
        # transient, not a saved cache multiplied by outstanding microbatches.
        # Copy-completion latency and the preceding chunk's initial pending
        # group require schedule-level state and are not inferred here.
        if id(module) in attention_starts:
            pending_forward.pop('moe_act', None)
        if id(module) in pending_launch_before:
            pending_forward.pop("expert_fc1", None)
        return sum(pending_forward.values())

    def restore_specs(specs, current_cache_mem):
        nonlocal offload_live_saved_mem
        for spec in specs:
            if not spec["released"] or spec["restored"]:
                continue
            size = int(spec["bytes"])
            act_info = spec["source_module"].get_act_info()
            if int(act_info.cache_for_bwd_mem) < 0:
                raise RuntimeError(
                    f"{spec['group_name']} offload restore saw negative live cache, "
                    f"got {act_info.cache_for_bwd_mem}"
                )
            act_info.cache_for_bwd_mem += size
            current_cache_mem += size
            offload_live_saved_mem = max(0, offload_live_saved_mem - size)
            peak_point.offload_cache_restored_bytes += size
            spec["restored"] = True
        return current_cache_mem

    def restore_offload_cache(module, current_cache_mem):
        return restore_specs(offload_restore_by_source.get(id(module), []), current_cache_mem)

    def prefetch_after_backward(module, current_cache_mem):
        return restore_specs(offload_prefetch_after_source.get(id(module), []), current_cache_mem)

    offload_memory_ctx = (
        {"release": release_offload_cache, "restore": restore_offload_cache,
         "after_backward": prefetch_after_backward, "pending_before": pending_before}
        if offload_specs
        else None
    )
    global_cache_mem = comp_fwd_activations(
        model,
        enable_recompute=enable_recompute,
        compute_nodes=leaf_nodes,
        global_cache_mem=0,
        peak_point=peak_point,
        offload_memory_ctx=offload_memory_ctx,
        tensor_stats_hooks=tensor_stats_hooks,
    )

    peak_point.offload_forward_pending_at_chunk_end = sum(pending_forward.values())
    global_cache_mem = comp_bwd_activations(
        model,
        enable_recompute=enable_recompute,
        global_cache_mem=global_cache_mem,
        peak_point=peak_point,
        offload_memory_ctx=offload_memory_ctx,
        tensor_stats_hooks=tensor_stats_hooks,
    )
    for spec in offload_specs:
        assert spec["released"] and spec["restored"], (
            f"{spec['group_name']} offload memory lifecycle incomplete: "
            f"released={spec['released']}, restored={spec['restored']}"
        )

    for i, m in enumerate(leaf_nodes):
        assert m._act_info.cache_for_bwd_mem == 0, f"{leaf_nodes[i].full_name}._act_info.cache_for_bwd_mem should be 0, but is {m._act_info.cache_for_bwd_mem/1024/1024:.2f} MB"

    assert global_cache_mem == 0, f"global_cache_mem should be 0, but is {global_cache_mem/1024/1024:.2f} MB"

    return peak_point


def collect_all_gemm_cost_info(model):
    cached = getattr(model, "_all_gemm_cost_info", None)
    if cached is not None:
        return deepcopy(cached)

    all_gemm_info = {
        "Module": [],
        "type": [],
        "B": [],
        "M": [],
        "K": [],
        "N": [],
        "layout": [],
        "accumulate": [],
        "out_dtype": [],
        # "flops": [],
        # "IO": [],
        "compute_cost": [],
        "memory_cost": [],
        "cost": [],
        "bound": [],
    }
    leaf_modules = model.get_all_leaf_modules()
    stages = ["fwd", "bwd_grad_act", "bwd_grad_w"]
    for module in leaf_modules:
        assert module._info_ready, f"{module.full_name} is not ready"
        if isinstance(module, LinearBase):
            cost_info = module.get_cost_info()
            # fwd/bwd_act/bwd_w
            bmnk_info = module.get_gemm_bmnk("all")
            all_gemm_info["B"].extend(bmnk_info["B"])
            all_gemm_info["M"].extend(bmnk_info["M"])
            all_gemm_info["K"].extend(bmnk_info["K"])
            all_gemm_info["N"].extend(bmnk_info["N"])
            all_gemm_info["layout"].extend(bmnk_info["layout"])
            all_gemm_info["accumulate"].extend(bmnk_info["accumulate"])
            all_gemm_info["out_dtype"].extend(bmnk_info["out_dtype"])
            compute_cost = [module.details[stage]["compute_details"]["compute_only_time"] for stage in stages]
            memory_cost = [module.details[stage]["io_details"]["io_time"] for stage in stages]
            bound = ["IO bound" if m_cost > c_cost else "compute bound" for m_cost, c_cost in zip(memory_cost, compute_cost)]
            all_gemm_info["compute_cost"].extend(compute_cost)
            all_gemm_info["memory_cost"].extend(memory_cost)
            all_gemm_info["bound"].extend(bound)
            all_gemm_info["cost"].extend(cost_info.get_all_costs())
            all_gemm_info["Module"].extend([module.full_name + ".fwd", module.full_name + ".bwd_act", module.full_name + ".bwd_w"])
            all_gemm_info["type"].extend([module.__class__.__name__] * 3)
    return all_gemm_info


def collect_op_info(model, return_details=False):
    assert model.init_ready and model.input_info and model.status_ready, "Please initialize the model first!"
    leaf_modules = model.get_all_leaf_modules()
    op_infos = {
        "op": [],
        "input_shapes": [],
        "output_shapes": [],
        "flops": [],
        "IO": [],
        "cost": [],
        "compute_only_time": [],
        "IO_time": [],
        "bound": [],
    }
    if return_details:
        op_infos["compute_only_details"] = []
        op_infos["IO_details"] = []

    for m in leaf_modules:
        # forward
        output_shape = m.output_info_.shapes if isinstance(m.output_info_, InputOutputInfo) else [m.output_info_.shape]
        op_infos["op"].append(m.__class__.__name__)
        op_infos["input_shapes"].append(m.input_info.shapes + ([m.weight.shape] if hasattr(m, "weight") else []))
        op_infos["output_shapes"].append(output_shape)
        op_infos["flops"].append(m._compute_info.fwd_flops)
        op_infos["IO"].append(m._compute_info.fwd_accessed_mem)
        op_infos["cost"].append(m._cost_info.fwd_compute_time)
        print("----------------------", m.full_name, m.details["fwd"])
        op_infos["compute_only_time"].append(m.details["fwd"]["compute_details"]["compute_only_time"])
        op_infos["IO_time"].append(m.details["fwd"]["io_details"]["io_time"])
        op_infos["bound"].append("IO bound" if op_infos["IO_time"][-1] > op_infos["compute_only_time"][-1] else "Compute bound")

        if return_details:
            op_infos["compute_only_details"].append(m.details["fwd"]["compute_details"])
            op_infos["IO_details"].append(m.details["fwd"]["io_details"])

        # bwd for act
        op_infos["op"].append(m.__class__.__name__ + "_bwd_act")
        if hasattr(m, "weight"):
            if isinstance(m, LinearBase):
                weight_shape = [m.get_weight().transpose(-1, -2).shape]
            else:
                weight_shape = [m.weight.shape]
        else:
            weight_shape = []

        op_infos["input_shapes"].append(output_shape + weight_shape)
        op_infos["output_shapes"].append(m.input_info.shapes)
        op_infos["flops"].append(m._compute_info.bwd_grad_act_flops)
        op_infos["IO"].append(m._compute_info.bwd_grad_act_accessed_mem)
        op_infos["cost"].append(m._cost_info.bwd_grad_act_time)
        op_infos["compute_only_time"].append(m.details["bwd_grad_act"]["compute_details"]["compute_only_time"])
        op_infos["IO_time"].append(m.details["bwd_grad_act"]["io_details"]["io_time"])
        op_infos["bound"].append("IO bound" if op_infos["IO_time"][-1] > op_infos["compute_only_time"][-1] else "Compute bound")

        if return_details:
            op_infos["compute_only_details"].append(m.details["bwd_grad_act"]["compute_details"])
            op_infos["IO_details"].append(m.details["bwd_grad_act"]["io_details"])

        # bwd for weight
        if hasattr(m, "get_weight") and m.get_weight():
            if isinstance(m, LinearBase):
                d_w_lhs_shape = [m.input_info.tensors[0].transpose(-1, -2).shape]
            else:
                d_w_lhs_shape = [m.input_info.shapes]
            op_infos["op"].append(m.__class__.__name__ + "_bwd_w")
            op_infos["input_shapes"].append(d_w_lhs_shape + m.output_info_.shapes)
            op_infos["output_shapes"].append([m.get_weight().shape])
            op_infos["flops"].append(m._compute_info.bwd_grad_w_flops)
            op_infos["IO"].append(m._compute_info.bwd_grad_w_accessed_mem)
            op_infos["cost"].append(m._cost_info.bwd_grad_w_time)
            op_infos["compute_only_time"].append(m.details["bwd_grad_w"]["compute_details"]["compute_only_time"])
            op_infos["IO_time"].append(m.details["bwd_grad_w"]["io_details"]["io_time"])
            op_infos["bound"].append("IO bound" if op_infos["IO_time"][-1] > op_infos["compute_only_time"][-1] else "Compute bound")

            if return_details:
                op_infos["compute_only_details"].append(m.details["bwd_grad_w"]["compute_details"])
                op_infos["IO_details"].append(m.details["bwd_grad_w"]["io_details"])

    return op_infos
