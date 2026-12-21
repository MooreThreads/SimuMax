"""Megatron-style runtime declarations used by simulator lowering.

These helpers are intentionally light: they record the source-level Megatron
concepts in module ``forward()`` and leave the actual simulator leaf expansion
to the owning module's ``prefill()``.

Checkpoint replay scope is derived from the modules that actually execute
inside the ``with activation_checkpoint.checkpoint(...):`` block.  This keeps
composite modules close to their forward implementation: the checkpoint region
owns replay semantics, while leaf ``FIRST``/``MIDDLE``/``LAST`` markers remain
only the lowering detail required by the current simulator runtime.
"""

from dataclasses import dataclass, field

from simumax.core import module_tree
from simumax.core import saved_tensor
from simumax.core.model_struct import RecomputeStatus
from simumax.core.recompute import (
    apply_recompute_replay_compute_info,
    apply_recompute_replay_cost_info,
)
from simumax.core.runtime_jobs import (
    append_runtime_job,
    prefill_runtime_job,
    prefill_runtime_marker,
)


class MegatronOffloadRuntimeLayout:
    """Helpers for deriving Megatron chunk offload layout from forward records."""

    @staticmethod
    def module_children(module):
        return module_tree.module_children(module)

    @staticmethod
    def iter_module_tree(root):
        stack = [root]
        while stack:
            module = stack.pop()
            yield module
            children = MegatronOffloadRuntimeLayout.module_children(module)
            stack.extend(reversed(children))

    @staticmethod
    def root_module(module):
        if module is None:
            return None
        getter = getattr(module, "get_root_module", None)
        if getter is not None:
            return getter()
        root = module
        while getattr(root, "parent_module", None) is not None:
            root = root.parent_module
        return root

    @staticmethod
    def module_call_idx(module):
        value = getattr(module, "call_idx", None)
        return value if value is not None else -1

    @classmethod
    def module_first_call_idx(cls, module):
        if module is None:
            return -1
        if getattr(module, "is_leaf_module", False):
            return cls.module_call_idx(module)
        children = cls.module_children(module)
        for child in children:
            value = cls.module_first_call_idx(child)
            if value >= 0:
                return value
        return cls.module_call_idx(module)

    @classmethod
    def module_last_call_idx(cls, module):
        if module is None:
            return -1
        if getattr(module, "is_leaf_module", False):
            return cls.module_call_idx(module)
        children = cls.module_children(module)
        for child in reversed(children):
            value = cls.module_last_call_idx(child)
            if value >= 0:
                return value
        return cls.module_call_idx(module)

    @classmethod
    def group_order_key(cls, group):
        source_module = getattr(group, "group_start_module", None)
        source_cache_module = (
            getattr(group, "source_cache_module", None) or source_module
        )
        commit_module = getattr(group, "group_commit_module", None) or source_module
        return (
            cls.module_first_call_idx(source_module),
            cls.module_last_call_idx(commit_module),
            cls.module_first_call_idx(source_cache_module),
            id(group),
        )

    @classmethod
    def group_layout_key(cls, group):
        source_module = getattr(group, "group_start_module", None)
        source_cache_module = (
            getattr(group, "source_cache_module", None) or source_module
        )
        commit_module = getattr(group, "group_commit_module", None) or source_module
        return (
            getattr(group, "group_name", None),
            cls.module_first_call_idx(source_module),
            cls.module_last_call_idx(commit_module),
            cls.module_first_call_idx(source_cache_module),
        )

    @classmethod
    def declared_groups(cls, root, *, enabled_group_names=None):
        groups = []
        enabled_group_names = (
            set(enabled_group_names) if enabled_group_names is not None else None
        )
        if root is None:
            return groups
        for module in cls.iter_module_tree(root):
            offloader = getattr(module, "fine_grained_activation_offloading", None)
            declared = (
                getattr(offloader, "_groups", {}) if offloader is not None else {}
            )
            for group in declared.values():
                group_name = group.group_name
                if enabled_group_names is not None and group_name not in enabled_group_names:
                    continue
                if getattr(group, "group_start_module", None) is None:
                    continue
                if getattr(group, "group_commit_module", None) is None:
                    continue
                groups.append(group)
        groups.sort(key=cls.group_order_key)
        return groups

    @classmethod
    def last_same_name_group_keys(cls, groups):
        last_by_name = {}
        for group in groups:
            last_by_name[getattr(group, "group_name", None)] = group
        return {cls.group_layout_key(group) for group in last_by_name.values()}

    @classmethod
    def is_last_same_name_in_chunk(cls, group):
        root = cls.root_module(getattr(group, "parent_model", None))
        strategy = getattr(getattr(group, "parent_model", None), "strategy", None)
        enabled_names = getattr(strategy, "offload_modules", None) if strategy is not None else None
        groups = cls.declared_groups(root, enabled_group_names=enabled_names)
        if not groups:
            return True
        return cls.group_layout_key(group) in cls.last_same_name_group_keys(groups)


@dataclass
class MegatronRecomputeRegion:
    """Source-level Megatron checkpoint region.

    ``kind="normal"`` is an ordinary checkpoint replay region.  ``kind="discard"``
    models Megatron's CheckpointWithoutOutput path: the forward output is not a
    long-lived cache and the body is replayed at the registered backward trigger.
    """

    name: str
    kind: str
    module: object = None
    body: object = None
    trigger_module: object = None
    consumer_modules: list = field(default_factory=list)
    extra_input_cache_bytes: int = 0
    discard_output_bytes: int = 0
    leaves: list = field(default_factory=list)

    def first_leaf(self):
        return self.leaves[0] if self.leaves else None

    def last_leaf(self):
        return self.leaves[-1] if self.leaves else None


class MegatronFineGrainedActivationOffloading:
    """Source-level declaration for Megatron saved-tensor activation offload.

    Megatron fine-grained activation offload is driven by saved-tensor hooks:
    forward packs/captures tensors for D2H, and backward unpacks them before
    reuse.  SimuMax records those source boundaries here and lowers them to
    explicit simulator markers in ``prefill()``.
    """

    def __init__(self, parent_model):
        self.parent_model = parent_model
        self._groups = {}

    def reset_forward_state(self):
        self._groups.clear()

    def is_enabled(self, group_name):
        strategy = self.parent_model.strategy
        return (
            strategy.enable_offload_module_overlap
            and group_name in set(strategy.offload_modules or [])
        )

    def group(self, group_name, *, enabled=True):
        if not enabled:
            return MegatronNoopOffloadGroup(self.parent_model, group_name)
        occurrence = sum(g.group_name == group_name for g in self._groups.values())
        group = MegatronOffloadGroup(self.parent_model, group_name)
        group.occurrence = occurrence
        key = group_name if occurrence == 0 else (group_name, occurrence)
        self._groups[key] = group
        return group

    def __call__(
        self,
        module,
        *,
        name,
        saved_tensor_index=0,
        source_cache_module=None,
        enabled=None,
    ):
        if enabled is None:
            enabled = self.is_enabled(name)
        return self.group(name, enabled=enabled).group_start(
            module,
            saved_tensor_index=saved_tensor_index,
            source_cache_module=source_cache_module,
        )

    def build_lowerings(self, args):
        lowerings = []
        for group in self._groups.values():
            lowering = MegatronOffloadGroupLowering.from_saved_tensor_group(
                group=group,
                args=args,
            )
            if lowering is not None:
                lowerings.append(lowering)
        for lowering in lowerings:
            lowering.register_recompute_jobs()
        return lowerings


def configure_deepep_moe_offload_runtime(offload_group):
    """Attach DeepEP/offload stream hints to an activation-offload group.

    This keeps MoE forward code focused on the Megatron dataflow while the
    saved-tensor offload runtime owns placement details for the D2H launch and
    MUSA DeepEP no-overlap dependency.
    """
    if not offload_group:
        return offload_group

    strategy = getattr(getattr(offload_group, "parent_model", None), "strategy", None)
    if strategy is None or getattr(strategy, "moe_dispatcher_policy", None) != "deepep":
        return offload_group

    enabled = bool(getattr(strategy, "offload_deepep_no_overlap", False))
    offload_group.configure_runtime(
        offload_deepep_no_overlap=enabled,
        offload_wait_streams=("deepep",) if enabled else (),
    )
    return offload_group


def commit_activation_offload(offload_group, target_module):
    """Declare the forward point where a saved-tensor offload group may launch."""
    if not offload_group:
        return offload_group
    offload_group.group_commit(target_module)
    return offload_group


class MegatronOffloadGroup:
    def __init__(self, parent_model, group_name):
        self.parent_model = parent_model
        self.group_name = group_name
        self.group_start_module = None
        self.group_commit_module = None
        self.tensor_pop_module = None
        self.source_cache_module = None
        self.saved_tensor_index = 0
        self.discard_output_and_register_recompute_module = None
        self.recompute_module = None
        self.runtime_options = {}

    def group_start(self, module, *, saved_tensor_index=0, source_cache_module=None):
        """Declare the module whose saved tensor is captured for offload."""
        self.group_start_module = module
        self.source_cache_module = source_cache_module or module
        self.tensor_pop_module = self.source_cache_module
        self.reload_trigger_module = self.source_cache_module
        self.saved_tensor_index = saved_tensor_index
        return self

    def __enter__(self):
        from simumax.core.runtime import record_offload_group_boundary
        self.start_recorded = record_offload_group_boundary(self, "start") is not None
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def group_commit(self, module):
        """Declare the forward point after which D2H may start."""
        self.group_commit_module = module

    def group_offload(self, tensor, forced_released_tensors=None, delay_offload=False,
                      *, commit_module=None):
        """Megatron identity commit; placement follows the executed forward site.

        forced_released_tensors are ownership hints only: the supported cache
        token is released by lowering, not by mutating descriptor storage.
        CUDA graph replay delay is outside the supported scope.
        """
        if delay_offload:
            raise NotImplementedError("delay_offload requires CUDA graph replay support")
        self.group_commit(commit_module or self.parent_model.last_called_module())
        if self.group_commit_module is None:
            raise RuntimeError("group_offload requires an executed commit module")
        from simumax.core.runtime import record_offload_group_boundary
        self.commit_recorded = record_offload_group_boundary(self, "commit") is not None
        return tensor

    def consumer_wait(self, module):
        """Declare the first backward consumer, before its backward body."""
        self.tensor_pop_module = module
        self.explicit_consumer_wait = True
        return self

    def configure_runtime(self, **options):
        """Attach simulator lowering hints at the source forward site.

        Fine-grained offload groups are declared in model forward code.  Keeping
        DeepEP/offload placement hints on that group avoids making the generic
        lowering path infer special cases from module names.
        """
        self.runtime_options.update({k: v for k, v in options.items() if v is not None})
        return self


class MegatronNoopOffloadGroup:
    def __init__(self, parent_model, group_name):
        self.parent_model = parent_model
        self.group_name = group_name

    def __bool__(self):
        return False

    def group_start(self, module, *, saved_tensor_index=0, source_cache_module=None):
        return self

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def group_commit(self, module):
        return None

    def group_offload(self, tensor, forced_released_tensors=None, delay_offload=False,
                      *, commit_module=None):
        return tensor

    def consumer_wait(self, module):
        return self

    def configure_runtime(self, **options):
        return self


class MegatronActivationCheckpoint:
    def __init__(self, parent_model):
        self.parent_model = parent_model
        self._last_checkpoint_module = None
        self._last_region = None
        self._regions = []

    def reset_forward_state(self):
        self._last_checkpoint_module = None
        self._last_region = None
        self._regions = []

    def checkpoint(
        self,
        module=None,
        *,
        name=None,
        capture_body=False,
        enabled=True,
        saved_input_tensors=None,
    ):
        """Declare a Megatron checkpoint region.

        Enabled checkpoints open a forward-trace window.  On exit, the modules
        that actually ran inside the ``with`` block are canonicalized into one
        replay body and marked as a checkpoint region.  This is true for both
        module-shaped checkpoints, such as layernorm or dense MLP, and
        function-shaped checkpoints such as MLA ``qkv_up_proj_and_rope_apply``.

        ``capture_body=True`` is kept as a readability/compatibility hint for
        function-shaped checkpoints, but it no longer selects a separate
        mechanism.  The trace window observes module calls; it cannot inspect
        arbitrary Python local ``TensorSize`` objects passed to the source-level
        checkpoint function.  Multi-input Megatron functions must pass extra
        saved function arguments through ``saved_input_tensors`` so formula and
        simulator memory account for those checkpoint inputs.
        """
        return MegatronCheckpointScope(
            self,
            module,
            name=name,
            capture_body=capture_body,
            enabled=enabled,
            saved_input_tensors=saved_input_tensors,
        )

    def discard_output_and_register_recompute(
        self,
        output,
        *,
        discard_output_module,
        recompute_module=None,
        discarded_output_consumer_modules=None,
        offload_group=None,
    ):
        recompute_module = recompute_module or self._last_checkpoint_module
        if recompute_module is None:
            raise RuntimeError(
                "activation_checkpoint.checkpoint() must be called before "
                "discard_output_and_register_recompute()"
            )
        region = self._find_region_for_body(recompute_module)
        if region is None:
            region = self._new_region(
                name=getattr(recompute_module, "name", None)
                or getattr(recompute_module, "full_name", None)
                or recompute_module.__class__.__name__,
                kind="discard",
                module=recompute_module,
                body=recompute_module,
            )
        region.kind = "discard"
        region.trigger_module = discard_output_module
        region.consumer_modules = self._discarded_output_consumers(
            region,
            fallback_modules=discarded_output_consumer_modules,
        )
        self._mark_discard_region(region)
        self._mark_discarded_output_consumers(region)
        self._mark_discard_output_duplicate_peak(region)
        if offload_group:
            offload_group.recompute_module = recompute_module
            offload_group.discard_output_and_register_recompute_module = discard_output_module
        return output

    def _new_region(self, *, name, kind, module=None, body=None, extra_input_cache_bytes=0):
        region = MegatronRecomputeRegion(
            name=name,
            kind=kind,
            module=module,
            body=body or module,
            extra_input_cache_bytes=int(extra_input_cache_bytes or 0),
        )
        region.leaves = self._leaf_modules(region.body)
        self._regions.append(region)
        self._last_region = region
        return region

    def _find_region_for_body(self, body):
        for region in reversed(self._regions):
            if region.body is body or region.module is body:
                return region
        return None

    @staticmethod
    def _leaf_modules(module_or_body):
        if module_or_body is None:
            return []
        if hasattr(module_or_body, "leaf_modules"):
            return module_or_body.leaf_modules()
        ordered = module_tree.module_children(module_or_body)
        if getattr(module_or_body, "is_leaf_module", False) or not ordered:
            return [module_or_body]
        leaves = []
        for child in ordered:
            leaves.extend(MegatronActivationCheckpoint._leaf_modules(child))
        return leaves

    @staticmethod
    def _last_leaf(module_or_body):
        leaves = MegatronActivationCheckpoint._leaf_modules(module_or_body)
        return leaves[-1] if leaves else module_or_body

    @staticmethod
    def _normalize_modules(modules):
        if modules is None:
            return []
        if isinstance(modules, (list, tuple, set)):
            return [module for module in modules if module is not None]
        return [modules]

    @staticmethod
    def _mark_recompute_leaf(leaf):
        leaf.enable_recompute = True
        # A checkpoint scope learns its exact body from the forward trace.  By
        # then a SimuMax leaf has already computed its forward compute/cost
        # records, so changing only ``enable_recompute`` would omit replay from
        # the estimate.  Refresh the replay projections when ownership of the
        # leaf is assigned to the region.
        if getattr(leaf, "_info_ready", False):
            apply_recompute_replay_compute_info(leaf)
            apply_recompute_replay_cost_info(leaf)

    @staticmethod
    def _mark_checkpoint_input_owner(region):
        first_leaf = region.first_leaf()
        if first_leaf is None:
            return
        saved_tensor.add_saved_tensor_spec(
            first_leaf,
            role="input",
            size_bytes=first_leaf.checkpoint_input_cache_mem(),
            owner="megatron_checkpoint",
            lifetime="forward_to_backward",
            dedup_key=f"checkpoint:{id(region)}:{id(first_leaf)}",
            save_policy="saved",
        )

    @classmethod
    def _refresh_region_recompute_info(cls, module):
        # Like _mark_recompute_leaf: a module whose info is not computed yet
        # (e.g. the checkpoint body fell back to a parent still in forward)
        # will aggregate its children itself later.
        if not getattr(module, "_info_ready", False):
            return
        children = module_tree.forward_order_modules(module)
        if not children:
            return
        for child in children:
            cls._refresh_region_recompute_info(child)

        compute_info = module.get_compute_info()
        compute_info.recompute_flops = sum(
            child.get_compute_info().recompute_flops for child in children
        )
        compute_info.recompute_accessed_mem = sum(
            child.get_compute_info().recompute_accessed_mem for child in children
        )

        cost_info = module.get_cost_info()
        cost_info.recompute_compute_time = sum(
            child.get_cost_info().recompute_compute_time for child in children
        )
        cost_info.recompute_net_time = sum(
            child.get_cost_info().recompute_net_time for child in children
        )
        cost_info.recompute_net_exposed_time = sum(
            child.get_cost_info().recompute_net_exposed_time for child in children
        )

    def _mark_checkpoint_region(self, region):
        region.leaves = self._leaf_modules(region.body)
        region_leaf_count = len(region.leaves)
        for idx, leaf in enumerate(region.leaves):
            self._mark_recompute_leaf(leaf)
            leaf.megatron_checkpoint_body_leaf = True
            leaf.megatron_checkpoint_body_index = idx
            leaf.megatron_checkpoint_body_size = region_leaf_count
            if idx == 0:
                leaf.recompute_status = RecomputeStatus.FIRST
            elif idx == region_leaf_count - 1:
                leaf.recompute_status = RecomputeStatus.LAST
            else:
                leaf.recompute_status = RecomputeStatus.MIDDLE
        for module in getattr(region.body, "modules", []) or []:
            self._refresh_region_recompute_info(module)
        self._mark_checkpoint_input_owner(region)

    def _mark_discard_region(self, region):
        trigger_leaf = self._last_leaf(region.trigger_module)
        region.leaves = self._leaf_modules(region.body)
        region_leaf_count = len(region.leaves)
        for idx, leaf in enumerate(region.leaves):
            self._mark_recompute_leaf(leaf)
            leaf.megatron_discard_output_region = region
            # The whole region is replayed at the trigger.  Only the first leaf
            # is a checkpoint-input boundary in the original forward; later
            # leaves rebuild their inputs during recompute_forward.
            leaf.megatron_discard_body_leaf = True
            leaf.megatron_discard_body_index = idx
            leaf.megatron_discard_body_size = region_leaf_count
            leaf.megatron_defer_recompute_to_trigger = True
            if idx == 0:
                leaf.recompute_status = RecomputeStatus.FIRST
            elif idx == region_leaf_count - 1:
                leaf.recompute_status = RecomputeStatus.LAST
            else:
                leaf.recompute_status = RecomputeStatus.MIDDLE
        if trigger_leaf is not None:
            jobs = list(getattr(trigger_leaf, "megatron_discard_recompute_regions", []) or [])
            if region not in jobs:
                jobs.append(region)
            trigger_leaf.megatron_discard_recompute_regions = jobs

    def _mark_discarded_output_consumers(self, region):
        # CheckpointWithoutOutput discards the checkpoint body's output after
        # the original forward.  Its direct consumers must not keep that output
        # as a long-lived backward input cache; it is replayed at the trigger
        # instead.  This is separate from trigger timing: for layernorm the
        # trigger is an attention/MLP output, while the discarded-output
        # consumers are the first attention/MLP leaves.
        region_output_ids = self._region_output_tensor_ids(region)
        matched_output_tensors = {}
        for module in region.consumer_modules:
            for leaf in self._leaf_modules(module):
                matched_bytes = self._matched_input_bytes(leaf, region_output_ids)
                for tensor in self._matched_input_tensors(leaf, region_output_ids):
                    matched_output_tensors[getattr(tensor, "id", id(tensor))] = tensor
                leaf.megatron_discarded_checkpoint_input = True
                leaf.megatron_discarded_checkpoint_input_bytes = (
                    int(getattr(leaf, "megatron_discarded_checkpoint_input_bytes", 0))
                    + matched_bytes
                )
                saved_tensor.mark_activation_input_already_saved(
                    leaf,
                    owner="megatron_discard_output",
                    size_bytes=matched_bytes,
                    dedup_key=f"discard:{id(region)}:{id(leaf)}",
                )
                regions = list(
                    getattr(leaf, "megatron_discarded_checkpoint_input_regions", [])
                    or []
                )
                if region not in regions:
                    regions.append(region)
                leaf.megatron_discarded_checkpoint_input_regions = regions
        region.discard_output_bytes = int(
            sum(
                tensor.get_memory_size()
                for tensor in matched_output_tensors.values()
                if hasattr(tensor, "get_memory_size")
            )
        )

    def _mark_discard_output_duplicate_peak(self, region):
        trigger_leaf = self._last_leaf(region.trigger_module)
        if trigger_leaf is None or region.discard_output_bytes <= 0:
            return
        if (
            region.name == "mla_up_proj"
            and self.parent_model.strategy.megatron_recompute_share_storage
        ):
            return
        # Megatron CheckpointWithoutOutput has two related live windows:
        #
        # 1. During ``_recompute()``, Megatron recomputes fresh outputs, copies
        #    them back into the resized ``self.outputs`` storage, and stores the
        #    fresh outputs in ``ctx.outputs``.  This means the restored
        #    ``self.outputs`` storage and the fresh ``ctx.outputs`` storage are
        #    both live; without this extra peak term SimuMax would only count
        #    the consumer input side and under-estimate real Megatron memory.
        # 2. During the consumer backward, the restored ``self.outputs`` is the
        #    consumer input while ``ctx.outputs`` remains live until the nested
        #    ``torch.autograd.backward(outputs, args)`` returns.
        #
        # SimuMax intentionally uses a consumer-bwd-window approximation here:
        # the restored ``self.outputs`` is already covered by the consumer peak,
        # and this extra term models only the duplicate ctx-side copy at the
        # trigger leaf's bwd peak.  We do not separately model the short
        # resize/copy overlap inside ``_recompute()`` because current global
        # peaks are bwd-dominated.  This is peak-only, not long-lived fwd cache.
        duplicate_bytes = int(region.discard_output_bytes)
        trigger_leaf.megatron_cwo_duplicate_output_bytes = (
            int(getattr(trigger_leaf, "megatron_cwo_duplicate_output_bytes", 0))
            + duplicate_bytes
        )
        trigger_leaf.get_act_info().bwd_peak_mem_no_cache += duplicate_bytes

    @staticmethod
    def _tensors_from_info(info):
        if info is None:
            return []
        if hasattr(info, "tensors"):
            return list(info.tensors)
        return [info]

    def _region_output_tensor_ids(self, region):
        tensor_ids = set()
        for leaf in self._leaf_modules(region.body):
            for tensor in self._tensors_from_info(getattr(leaf, "output_info", None)):
                tensor_ids.add(getattr(tensor, "id", id(tensor)))
        return tensor_ids

    def _matched_input_bytes(self, leaf, tensor_ids):
        matched = 0
        for tensor in self._tensors_from_info(getattr(leaf, "input_info", None)):
            if getattr(tensor, "id", id(tensor)) in tensor_ids:
                if hasattr(tensor, "get_memory_size"):
                    matched += tensor.get_memory_size()
        return int(matched)

    def _matched_input_tensors(self, leaf, tensor_ids):
        return [
            tensor
            for tensor in self._tensors_from_info(getattr(leaf, "input_info", None))
            if getattr(tensor, "id", id(tensor)) in tensor_ids
        ]

    def _all_parent_leaves(self):
        return self._leaf_modules(self.parent_model)

    def _discarded_output_consumers(self, region, *, fallback_modules=None):
        """Infer direct consumers of a discarded checkpoint output from forward dataflow.

        CheckpointWithoutOutput discards the checkpoint function outputs after
        the original forward.  The modules that consumed those exact TensorSize
        objects must not keep them as long-lived activation cache.  We derive
        that set from the region leaves' recorded outputs and later leaf inputs
        instead of requiring every attention/MLP variant to hand-code its first
        consumer modules.
        """
        output_tensor_ids = self._region_output_tensor_ids(region)
        region_leaves = set(self._leaf_modules(region.body))
        consumers = []
        if output_tensor_ids:
            for leaf in self._all_parent_leaves():
                if leaf in region_leaves:
                    continue
                input_tensor_ids = {
                    getattr(tensor, "id", id(tensor))
                    for tensor in self._tensors_from_info(
                        getattr(leaf, "input_info", None)
                    )
                }
                if output_tensor_ids.intersection(input_tensor_ids):
                    matched_bytes = self._matched_input_bytes(leaf, output_tensor_ids)
                    act_cache = int(leaf.get_act_info().total_activation_mem_cache)
                    if act_cache < matched_bytes:
                        continue
                    consumers.append(leaf)
        if consumers:
            return consumers
        if fallback_modules is not None:
            return self._normalize_modules(fallback_modules)
        return self._normalize_modules(region.trigger_module)

    def build_lowerings(self, args):
        lowerings = []
        for region in self._regions:
            if region.kind == "discard" and region.trigger_module is not None:
                lowerings.append(MegatronDiscardOutputRecomputeLowering(region))
        for lowering in lowerings:
            lowering.register_recompute_jobs()
        return lowerings


class MegatronCheckpointScope:
    def __init__(
        self,
        activation_checkpoint,
        module,
        *,
        name=None,
        capture_body=False,
        enabled=True,
        saved_input_tensors=None,
    ):
        self.activation_checkpoint = activation_checkpoint
        self.module = module
        self.name = name
        self.capture_body = capture_body
        self.enabled = enabled
        self.saved_input_tensors = list(saved_input_tensors or [])
        self._start_child_index = None
        self._captured_modules = []
        self._captured_leaves = []
        self._capture_active = False
        self._region = None
        self._capture_hook_fn = self._capture_hook
        self._registered_hook_modules = []

    def _saved_input_cache_bytes(self):
        return int(
            sum(
                tensor.get_memory_size()
                for tensor in self.saved_input_tensors
                if hasattr(tensor, "get_memory_size")
            )
        )

    def __enter__(self):
        if self.enabled:
            parent = self.activation_checkpoint.parent_model
            self._start_child_index = module_tree.forward_order_count(parent)
            self._capture_active = True
            self._register_capture_hooks(parent)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.enabled:
            self._capture_active = False
            self._unregister_capture_hooks()
            parent = self.activation_checkpoint.parent_model
            modules = module_tree.forward_order_slice(
                parent,
                self._start_child_index,
            )
            modules = self._trace_body_modules(self._captured_modules, modules)
            if not modules and self.module is not None:
                modules = [self.module]
            leaves = self._trace_body_leaves(modules, self._captured_leaves)
            body = MegatronCheckpointBody(
                name=self._region_name(default="checkpoint_body"),
                modules=modules,
                leaves=leaves,
                extra_input_cache_bytes=self._saved_input_cache_bytes(),
            )
            self.activation_checkpoint._last_checkpoint_module = body
            self._region = self.activation_checkpoint._new_region(
                name=self._region_name(default="checkpoint"),
                kind="normal",
                module=self.module,
                body=body,
                extra_input_cache_bytes=self._saved_input_cache_bytes(),
            )
            self.activation_checkpoint._mark_checkpoint_region(self._region)
            # A function checkpoint may span child composites (projection,
            # norms, transformer, ...). Its declaring parent must schedule
            # the complete captured region; child-local replay alone can
            # release caches whose recompute forward was never executed.
            parent.configure_runtime_prefill(prepare_status=True)
            parent.enable_block_recompute_schedule = True
        return False

    def _region_name(self, *, default):
        if self.name:
            return self.name
        if self.module is not None:
            return getattr(self.module, "name", None) or getattr(
                self.module, "full_name", None
            ) or default
        return default

    def _capture_hook(self, module, *_args):
        if not self._capture_active:
            return
        if module is self.activation_checkpoint.parent_model:
            return
        ordered = module_tree.module_children(module, prefer_runtime=False)
        if getattr(module, "is_leaf_module", False) or not ordered:
            self.activation_checkpoint._mark_recompute_leaf(module)
            if module not in self._captured_leaves:
                self._captured_leaves.append(module)
        if module not in self._captured_modules:
            self._captured_modules.append(module)

    def _register_capture_hooks(self, module):
        if module not in self._registered_hook_modules:
            module.add_forward_pre_hooks(self._capture_hook_fn)
            self._registered_hook_modules.append(module)
        for child in module_tree.known_child_modules(module):
            self._register_capture_hooks(child)

    def _unregister_capture_hooks(self):
        for module in self._registered_hook_modules:
            hooks = getattr(module, "forward_pre_hooks", None)
            if not hooks:
                continue
            module.forward_pre_hooks = [
                hook for hook in hooks if hook is not self._capture_hook_fn
            ]
        self._registered_hook_modules = []

    @staticmethod
    def _is_descendant_of(module, ancestor):
        parent = getattr(module, "parent_module", None)
        while parent is not None:
            if parent is ancestor:
                return True
            parent = getattr(parent, "parent_module", None)
        return False

    @classmethod
    def _trace_body_modules(cls, captured, dynamic_modules):
        """Return a replay body from observed forward calls.

        Forward hooks catch existing modules.  The parent ordered-module delta
        catches dynamically-created function modules that did not exist when
        the scope registered hooks.  Composite parents and their descendants can
        both appear in that union, so keep the earliest parent and drop nested
        duplicates.  The resulting sequence is the semantic replay body for the
        checkpoint region.
        """
        merged = []
        for module in list(captured or []) + list(dynamic_modules or []):
            if module is None:
                continue
            if any(existing is module for existing in merged):
                continue
            if any(cls._is_descendant_of(module, existing) for existing in merged):
                continue
            merged = [
                existing
                for existing in merged
                if not cls._is_descendant_of(existing, module)
            ]
            merged.append(module)
        return merged

    @classmethod
    def _trace_body_leaves(cls, modules, captured_leaves):
        leaves = []

        def append_leaf(leaf):
            if leaf is not None and leaf not in leaves:
                leaves.append(leaf)

        for leaf in captured_leaves or []:
            if not modules or any(
                leaf is module or cls._is_descendant_of(leaf, module)
                for module in modules
            ):
                append_leaf(leaf)

        for module in modules or []:
            if any(
                leaf is module or cls._is_descendant_of(leaf, module)
                for leaf in captured_leaves or []
            ):
                continue
            for leaf in MegatronActivationCheckpoint._leaf_modules(module):
                append_leaf(leaf)

        return leaves


class MegatronCheckpointBody:
    """A checkpoint replay body that can contain one or more SimuMax modules."""

    def __init__(self, name, modules, leaves=None, extra_input_cache_bytes=0):
        self.name = name
        self.modules = list(modules or [])
        self._leaves = list(leaves or [])
        self.extra_input_cache_bytes = int(extra_input_cache_bytes or 0)
        first_leaf = self.first_leaf()
        if first_leaf is not None and self.extra_input_cache_bytes > 0:
            first_leaf.checkpoint_extra_input_cache_bytes = (
                int(getattr(first_leaf, "checkpoint_extra_input_cache_bytes", 0))
                + self.extra_input_cache_bytes
            )

    def leaf_modules(self):
        if self._leaves:
            return list(self._leaves)
        leaves = []

        for module in self.modules:
            leaves.extend(MegatronActivationCheckpoint._leaf_modules(module))
        return leaves

    def first_leaf(self):
        leaves = self.leaf_modules()
        return leaves[0] if leaves else None

    def last_leaf(self):
        leaves = self.leaf_modules()
        return leaves[-1] if leaves else None


class MegatronDiscardOutputRecomputeJob:
    """Replay a discard-output checkpoint body at its registered bwd trigger."""

    def __init__(self, region):
        self.region = region

    def prefill_bwd(self):
        from simumax.core.runtime_jobs import RecomputeBlockJob

        fwd_jobs = []
        discard_output_bwd_jobs = []
        for leaf in self.region.leaves:
            for job in getattr(leaf, "recompute_discard_output_bwd_jobs", []) or []:
                discard_output_bwd_jobs.append(prefill_runtime_job(job, "prefill_bwd"))
            for job in getattr(leaf, "recompute_fwd_pre_jobs", []) or []:
                fwd_jobs.append(prefill_runtime_job(job, "prefill_recompute_fwd"))
            fwd_jobs.append(leaf.prefill_recompute_fwd())
        return RecomputeBlockJob(
            call_stk=f"megatron_discard_output:{self.region.name}",
            fwd_jobs=fwd_jobs,
            bwd_jobs=[],
            discard_output_bwd_jobs=discard_output_bwd_jobs,
        )


class MegatronDiscardOutputRecomputeLowering:
    def __init__(self, region):
        self.region = region

    @staticmethod
    def _last_recompute_leaf(module_or_body):
        return MegatronActivationCheckpoint._last_leaf(module_or_body)

    def register_recompute_jobs(self):
        trigger_leaf = self._last_recompute_leaf(self.region.trigger_module)
        job = getattr(self.region, "_trigger_job", None)
        if job is None:
            job = MegatronDiscardOutputRecomputeJob(self.region)
            self.region._trigger_job = job
        # Tensor backward hooks run in registration order. BwdStk executes
        # its entries in reverse, so prepend newly registered hooks. This is
        # essential for QKV replay -> FA replay on a shared projection trigger.
        jobs = list(getattr(trigger_leaf, "recompute_bwd_pre_jobs", []) or [])
        if job not in jobs:
            jobs.insert(0, job)
        trigger_leaf.recompute_bwd_pre_jobs = jobs

    def prefill_runtime_only_markers(self, args, call_stk, com_buff=None):
        return None

    def prefill_before_layer(self, layer, args, call_stk, com_buff=None):
        return []

    def prefill_after_layer(self, layer, args, call_stk, com_buff=None):
        return []


def offload_saved_tensor_info(group):
    """Common eligibility contract for simulator, perf timing and memory.

    This describes the supported saved activation input, not a complete torch
    saved_tensors_hooks implementation. Parameters and wrapper tensors require
    a future tensor runtime and are not inferred from module names.
    """
    tensor = MegatronOffloadGroupLowering._saved_tensor_from_group(group)
    strategy = group.parent_model.strategy
    numel = tensor.numel()
    dtype = getattr(tensor, "dtype", None) or strategy.dtype
    size = numel * group.parent_model.dtype_to_element_size[dtype]
    preferred = not (getattr(tensor, "_TE_do_not_offload", False)
                     or getattr(tensor, "_do_not_offload", False))
    enabled = preferred and numel >= strategy.min_offloaded_tensor_size and size > 0
    return {"numel": numel, "bytes": int(size), "enabled": enabled,
            "skip_reason": None if enabled else
            ("offload_preference" if not preferred else "tensor_size_threshold")}


class MegatronOffloadGroupLowering:
    """Lower one Megatron offload group declaration to simulator markers."""

    def __init__(
        self,
        *,
        group,
        group_start_marker,
        tensor_pop_marker,
        group_commit_marker,
    ):
        self.group = group
        self.group_start_marker = group_start_marker
        self.tensor_pop_marker = tensor_pop_marker
        self.group_commit_marker = group_commit_marker

    @classmethod
    def from_saved_tensor_group(
        cls,
        *,
        group,
        args,
        specific_name=None,
    ):
        """Build a lowering from the tensor captured by ``group_start``.

        The default Megatron fine-grained activation offload contract is that
        saved-tensor hooks capture tensors used by the wrapped module.  SimuMax
        models the first saved input by default, which covers the currently
        supported groups.  More complex groups can pass a different
        ``saved_tensor_index`` to ``group_start`` before using this factory.
        """
        # Lazy import keeps this declaration module independent from simulator
        # leaf classes during normal model construction.
        from simumax.core.simu_models import (
            ModuleOffloadGroupCommitModel,
            ModuleOffloadGroupStartModel,
            ModuleOffloadTensorPopModel,
        )

        parent = group.parent_model
        info = offload_saved_tensor_info(group)
        offload_bytes = info["bytes"]
        min_numel = int(parent.strategy.min_offloaded_tensor_size)
        element_size = parent.dtype_to_element_size[parent.strategy.dtype]
        enabled = info["enabled"]
        uses_discard_output_recompute = bool(
            group.recompute_module is not None
            and group.discard_output_and_register_recompute_module is not None
        )
        if (getattr(group, "explicit_consumer_wait", False)
                and group.tensor_pop_module is not group.source_cache_module
                and (uses_discard_output_recompute
                     or getattr(group.source_cache_module, "enable_recompute", False))):
            raise NotImplementedError(
                "moving a checkpoint offload consumer across its replay boundary is unsupported"
            )
        last_same_name_in_chunk = (
            MegatronOffloadRuntimeLayout.is_last_same_name_in_chunk(group)
        )

        metadata = {
            "overlap_family": "offload",
            "schedule_type": "megatron_fine_grained_activation_offload",
            "module_type": parent.__class__.__name__,
            "group_name": group.group_name,
            "source_cache_module": group.source_cache_module.__class__.__name__,
            "commit_module": group.group_commit_module.__class__.__name__,
            "selective_recompute": uses_discard_output_recompute,
            "offload_bytes": int(offload_bytes),
            "min_offloaded_numel": min_numel,
            "min_offloaded_bytes": int(min_numel * element_size),
            "enabled": enabled,
            "skip_reason": info["skip_reason"],
            "last_same_name_in_chunk": last_same_name_in_chunk,
            "runtime_skip_candidate": last_same_name_in_chunk,
        }
        parent._overlap_schedule_records.append(metadata)
        if not enabled:
            return None

        specific_name = specific_name or f"{group.group_name}_offload"
        occurrence = getattr(group, "occurrence", 0)
        if occurrence:
            specific_name += f"_group{occurrence}"
        rendezvous_scope = f"offload-{args.rank}"
        if getattr(parent.strategy, "enable_offload_timing_modeling", False):
            d2h_ms = parent.system.compute_offload_transfer_time(
                offload_bytes,
                direction="d2h",
            )
            h2d_ms = parent.system.compute_offload_transfer_time(
                offload_bytes,
                direction="h2d",
            )
        else:
            d2h_ms = 0.0
            h2d_ms = 0.0
        start_marker = ModuleOffloadGroupStartModel(
            group_name=group.group_name,
            global_rank=args.rank,
            rendezvous_scope=rendezvous_scope,
            specific_name=specific_name,
        )
        runtime_options = getattr(group, "runtime_options", {}) or {}
        start_marker.offload_deepep_no_overlap = bool(runtime_options.get("offload_deepep_no_overlap", False))
        commit_marker = ModuleOffloadGroupCommitModel(
            group_name=group.group_name,
            offload_bytes=offload_bytes,
            d2h_ms=d2h_ms,
            h2d_ms=h2d_ms,
            global_rank=args.rank,
            rendezvous_scope=rendezvous_scope,
            specific_name=specific_name,
            offload_deepep_no_overlap=bool(runtime_options.get("offload_deepep_no_overlap", False)),
            offload_wait_streams=runtime_options.get("offload_wait_streams"),
            offload_signal_streams=runtime_options.get("offload_signal_streams"),
            last_same_name_in_chunk=last_same_name_in_chunk,
        )
        commit_marker.defer_d2h_to_attention = bool(
            group.group_name == "moe_act"
            and parent.strategy.offload_moe_act_d2h_at_attention_start
        )
        tensor_pop_marker = ModuleOffloadTensorPopModel(
            group_name=group.group_name,
            h2d_ms=h2d_ms,
            global_rank=args.rank,
            rendezvous_scope=rendezvous_scope,
            specific_name=specific_name,
        )
        for marker in (start_marker, commit_marker, tensor_pop_marker):
            marker.group_identity = (group.group_name if not occurrence
                                     else f"{group.group_name}@{occurrence}")
        return cls(
            group=group,
            group_start_marker=start_marker,
            tensor_pop_marker=tensor_pop_marker,
            group_commit_marker=commit_marker,
        )

    @staticmethod
    def _saved_tensor_from_group(group):
        input_info = getattr(group.group_start_module, "input_info", None)
        tensors = getattr(input_info, "tensors", None)
        if not tensors:
            raise RuntimeError(
                f"{group.group_name} offload lowering cannot infer saved tensor "
                "from group_start module input_info"
            )
        tensor_index = getattr(group, "saved_tensor_index", 0)
        try:
            return tensors[tensor_index]
        except IndexError as exc:
            raise RuntimeError(
                f"{group.group_name} offload lowering saved_tensor_index "
                f"{tensor_index} is out of range for group_start module inputs"
            ) from exc

    @property
    def uses_discard_output_recompute(self):
        return bool(
            self.group.recompute_module is not None
            and self.group.discard_output_and_register_recompute_module is not None
        )

    @property
    def uses_normal_recompute(self):
        return bool(
            not self.uses_discard_output_recompute
            and getattr(self.group.tensor_pop_module, "enable_recompute", False)
        )

    @staticmethod
    def _first_recompute_leaf(module_or_body):
        if hasattr(module_or_body, "first_leaf"):
            return module_or_body.first_leaf()
        return module_or_body

    @staticmethod
    def _last_recompute_leaf(module_or_body):
        if hasattr(module_or_body, "last_leaf"):
            return module_or_body.last_leaf()
        return module_or_body

    def register_recompute_jobs(self):
        if self.uses_discard_output_recompute:
            recompute_first = self._first_recompute_leaf(self.group.recompute_module)
            recompute_last = self._last_recompute_leaf(self.group.recompute_module)
            append_runtime_job(
                recompute_first,
                "recompute_fwd_pre_jobs",
                self.tensor_pop_marker,
            )
            append_runtime_job(
                recompute_last,
                "recompute_bwd_post_jobs",
                self.group_start_marker,
            )
            append_runtime_job(
                recompute_first,
                "recompute_discard_output_bwd_jobs",
                self.group_commit_marker,
            )
            return
        if self.uses_normal_recompute:
            append_runtime_job(
                self.group.tensor_pop_module,
                "recompute_fwd_pre_jobs",
                self.tensor_pop_marker,
            )
            append_runtime_job(
                self.group.tensor_pop_module,
                "recompute_bwd_post_jobs",
                self.group_start_marker,
            )
            return

        append_runtime_job(
            self.group.tensor_pop_module,
            "recompute_bwd_pre_jobs",
            self.tensor_pop_marker,
        )
        append_runtime_job(
            getattr(self.group, "reload_trigger_module", self.group.tensor_pop_module),
            "recompute_bwd_post_jobs",
            self.group_start_marker,
        )

    def prefill_runtime_only_markers(self, args, call_stk, com_buff=None):
        if self.uses_discard_output_recompute or self.uses_normal_recompute:
            prefill_runtime_marker(self.tensor_pop_marker, args, call_stk, com_buff)

    def prefill_before_layer(self, layer, args, call_stk, com_buff=None):
        if layer is self.group.group_start_module and not getattr(self.group, "start_recorded", False):
            # Megatron saved-tensor hook pack/capture boundary.
            return [
                prefill_runtime_marker(
                    self.group_start_marker,
                    args,
                    call_stk,
                    com_buff,
                )
            ]
        return []

    def prefill_after_layer(self, layer, args, call_stk, com_buff=None):
        markers = []
        if layer is self.group.source_cache_module:
            self.group_commit_marker.set_source_cache_profile(
                layer.build_simu_mem_profile(
                    phase="fwd",
                    include_checkpoint_extra=False,
                )
            )
        if (
            not self.uses_discard_output_recompute
            and not self.uses_normal_recompute
            and layer is self.group.tensor_pop_module
        ):
            # Megatron saved-tensor hook unpack/tensor_pop boundary.
            markers.append(
                prefill_runtime_marker(
                    self.tensor_pop_marker,
                    args,
                    call_stk,
                    com_buff,
                )
            )
        if layer is self.group.group_commit_module and not getattr(self.group, "commit_recorded", False):
            # Megatron bulk-offload point: the wrapped module's forward output
            # is ready, so the saved tensor may be moved by D2H.
            markers.append(
                prefill_runtime_marker(
                    self.group_commit_marker,
                    args,
                    call_stk,
                    com_buff,
                )
            )
        return markers
