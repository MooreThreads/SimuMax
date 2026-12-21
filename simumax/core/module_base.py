"""Basic data structures for simumax"""

from copy import deepcopy
from typing import List, Dict
import json
import os
from simumax.core.tensor import TensorSize
from simumax.core.config import (
    StrategyConfig,
    SystemConfig,
    SIMU_DEBUG,
)
from simumax.core.model_struct import (
    ActivationInfo,
    InputOutputInfo,
    ModuleComputeInfo,
    ModuleCostInfo,
    ModuleMemoryInfo,
    PathDebugContext,
    RecomputeStatus,
    Result,
)
from simumax.core import module_forward_call
from simumax.core import module_hooks
from simumax.core import module_info_aggregation
from simumax.core import module_memory_profile
from simumax.core import module_prefill_schedule
from simumax.core import module_registry
from simumax.core import module_repr
from simumax.core import module_runtime_config
from simumax.core import module_runtime_prefill
from simumax.core import saved_tensor
from simumax.core import module_tree
from simumax.core.runtime_jobs import BwdStk, FwdQue, RecomputeBlockJob

_RUNTIME_CONFIG_UNSET = object()

class BaseModel: #templete for non-leaf model
    def __init__(self, specific_name=''):
        # self.call_stk = call_stk+f'-{self.__class__.__name__}'
        self.call_stk = f'-{self.__class__.__name__}'
        self.specific_name = specific_name
        if specific_name:
            self.call_stk =f'-{specific_name}'
        self.simu_layers = [] #layer require prefill_fwd/bwd, could be (non-)leaf model

    @property
    def layers(self):
        """Backward-compatible view of simulator layers unless user owns ``layers``.

        Megatron-style modules commonly use ``self.layers`` for block
        containers. Keep that public name free for user modules while SimuMax
        internals use ``simu_layers`` explicitly.
        """

        if "_user_layers" in self.__dict__:
            return self.__dict__["_user_layers"]
        return self.simu_layers

    @layers.setter
    def layers(self, value):
        if hasattr(value, "simumax_named_modules"):
            self.__dict__["_user_layers"] = value
            return
        self.simu_layers = value

    def prefill(self, args, call_stk='', com_buff=None):
        #
        pass

    def prefill_fwd(self):
        # return a fwd job:  FwdQue or LeafModel
        fwd = FwdQue(call_stk=self.call_stk)
        for layer in self.simu_layers:
            fwd.append(layer.prefill_fwd())
        return fwd

    def prefill_bwd(self):
        # return a bwd job:  BwdStk or LeafModel
        bwd = BwdStk(call_stk=self.call_stk)
        for layer in self.simu_layers:
            bwd.append(layer.prefill_bwd())
        return bwd

class PostInitMeta(type):
    def __call__(cls, *args, **kwargs):
        obj = super().__call__(*args, **kwargs)
        if hasattr(obj, '__post_init__'):
            obj.__post_init__()
        return obj

class MetaModule(BaseModel, metaclass = PostInitMeta):
    """
    Assume that there are two types of modules:
    1. The most basic module that does not have children modules
    2. A module composed of children modules, except for children modules,
       there are no other calculations
    """

    dtype_to_element_size = {"fp32": 4, "fp16": 2, "bf16": 2, "fp8": 1}
    _non_child_module_attrs = {"p_recom_m"}
    _forward_reset_runtime_attrs = {
        "megatron_checkpoint_body_leaf": False,
        "megatron_checkpoint_body_index": None,
        "megatron_checkpoint_body_size": 0,
        "megatron_discard_output_region": None,
        "megatron_discard_body_leaf": False,
        "megatron_discard_body_index": None,
        "megatron_discard_body_size": 0,
        "megatron_defer_recompute_to_trigger": False,
        "megatron_discard_recompute_regions": list,
        "megatron_discarded_checkpoint_input": False,
        "megatron_discarded_checkpoint_input_bytes": 0,
        "megatron_discarded_checkpoint_input_regions": list,
        "megatron_cwo_duplicate_output_bytes": 0,
        "recompute_fwd_pre_jobs": list,
        "recompute_bwd_pre_jobs": list,
        "recompute_bwd_post_jobs": list,
        "recompute_discard_output_bwd_jobs": list,
    }
    id_counter = 0
    @staticmethod
    def _is_parameter_like(value):
        return module_registry.is_parameter_like(value)

    def _module_attr_value(self, name):
        return module_registry.module_attr_value(self, name)

    @classmethod
    def _is_module_child_attr_name(cls, name):
        return module_registry.is_module_child_attr_name(cls, name)

    def _unregister_child_module(self, module, name):
        return module_registry.unregister_child_module(self, module, name, MetaModule)

    def _unbind_module_attr(self, name, value):
        return module_registry.unbind_module_attr(self, name, value, MetaModule)

    def __setattr__(self, name, value):
        return module_registry.set_attr(self, name, value, MetaModule)

    def __delattr__(self, name):
        return module_registry.del_attr(self, name, MetaModule)

    def __init__(self, strategy:StrategyConfig, system:SystemConfig, specific_name='', parent_module = None) -> None:
        super().__init__(specific_name)
        self.strategy = strategy
        self.system = system
        self.offload_inputs = False
        self.training = True
        self._buffers = {}
        self._parameters = {}
        saved_tensor.init_saved_tensor_ownership(self)

        self.children_ordered_module:List[MetaModule] = []
        self.children_modules:List[MetaModule] = []  # Unordered list of all child modules.
        self.children_modules_names:Dict[MetaModule, str] = {}
        self.default_dtype = strategy.dtype
        self._init_strategy = False
        self.input_info = None
        self.output_info_ = None
        # self.cache_info = []
        self.enable_recompute = False
        self.recompute_granularity = "full"
        self.enable_block_recompute_schedule = False
        self.parent_module:MetaModule = parent_module
        self._reset_infos()
        self.is_leaf_module = False
        self.forward_driven_leaf = False
        self.cache_outputs = False
        self.recompute_status:str = RecomputeStatus.NO_RECOMPUTE # "first", "middle", "last", default = middle
        self.ordered_module_hooks:List[callable] = None
        self.forward_pre_hooks:List[callable] = None
        self.forward_post_hooks:List[callable] = None
        self._post_init_finalizers:List[callable] = []
        self.init_ready = False
        self.is_recompute_forward_finished = False
        self.full_name = "self"
        self.name = ''
        self.call_idx = -1

        # for Selective recompute strategy
        self.all_recompute_nodes:List[MetaModule] = []
        self.all_leaf_nodes:List[MetaModule] = []
        self.status_ready = False
        self.runtime_prefill_prepare_status = False
        self.runtime_prefill_rank_scope = False
        self.runtime_prefill_input_info = None
        self.runtime_prefill_call_stk_suffix = ""
        self.runtime_leaf_atom_enabled = True
        self.runtime_leaf_atom_name = None
        self.runtime_leaf_atom_skip_if_zero = False
        self.runtime_leaf_atom_fwd_cost = 0.0
        self.runtime_leaf_atom_bwd_cost = 0.0
        self.runtime_leaf_atom_recompute_cost = None
        self.runtime_leaf_atom_fwd_cost_attr = "fwd_compute_time"
        self.runtime_leaf_atom_bwd_cost_attr = (
            "bwd_grad_act_time",
            "bwd_grad_w_time",
        )
        self.runtime_leaf_atom_recompute_cost_attr = None
        self._runtime_forward_args = None
        self._runtime_forward_kwargs = None
        self.is_variance_node = False
        self.id = MetaModule.id_counter
        MetaModule.id_counter += 1

    def __post_init__(self):
        self.is_leaf_module = self.set_children_modules()
        self.init_ready = True
        for finalizer in self._post_init_finalizers:
            finalizer()

    def configure_runtime_prefill(
        self,
        *,
        prepare_status=None,
        rank_scope=None,
        input_info=_RUNTIME_CONFIG_UNSET,
        call_stk_suffix=None,
    ):
        return module_runtime_config.configure_runtime_prefill(
            self,
            prepare_status=prepare_status,
            rank_scope=rank_scope,
            input_info=input_info,
            input_info_unset=_RUNTIME_CONFIG_UNSET,
            call_stk_suffix=call_stk_suffix,
        )

    def enable_forward_runtime(
        self,
        *,
        input_info=_RUNTIME_CONFIG_UNSET,
        prepare_status=None,
        rank_scope=None,
        call_stk_suffix=None,
    ):
        return module_runtime_config.enable_forward_runtime(
            self,
            prepare_status=prepare_status,
            rank_scope=rank_scope,
            input_info=input_info,
            input_info_unset=_RUNTIME_CONFIG_UNSET,
            call_stk_suffix=call_stk_suffix,
        )

    def configure_runtime_leaf_atom(
        self,
        *,
        name=_RUNTIME_CONFIG_UNSET,
        skip_if_zero=None,
        enabled=None,
        fwd_cost=_RUNTIME_CONFIG_UNSET,
        bwd_cost=_RUNTIME_CONFIG_UNSET,
        recompute_cost=_RUNTIME_CONFIG_UNSET,
        fwd_cost_attr=_RUNTIME_CONFIG_UNSET,
        bwd_cost_attr=_RUNTIME_CONFIG_UNSET,
        recompute_cost_attr=_RUNTIME_CONFIG_UNSET,
    ):
        return module_runtime_config.configure_runtime_leaf_atom(
            self,
            name=name,
            name_unset=_RUNTIME_CONFIG_UNSET,
            config_unset=_RUNTIME_CONFIG_UNSET,
            skip_if_zero=skip_if_zero,
            enabled=enabled,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            recompute_cost=recompute_cost,
            fwd_cost_attr=fwd_cost_attr,
            bwd_cost_attr=bwd_cost_attr,
            recompute_cost_attr=recompute_cost_attr,
        )

    def configure_saved_input_already_saved(self, enabled=True, *, owner="runtime"):
        return module_runtime_config.configure_saved_input_already_saved(
            self,
            enabled=enabled,
            owner=owner,
        )

    def configure_saved_input_already_saved_target(self, target):
        return module_runtime_config.configure_saved_input_already_saved_target(
            self,
            target,
        )

    def configure_cached_outputs(self, enabled=True):
        return module_runtime_config.configure_cached_outputs(
            self,
            enabled=enabled,
        )

    def configure_cached_outputs_target(self, target):
        return module_runtime_config.configure_cached_outputs_target(
            self,
            target,
        )

    def configure_offload_inputs(self, enabled=True):
        return module_runtime_config.configure_offload_inputs(
            self,
            enabled=enabled,
        )

    def configure_offload_inputs_target(self, target):
        return module_runtime_config.configure_offload_inputs_target(
            self,
            target,
        )

    @staticmethod
    def _iter_member_child_modules(name, member):
        yield from module_registry.iter_member_child_modules(name, member, MetaModule)

    def set_children_modules(self):
        return module_registry.set_children_modules(self, MetaModule)

    def _register_child_module(self, name, module):
        return module_registry.register_child_module(self, name, module, MetaModule)

    def add_module(self, name, module):
        return module_registry.add_module(self, name, module, MetaModule)

    def children(self):
        return module_registry.children(self)

    def named_children(self):
        yield from module_registry.named_children(self)

    def modules(self):
        return module_registry.modules(self)

    def named_modules(self, memo=None, prefix="", remove_duplicate=True):
        yield from module_registry.named_modules(
            self,
            memo=memo,
            prefix=prefix,
            remove_duplicate=remove_duplicate,
        )

    def register_buffer(self, name, tensor, persistent=True):
        return module_registry.register_buffer(
            self,
            name,
            tensor,
            persistent=persistent,
        )

    def register_parameter(self, name, parameter):
        return module_registry.register_parameter(self, name, parameter)

    def named_buffers(self, prefix="", recurse=True, remove_duplicate=True):
        yield from module_registry.named_buffers(
            self,
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )

    def buffers(self, recurse=True):
        return module_registry.buffers(self, recurse=recurse)

    def named_parameters(self, prefix="", recurse=True, remove_duplicate=True):
        yield from module_registry.named_parameters(
            self,
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )

    def parameters(self, recurse=True):
        return module_registry.parameters(self, recurse=recurse)

    def train(self, mode=True):
        return module_tree.train(self, mode=mode)

    def eval(self):
        return module_tree.eval(self)

    @property
    def output_info(self):
        if self.output_info_ is None:
            self.output_info_ = (
                self._replay_forward_for_output_info()
                or self.create_output_info()
            )
        return self.output_info_

    def set_leaf_full_name(self, parent_name:str):
        return module_tree.set_leaf_full_name(self, parent_name)

    def _reset_infos(self):
        saved_tensor.clear_forward_saved_tensor_specs(self)
        for attr_name, default in self._forward_reset_runtime_attrs.items():
            setattr(self, attr_name, default() if default is list else default)
        offloader = getattr(self, "fine_grained_activation_offloading", None)
        if offloader is not None and hasattr(offloader, "reset_forward_state"):
            offloader.reset_forward_state()
        activation_checkpoint = getattr(self, "activation_checkpoint", None)
        if activation_checkpoint is not None and hasattr(
            activation_checkpoint,
            "reset_forward_state",
        ):
            activation_checkpoint.reset_forward_state()
        self._act_info = ActivationInfo()
        self._act_info_with_recomp = ActivationInfo()
        self._model_info = ModuleMemoryInfo()
        self._compute_info = ModuleComputeInfo()
        self._cost_info = ModuleCostInfo()
        self._overlap_schedule_records = []
        self._tp_overlap_schedule_results = {}
        self._tensor_modeling_compute_ready = False
        self._tensor_modeling_activation_ready = False
        self._tensor_modeling_compute_contract = None
        self._tensor_modeling_activation_contract = None
        self.path_debug_context = None
        self.parent = None
        self.current = None
        self._info_ready = False
        self._runtime_records = []
        self._runtime_forward_args = None
        self._runtime_forward_kwargs = None
        self.is_recompute_forward_finished = False
        self.children_ordered_module:List[MetaModule] = []
        self.children_modules:List[MetaModule] = []
        self.all_recompute_nodes:List[MetaModule] = []
        self.all_leaf_nodes:List[MetaModule] = []

    def get_root_module(self):
        return module_tree.get_root_module(self)

    def get_overlap_schedule_records(self):
        return module_tree.get_overlap_schedule_records(self)

    def _runtime_call_modules(self):
        return module_tree.runtime_call_modules(self)

    def _forward_order_modules(self):
        return module_tree.forward_order_modules(self)

    def leaf_modules(self):
        return module_tree.leaf_modules(self)

    def first_leaf(self):
        return module_tree.first_leaf(self)

    def last_leaf(self):
        return module_tree.last_leaf(self)

    def first_called_module(self):
        return module_tree.first_called_module(self)

    def last_called_module(self):
        return module_tree.last_called_module(self)

    def _snapshot_runtime_call(self):
        return module_tree.snapshot_runtime_call(self)

    def _snapshot_runtime_records_for_module(self, module):
        return module_tree.snapshot_runtime_records_for_module(self, module)

    def get_tensor_modeling_coverage_records(self):
        return module_tree.tensor_modeling_coverage_records(self)

    def get_tensor_modeling_coverage_summary(self):
        return module_tree.tensor_modeling_coverage_summary(self)

    def export_overlap_schedule_records(self, output_json_path):
        output_dir = os.path.dirname(str(output_json_path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        payload = {
            "module": self.full_name or self.name or self.__class__.__name__,
            "records": self.get_overlap_schedule_records(),
        }
        with open(output_json_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        return output_json_path

    def is_last_leaf_in_root(self):
        return module_tree.is_last_leaf_in_root(self)

    def build_simu_mem_profile(self, phase: str = "fwd", include_checkpoint_extra: bool = True):
        return module_memory_profile.build_simu_mem_profile(
            self,
            phase=phase,
            include_checkpoint_extra=include_checkpoint_extra,
        )

    def prefill_fwd(self):
        return module_prefill_schedule.prefill_fwd(self, FwdQue)

    def prefill_recompute_fwd(self, recompute_cost_override=None):
        return module_prefill_schedule.prefill_recompute_fwd(
            self,
            FwdQue,
            recompute_cost_override=recompute_cost_override,
        )

    def _use_block_recompute_schedule(self):
        return module_prefill_schedule.use_block_recompute_schedule(self)

    @staticmethod
    def _uses_segment_recompute(node):
        return module_prefill_schedule.uses_segment_recompute(node)

    @staticmethod
    def _is_recompute_transparent_leaf(node):
        return module_prefill_schedule.is_recompute_transparent_leaf(node)

    def _append_checkpoint_segment(self, bwd, segment):
        return module_prefill_schedule.append_checkpoint_segment(
            self,
            bwd,
            segment,
            RecomputeBlockJob,
        )

    def prefill_bwd(self):
        return module_prefill_schedule.prefill_bwd(
            self,
            BwdStk,
            RecomputeBlockJob,
        )

    def get_all_leaf_modules(self):
        return module_prefill_schedule.get_all_leaf_modules(self)

    def set_first_last_recompute_status(self):
        return module_prefill_schedule.set_first_last_recompute_status(self)

    def get_weight(self) -> TensorSize:
        return None

    def register_add_ordered_module_hooks(self, hook):
        return module_hooks.register_add_ordered_module_hooks(self, hook)

    def register_add_forward_pre_hook(self, hook):
        return module_hooks.register_add_forward_pre_hook(self, hook)

    def register_forward_post_hook(self, hook):
        return module_hooks.register_forward_post_hook(self, hook)

    def add_ordered_module_hooks(self, hook):
        return module_hooks.add_ordered_module_hook(self, hook)
    def add_forward_pre_hooks(self, hook):
        return module_hooks.add_forward_pre_hook(self, hook)
    def add_forward_post_hooks(self, hook):
        return module_hooks.add_forward_post_hook(self, hook)
    def call_add_ordered_module_hooks(self, *args):
        return module_hooks.call_ordered_module_hooks(self, *args)
    def call_forward_pre_hook(self, *args):
        return module_hooks.call_forward_pre_hooks(self, *args)
    def call_forward_post_hook(self, *args):
        return module_hooks.call_forward_post_hooks(self, *args)

    def register_module(self, name_or_module, module=None):
        return module_hooks.register_module(self, name_or_module, module, MetaModule)

    def set_dtype(self, dtype: str):
        assert dtype in ["fp32", "fp16", "bf16"]
        self.dtype = dtype

    def _build_runtime_lowerings(self, args):
        return module_runtime_config.build_runtime_lowerings(self, args)

    def _runtime_job_stream(self):
        return module_runtime_config.runtime_job_stream(self)

    @staticmethod
    def _apply_runtime_stream_to_job(job, stream):
        return module_runtime_config.apply_runtime_stream_to_job(job, stream)

    def _append_leaf_atom_layer(self, specific_name=None, skip_if_zero=False):
        return module_runtime_config.append_leaf_atom_layer(
            self,
            specific_name=specific_name,
            skip_if_zero=skip_if_zero,
        )

    def _prefill_appended_layers(self, args, com_buff=None):
        return module_runtime_prefill.prefill_appended_layers(
            self,
            args,
            com_buff=com_buff,
        )

    def _prefill_leaf_atom(
        self,
        args,
        call_stk='',
        com_buff=None,
        specific_name=None,
        skip_if_zero=False,
        enabled=True,
    ):
        return module_runtime_prefill.prefill_leaf_atom(
            self,
            args,
            call_stk=call_stk,
            com_buff=com_buff,
            specific_name=specific_name,
            skip_if_zero=skip_if_zero,
            enabled=enabled,
        )

    def _prefill_runtime_records(self, args, com_buff=None):
        return module_runtime_prefill.prefill_runtime_records(
            self,
            args,
            com_buff=com_buff,
        )

    def _ensure_runtime_prefill_records(self):
        return module_runtime_prefill.ensure_runtime_prefill_records(self)

    def _runtime_prefill_input_info(self):
        return module_runtime_prefill.runtime_prefill_input_info(self)

    def _prepare_runtime_prefill(self):
        return module_runtime_prefill.prepare_runtime_prefill(self)

    def _runtime_prefill_call_stk(self, args, call_stk):
        return module_runtime_prefill.runtime_prefill_call_stk(self, args, call_stk)

    def prefill(self, args, call_stk='', com_buff=None):
        return module_runtime_prefill.prefill(
            self,
            args,
            call_stk=call_stk,
            com_buff=com_buff,
        )

    @property
    def element_size(self):
        dtype = self.default_dtype
        if getattr(self, "dtype", False):
            dtype = self.dtype
        return self.dtype_to_element_size[dtype]

    @property
    def main_grad_element_size(self):
        """Main gradient precision used by memory/communication modeling."""
        if self.strategy.grad_reduce_in_bf16 or (not self.strategy.use_fp32_accum_grad):
            return self.dtype_to_element_size["bf16"]
        return self.dtype_to_element_size["fp32"]

    @property
    def first_compute_module(self):
        return module_tree.first_compute_module(self)
    # =========================
    # Basic Compute Related
    # =========================
    def compute_end2end_time(self, compute_time, mem_time):
        return self.system.compute_end2end_time(compute_time, mem_time)

    def all_input_element_num(self):
        res = 0

        if isinstance(self.input_info, InputOutputInfo):
            input_info = [self.input_info]
        else:
            input_info = self.input_info
        for ii in input_info:
            if isinstance(ii, InputOutputInfo):
                for x in ii.tensors:
                    res += x.get_memory_size()
            elif isinstance(ii, TensorSize):
                res += ii.get_memory_size()
        return res

    def add_saved_tensor_spec(self, **kwargs):
        return saved_tensor.add_saved_tensor_spec(self, **kwargs)

    def mark_activation_input_already_saved(
        self,
        *,
        owner,
        size_bytes=0,
        lifetime="forward_to_backward",
        dedup_key=None,
    ):
        return saved_tensor.mark_activation_input_already_saved(
            self,
            owner=owner,
            size_bytes=size_bytes,
            lifetime=lifetime,
            dedup_key=dedup_key,
        )

    def mark_activation_input_already_saved_by_owner(self, owner, **kwargs):
        return saved_tensor.mark_activation_input_already_saved_by_owner(
            self,
            owner,
            **kwargs,
        )

    def clear_activation_input_already_saved(self, *, owner=None):
        return saved_tensor.clear_activation_input_already_saved(
            self,
            owner=owner,
        )

    def saved_tensor_specs(self, *, role=None):
        return saved_tensor.saved_tensor_specs(self, role=role)

    def activation_input_already_saved(self):
        return saved_tensor.activation_input_already_saved(self)

    def activation_input_already_saved_bytes(self):
        return saved_tensor.activation_input_already_saved_bytes(self)

    def checkpoint_input_cache_mem(self):
        return module_memory_profile.checkpoint_input_cache_mem(self)

    def effective_checkpoint_input_cache_mem(self):
        return module_memory_profile.effective_checkpoint_input_cache_mem(self)

    def discarded_checkpoint_input_cache_mem(self):
        return module_memory_profile.discarded_checkpoint_input_cache_mem(self)

    def forward_activation_cache_mem(self):
        return module_memory_profile.forward_activation_cache_mem(self)

    def all_output_element_num(self):
        res = 0
        # element_size = self.element_size
        if isinstance(self.output_info, InputOutputInfo):
            output_info = [self.output_info]
        else:
            output_info = self.output_info
        for oi in output_info:
            if isinstance(oi, InputOutputInfo):
                for x in oi.tensors:
                    res += x.get_memory_size()
            elif isinstance(oi, TensorSize):
                res += oi.get_memory_size()
        return res

    def set_input_state_info(self, input_info: InputOutputInfo):
        # self.input_info = deepcopy(input_info)
        self.input_info = input_info # reference assignments are allowed here

    def set_path_debug_context(self, path_debug_context: PathDebugContext):
        self.path_debug_context = deepcopy(path_debug_context)

    def create_output_info(self):
        return InputOutputInfo([])

    # =========================
    # Pre/Post Porcess Related
    # =========================
    def _pre_op(self):
        pass

    def _post_op(self):
        pass

    # =========================
    # Memory Related
    # =========================
    def _comp_submod_cache_info_impl(self):
        ...
    def _comp_leaf_act_info_impl(self):
        self._act_info.activation_mem_cache = 0
        self._act_info.fwd_peak_mem_no_cache = 0
        self._act_info.bwd_peak_mem_no_cache = 0

    def _comp_act_info(self):
        return module_info_aggregation.compute_activation_info(self)

    def _comp_leaf_model_info_impl(self):
        self._model_info.dense_weight_bytes = 0
        self._model_info.dense_grad_bytes = 0
        self._model_info.dense_state_bytes = 0

    def _comp_model_info(self):
        return module_info_aggregation.compute_model_info(self)

    # =========================
    # Compute or Communicate Related
    # =========================

    def _comp_leaf_flops_info(self):
        self._compute_info.fwd_flops = 0
        self._compute_info.recompute_flops = 0
        self._compute_info.bwd_grad_act_flops = 0
        self._compute_info.bwd_grad_w_flops = 0

    def _comp_leaf_mem_accessed_info(self):
        self._compute_info.fwd_accessed_mem = 0
        self._compute_info.bwd_grad_act_accessed_mem = 0
        self._compute_info.bwd_grad_w_accessed_mem = 0
        self._compute_info.recompute_accessed_mem = 0

    def _comp_leaf_intra_net_info(self):
        pass

    def _comp_compute_info(self):
        return module_info_aggregation.compute_compute_info(self)

    def _comp_cost_info(self):
        return module_info_aggregation.compute_cost_info(self)

    def set_details(
        self, stage, compute_details, io_details
    ):
        if not hasattr(self, 'details'):
            self.details = {}
        self.details[stage] = {
            "compute_details" : deepcopy(compute_details),
            "io_details" : deepcopy(io_details),
        }

    def get_input_shapes_desc(self, stage):
        return ""

    def _comp_cost_info_impl(
        self,
        fwd_op="default",
        bwd_grad_act_op="default",
        bwd_grad_w_op="default",
        enable_recompute=False,
    ):
        return module_info_aggregation.default_cost_info_impl(
            self,
            fwd_op=fwd_op,
            bwd_grad_act_op=bwd_grad_act_op,
            bwd_grad_w_op=bwd_grad_w_op,
            enable_recompute=enable_recompute,
        )

    # =========================
    # Agg Related
    # =========================

    def get_compute_info(self) -> ModuleComputeInfo:
        assert (
            self._info_ready
        ), "flops/mem info not ready, please call the module to compute info"
        return self._compute_info

    def get_act_info(self) -> ActivationInfo:
        assert (
            self._info_ready
        ), "act info not ready, please call the module to compute info"
        return self._act_info

    def get_act_info_with_recomp(self) -> ActivationInfo:
        assert (
            self._info_ready
        ), "act info with recompute not ready, please call the module to compute info"
        return self._act_info_with_recomp

    def get_model_info(self) -> ModuleMemoryInfo:
        assert (
            self._info_ready
        ), f"model {self.__class__.__name__} info not ready, please call the module to compute info"
        return self._model_info

    def get_cost_info(self) -> ModuleCostInfo:
        assert (
            self._info_ready
        ), "cost info not ready, please call the module to compute info"
        return self._cost_info

    def _runtime_leaf_atom_enabled(self):
        return module_runtime_config.runtime_leaf_atom_enabled(self)

    def _runtime_leaf_atom_name(self):
        return module_runtime_config.runtime_leaf_atom_name(self)

    def _runtime_leaf_atom_skip_if_zero(self):
        return module_runtime_config.runtime_leaf_atom_skip_if_zero(self)

    def _record_default_runtime_leaf_atom(self):
        return module_runtime_config.record_default_runtime_leaf_atom(self)

    def forward(self, input_info: InputOutputInfo) -> InputOutputInfo:
        if not self.is_leaf_module:
            raise NotImplementedError
        self._record_default_runtime_leaf_atom()
        previous_input_info = self.input_info
        self.input_info = input_info
        try:
            return self.create_output_info()
        finally:
            self.input_info = previous_input_info

    _PACKED_FORWARD_INPUT_NAMES = module_forward_call.PACKED_FORWARD_INPUT_NAMES

    @staticmethod
    def _is_path_debug_parameter(parameter):
        return module_forward_call.is_path_debug_parameter(parameter)

    @staticmethod
    def _is_forward_data_parameter(parameter):
        return module_forward_call.is_forward_data_parameter(parameter)

    def _forward_signature(self):
        return module_forward_call.forward_signature(self)

    def _forward_accepts_path_debug_context(self):
        return module_forward_call.forward_accepts_path_debug_context(self)

    def _forward_uses_packed_input_info(self, signature):
        return module_forward_call.forward_uses_packed_input_info(
            self,
            signature,
            self._PACKED_FORWARD_INPUT_NAMES,
        )

    @staticmethod
    def _signature_accepts_var_keyword(signature):
        return module_forward_call.signature_accepts_var_keyword(signature)

    @staticmethod
    def _signature_accepts_var_positional(signature):
        return module_forward_call.signature_accepts_var_positional(signature)

    def _add_path_debug_to_forward_call(self, signature, args, kwargs):
        return module_forward_call.add_path_debug_to_forward_call(
            self,
            signature,
            args,
            kwargs,
        )

    def _filtered_forward_kwargs(self, signature, forward_kwargs):
        return module_forward_call.filtered_forward_kwargs(
            signature,
            forward_kwargs,
        )

    def _packed_forward_args_kwargs(self, signature, input_info, forward_kwargs):
        return module_forward_call.packed_forward_args_kwargs(
            self,
            signature,
            input_info,
            forward_kwargs,
        )

    def _binds_forward_signature(self, signature, args, kwargs):
        return module_forward_call.binds_forward_signature(signature, args, kwargs)

    def _packable_kwarg_value(self, value):
        return module_forward_call.packable_kwarg_value(value)

    def _kwargs_are_packable(self, forward_kwargs):
        return module_forward_call.kwargs_are_packable(forward_kwargs)

    def _forward_takes_no_data_parameters(self):
        return module_forward_call.forward_takes_no_data_parameters(self)

    def _call_forward(self, input_info, forward_args=None, forward_kwargs=None):
        return module_forward_call.call_forward(
            self,
            input_info,
            forward_args=forward_args,
            forward_kwargs=forward_kwargs,
        )

    def _collect_tensor_inputs(self, value):
        return module_forward_call.collect_tensor_inputs(value)

    def _normalize_forward_output_info(self, output_info):
        return module_forward_call.normalize_forward_output_info(output_info)

    def _can_replay_forward_from_state(self):
        return module_forward_call.can_replay_forward_from_state(self)

    def _replay_forward_for_output_info(self):
        return module_forward_call.replay_forward_for_output_info(self)

    def _normalize_call_inputs(self, input_args, input_kwargs=None):
        return module_forward_call.normalize_call_inputs(
            self,
            input_args,
            input_kwargs,
        )

    def _split_call_inputs_and_debug_context(
        self,
        input_args,
        input_kwargs,
        path_debug_context,
    ):
        return module_forward_call.split_call_inputs_and_debug_context(
            self,
            input_args,
            input_kwargs,
            path_debug_context,
        )

    def __call__(
        self,
        *input_args,
        path_debug_context: PathDebugContext = None,
        **input_kwargs,
    ) -> InputOutputInfo:
        return module_forward_call.invoke_module(
            self,
            *input_args,
            path_debug_context=path_debug_context,
            **input_kwargs,
        )

    def _get_name(self):
        return self.__class__.__name__

    def extra_repr(self) -> str:
        """
        Set the extra representation of the module
        """
        return ""

    # modified from
    # https://github.com/pytorch/pytorch/blob/08b5e07/torch/ao/nn/quantized/modules/utils.py#L114  # pylint: disable=line-too-long
    def __repr__(self) -> str:
        return module_repr.module_repr(self)
