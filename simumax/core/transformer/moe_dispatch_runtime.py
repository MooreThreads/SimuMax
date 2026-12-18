import simumax.core.expert_parallel as expert_parallel


def memory_bound_stage_time(module, op_name, mem_bytes):
    return module.compute_end2end_time(
        compute_time=0,
        mem_time=module.system.compute_mem_access_time(op_name, mem_bytes),
    )


def sort_chunks_stage_time(module, direction, mem_bytes):
    """A2A local-expert chunk sort (TE moe_sort_chunks_by_index) stage time.

    Uses the dedicated ``moe_sort_chunks_{fwd,bwd}`` bandwidth entry when the
    system profile has one; otherwise keeps the generic permute estimate.
    """
    op_name = f"moe_sort_chunks_{direction}"
    accelerator = getattr(module.system, "accelerator", None)
    bandwidth = getattr(accelerator, "bandwidth", {})
    if op_name not in bandwidth:
        op_name = (
            module._permute_fwd_op_name
            if direction == "fwd"
            else module._permute_bwd_op_name
        )
    return memory_bound_stage_time(module, op_name, mem_bytes)


def split_memory_bound_stage_time(module, op_name, mem_chunks):
    return sum(
        memory_bound_stage_time(module, op_name, mem_bytes)
        for mem_bytes in mem_chunks
    )


def record_permutation_forward_runtime(module, input_info, output_info):
    if module.is_deepep_dispatcher:
        dispatch_time = module._deepep_net_time(
            "deepep_dispatch", "Dispatch_FWD_DEEPEP"
        )
        combine_time = module._deepep_net_time(
            "deepep_combine", "Dispatch_BWD_DEEPEP"
        )
        hidden_states = module._record_deepep_comm_with_offload_boundaries(
            "deepep_dispatch",
            input_info,
            output_info=output_info,
            fwd_cost=dispatch_time,
            bwd_cost=combine_time,
        )
        module._record_moe_atom_action(
            "permute_by_experts",
            hidden_states,
            output_info=output_info,
            fwd_cost=memory_bound_stage_time(
                module,
                module._permute_fwd_op_name,
                module.local_permute_mem_accessed,
            ),
            bwd_cost=memory_bound_stage_time(
                module,
                module._permute_bwd_op_name,
                module.local_permute_mem_accessed,
            ),
        )
        return output_info

    hidden_states = input_info
    permute1_mem_accessed = (
        module.input_act_size + module.permuted_act_size
    ) * module.dtype_to_element_size[module.strategy.dtype]
    hidden_states = module._record_moe_atom_action(
        "permute1",
        hidden_states,
        output_info=output_info,
        fwd_cost=memory_bound_stage_time(
            module,
            module._permute_fwd_op_name,
            permute1_mem_accessed,
        ),
        bwd_cost=memory_bound_stage_time(
            module,
            module._permute_bwd_op_name,
            permute1_mem_accessed,
        ),
    )
    if module.strategy.ep_size > 1:
        comm_size = (
            module.permuted_act_size
            * module.dtype_to_element_size[module.strategy.dtype]
        )
        cost = expert_parallel.expert_net_op_time(
            module.system,
            "all2all",
            comm_size,
            comm_num=module.strategy.ep_size,
            net=module.strategy.ep_net,
        )
        hidden_states = module._record_ep_all2all_action(
            "all2all",
            hidden_states,
            output_info=output_info,
            fwd_cost=cost,
            bwd_cost=cost,
        )
    if module.strategy.etp_size > 1:
        comm_size = (
            module.permuted_act_size
            * module.dtype_to_element_size[module.strategy.dtype]
            * module.strategy.etp_size
        )
        cost = expert_parallel.expert_net_op_time(
            module.system,
            "all_gather",
            comm_size,
            comm_num=module.strategy.tp_size,
            net=module.strategy.tp_net,
        )
        hidden_states = module._record_etp_all_gather_action(
            "all_gather",
            hidden_states,
            output_info=output_info,
            fwd_cost=cost,
            bwd_cost=cost,
        )
    permute2_mem_accessed = (
        module.permuted_act_size + module.permuted_act_size
    ) * module.dtype_to_element_size[module.strategy.dtype]
    module._record_moe_atom_action(
        "permute2",
        hidden_states,
        output_info=output_info,
        fwd_cost=sort_chunks_stage_time(
            module, "fwd", permute2_mem_accessed
        ),
        bwd_cost=sort_chunks_stage_time(
            module, "bwd", permute2_mem_accessed
        ),
    )
    return output_info


def record_unpermutation_forward_runtime(module, input_info, output_info):
    if module.is_deepep_dispatcher:
        hidden_states = module._record_moe_atom_action(
            "restore_by_experts",
            input_info,
            output_info=input_info,
            fwd_cost=memory_bound_stage_time(
                module,
                module._permute_fwd_op_name,
                module.local_restore_mem_accessed,
            ),
            bwd_cost=memory_bound_stage_time(
                module,
                module._permute_bwd_op_name,
                module.local_restore_mem_accessed,
            ),
        )
        combine_time = module._deepep_net_time(
            "deepep_combine", "Combine_FWD_DEEPEP"
        )
        dispatch_time = module._deepep_net_time(
            "deepep_dispatch", "Combine_BWD_DEEPEP"
        )
        module._record_deepep_comm_with_offload_boundaries(
            "deepep_combine",
            hidden_states,
            output_info=output_info,
            fwd_cost=combine_time,
            bwd_cost=dispatch_time,
        )
        return output_info

    hidden_states = input_info
    unpermute1_mem_accessed = (
        2 * module.act_size_before_combined
    ) * module.dtype_to_element_size[module.strategy.dtype]
    hidden_states = module._record_moe_atom_action(
        "unpermute1",
        hidden_states,
        output_info=input_info,
        fwd_cost=sort_chunks_stage_time(
            module, "fwd", unpermute1_mem_accessed
        ),
        bwd_cost=sort_chunks_stage_time(
            module, "bwd", unpermute1_mem_accessed
        ),
    )
    if module.strategy.etp_size > 1:
        comm_size = (
            module.act_size_before_combined
            * module.dtype_to_element_size[module.strategy.dtype]
            * module.strategy.etp_size
        )
        cost = expert_parallel.expert_net_op_time(
            module.system,
            "reduce_scatter",
            comm_size,
            comm_num=module.strategy.tp_size,
            net=module.strategy.tp_net,
        )
        hidden_states = module._record_etp_reduce_scatter_action(
            "reduce_scatter",
            hidden_states,
            output_info=input_info,
            fwd_cost=cost,
            bwd_cost=cost,
        )
    if module.strategy.ep_size > 1:
        comm_size = (
            module.act_size_before_combined
            * module.dtype_to_element_size[module.strategy.dtype]
        )
        cost = expert_parallel.expert_net_op_time(
            module.system,
            "all2all",
            comm_size,
            comm_num=module.strategy.ep_size,
            net=module.strategy.ep_net,
        )
        hidden_states = module._record_ep_all2all_action(
            "all2all",
            hidden_states,
            output_info=input_info,
            fwd_cost=cost,
            bwd_cost=cost,
        )
    unpermute2_and_combine_mem_accessed = (
        module.act_size_before_combined + output_info.tensors[0].numel()
    ) * module.dtype_to_element_size[module.strategy.dtype]
    module._record_moe_atom_action(
        "unpermutate2_and_combine",
        hidden_states,
        output_info=output_info,
        fwd_cost=memory_bound_stage_time(
            module,
            module._permute_fwd_op_name,
            unpermute2_and_combine_mem_accessed,
        ),
        bwd_cost=memory_bound_stage_time(
            module,
            module._permute_bwd_op_name,
            unpermute2_and_combine_mem_accessed,
        ),
    )
    return output_info


class MoERuntimeTraceMixin:
    @property
    def is_deepep_dispatcher(self):
        return self.moe_dispatcher_policy == "deepep"

    @property
    def deepep_comm_num(self):
        return self.strategy.ep_size * self.strategy.etp_size

    def _deepep_net_time(self, op_name, comm_stage):
        return expert_parallel.deepep_net_op_time(
            self.system,
            self.strategy,
            op_name,
            self.deepep_comm_size,
            comm_num=self.deepep_comm_num,
            comm_stage=comm_stage,
        )

    def _record_moe_atom_action(
        self,
        name,
        input_info,
        *,
        output_info,
        fwd_cost,
        bwd_cost,
        stream=None,
    ):
        expert_parallel.local_action(
            name,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            stream=stream,
        )
        return output_info or input_info

    def _record_deepep_comm_action(
        self,
        name,
        input_info,
        *,
        output_info,
        fwd_cost,
        bwd_cost,
    ):
        expert_parallel.deepep_comm(
            name,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            stream="deepep" if self.strategy.offload_deepep_no_overlap else "comm",
            model_info_name=self.__class__.__name__,
            layer_idx=self.layer_idx,
        )
        return output_info or input_info

    def _record_deepep_comm_with_offload_boundaries(
        self,
        name,
        input_info,
        *,
        output_info,
        fwd_cost,
        bwd_cost,
    ):
        kind = "dispatch" if name == "deepep_dispatch" else "combine"
        special = self.strategy.offload_deepep_no_overlap
        if special:
            expert_parallel.deepep_boundary(kind, "before")
        output = self._record_deepep_comm_action(
            name, input_info, output_info=output_info,
            fwd_cost=fwd_cost, bwd_cost=bwd_cost)
        if special:
            expert_parallel.deepep_boundary(kind, "after")
        return output

    def _record_ep_all2all_action(
        self,
        name,
        input_info,
        *,
        output_info,
        fwd_cost,
        bwd_cost,
    ):
        expert_parallel.expert_all_to_all(
            name,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            model_info_name=self.__class__.__name__,
            layer_idx=self.layer_idx,
        )
        return output_info or input_info

    def _record_etp_all_gather_action(
        self,
        name,
        input_info,
        *,
        output_info,
        fwd_cost,
        bwd_cost,
    ):
        expert_parallel.expert_tensor_all_gather(
            name,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            model_info_name=self.__class__.__name__,
            layer_idx=self.layer_idx,
        )
        return output_info or input_info

    def _record_etp_reduce_scatter_action(
        self,
        name,
        input_info,
        *,
        output_info,
        fwd_cost,
        bwd_cost,
    ):
        expert_parallel.expert_tensor_reduce_scatter(
            name,
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            model_info_name=self.__class__.__name__,
            layer_idx=self.layer_idx,
        )
        return output_info or input_info
