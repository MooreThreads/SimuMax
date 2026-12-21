"""Lower forward-runtime records into simulator jobs.

The source-level runtime API intentionally stays small and torch-like.  This
module is the boundary where those records become SimuMax simulator objects.
Keeping the lowering here lets ``MetaModule`` focus on module state and data
flow while the stream/comm/offload translation remains centralized.
"""

from __future__ import annotations

import types

from simumax.core.runtime import iter_prefill_records
from simumax.core import simu_models
from simumax.core.utils import format_model_info_microbatch_tag, get_rank_group


class RuntimeRecordLowerer:
    """Translate one module's runtime records into legacy simulator layers."""

    def __init__(self, module, args, com_buff=None):
        self.module = module
        self.args = args
        self.com_buff = com_buff
        self.runtime_lowerings = module._build_runtime_lowerings(args)

    def prefill(self):
        for lowering in self.runtime_lowerings:
            lowering.prefill_runtime_only_markers(
                self.args,
                self.module.call_stk,
                self.com_buff,
            )
        for record in iter_prefill_records(self.module):
            self.prefill_record(record)

    def prefill_record(self, record):
        if record.kind == "module":
            self._append_module(record)
            return

        if record.kind in ("wait_stream", "wait_event"):
            self._append_stream_wait(record)
            return

        if record.kind == "event_record":
            self._append_stream_signal(record)
            return

        if record.kind == "comm":
            self._append_comm(record)
            return

        if record.kind == "atom":
            self._append_atom(record)
            return

        if record.kind in {"offload_group_start", "offload_group_commit"}:
            metadata = record.metadata or {}
            matches = [lowering for lowering in self.runtime_lowerings
                       if getattr(getattr(lowering, "group", None), "group_name", None)
                       == metadata["group_name"]
                       and getattr(lowering.group, "occurrence", 0)
                       == metadata.get("occurrence", 0)]
            if len(matches) > 1:
                raise RuntimeError(f"ambiguous offload boundary: {metadata}")
            if matches:  # Ineligible groups still appear in declaration summaries.
                marker = (matches[0].group_start_marker if record.kind.endswith("start")
                          else matches[0].group_commit_marker)
                self._append_marker(marker)
            return

        if record.kind == "deepep_boundary":
            marker = simu_models.DeepEPBoundaryModel(
                **record.metadata, global_rank=self.args.rank)
            marker.prefill(self.args, self.module.call_stk)
            self.module.simu_layers.append(marker)
            return

        if record.kind == "module_overlap_schedule":
            self._append_module_overlap_schedule(record)
            return

        raise ValueError(f"Unknown runtime record kind: {record.kind}")

    def _append_module(self, record):
        layer = record.module
        for lowering in self.runtime_lowerings:
            self.module.simu_layers.extend(
                lowering.prefill_before_layer(
                    layer,
                    self.args,
                    self.module.call_stk,
                    self.com_buff,
                )
            )
        self.module.simu_layers.append(layer)
        layer.prefill(self.args, self.module.call_stk, com_buff=self.com_buff)
        for lowering in self.runtime_lowerings:
            self.module.simu_layers.extend(
                lowering.prefill_after_layer(
                    layer,
                    self.args,
                    self.module.call_stk,
                    self.com_buff,
                )
            )

    def _append_marker(self, marker):
        marker.prefill(self.args, self.module.call_stk, com_buff=self.com_buff)
        self.module.simu_layers.append(marker)

    def _append_stream_wait(self, record):
        metadata = record.metadata or {}
        has_rank_scope = metadata.get("group_ranks") is not None
        if has_rank_scope and self._comm_group_info(metadata) is None:
            return
        self._append_marker(
            simu_models.StreamWaitModel(
                stream=record.stream,
                wait_stream=record.wait_stream,
                global_rank=metadata.get("global_rank"),
                specific_name=record.name,
            )
        )

    def _append_stream_signal(self, record):
        metadata = record.metadata or {}
        self._append_marker(
            simu_models.StreamSignalModel(
                stream=record.stream,
                signal_stream=record.signal_stream,
                global_rank=metadata.get("global_rank"),
                specific_name=record.name,
            )
        )

    def _runtime_comm_cost(self, record, cost_key):
        metadata = record.metadata or {}
        attr_name = metadata.get(f"{cost_key}_cost_attr")
        if attr_name:
            if isinstance(attr_name, (list, tuple)):
                return sum(getattr(self.module._cost_info, name) for name in attr_name)
            return getattr(self.module._cost_info, attr_name)
        return metadata.get(f"{cost_key}_cost", 0.0)

    def _runtime_atom_cost(self, record, cost_key, default=0.0):
        metadata = record.metadata or {}
        attr_name = metadata.get(f"{cost_key}_cost_attr")
        if attr_name:
            if isinstance(attr_name, (list, tuple)):
                return sum(getattr(self.module._cost_info, name) for name in attr_name)
            return getattr(self.module._cost_info, attr_name)
        return metadata.get(f"{cost_key}_cost", default)

    @staticmethod
    def _comm_classes():
        return {
            "comm": simu_models.Com,
            "all_gather": simu_models.all_gather,
            "all_gather_fwd": simu_models.all_gather_fwd,
            "all_gather_bwd": simu_models.all_gather_bwd,
            "reduce_scatter": simu_models.reduce_scatter,
            "all_reduce": simu_models.all_reduce,
            "all2all": simu_models.all2all,
            "all2all_fwd": simu_models.all2all_fwd,
            "all2all_bwd": simu_models.all2all_bwd,
            "broadcast": simu_models.broadcast,
            "barrier": simu_models.barrier,
            "reduce": simu_models.reduce,
            "gather": simu_models.gather,
            "scatter": simu_models.scatter,
            "sync_send": simu_models.sync_send,
            "sync_wait_recv": simu_models.sync_wait_recv,
            "async_send": simu_models.async_send,
            "async_recv": simu_models.async_recv,
            "async_wait_recv": simu_models.async_wait_recv,
        }

    def _comm_group_info(self, metadata):
        explicit_rank = metadata.get("group_rank")
        explicit_size = metadata.get("group_size")
        explicit_id = metadata.get("group_id")
        explicit_label = metadata.get("group_label")
        explicit_ranks = metadata.get("group_ranks")
        if explicit_ranks is not None:
            ranks = tuple(int(rank) for rank in explicit_ranks)
            global_rank = metadata.get("global_rank")
            if global_rank is None:
                global_rank = self.args.rank
            try:
                return {
                    "rank": ranks.index(int(global_rank)),
                    "size": len(ranks),
                    "id": explicit_id if explicit_id is not None else "custom",
                    "label": explicit_label or "group",
                }
            except ValueError:
                return None
        if explicit_rank is not None and explicit_size is not None:
            return {
                "rank": explicit_rank,
                "size": explicit_size,
                "id": explicit_id if explicit_id is not None else "custom",
                "label": explicit_label or "group",
            }

        group = metadata.get("group", "tp")
        rank_info = get_rank_group(self.args.rank, self.module.strategy)
        if group == "deepep":
            comm_num = self.module.strategy.ep_size * self.module.strategy.etp_size
            return {
                "rank": self.args.rank % comm_num,
                "size": comm_num,
                "id": self.args.rank // comm_num,
                "label": explicit_label or "deepep_group",
            }
        if group == "world":
            return {
                "rank": self.args.rank,
                "size": self.module.strategy.world_size,
                "id": "world",
                "label": explicit_label or "world_group",
            }

        group_specs = {
            "tp": ("tp_rank", "tp_group_id", self.module.strategy.tp_size),
            "cp": ("cp_rank", "cp_group_id", self.module.strategy.cp_size),
            "dp": ("dp_rank", "dp_group_id", self.module.strategy.dp_size),
            "dp_cp": (
                "dp_cp_rank",
                "dp_cp_group_id",
                self.module.strategy.dp_size * self.module.strategy.cp_size,
            ),
            "ep": ("ep_rank", "ep_group_id", self.module.strategy.ep_size),
            "edp": ("edp_rank", "edp_group_id", self.module.strategy.edp_size),
            "pp": ("pp_rank", "pp_group_id", self.module.strategy.pp_size),
        }
        if group not in group_specs:
            raise ValueError(f"Unknown runtime comm group: {group}")
        rank_key, group_id_key, group_size = group_specs[group]
        return {
            "rank": rank_info[rank_key],
            "size": group_size,
            "id": rank_info[group_id_key],
            "label": explicit_label or f"{group}_group",
        }

    def _append_comm(self, record):
        metadata = record.metadata or {}
        op_name = metadata.get("op_name")
        comm_classes = self._comm_classes()
        if op_name not in comm_classes:
            raise ValueError(f"Unknown runtime comm op: {op_name}")

        if not hasattr(self.args, "thread_state") or self.args.thread_state is None:
            self.args.thread_state = types.SimpleNamespace(comm_order=0)
        if not hasattr(self.args.thread_state, "comm_order"):
            self.args.thread_state.comm_order = 0
        if not hasattr(self.args, "microbatch"):
            self.args.microbatch = 0

        state = self.args.thread_state
        group_info = self._comm_group_info(metadata)
        if group_info is None:
            return
        global_rank = metadata.get("global_rank")
        if global_rank is None:
            global_rank = self.args.rank
        model_info_name = metadata.get("model_info_name") or self.module.__class__.__name__
        model_info = format_model_info_microbatch_tag(self.args)
        if metadata.get("layer_idx") is not None:
            model_info = f"{model_info}-layer:{metadata['layer_idx']}"
        model_info = f"{model_info}-name:{model_info_name}"
        comm_id = metadata.get("comm_id")
        if comm_id is None:
            comm_id_template = metadata.get("comm_id_template")
            if comm_id_template:
                comm_id = comm_id_template.format(
                    comm_order=state.comm_order,
                    model_info=model_info,
                    group_label=group_info["label"],
                    group_id=group_info["id"],
                    rank=group_info["rank"],
                    group_size=group_info["size"],
                    global_rank=global_rank,
                    microbatch=self.args.microbatch,
                    pp_size=self.module.strategy.pp_size,
                    world_size=self.module.strategy.world_size,
                )
            else:
                comm_id_prefix = metadata.get("comm_id_prefix") or ""
                comm_id_suffix = metadata.get("comm_id_suffix") or ""
                comm_id = (
                    f"{comm_id_prefix}{state.comm_order}-{model_info}-"
                    f"{group_info['label']}:{group_info['id']}{comm_id_suffix}"
                )

        if op_name in {
            "sync_send",
            "sync_wait_recv",
            "async_send",
            "async_recv",
            "async_wait_recv",
        }:
            comm_layer = comm_classes[op_name](
                comm_id,
                fwd_cost=self._runtime_comm_cost(record, "fwd"),
                global_rank=global_rank,
                stream=record.stream,
                call_stk=(
                    self.module.call_stk
                    + (f"-{record.name}" if record.name else "")
                ),
            )
            self.module.simu_layers.append(comm_layer)
            if metadata.get("increment_comm_order", True):
                state.comm_order += 1
            return

        comm_layer = comm_classes[op_name](
            comm_id,
            group_info["rank"],
            group_info["size"],
            com_buff=self.com_buff,
            fwd_cost=self._runtime_comm_cost(record, "fwd"),
            bwd_cost=self._runtime_comm_cost(record, "bwd"),
            global_rank=global_rank,
            stream=record.stream,
            specific_name=record.name,
        )
        comm_layer.prefill(self.args, self.module.call_stk, com_buff=self.com_buff)
        # Semantic tag for combined 1F1B; do not infer EP from a trace name.
        comm_layer.ep_overlap_transfer = metadata.get("group") in {"ep", "deepep"}
        self.module.simu_layers.append(comm_layer)
        if metadata.get("increment_comm_order", True):
            state.comm_order += 1

    def _append_atom(self, record):
        metadata = record.metadata or {}
        fwd_cost = self._runtime_atom_cost(record, "fwd")
        bwd_cost = self._runtime_atom_cost(record, "bwd")
        if metadata.get("skip_if_zero") and not fwd_cost and not bwd_cost:
            return
        atom = simu_models.AtomModel(
            fwd_cost=fwd_cost,
            bwd_cost=bwd_cost,
            recompute_cost=self._runtime_atom_cost(
                record,
                "recompute",
                default=None,
            ),
            stream=record.stream,
            specific_name=record.name or "",
        )
        from simumax.core.gemm_backward import SplitGemmAtom, split_backward_enabled

        if split_backward_enabled(self.module):
            atom = SplitGemmAtom(self.module, atom)
        atom.prefill(self.args, self.module.call_stk, com_buff=self.com_buff)
        self.module.simu_layers.append(atom)

    def _append_module_overlap_schedule(self, record):
        metadata = record.metadata or {}
        result_attr = metadata.get("result_attr")
        if not result_attr:
            raise ValueError("module_overlap_schedule runtime record requires result_attr")
        results = getattr(self.module, result_attr, None)
        if not results:
            raise RuntimeError(
                f"{self.module.__class__.__name__} has no overlap schedule results "
                f"in {result_attr}"
            )

        group_info = self._comm_group_info(metadata)
        module_name = (
            self.module.full_name
            or self.module.name
            or self.module.__class__.__name__
        )
        rendezvous_scope = metadata.get("rendezvous_scope")
        if rendezvous_scope is None:
            rendezvous_scope = (
                f"microbatch:{getattr(self.args, 'microbatch', 0)}-"
                f"module:{module_name}-"
                f"{group_info['label']}:{group_info['id']}"
            )
        specific_name = (
            metadata.get("specific_name")
            or record.name
            or f"{self.module.__class__.__name__}Overlap"
        )
        layer = simu_models.ModuleOverlapScheduleModel(
            fwd_result=results.get("fwd"),
            bwd_result=results.get("bwd"),
            specific_name=specific_name,
            global_rank=self.args.rank,
            group_size=group_info["size"],
            rendezvous_scope=rendezvous_scope,
        )
        layer.prefill(self.args, self.module.call_stk, com_buff=self.com_buff)
        self.module.simu_layers.append(layer)
