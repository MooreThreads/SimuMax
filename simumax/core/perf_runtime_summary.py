"""Perf-side summaries for forward-runtime streams and offload timing."""

from __future__ import annotations

from copy import deepcopy

from simumax.core import module_tree
from simumax.core.megatron_runtime import MegatronOffloadRuntimeLayout, offload_saved_tensor_info
from simumax.core.perf_pipeline_layout import LAST_CHUNK
from simumax.core.runtime_perf import (
    normalize_stream_domains,
    summarize_forward_runtime_streams,
)


class PerfRuntimeSummaryMixin:
    """Coarse perf summaries for forward runtime records and offload waits."""

    def _iter_module_tree(self, module):
        yield from MegatronOffloadRuntimeLayout.iter_module_tree(module)

    def _collect_forward_runtime_stream_summary(self, model_obj):
        records = module_tree.forward_runtime_records(
            model_obj,
            iter_modules=self._iter_module_tree,
        )
        return summarize_forward_runtime_streams(records).to_dict()

    def _forward_runtime_stream_summary(self, model_obj):
        cached = getattr(model_obj, "forward_runtime_stream_summary", None)
        if cached is not None:
            return deepcopy(cached)
        return self._collect_forward_runtime_stream_summary(model_obj)

    def _runtime_stream_chunk_items(self):
        return list(getattr(self, "model_chunk_dict", {}).items()) + list(
            getattr(self, "vpp_chunk_dict", {}).items()
        )

    @staticmethod
    def _module_call_idx(module):
        return MegatronOffloadRuntimeLayout.module_call_idx(module)

    @classmethod
    def _module_first_call_idx(cls, module):
        return MegatronOffloadRuntimeLayout.module_first_call_idx(module)

    @classmethod
    def _module_last_call_idx(cls, module):
        return MegatronOffloadRuntimeLayout.module_last_call_idx(module)

    @staticmethod
    def _offload_layer_key(group):
        module = getattr(group, "parent_model", None)
        while module is not None:
            if hasattr(module, "layer_idx"):
                return getattr(module, "layer_idx")
            module = getattr(module, "parent_module", None)
        source = getattr(group, "source_cache_module", None) or getattr(
            group, "group_start_module", None
        )
        return getattr(source, "full_name", None) or id(source)

    def _model_obj_for_chunk_name(self, model_name):
        model_obj = self.model_chunk_dict.get(model_name)
        if model_obj is None:
            model_obj = self.vpp_chunk_dict.get(model_name)
        if model_obj is None:
            raise KeyError(f"Unknown model chunk: {model_name}")
        return model_obj

    def _strategy_for_model_obj(self, model_obj):
        return getattr(model_obj, "strategy", self.strategy)

    def _offload_timing_enabled_for_model(self, model_obj):
        cached = getattr(model_obj, "offload_timing_enabled", None)
        if cached is not None:
            return cached
        strategy = self._strategy_for_model_obj(model_obj)
        return bool(getattr(strategy, "enable_offload_timing_modeling", False))

    def _offload_timing_chunk_names(self):
        if self._vp_size() > 1 and self.vpp_chunk_dict:
            chunk_names = []
            for pp_rank in range(self.strategy.pp_size):
                for chunk_name in self.pp_rank_vpp_chunk_names.get(pp_rank, []):
                    if chunk_name not in chunk_names:
                        chunk_names.append(chunk_name)
            return chunk_names
        return list(self.model_chunk_dict.keys())

    def _has_offload_timing_enabled_chunks(self):
        return any(
            self._offload_timing_enabled_for_model(
                self._model_obj_for_chunk_name(chunk_name)
            )
            for chunk_name in self._offload_timing_chunk_names()
        )

    def _collect_offload_timing_groups(self, model_obj):
        cached = getattr(model_obj, "offload_groups", None)
        if cached is not None:
            return deepcopy(cached)
        strategy = self._strategy_for_model_obj(model_obj)
        if not getattr(strategy, "enable_offload_timing_modeling", False):
            return []
        if not getattr(strategy, "enable_offload_module_overlap", False):
            return []
        enabled_group_names = set(getattr(strategy, "offload_modules", None) or [])
        if not enabled_group_names:
            return []

        groups = []
        declared_runtime_groups = MegatronOffloadRuntimeLayout.declared_groups(
            model_obj,
            enabled_group_names=enabled_group_names,
        )
        last_same_name_group_keys = MegatronOffloadRuntimeLayout.last_same_name_group_keys(
            declared_runtime_groups
        )
        for module in self._iter_module_tree(model_obj):
            offloader = getattr(module, "fine_grained_activation_offloading", None)
            declared_groups = (
                getattr(offloader, "_groups", {}) if offloader is not None else {}
            )
            for group in declared_groups.values():
                group_name = group.group_name
                if group_name not in enabled_group_names:
                    continue
                source_module = getattr(group, "group_start_module", None)
                if source_module is None:
                    continue
                info = offload_saved_tensor_info(group)
                offload_bytes = info["bytes"]
                if not info["enabled"]:
                    continue
                source_cache_module = getattr(group, "source_cache_module", None) or source_module
                commit_module = getattr(group, "group_commit_module", None) or source_module
                runtime_options = getattr(group, "runtime_options", {}) or {}
                groups.append(
                    {
                        "group_name": group_name,
                        "layer_key": self._offload_layer_key(group),
                        "source_order": self._module_first_call_idx(source_cache_module),
                        "start_order": self._module_first_call_idx(source_module),
                        "commit_order": self._module_last_call_idx(commit_module),
                        "consumer_order": (self._module_first_call_idx(group.tensor_pop_module)
                                           if getattr(group, "explicit_consumer_wait", False)
                                           else None),
                        "delayed_commit": self._module_last_call_idx(commit_module)
                        > self._module_first_call_idx(source_module),
                        "offload_bytes": offload_bytes,
                        "d2h_ms": self.system.compute_offload_transfer_time(
                            offload_bytes,
                            direction="d2h",
                        ),
                        "h2d_ms": self.system.compute_offload_transfer_time(
                            offload_bytes,
                            direction="h2d",
                        ),
                        "offload_wait_streams": tuple(
                            normalize_stream_domains(
                                runtime_options.get("offload_wait_streams")
                            )
                        ),
                        "offload_signal_streams": tuple(
                            normalize_stream_domains(
                                runtime_options.get("offload_signal_streams")
                            )
                        ),
                        "last_same_name_in_chunk": (
                            MegatronOffloadRuntimeLayout.group_layout_key(group)
                            in last_same_name_group_keys
                        ),
                    }
                )
        return groups

    @staticmethod
    def _leaf_backward_replay_duration(module):
        cost = module.get_cost_info()
        return (
            cost.bwd_compute_time
            + cost.bwd_net_time
            + cost.recompute_compute_time
            + cost.recompute_net_time
        )

    def _backward_replay_points(self, model_obj):
        cached = getattr(model_obj, "offload_backward_points", None)
        if cached is not None:
            return cached
        leaves = []
        for module in self._iter_module_tree(model_obj):
            if not getattr(module, "is_leaf_module", False):
                continue
            order = self._module_call_idx(module)
            if order < 0:
                continue
            leaves.append((order, module))
        leaves.sort(key=lambda item: item[0])

        commit_time = {}
        start_time = {}
        current_t = 0.0
        for order, module in reversed(leaves):
            commit_time[order] = current_t
            current_t += self._leaf_backward_replay_duration(module)
            start_time[order] = current_t
        return commit_time, start_time

    @staticmethod
    def _offload_group_consumer_time(group, commit_time, start_time):
        if group.get("consumer_order") is not None:
            return commit_time.get(group["consumer_order"], 0.0)
        if group["delayed_commit"]:
            return commit_time.get(group["commit_order"], 0.0)
        return start_time.get(group["start_order"], commit_time.get(group["start_order"], 0.0))

    @staticmethod
    def _offload_group_demand_trigger_time(group, commit_time, consumer_time):
        if group.get("consumer_order") is not None:
            return consumer_time
        if group["commit_order"] >= 0:
            return commit_time.get(group["commit_order"], consumer_time)
        return consumer_time

    def _standard_offload_front_group_names(self, model_name, groups):
        """Names whose first backward VP chunk is represented by this profile.

        This remains a local timing approximation, not per-microbatch copy
        accounting. Inspect later VP chunks by name: a loss-only chunk must
        not move the margin away from the last chunk that has that group.
        Shared profiles retain a name only when it is a boundary on every
        represented rank.
        """
        names = {group["group_name"] for group in groups}
        if self._vpp_chunk_index_from_name(model_name) is None:
            return names
        for chunk_names in self.pp_rank_vpp_chunk_names.values():
            if model_name not in chunk_names:
                continue
            index = chunk_names.index(model_name)
            for later_name in chunk_names[index + 1:]:
                later_model = self._model_obj_for_chunk_name(later_name)
                names.difference_update(
                    group["group_name"]
                    for group in self._collect_offload_timing_groups(later_model)
                )
        return names

    def _replay_offload_consumer_waits(
        self,
        ordered_groups,
        model_obj,
        stage_key,
        model_name=None,
    ):
        commit_time, start_time = self._backward_replay_points(model_obj)
        vpp_chunk_idx = self._vpp_chunk_index_from_name(model_name)
        is_last_vpp_chunk = (
            vpp_chunk_idx is None
            or vpp_chunk_idx == self._vp_size() - 1
        )
        expose_boundary_first = self.strategy.pp_size == 1 or (
            self.strategy.pp_size > 1
            and stage_key == LAST_CHUNK
            and is_last_vpp_chunk
        )
        single_group_family = len({group["group_name"] for group in ordered_groups}) <= 1
        records = []
        previous_group = None
        previous_prefetch_ready_time = None
        seen_group_names = set()
        runtime_skip_seen = False
        offloaded_idx = 0
        h2d_tail = 0.0
        compute_delay = 0.0
        front_group_names = self._standard_offload_front_group_names(
            model_name, ordered_groups
        )

        for idx, group in enumerate(ordered_groups):
            runtime_skipped = bool(
                group.get("last_same_name_in_chunk")
                and group["group_name"] not in seen_group_names
                and group["group_name"] in front_group_names
            )
            seen_group_names.add(group["group_name"])
            base_consumer_time = self._offload_group_consumer_time(
                group,
                commit_time,
                start_time,
            )
            base_trigger_time = self._offload_group_demand_trigger_time(
                group,
                commit_time,
                base_consumer_time,
            )
            reload_mode = "tensor_pop"
            skipped_async = False
            affects_async_tail = True
            uses_h2d_tail = False

            if runtime_skipped:
                reload_mode = "front_backward_chunk_runtime_skip"
                skipped_async = True
                affects_async_tail = False
                hidden = 0.0
                exposed = 0.0
                async_start = None
                async_end = None
                trigger_time = base_trigger_time + compute_delay
                consumer_time = base_consumer_time + compute_delay
                records.append(
                    {
                        "async_start_ms": async_start,
                        "async_end_ms": async_end,
                        "trigger_ready_ms": trigger_time,
                        "consumer_ready_ms": consumer_time,
                        "exposed_wait_ms": exposed,
                        "hidden_async_ms": hidden,
                        "skipped_async": skipped_async,
                        "runtime_skipped": True,
                        "affects_async_tail": affects_async_tail,
                        "metadata": {
                            "layer": str(group["layer_key"]),
                            "group": group["group_name"],
                            "is_boundary_first": offloaded_idx == 0,
                            "stage_key": stage_key,
                            "commit_order": group["commit_order"],
                            "source_order": group["source_order"],
                            "start_order": group["start_order"],
                            "reload_mode": reload_mode,
                        },
                    }
                )
                previous_prefetch_ready_time = consumer_time
                previous_group = group
                runtime_skip_seen = True
                continue

            is_boundary_first = offloaded_idx == 0 and not runtime_skip_seen
            if is_boundary_first:
                if expose_boundary_first:
                    base_trigger_time = base_consumer_time
                    reload_mode = "boundary_cold_start"
                    affects_async_tail = False
                else:
                    skipped_async = True
                    reload_mode = "boundary_preloaded"
            elif previous_group is not None:
                previous_start_time = start_time.get(
                    previous_group["start_order"],
                    self._offload_group_consumer_time(previous_group, commit_time, start_time),
                )
                current_consumer_order = (
                    group["commit_order"] if group["delayed_commit"] else group["start_order"]
                )
                if (
                    not single_group_family
                    and previous_group["group_name"] != group["group_name"]
                    and previous_group["delayed_commit"]
                    and previous_group["start_order"] > current_consumer_order
                ):
                    base_trigger_time = base_consumer_time
                    reload_mode = "bulk_reload_after_delayed_commit"
                    uses_h2d_tail = True
                elif previous_start_time <= base_consumer_time:
                    base_trigger_time = previous_start_time
                    reload_mode = "bulk_reload"
                    uses_h2d_tail = True

            if reload_mode == "tensor_pop":
                # Demand reloads consume the tensor at the pop site itself.
                # The H2D tail used by Megatron bulk_reload() is not part of
                # the tensor_pop launch condition, so keep it out of this
                # local replay and propagate only the compute-side wait.
                base_consumer_time = base_trigger_time

            trigger_time = base_trigger_time + compute_delay
            consumer_time = base_consumer_time + compute_delay
            steady_state_preloaded = bool(
                runtime_skip_seen
            )

            if skipped_async:
                async_start = None
                async_end = None
                exposed = 0.0
                hidden = group["h2d_ms"]
            elif steady_state_preloaded:
                # Once the front backward chunk keeps the same-name boundary
                # groups resident, later chunks can be preloaded by the previous
                # chunk's group_start_backward.  Count the copy budget, but do
                # not expose it on this chunk's consumer path.
                async_start = max(
                    0.0,
                    h2d_tail if uses_h2d_tail else 0.0,
                )
                async_end = async_start + group["h2d_ms"]
                exposed = 0.0
                hidden = group["h2d_ms"]
                if affects_async_tail and uses_h2d_tail:
                    h2d_tail = async_end
            else:
                async_start = max(
                    trigger_time,
                    h2d_tail if uses_h2d_tail else 0.0,
                )
                async_end = async_start + group["h2d_ms"]
                exposed = max(0.0, async_end - consumer_time)
                hidden = max(0.0, group["h2d_ms"] - exposed)
                compute_delay += exposed
                if affects_async_tail and uses_h2d_tail:
                    h2d_tail = async_end

            records.append(
                {
                    "async_start_ms": async_start,
                    "async_end_ms": async_end,
                    "trigger_ready_ms": trigger_time,
                    "consumer_ready_ms": consumer_time,
                    "exposed_wait_ms": exposed,
                    "hidden_async_ms": hidden,
                    "skipped_async": skipped_async,
                    "runtime_skipped": False,
                    "affects_async_tail": affects_async_tail,
                    "metadata": {
                        "layer": str(group["layer_key"]),
                        "group": group["group_name"],
                        "is_boundary_first": is_boundary_first,
                        "stage_key": stage_key,
                        "commit_order": group["commit_order"],
                        "source_order": group["source_order"],
                        "start_order": group["start_order"],
                        "reload_mode": reload_mode,
                    },
                }
            )
            previous_prefetch_ready_time = (
                async_end if async_end is not None else consumer_time
            )
            previous_group = group
            offloaded_idx += 1
        return records

    def _estimate_single_batch_offload_timing(self, model_name):
        cache = getattr(self, "_offload_timing_cache", None)
        if cache is not None and model_name in cache:
            return cache[model_name]

        model_obj = self._model_obj_for_chunk_name(model_name)
        cached_summary = getattr(model_obj, "offload_timing_summary", None)
        if cached_summary is not None:
            summary = deepcopy(cached_summary)
            if cache is not None:
                cache[model_name] = summary
            return summary
        if getattr(self._strategy_for_model_obj(model_obj), "offload_deepep_no_overlap", False):
            from simumax.core.musa_offload_perf import replay_local_offload_timing
            ranks = getattr(self, "chunk_stage_ranks", {}).get(model_name)
            if not ranks:
                ranks = [rank for rank, names in self.pp_rank_vpp_chunk_names.items()
                         if model_name in names]
            summary = replay_local_offload_timing(model_obj, pp_rank=min(ranks or [0]))
            if cache is not None:
                cache[model_name] = summary
            return summary
        groups = self._collect_offload_timing_groups(model_obj)
        ordered_groups = sorted(
            groups,
            # Megatron reloads from the forward commit/offload queue:
            # on_group_commit_forward() appends to _groups_to_reload and
            # bulk_reload_group() consumes _groups_to_reload[-1].  Delayed
            # commits such as attn_norm/mlp_norm therefore reorder H2D by
            # commit position, not by group_start position.
            key=lambda group: (
                group["commit_order"],
                group["source_order"],
                group["start_order"],
            ),
            reverse=True,
        )

        boundary_first_h2d_copy_ms = 0.0
        boundary_first_h2d_exposed_ms = 0.0
        later_group_h2d_copy_ms = 0.0
        later_group_exposed_wait_ms = 0.0
        groups_detail = []
        stage_key = self._chunk_stage_key(model_name)
        replay_records = self._replay_offload_consumer_waits(
            ordered_groups,
            model_obj,
            stage_key,
            model_name=model_name,
        )
        offloaded_groups = []
        for group, record in zip(ordered_groups, replay_records):
            is_boundary_first = bool(record["metadata"].get("is_boundary_first"))
            exposed = record["exposed_wait_ms"]
            runtime_skipped = bool(record.get("runtime_skipped"))
            if not runtime_skipped:
                offloaded_groups.append(group)
                if is_boundary_first:
                    boundary_first_h2d_copy_ms += group["h2d_ms"]
                    boundary_first_h2d_exposed_ms += exposed
                else:
                    later_group_h2d_copy_ms += group["h2d_ms"]
                    later_group_exposed_wait_ms += exposed
            group_detail = {
                "layer": str(group["layer_key"]),
                "group": group["group_name"],
                "is_boundary_first": is_boundary_first,
                "runtime_skipped": runtime_skipped,
                "stage_key": stage_key,
                "commit_order": group["commit_order"],
                "source_order": group["source_order"],
                "start_order": group["start_order"],
                "h2d_ms": 0.0 if runtime_skipped else group["h2d_ms"],
                "exposed_wait_ms": exposed,
                "hidden_h2d_ms": record["hidden_async_ms"],
                "trigger_ready_ms": record["trigger_ready_ms"],
                "consumer_ready_ms": record["consumer_ready_ms"],
                "h2d_start_ms": record["async_start_ms"],
                "h2d_end_ms": record["async_end_ms"],
                "affects_h2d_tail": record["affects_async_tail"],
                "reload_mode": record["metadata"].get("reload_mode"),
            }
            if group.get("offload_wait_streams"):
                group_detail["offload_wait_streams"] = list(
                    group.get("offload_wait_streams") or ()
                )
            if group.get("offload_signal_streams"):
                group_detail["offload_signal_streams"] = list(
                    group.get("offload_signal_streams") or ()
                )
            groups_detail.append(group_detail)

        d2h_duration_ms = sum(group["d2h_ms"] for group in offloaded_groups)
        h2d_duration_ms = boundary_first_h2d_copy_ms + later_group_h2d_copy_ms
        consumer_h2d_exposed_wait_ms = (
            boundary_first_h2d_exposed_ms + later_group_exposed_wait_ms
        )
        runtime_skip_tail_exposed_wait_ms = 0.0
        exposed_wait_ms = consumer_h2d_exposed_wait_ms
        summary = {
            "enabled": bool(offloaded_groups),
            "groups": len(offloaded_groups),
            "runtime_skipped_groups": len(groups) - len(offloaded_groups),
            "layers": len({group["layer_key"] for group in offloaded_groups}),
            "offloaded_bytes": sum(group["offload_bytes"] for group in offloaded_groups),
            "d2h_duration_ms": d2h_duration_ms,
            "h2d_duration_ms": h2d_duration_ms,
            "serial_copy_ms": d2h_duration_ms + h2d_duration_ms,
            "boundary_first_h2d_copy_ms": boundary_first_h2d_copy_ms,
            "boundary_first_h2d_exposed_ms": boundary_first_h2d_exposed_ms,
            "later_group_h2d_copy_ms": later_group_h2d_copy_ms,
            "later_group_exposed_wait_ms": later_group_exposed_wait_ms,
            "runtime_skip_tail_exposed_wait_ms": runtime_skip_tail_exposed_wait_ms,
            "consumer_h2d_exposed_wait_ms": consumer_h2d_exposed_wait_ms,
            "exposed_wait_ms": exposed_wait_ms,
            "hidden_h2d_ms": max(0.0, h2d_duration_ms - consumer_h2d_exposed_wait_ms),
            "semantics": (
                "sync-PP local approximation: last-stage first backward H2D is "
                "exposed because F/B alternation leaves no preload window; "
                "non-last first backward H2D contributes copy/debug time but "
                "zero exposed wait; H2D order follows Megatron's forward "
                "group_commit/offload queue in reverse; H2D exposed wait is "
                "computed by a consumer-wait replay over the offload H2D lane; "
                "standard Megatron offload only"
            ),
            "groups_detail": groups_detail,
        }
        if cache is not None:
            cache[model_name] = summary
        return summary

    def analysis_offload_timing(self, include_details=True):
        if not self._has_offload_timing_enabled_chunks():
            return {
                "enabled": False,
                "reason": "enable_offload_timing_modeling=False",
            }
        chunk_names = self._offload_timing_chunk_names()
        result = {
            "enabled": True,
            "schema": "simumax_perf_offload_timing_v1",
            "per_microbatch_by_chunk": {},
        }
        total_exposed_per_microbatch = 0.0
        for chunk_name in chunk_names:
            summary = dict(self._estimate_single_batch_offload_timing(chunk_name))
            summary["stage_multiplicity"] = self._chunk_stage_multiplicity(chunk_name)
            if not include_details:
                summary.pop("groups_detail", None)
            result["per_microbatch_by_chunk"][chunk_name] = summary
            total_exposed_per_microbatch += (
                summary["exposed_wait_ms"] * summary["stage_multiplicity"]
            )
        result["total_exposed_wait_per_microbatch_ms"] = total_exposed_per_microbatch
        result["total_exposed_wait_before_pp_schedule_ms"] = (
            total_exposed_per_microbatch * self.strategy.micro_batch_num
        )
        return result

    def analysis_forward_runtime_streams(self, model_name=None, include_details=True):
        if model_name is None:
            chunk_items = self._runtime_stream_chunk_items()
        else:
            chunk_items = [(model_name, self._model_obj_for_chunk_name(model_name))]

        chunks = {}
        enabled = False
        for chunk_name, model_obj in chunk_items:
            summary = self._forward_runtime_stream_summary(model_obj)
            if not include_details:
                summary.pop("wait_records", None)
                summary.pop("signal_records", None)
            enabled = enabled or bool(
                summary.get("wait_streams")
                or summary.get("signal_streams")
                or len(summary.get("streams") or []) > 1
            )
            chunks[chunk_name] = summary

        return {
            "enabled": enabled,
            "schema": "simumax_perf_forward_runtime_streams_v1",
            "semantics": (
                "perf summary only: records forward runtime stream domains, "
                "waits, and event signals without replaying a full stream "
                "scheduler"
            ),
            "chunks": chunks,
        }
