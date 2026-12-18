"""Pipeline schedule and optimizer simulator helpers."""

from copy import copy, deepcopy
from dataclasses import is_dataclass

from simumax.core.module_base import MetaModule
from simumax.core.runtime_jobs import FwdQue
from simumax.core.simu_memory import OpMemoryProfile
from simumax.core import module_forward_call
from simumax.core.config import StrategyConfig, validate_pp_schedule_support
import simumax.core.distributed as distributed
import simumax.core.pipeline_parallel as pipeline_parallel
from simumax.core.utils import (
    get_pp_p2p_comm_size,
    get_rank_group,
)


def _replace_replay_tags(value, *, source_microbatch, microbatch):
    """Rewrite the small amount of per-replay identity in a job template.

    A prefilled model contains a large immutable modeling tree, while the
    executable jobs only need a fresh mutable state and a few trace/cache
    identities.  The old scheduler deep-copied the complete model for every
    microbatch.  Templates are prefetched once and this helper retags the
    copied job tree for the current replay.
    """
    if not isinstance(value, str):
        return value
    old = str(source_microbatch)
    new = str(microbatch)
    if old == new:
        return value
    if (
        f"microbatch{old}" not in value
        and f"microbatch:{old}" not in value
        and f"mb{old}" not in value
    ):
        return value
    # Runtime lowerings use both scope (microbatch0) and model-info
    # (microbatch:0) spellings.  The standalone ``mb0`` spelling is used by
    # a few communication identifiers.
    return (
        value.replace(f"microbatch{old}", f"microbatch{new}")
        .replace(f"microbatch:{old}", f"microbatch:{new}")
        .replace(f"mb{old}", f"mb{new}")
    )


def _retag_replay_tree(
    value,
    *,
    source_microbatch,
    microbatch,
    seen=None,
    call_stk_only=False,
    virtual_microbatch=None,
):
    """Retag replay identities, optionally following only runtime call stacks."""
    if seen is None:
        seen = set()
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return _replace_replay_tags(
            value, source_microbatch=source_microbatch, microbatch=microbatch
        )
    object_id = id(value)
    if object_id in seen:
        return value
    params = getattr(type(value), "__dataclass_params__", None)
    if is_dataclass(value) and params is not None and params.frozen:
        return value
    seen.add(object_id)
    if isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _retag_replay_tree(
                item, source_microbatch=source_microbatch, microbatch=microbatch,
                seen=seen, call_stk_only=call_stk_only
                , virtual_microbatch=virtual_microbatch
            )
        return value
    if isinstance(value, tuple):
        return tuple(
            _retag_replay_tree(
                item, source_microbatch=source_microbatch, microbatch=microbatch,
                seen=seen, call_stk_only=call_stk_only
                , virtual_microbatch=virtual_microbatch
            ) for item in value
        )
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            items.append((
                _retag_replay_tree(
                    key, source_microbatch=source_microbatch, microbatch=microbatch,
                    seen=seen, call_stk_only=call_stk_only
                    , virtual_microbatch=virtual_microbatch
                ),
                _retag_replay_tree(
                    item, source_microbatch=source_microbatch, microbatch=microbatch,
                    seen=seen, call_stk_only=call_stk_only
                    , virtual_microbatch=virtual_microbatch
                ),
            ))
        value.clear()
        value.update(items)
        return value
    attrs = getattr(value, "__dict__", None)
    if attrs is not None:
        recursive = {
            "que", "stk", "discard_output_bwd", "recompute_fwd",
            "post_recompute_bwd", "bwd_stk", "_deferred_wgrad_job",
            "mem_profile", "extra_cache_tokens", "source_cache_token_key",
            "fwd_result", "bwd_result",
            "gid", "group_key", "id", "module", "operands",
        }
        for name, item in list(attrs.items()):
            if (
                call_stk_only
                and name != "call_stk"
                and name not in recursive
                and name
                not in {
                    "microbatch",
                    "_perf_mb",
                    "virtual_microbatch",
                    "mb_virtual",
                }
            ):
                continue
            if name in {"microbatch", "_perf_mb"} and isinstance(item, int):
                setattr(value, name, microbatch)
                continue
            if name in {"virtual_microbatch", "mb_virtual"} and isinstance(item, int):
                setattr(
                    value,
                    name,
                    microbatch if virtual_microbatch is None else virtual_microbatch,
                )
                continue
            setattr(
                value, name, _retag_replay_tree(
                    item, source_microbatch=source_microbatch,
                    microbatch=microbatch,
                    seen=(
                        set()
                        if name
                        in {
                            "mem_profile",
                            "extra_cache_tokens",
                            "fwd_result",
                            "bwd_result",
                        }
                        else seen
                    ),
                    call_stk_only=(
                        False
                        if name in {"mem_profile", "extra_cache_tokens"}
                        else call_stk_only
                    ),
                    virtual_microbatch=virtual_microbatch,
                )
            )
    return value


_REPLAY_STATE_FIELDS = {
    "_cursor",
    "st",
    "st_bwd",
    "_phase_state",
    "_completed",
    "_launched",
    "_entry_by_gid",
    "_fwd_launch_st",
    "_bwd_launch_st",
    "_fwd_issue_order",
    "_bwd_issue_order",
    "_fwd_entry_eid",
    "_bwd_entry_eid",
    "_blocking_start_by_gid",
    "_fwd_done_t",
    "_bwd_done_t",
    "_batch_submit_by_gid",
    "_mem_started",
    "_mem_finished",
}


def _clone_replay_job(value, memo=None):
    """Clone executable state without copying immutable modeling payloads."""
    if memo is None:
        memo = {}
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return value
    object_id = id(value)
    if object_id in memo:
        return memo[object_id]
    if isinstance(value, list):
        clone = []
        memo[object_id] = clone
        clone.extend(_clone_replay_job(item, memo) for item in value)
        return clone
    if isinstance(value, dict):
        clone = {}
        memo[object_id] = clone
        for key, item in value.items():
            clone[_clone_replay_job(key, memo)] = _clone_replay_job(item, memo)
        return clone
    if isinstance(value, tuple):
        clone = tuple(_clone_replay_job(item, memo) for item in value)
        memo[object_id] = clone
        return clone

    clone = copy(value)
    memo[object_id] = clone
    attrs = getattr(value, "__dict__", {})
    # Containers own the executable children and need recursive clones.
    for name in ("que", "stk"):
        if name in attrs:
            setattr(clone, name, _clone_replay_job(attrs[name], memo))
    for name in (
        "discard_output_bwd",
        "recompute_fwd",
        "post_recompute_bwd",
        "bwd_stk",
        "_deferred_wgrad_job",
        "mem_profile",
        "module",
        "operands",
    ):
        if name in attrs and attrs[name] is not None:
            setattr(clone, name, _clone_replay_job(attrs[name], memo))
    for name in _REPLAY_STATE_FIELDS:
        if name not in attrs:
            continue
        value = attrs[name]
        if name == "_cursor":
            setattr(clone, name, 0)
        elif name in {"_completed", "_launched"}:
            setattr(clone, name, set())
        elif name in {
            "_phase_state",
            "_entry_by_gid",
            "_blocking_start_by_gid",
            "_batch_submit_by_gid",
        }:
            setattr(clone, name, {})
        elif name in {"_mem_started", "_mem_finished"}:
            setattr(clone, name, False)
        else:
            setattr(clone, name, None)
    # OpMemoryProfile is immutable during replay except for the per-profile
    # token list, which must be private because retagging changes its scope.
    if "extra_cache_tokens" in attrs:
        setattr(clone, "extra_cache_tokens", deepcopy(attrs["extra_cache_tokens"]))
    return clone


class _ReplayModelTemplate:
    """Fresh executable jobs backed by one prefetched model template."""

    def __init__(self, fwd_job, bwd_job, overlap_records=None, microbatch=0, strategy=None):
        self._fwd_job = fwd_job
        self._bwd_job = bwd_job
        self._overlap_records = overlap_records or []
        self._source_microbatch = microbatch
        self.strategy = strategy

    def _clone(self, template, microbatch, virtual_microbatch=None):
        clone = _clone_replay_job(template)
        _retag_replay_tree(
            clone,
            source_microbatch=self._source_microbatch,
            microbatch=microbatch,
            call_stk_only=True,
            virtual_microbatch=virtual_microbatch,
        )
        return clone

    def prefill_fwd(self, microbatch=None, virtual_microbatch=None):
        return self._clone(
            self._fwd_job,
            self._source_microbatch if microbatch is None else microbatch,
            virtual_microbatch,
        )

    def prefill_bwd(self, microbatch=None, virtual_microbatch=None):
        return self._clone(
            self._bwd_job,
            self._source_microbatch if microbatch is None else microbatch,
            virtual_microbatch,
        )

    def get_overlap_schedule_records(self, microbatch=None):
        records = deepcopy(self._overlap_records)
        if microbatch is not None:
            _retag_replay_tree(
                records,
                source_microbatch=self._source_microbatch,
                microbatch=microbatch,
            )
        return records


class _ReplayModelView:
    """Microbatch-specific view used by the existing PP builder API."""

    def __init__(self, template, microbatch, virtual_microbatch=None):
        self._template = template
        self._microbatch = microbatch
        self._virtual_microbatch = virtual_microbatch
        self.strategy = template.strategy

    def prefill_fwd(self):
        return self._template.prefill_fwd(self._microbatch, self._virtual_microbatch)

    def prefill_bwd(self):
        return self._template.prefill_bwd(self._microbatch, self._virtual_microbatch)

    def get_overlap_schedule_records(self):
        return self._template.get_overlap_schedule_records(self._microbatch)


def _build_replay_model_template(model, args, *, call_stk="", com_buff=None):
    """Compile one model chunk into reusable forward/backward job templates."""
    model.prefill(args, call_stk=call_stk, com_buff=com_buff)
    return _ReplayModelTemplate(
        model.prefill_fwd(),
        model.prefill_bwd(),
        model.get_overlap_schedule_records()
        if hasattr(model, "get_overlap_schedule_records")
        else [],
        microbatch=getattr(args, "microbatch", 0),
        strategy=getattr(model, "strategy", None),
    )


def _capture_overlap_schedule_records(args, model):
    strategy = getattr(model, "strategy", None)
    if not (
        getattr(strategy, "export_offload_schedule_summary", False)
        or getattr(args.thread_state, "export_offload_schedule_summary", False)
    ):
        return
    records = (
        model.get_overlap_schedule_records()
        if hasattr(model, "get_overlap_schedule_records")
        else []
    )
    if not records:
        return
    target = getattr(args.thread_state, "overlap_schedule_records", None)
    if target is None:
        target = []
        args.thread_state.overlap_schedule_records = target
    for record in records:
        item = deepcopy(record)
        item.setdefault("rank", args.rank)
        item.setdefault("microbatch", getattr(args, "microbatch", None))
        if hasattr(args, "chunk_idx"):
            item.setdefault("chunk_idx", args.chunk_idx)
        if hasattr(args, "virtual_microbatch"):
            item.setdefault("virtual_microbatch", args.virtual_microbatch)
        target.append(item)


class _InterleavedPpPlan:
    """Pure VPP schedule indexing and P2P cost helpers."""

    def __init__(
        self,
        *,
        strategy,
        system,
        models,
        pp_comm_size,
        pp_rank,
        pp_size,
        vp_size,
        group_size_per_vp_stage,
    ):
        self.strategy = strategy
        self.system = system
        self.models = models
        self.pp_comm_size = pp_comm_size
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.vp_size = vp_size
        self.total_virtual_stages = vp_size * pp_size
        self.total_virtual_microbatches = strategy.micro_batch_num * vp_size
        self.schedule_table = self._build_schedule_table(
            strategy.micro_batch_num,
            vp_size,
            group_size_per_vp_stage,
        )

    @staticmethod
    def _build_schedule_table(num_microbatches, vp_size, group_size_per_vp_stage):
        schedule_table = []
        for min_mb in range(0, num_microbatches, group_size_per_vp_stage):
            max_mb = min(num_microbatches, min_mb + group_size_per_vp_stage)
            for chunk_idx in range(vp_size):
                for mb in range(min_mb, max_mb):
                    schedule_table.append((mb, chunk_idx))
        return schedule_table

    def pp_cost_for_model(self, model, factor_attr):
        factor = max(1, int(getattr(model, factor_attr, 1)))
        return pipeline_parallel.pp_net_op_time(
            self.system,
            self.strategy,
            self.pp_comm_size * factor,
        )

    def pp_cost_for_chunk(self, chunk_idx, factor_attr):
        return self.pp_cost_for_model(self.models[chunk_idx], factor_attr)

    def chunk_idx_from_virtual_idx(self, virtual_idx):
        if virtual_idx is None:
            return 0
        return max(0, min(self.vp_size - 1, virtual_idx // self.pp_size))

    def schedule_entry(self, virtual_k):
        return self.schedule_table[virtual_k]

    def model_chunk_id(self, virtual_k, forward):
        chunk = self.schedule_table[
            virtual_k % self.total_virtual_microbatches
        ][1]
        if not forward:
            chunk = self.vp_size - chunk - 1
        return chunk

    def recv_tensor_from_previous_stage(self, virtual_k, forward):
        recv = True
        is_leading = (
            self.pp_rank == 0
            if forward
            else self.pp_rank == self.pp_size - 1
        )
        last_chunk = (self.vp_size - 1) if forward else 0
        if is_leading:
            if virtual_k < (self.pp_size - 1):
                recv = False
                next_chunk = self.model_chunk_id(virtual_k + 1, forward)
            else:
                next_chunk = self.model_chunk_id(
                    virtual_k - (self.pp_size - 1),
                    forward,
                )
            if next_chunk == last_chunk:
                recv = False
            next_chunk = next_chunk + 1 if forward else next_chunk - 1
        else:
            next_chunk = self.model_chunk_id(virtual_k + 1, forward)
        return recv, next_chunk

    def fwd_ref(self, virtual_k):
        real_mb, chunk_idx = self.schedule_entry(virtual_k)
        virtual_idx = chunk_idx * self.pp_size + self.pp_rank
        mb_virtual = real_mb * self.vp_size + chunk_idx
        return real_mb, chunk_idx, virtual_idx, mb_virtual

    def bwd_ref(self, virtual_k):
        real_mb, fwd_chunk_idx = self.schedule_entry(virtual_k)
        chunk_idx = self.vp_size - 1 - fwd_chunk_idx
        virtual_idx = chunk_idx * self.pp_size + self.pp_rank
        mb_virtual = real_mb * self.vp_size + chunk_idx
        return real_mb, chunk_idx, virtual_idx, mb_virtual


class _PipelineInputRefs:
    def __init__(self, size):
        self.size = size
        self.bound = {}
        self.previous = None

    @property
    def bound_width(self):
        return sum(2 * width for _, width in self.bound.values())

    @property
    def live_width(self):
        if self.previous is None:
            return self.bound_width
        chunk, mb, width = self.previous
        shared = self.bound.get(chunk) == (mb, width)
        return self.bound_width + (0 if shared else width)

    def forward(self, job, chunk, mb, outgoing=0):
        self.bound[chunk] = (mb, 0)
        count = self.live_width + outgoing
        if count:
            job.retained_gradient_profile = OpMemoryProfile(
                op_name='pipeline.forward_refs', cache_size_bytes=int(count * self.size),
                cache_alloc_phase='fwd', cache_token_scope=f'microbatch{mb}.chunk{chunk}',
            )

    def backward(self, chunk, mb, width, retain_local=True):
        if self.bound[chunk][0] == mb:
            self.bound[chunk] = (mb, width)
        self.previous = (chunk, mb, width) if retain_local else None

    def optimizer_profile(self):
        if self.bound_width:
            return OpMemoryProfile(op_name='pipeline.optimizer_refs',
                                   cache_alloc_phase='optimizer_entry', cache_release_phase='optimizer_exit',
                                   cache_size_bytes=int(self.size * self.bound_width))


def _backward_refs(index, size, incoming, previous, prefetched=0, pending_output=0, bound=0):
    total = size * (incoming + previous + prefetched + pending_output + bound)
    if not total:
        return None
    return OpMemoryProfile(
        op_name='pipeline.backward_refs', cache_size_bytes=int(total),
        cache_alloc_phase='fwd', cache_token_scope=f'microbatch{index}.pipeline_refs',
    )


class _BasicPpPlan:
    """Pure non-interleaved 1F1B schedule parameters."""

    def __init__(self, *, strategy, rank_info, pp_comm_size):
        self.pp_size = strategy.pp_size
        self.pp_rank = rank_info["pp_rank"]
        self.pp_group = rank_info["pp_group_id"]
        self.pp_comm_size = pp_comm_size
        self.use_async_pp_comm = getattr(strategy, "pp_comm_async", True)
        self.num_warmup_microbatches = min(
            self.pp_size - self.pp_rank - 1,
            strategy.micro_batch_num,
        )
        self.num_microbatches_remaining = (
            strategy.micro_batch_num - self.num_warmup_microbatches
        )

    @property
    def is_first_pipeline_rank(self):
        return self.pp_rank == 0

    @property
    def is_last_pipeline_rank(self):
        return self.pp_rank == self.pp_size - 1

    def is_last_steady_iteration(self, iteration):
        return iteration == (self.num_microbatches_remaining - 1)


class _InterleavedPpJobBuilder:
    """Lower a VPP plan into simulator jobs while preserving PP op order."""

    def __init__(self, schedule, plan, args, job, pp_group, com_buff=None):
        self.schedule = schedule
        self.plan = plan
        self.args = args
        self.job = job
        self.pp_group = pp_group
        self.com_buff = com_buff
        self.prefetched_fwd_recv_keys = set()
        self.prefetched_bwd_recv_keys = set()
        self.recv_counts = {True: [0] * plan.vp_size, False: [0] * plan.vp_size}
        self.pending_sends = {True: None, False: None}
        self.pending_recvs = {True: [], False: []}
        self._replay_templates = {}

    def pending_gradient_width(self):
        return sum(
            self.schedule.models[self.plan.chunk_idx_from_virtual_idx(stage)].output_sequence_factor
            for _, stage in self.pending_recvs[False]
        )

    def initial_recv_spec(self, forward):
        chunk = 0 if forward else self.plan.vp_size - 1
        leading = 0 if forward else self.plan.pp_size - 1
        if self.plan.pp_rank == leading:
            return None
        self.recv_counts[forward][chunk] += 1
        return (0, chunk * self.plan.pp_size + self.plan.pp_rank)

    def next_recv_spec(self, k, forward, enabled=True):
        recv, chunk = self.plan.recv_tensor_from_previous_stage(k, forward)
        if not enabled or not recv or k == self.plan.total_virtual_microbatches - 1:
            return None
        mb = self.recv_counts[forward][chunk]
        self.recv_counts[forward][chunk] += 1
        return (mb, chunk * self.plan.pp_size + self.plan.pp_rank)

    def append_send_wait(self, forward, spec):
        if spec is None:
            return
        op = (self.async_send_next if forward else self.async_send_prev)(*spec)
        self.job.append(FwdQue(que=[pipeline_parallel.async_wait_send(
            id=op.id, global_rank=self.args.rank, stream=op.stream,
            call_stk=self.rank_call_stk,
        )]))
        if forward and self.schedule.strategy.pp_defer_output_deallocation:
            self.append_output_memory(spec, release=True)

    def append_output_memory(self, spec, *, release=False):
        if spec is None:
            return
        mb, virtual_idx = spec
        chunk = self.plan.chunk_idx_from_virtual_idx(virtual_idx)
        size = self.plan.pp_comm_size * getattr(
            self.schedule.models[chunk], "output_sequence_factor", 1)
        scope = f"rank{self.args.rank}-microbatch{mb}-chunk{chunk}-pp_output"
        profile = OpMemoryProfile(
            op_name="pp_output", cache_size_bytes=int(size),
            cache_alloc_phase="fwd", cache_release_phase="bwd",
            cache_token_scope=scope,
        )
        job = FwdQue(mem_profile=profile, phase="bwd" if release else "fwd")
        job._pp_output_action = "release" if release else "retain"
        self.job.append(job)

    def retire_forward(self, spec=None):
        """Before its own backward, or at the forward/cooldown boundary."""
        pending = self.pending_sends[True]
        if (self.schedule.strategy.pp_defer_output_deallocation
                and pending is not None and (spec is None or spec == pending)):
            self.append_send_wait(True, pending)
            self.pending_sends[True] = None

    def finish_send(self, forward, spec):
        # Megatron waits the previous Work after posting the new send.
        if forward and self.schedule.strategy.pp_defer_output_deallocation:
            self.append_output_memory(spec)
        self.append_send_wait(forward, self.pending_sends[forward])
        self.pending_sends[forward] = spec
        if (forward and self.schedule.strategy.pp_deallocate_pipeline_outputs
                and not self.schedule.strategy.pp_defer_output_deallocation):
            self.append_send_wait(True, spec)
            self.pending_sends[True] = None

    def append_async_blocking_comms(self, sf=None, sb=None, rf=None, rb=None):
        # wait_on_reqs=True still uses the same transport and endpoint FIFOs
        # as outstanding async Work. Do not mix the legacy barrier backend
        # with these receives (notably the all-warmup -> cooldown boundary).
        ops = [
            self._async_send_next_from_spec(sf),
            self._async_recv_prev_once(rf),
            self._async_send_prev_from_spec(sb),
            self._async_recv_next_once(rb),
        ]
        if self.plan.pp_rank % 2:
            ops = [ops[1], ops[0], ops[3], ops[2]]
        ops = [op for op in ops if op is not None]
        if not ops:
            return
        waits = [pipeline_parallel.async_wait_send(
            id=op.id, global_rank=self.args.rank, stream=op.stream,
            call_stk=self.rank_call_stk,
        ) for op in ops]
        bundle = FwdQue(que=ops + waits)
        bundle.pp_blocking_join = True
        self.job.append(bundle)

    @property
    def rank_call_stk(self):
        return f"rank{self.args.rank}"

    def make_model(self, chunk_idx, real_mb, mb_virtual):
        self.args.microbatch = real_mb
        self.args.chunk_idx = chunk_idx
        self.args.virtual_microbatch = mb_virtual
        template = self._replay_templates.get(chunk_idx)
        if template is None:
            model = deepcopy(self.schedule.models[chunk_idx])
            template = _build_replay_model_template(
                model,
                self.args,
                call_stk=f"-chunk{chunk_idx}-",
                com_buff=self.com_buff,
            )
            self._replay_templates[chunk_idx] = template
        _capture_overlap_schedule_records(
            self.args,
            _ReplayModelView(template, real_mb, mb_virtual),
        )
        return _ReplayModelView(template, real_mb, mb_virtual)

    def _cost(self, virtual_idx, factor_attr):
        chunk_idx = self.plan.chunk_idx_from_virtual_idx(virtual_idx)
        return self.plan.pp_cost_for_chunk(chunk_idx, factor_attr)

    def async_recv_prev(self, real_mb, virtual_idx):
        return pipeline_parallel.async_recv_prev(
            id=f'forward-v{virtual_idx}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            fwd_cost=self._cost(virtual_idx, "input_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def async_recv_next(self, real_mb, virtual_idx):
        return pipeline_parallel.async_recv_next(
            id=f'backward-v{virtual_idx}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            fwd_cost=self._cost(virtual_idx, "output_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def async_wait_recv_prev(self, real_mb, virtual_idx):
        return pipeline_parallel.async_wait_recv_prev(
            id=f'forward-v{virtual_idx}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            fwd_cost=self._cost(virtual_idx, "input_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def async_wait_recv_next(self, real_mb, virtual_idx):
        return pipeline_parallel.async_wait_recv_next(
            id=f'backward-v{virtual_idx}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            fwd_cost=self._cost(virtual_idx, "output_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def async_send_next(self, real_mb, virtual_idx):
        return pipeline_parallel.async_send_next(
            id=f'forward-v{virtual_idx + 1}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            fwd_cost=self._cost(virtual_idx, "output_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def async_send_prev(self, real_mb, virtual_idx):
        return pipeline_parallel.async_send_prev(
            id=f'backward-v{virtual_idx - 1}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            fwd_cost=self._cost(virtual_idx, "input_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def recv_prev(self, real_mb, virtual_idx):
        return pipeline_parallel.recv_prev(
            id=f'forward-v{virtual_idx}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            com_buff=self.com_buff,
            fwd_cost=self._cost(virtual_idx, "input_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def recv_next(self, real_mb, virtual_idx):
        return pipeline_parallel.recv_next(
            id=f'backward-v{virtual_idx}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            com_buff=self.com_buff,
            fwd_cost=self._cost(virtual_idx, "output_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def send_next(self, real_mb, virtual_idx):
        return pipeline_parallel.send_next(
            id=f'forward-v{virtual_idx + 1}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            com_buff=self.com_buff,
            fwd_cost=self._cost(virtual_idx, "output_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def send_prev(self, real_mb, virtual_idx):
        return pipeline_parallel.send_prev(
            id=f'backward-v{virtual_idx - 1}-mb{real_mb}-pp_group:{self.pp_group}-',
            rank=self.plan.pp_rank,
            pp_size=self.plan.pp_size,
            com_buff=self.com_buff,
            fwd_cost=self._cost(virtual_idx, "input_sequence_factor"),
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def _async_recv_prev_once(self, spec):
        if spec is None:
            return None
        real_mb, virtual_idx = spec
        key = ("fwd", real_mb, virtual_idx)
        if key in self.prefetched_fwd_recv_keys:
            return None
        self.prefetched_fwd_recv_keys.add(key)
        return self.async_recv_prev(real_mb, virtual_idx)

    def _async_recv_next_once(self, spec):
        if spec is None:
            return None
        real_mb, virtual_idx = spec
        key = ("bwd", real_mb, virtual_idx)
        if key in self.prefetched_bwd_recv_keys:
            return None
        self.prefetched_bwd_recv_keys.add(key)
        return self.async_recv_next(real_mb, virtual_idx)

    def _async_send_next_from_spec(self, spec):
        if spec is None:
            return None
        real_mb, virtual_idx = spec
        return self.async_send_next(real_mb, virtual_idx)

    def _async_send_prev_from_spec(self, spec):
        if spec is None:
            return None
        real_mb, virtual_idx = spec
        return self.async_send_prev(real_mb, virtual_idx)

    def append_async_bundle(
        self,
        *,
        send_next_spec=None,
        send_prev_spec=None,
        recv_prev_spec=None,
        recv_next_spec=None,
    ):
        recv_prev_op = self._async_recv_prev_once(recv_prev_spec)
        send_next_op = self._async_send_next_from_spec(send_next_spec)
        recv_next_op = self._async_recv_next_once(recv_next_spec)
        send_prev_op = self._async_send_prev_from_spec(send_prev_spec)
        if recv_prev_op is not None:
            self.pending_recvs[True].append(recv_prev_spec)
        if recv_next_op is not None:
            self.pending_recvs[False].append(recv_next_spec)

        if self.plan.pp_rank % 2 == 0:
            ordered = [send_next_op, recv_prev_op, send_prev_op, recv_next_op]
        else:
            ordered = [recv_prev_op, send_next_op, recv_next_op, send_prev_op]
        ops = [op for op in ordered if op is not None]
        if ops:
            self.job.append(FwdQue(que=ops))

    def append_fwd_compute(self, virtual_k, need_recv_prev):
        real_mb, chunk_idx, virtual_idx, mb_virtual = self.plan.fwd_ref(virtual_k)
        if virtual_idx > 0 and need_recv_prev:
            self.job.append(
                FwdQue(que=[self.async_wait_recv_prev(real_mb, virtual_idx)])
            )
        model = self.make_model(chunk_idx, real_mb, mb_virtual)
        self.job.append(model.prefill_fwd())

    def append_bwd_compute(self, virtual_k, need_recv_next):
        real_mb, chunk_idx, virtual_idx, mb_virtual = self.plan.bwd_ref(virtual_k)
        if (
            virtual_idx < self.plan.total_virtual_stages - 1
            and need_recv_next
        ):
            self.job.append(
                FwdQue(que=[self.async_wait_recv_next(real_mb, virtual_idx)])
            )
        model = self.make_model(chunk_idx, real_mb, mb_virtual)
        self.job.append(model.prefill_bwd())

    def append_blocking_comms(
        self,
        *,
        send_prev_op=None,
        recv_prev_op=None,
        send_next_op=None,
        recv_next_op=None,
    ):
        # Mirror Megatron blocking VPP with batch_isend_irecv: only non-None
        # ops are issued, and the local submission order is
        # [send_prev, recv_prev, send_next, recv_next].
        ordered = [
            op
            for op in (send_prev_op, recv_prev_op, send_next_op, recv_next_op)
            if op is not None
        ]
        if ordered:
            self.job.append(
                FwdQue(
                    call_stk=f"{self.rank_call_stk}-batch_pp_comm",
                    que=ordered,
                    batch_blocking_comm=True,
                )
            )


class _BasicPpJobBuilder:
    """Lower the non-interleaved 1F1B PP schedule into simulator jobs."""

    def __init__(
        self,
        schedule,
        args,
        job,
        plan,
        com_buff=None,
    ):
        self.schedule = schedule
        self.args = args
        self.job = job
        self.plan = plan
        self.pp_group = plan.pp_group
        self.pp_rank = plan.pp_rank
        self.pp_size = plan.pp_size
        self.pp_comm_size = plan.pp_comm_size
        self.use_async_pp_comm = plan.use_async_pp_comm
        self.com_buff = com_buff
        self.input_pp_cost = self.pp_cost("input_sequence_factor")
        self.output_pp_cost = self.pp_cost("output_sequence_factor")
        self._replay_template = None

    @property
    def rank_call_stk(self):
        return f"rank{self.args.rank}"

    def pp_cost(self, factor_attr):
        factor = max(1, int(getattr(self.schedule.model, factor_attr, 1)))
        return pipeline_parallel.pp_net_op_time(
            self.schedule.system,
            self.schedule.strategy,
            self.pp_comm_size * factor,
        )

    def make_model(self):
        if self._replay_template is None:
            model = deepcopy(self.schedule.model)
            self._replay_template = _build_replay_model_template(
                model,
                self.args,
                com_buff=self.com_buff,
            )
        _capture_overlap_schedule_records(
            self.args,
            _ReplayModelView(self._replay_template, self.args.microbatch),
        )
        return _ReplayModelView(self._replay_template, self.args.microbatch)

    def _append(self, comm):
        self.job.append(FwdQue(que=[comm]))

    def _forward_id(self, fwd_idx):
        return f'forward-{fwd_idx}-pp_group:{self.pp_group}-'

    def _backward_id(self, bwd_idx):
        return f'backward-{bwd_idx}-pp_group:{self.pp_group}-'

    def recv_prev_forward(self, fwd_idx):
        if self.use_async_pp_comm:
            return pipeline_parallel.async_wait_recv_prev(
                id=self._forward_id(fwd_idx),
                rank=self.pp_rank,
                pp_size=self.pp_size,
                fwd_cost=self.input_pp_cost,
                global_rank=self.args.rank,
                call_stk=self.rank_call_stk,
            )
        return pipeline_parallel.recv_prev(
            id=self._forward_id(fwd_idx),
            rank=self.pp_rank,
            com_buff=self.com_buff,
            fwd_cost=self.input_pp_cost,
            pp_size=self.pp_size,
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def post_recv_prev_forward(self, fwd_idx):
        return pipeline_parallel.async_recv_prev(
            id=self._forward_id(fwd_idx),
            rank=self.pp_rank,
            pp_size=self.pp_size,
            fwd_cost=self.input_pp_cost,
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def send_next_forward(self, fwd_idx):
        if self.use_async_pp_comm:
            return pipeline_parallel.async_send_next(
                id=self._forward_id(fwd_idx),
                rank=self.pp_rank,
                pp_size=self.pp_size,
                fwd_cost=self.output_pp_cost,
                global_rank=self.args.rank,
                call_stk=self.rank_call_stk,
            )
        return pipeline_parallel.send_next(
            id=self._forward_id(fwd_idx),
            rank=self.pp_rank,
            com_buff=self.com_buff,
            fwd_cost=self.output_pp_cost,
            pp_size=self.pp_size,
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def recv_next_backward(self, bwd_idx):
        if self.use_async_pp_comm:
            return pipeline_parallel.async_wait_recv_next(
                id=self._backward_id(bwd_idx),
                rank=self.pp_rank,
                pp_size=self.pp_size,
                fwd_cost=self.output_pp_cost,
                global_rank=self.args.rank,
                call_stk=self.rank_call_stk,
            )
        return pipeline_parallel.recv_next(
            id=self._backward_id(bwd_idx),
            rank=self.pp_rank,
            com_buff=self.com_buff,
            fwd_cost=self.output_pp_cost,
            pp_size=self.pp_size,
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def post_recv_next_backward(self, bwd_idx):
        return pipeline_parallel.async_recv_next(
            id=self._backward_id(bwd_idx),
            rank=self.pp_rank,
            pp_size=self.pp_size,
            fwd_cost=self.output_pp_cost,
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def send_prev_backward(self, bwd_idx):
        if self.use_async_pp_comm:
            return pipeline_parallel.async_send_prev(
                id=self._backward_id(bwd_idx),
                rank=self.pp_rank,
                pp_size=self.pp_size,
                fwd_cost=self.input_pp_cost,
                global_rank=self.args.rank,
                call_stk=self.rank_call_stk,
            )
        return pipeline_parallel.send_prev(
            id=self._backward_id(bwd_idx),
            rank=self.pp_rank,
            com_buff=self.com_buff,
            fwd_cost=self.input_pp_cost,
            pp_size=self.pp_size,
            global_rank=self.args.rank,
            call_stk=self.rank_call_stk,
        )

    def append_wait_recv_prev_forward(self, fwd_idx):
        if self.pp_rank == 0:
            return
        self._append(self.recv_prev_forward(fwd_idx))

    def append_post_recv_prev_forward(self, fwd_idx):
        if self.pp_rank == 0 or not self.use_async_pp_comm:
            return
        self._append(self.post_recv_prev_forward(fwd_idx))

    def append_send_next_forward(self, fwd_idx):
        if self.pp_rank == self.pp_size - 1:
            return
        self._append(self.send_next_forward(fwd_idx))

    def append_wait_recv_next_backward(self, bwd_idx):
        if self.pp_rank == self.pp_size - 1:
            return
        self._append(self.recv_next_backward(bwd_idx))

    def append_post_recv_next_backward(self, bwd_idx):
        if self.pp_rank == self.pp_size - 1 or not self.use_async_pp_comm:
            return
        self._append(self.post_recv_next_backward(bwd_idx))

    def append_send_prev_backward(self, bwd_idx):
        if self.pp_rank == 0:
            return
        self._append(self.send_prev_backward(bwd_idx))

    def append_forward_backward_blocking_pair(self, fwd_idx, bwd_idx):
        if self.pp_rank == self.pp_size - 1 or self.use_async_pp_comm:
            return
        que = [
            self.send_next_forward(fwd_idx),
            self.recv_next_backward(bwd_idx),
        ]
        self.job.append(FwdQue(que=que if self.pp_rank % 2 else que[::-1]))

    def append_backward_forward_blocking_pair(self, bwd_idx, fwd_idx):
        if self.pp_rank == 0 or self.use_async_pp_comm:
            return
        que = [
            self.send_prev_backward(bwd_idx),
            self.recv_prev_forward(fwd_idx),
        ]
        self.job.append(FwdQue(que=que if self.pp_rank % 2 else que[::-1]))


class OptimizerSimulator(MetaModule):

    def __init__(self, perf_model=None, model_name=None, global_rank=0) -> None:
        model_base = perf_model.model_chunk_dict[model_name]
        strategy = model_base.strategy
        system = model_base.system
        model_info = model_base.get_model_info()
        super().__init__(strategy, system)
        self.model_info = model_info
        self.perf_model = perf_model
        self.model_name = model_name
        self.global_rank = global_rank
        self.enable_forward_runtime(
            rank_scope=True,
            input_info=module_forward_call.empty_input_output_info(),
        )
        self.configure_runtime_leaf_atom(
            name="optimizer_step",
            fwd_cost_attr=None,
            bwd_cost_attr=None,
        )

    def forward(self):
        pp_rank = self.global_rank // (self.strategy.world_size // self.strategy.pp_size)
        comm_info = self.perf_model._compute_dp_time(self.model_name, pp_rank=pp_rank)
        opt_info = self.perf_model._compute_optim_time(self.model_name, pp_rank=pp_rank)
        if self.strategy.zero_state < 1:
            raise NotImplementedError(
                "zero_state < 1 optimizer simulation is not supported"
            )

        # optimizer_group_size = self.strategy.dp_size * self.strategy.cp_size,
        # set comm_num accordingly.
        cost_dense, cost_moe = comm_info['dense'], comm_info['moe']

        for group, cost in (("dp_cp", cost_dense), ("edp", cost_moe)):
            if norm_time := cost.get("local_op_grad_drop_norm_time", 0.0):
                self.configure_runtime_leaf_atom(name=f"local_op_grad_drop_norm_{group}", fwd_cost=norm_time)
                self._record_default_runtime_leaf_atom()
            reduce = (
                distributed.all_reduce
                if cost["grad_reduce_op"] == "all_reduce"
                else distributed.reduce_scatter_tensor
            )
            reduce(
                None,
                None,
                group=group,
                fwd_cost=cost["grad_sync_time"],
                comm_id_template="{comm_order}-" + group + "_group:{group_id}",
                name="",
            )
        for cost in comm_info.get('adam', []):
            if norm_time := cost.get("local_op_grad_drop_norm_time", 0.0):
                self.configure_runtime_leaf_atom(
                    name=f'local_op_grad_drop_norm_adam_chunk{cost["chunk_index"]}', fwd_cost=norm_time
                )
                self._record_default_runtime_leaf_atom()
            distributed.reduce_scatter_tensor(
                None, None, group='dp_cp', fwd_cost=cost['grad_sync_time'],
                comm_id_template='{comm_order}-dp_cp_group:{group_id}',
                name=f'adam_distopt_grad_chunk{cost["chunk_index"]}',
            )
        if comm_info["embedding_grad_all_reduce_time"]:
            # Embedding group: the same position on the first stage and on
            # every stage holding a copy of its embedding.
            stage_size = self.strategy.world_size // self.strategy.pp_size
            local = self.global_rank % stage_size
            distributed.all_reduce(
                None,
                group=distributed.ProcessGroup(
                    group="embedding",
                    id=f"embedding-{local}",
                    label="embedding_group",
                    ranks=tuple(
                        stage * stage_size + local
                        for stage in self.perf_model.embedding_group_stages()
                    ),
                ),
                fwd_cost=comm_info["embedding_grad_all_reduce_time"],
                comm_id_template="{group_label}:{group_id}",
                increment_comm_order=False,
                name="",
            )
        # sync whole world in rerun_state_machine
        distributed.all_reduce(
            None,
            group="world",
            fwd_cost=1e-3,
            comm_id_template="default_group-pp_size:{pp_size}",
            increment_comm_order=False,
            name="",
        )
        self.configure_runtime_leaf_atom(fwd_cost=opt_info['optim_time'])
        self._record_default_runtime_leaf_atom()
        for cost in comm_info.get('adam', []):
            distributed.all_gather_into_tensor(
                None, None, group='dp_cp', fwd_cost=cost['param_sync_time'],
                comm_id_template='{comm_order}-dp_cp_group:{group_id}',
                name=f'adam_distopt_param_chunk{cost["chunk_index"]}',
            )
        for group, cost, name in (
            ("dp_cp", cost_dense, "optimizer_param_sync_dense"),
            ("edp", cost_moe, "optimizer_param_sync_expert"),
        ):
            distributed.all_gather_into_tensor(
                None,
                None,
                group=group,
                fwd_cost=cost["param_sync_time"],
                comm_id_template="{comm_order}-" + group + "_group:{group_id}",
                name=name,
            )
        return module_forward_call.empty_input_output_info()

class PpSchedule:
    """Pipeline job scheduler, not a data-flow module."""

    dtype_to_element_size = MetaModule.dtype_to_element_size

    def __init__(self, strategy:StrategyConfig, system, model) -> None:
        if strategy.pp_overlap_wgrad:
            from copy import copy
            strategy = copy(strategy)
            # W overlap requires asynchronous Work even for a blocking 1F1B
            # control. Do not mutate the user's config/offload cost defaults.
            strategy.pp_comm_async = True
        self.strategy = strategy
        self.system = system
        self.models = model if isinstance(model, list) else [model]
        self.model = self.models[0]
        self.vp_size = max(1, len(self.models))

    def _prefill_batch_zbh1(self, args, com_buff=None):
        from simumax.core.gemm_backward import ScheduledWgradGroup, deferred_wgrad_specs
        from simumax.core.zbh1_schedule import zbh1_order, zbh1_recv_posts

        validate_pp_schedule_support(self.strategy, self.vp_size)
        rank_info = get_rank_group(args.rank, self.strategy)
        pp_rank, pp_size = rank_info['pp_rank'], self.strategy.pp_size
        group_size = self.strategy.microbatch_group_size_per_vp_stage or pp_size
        actions = zbh1_order(pp_size, pp_rank, self.strategy.micro_batch_num,
                              self.vp_size, group_size,
                              self.strategy.zbh1_warmup_rank_multiplier)
        self.zbh1_actions = actions
        plan = _InterleavedPpPlan(
            strategy=self.strategy, system=self.system, models=self.models,
            pp_comm_size=get_pp_p2p_comm_size(
                self.strategy, self.model.model_config.hidden_size,
                self.dtype_to_element_size[self.strategy.dtype]),
            pp_rank=pp_rank, pp_size=pp_size, vp_size=self.vp_size,
            group_size_per_vp_stage=group_size,
        )
        jobs = []
        builder = _InterleavedPpJobBuilder(self, plan, args, jobs,
                                           rank_info['pp_group_id'], com_buff)
        models = {}
        recv_posts = zbh1_recv_posts(pp_size, self.strategy.micro_batch_num,
                                     self.vp_size, group_size,
                                     self.strategy.zbh1_warmup_rank_multiplier)[pp_rank]
        expected = [len(getattr(model, 'phase', {}).get('deferred_fc1_wgrad_times', ()))
                    if hasattr(model, 'phase') else len(deferred_wgrad_specs(model))
                    for model in self.models]

        def virtual_stage(action):
            return action.chunk * pp_size + pp_rank

        def receive_spec(action):
            if action is None:
                return None
            stage = virtual_stage(action)
            boundary = 0 if action.kind == 'F' else pp_size * self.vp_size - 1
            return None if stage == boundary else (action.microbatch, stage)

        refs = _PipelineInputRefs(plan.pp_comm_size)
        pending_inputs = {}

        def post_receives(boundary):
            for consumer in recv_posts[boundary]:
                spec = receive_spec(consumer)
                if spec is not None:
                    target = self.models[consumer.chunk]
                    pending_inputs[consumer.kind, spec] = (
                        target.input_sequence_factor if consumer.kind == 'F'
                        else target.output_sequence_factor
                    )
                if consumer.kind == 'F':
                    builder.append_async_bundle(recv_prev_spec=spec)
                else:
                    builder.append_async_bundle(recv_next_spec=spec)

        post_receives(0)
        for index, action in enumerate(actions):
            identity = action.microbatch, action.chunk
            if action.kind == 'W':
                jobs.append(ScheduledWgradGroup(action, expected[action.chunk]))
                post_receives(index + 1)
                continue
            forward = action.kind == 'F'
            if not forward:
                builder.retire_forward((action.microbatch, virtual_stage(action)))
            spec = receive_spec(action)
            if spec:
                wait = builder.async_wait_recv_prev if forward else builder.async_wait_recv_next
                jobs.append(FwdQue(que=[wait(*spec)]))
            if self.vp_size == 1:
                if forward:
                    model = deepcopy(self.model)
                    args.microbatch = action.microbatch
                    model.prefill(args, com_buff=com_buff)
                    _capture_overlap_schedule_records(args, model)
                    models[identity] = model
                else:
                    model = models.pop(identity)
            else:
                model = builder.make_model(action.chunk, action.microbatch,
                                             action.microbatch * self.vp_size + action.chunk)
            compute_job = model.prefill_fwd() if forward else model.prefill_bwd()
            if forward:
                pending_grads = sum(width for (kind, _), width in pending_inputs.items() if kind == 'B')
                refs.forward(compute_job, action.chunk, action.microbatch, pending_grads)
            else:
                compute_job.pipeline_refs = _backward_refs(
                    index, plan.pp_comm_size, sum(pending_inputs.values()), refs.live_width,
                )
                width = self.models[action.chunk].input_sequence_factor if virtual_stage(action) else 0
                refs.backward(action.chunk, action.microbatch, width, retain_local=False)
            if spec is not None:
                pending_inputs.pop((action.kind, spec))
            compute_job._zbh1_action = action
            jobs.append(compute_job)
            # Includes the peer receives needed to make send joins safe even
            # across cyclic chunks and H1's shorter warmup.
            post_receives(index + 1)
            stage = virtual_stage(action)
            boundary = pp_size * self.vp_size - 1 if forward else 0
            if stage != boundary:
                send_spec = (action.microbatch, stage)
                if forward:
                    builder.append_async_bundle(send_next_spec=send_spec)
                else:
                    builder.append_async_bundle(send_prev_spec=send_spec)
                # Match Megatron's previous-Work join, plus the current F
                # send join before pseudo-deallocation when enabled. B's
                # current send can overlap W; W never owns its source buffer.
                builder.finish_send(forward, send_spec)
            elif forward and self.strategy.pp_defer_output_deallocation:
                # A loss-only forward still ends the one-forward retention
                # window even though it has no downstream send of its own.
                builder.finish_send(True, None)
        for forward in (True, False):
            builder.append_send_wait(forward, builder.pending_sends[forward])
        self.optimizer_refs = refs.optimizer_profile()
        return jobs

    def _prefill_batch_interleaved(self, args, com_buff=None):
        validate_pp_schedule_support(self.strategy, self.vp_size)
        job = []
        rank_info = get_rank_group(args.rank, self.strategy)
        pp_size = self.strategy.pp_size
        pp_rank = rank_info['pp_rank']
        pp_group = rank_info['pp_group_id']
        if pp_size <= 1:
            raise NotImplementedError(
                "Strict interleaved simu schedule requires pp_size > 1."
            )
        pp_comm_size = get_pp_p2p_comm_size(
            self.strategy,
            self.model.model_config.hidden_size,
            self.dtype_to_element_size[self.strategy.dtype],
        )
        group_size_per_vp_stage = getattr(
            self.strategy, "microbatch_group_size_per_vp_stage", None
        )
        if group_size_per_vp_stage is None:
            group_size_per_vp_stage = pp_size
        # Match Megatron's interleaved schedule contract. Without this check
        # simulator-only runs could construct a partial final group that the
        # real non-async VPP schedule rejects (or async VPP cannot rendezvous).
        if group_size_per_vp_stage > self.strategy.micro_batch_num or group_size_per_vp_stage < pp_size:
            raise RuntimeError(
                "interleaved VPP requires microbatch_group_size_per_vp_stage "
                f"in [pp_size={pp_size}, micro_batch_num={self.strategy.micro_batch_num}], "
                f"got {group_size_per_vp_stage}."
            )
        final_microbatch_group_size = self.strategy.micro_batch_num % group_size_per_vp_stage
        if 0 < final_microbatch_group_size < pp_size:
            raise RuntimeError(
                "interleaved VPP final microbatch group must be empty or have "
                f"at least pp_size={pp_size} microbatches; got "
                f"{final_microbatch_group_size} from micro_batch_num="
                f"{self.strategy.micro_batch_num}, group_size_per_vp_stage="
                f"{group_size_per_vp_stage}."
            )
        plan = _InterleavedPpPlan(
            strategy=self.strategy,
            system=self.system,
            models=self.models,
            pp_comm_size=pp_comm_size,
            pp_rank=pp_rank,
            pp_size=pp_size,
            vp_size=self.vp_size,
            group_size_per_vp_stage=group_size_per_vp_stage,
        )
        total_virtual_stages = plan.total_virtual_stages
        total_virtual_microbatches = plan.total_virtual_microbatches
        builder = _InterleavedPpJobBuilder(
            self,
            plan,
            args,
            job,
            pp_group,
            com_buff=com_buff,
        )

        ep_overlap = self.strategy.overlap_moe_expert_parallel_comm
        num_warmup_microbatches = min(
            (pp_size - pp_rank - 1) * 2
            + (self.vp_size - 1) * group_size_per_vp_stage + int(ep_overlap),
            total_virtual_microbatches,
        )
        remaining = total_virtual_microbatches - num_warmup_microbatches
        use_async_pp_comm = self.strategy.pp_comm_async
        overlap_flush = use_async_pp_comm and self.strategy.pp_overlap_p2p_comm_warmup_flush

        refs = _PipelineInputRefs(pp_comm_size)

        def compute(k, forward, prefetched=None, sent=None):
            ref = plan.fwd_ref(k) if forward else plan.bwd_ref(k)
            mb, chunk, _, mb_virtual = ref
            if not forward:
                builder.retire_forward((mb, ref[2]))
            model = builder.make_model(chunk, mb, mb_virtual)
            compute_job = model.prefill_fwd() if forward else model.prefill_bwd()
            if forward:
                refs.forward(compute_job, chunk, mb, builder.pending_gradient_width())
            else:
                current = self.models[chunk]
                incoming = int(ref[2] != total_virtual_stages - 1) * current.output_sequence_factor
                pending = 0
                if sent and not self.strategy.pp_defer_output_deallocation:
                    pending = self.models[plan.chunk_idx_from_virtual_idx(sent[1])].output_sequence_factor
                extra = 0
                if prefetched:
                    target = self.models[plan.chunk_idx_from_virtual_idx(prefetched[1])]
                    extra = target.input_sequence_factor if k < remaining else target.output_sequence_factor
                compute_job.pipeline_refs = _backward_refs(
                    k, pp_comm_size, incoming, refs.live_width, extra, pending,
                )
                refs.backward(chunk, mb, current.input_sequence_factor if ref[2] else 0)
            job.append(compute_job)

        def wait(k, forward):
            ref = plan.fwd_ref(k) if forward else plan.bwd_ref(k)
            boundary = 0 if forward else total_virtual_stages - 1
            if ref[2] != boundary:
                handles = builder.pending_recvs[forward]
                if overlap_flush:
                    assert handles, (pp_rank, k, forward, "missing receive Work")
                if handles:
                    op = builder.async_wait_recv_prev if forward else builder.async_wait_recv_next
                    job.append(FwdQue(que=[op(*handles.pop(0))]))

        def send_spec(k, forward):
            ref = plan.fwd_ref(k) if forward else plan.bwd_ref(k)
            boundary = total_virtual_stages - 1 if forward else 0
            return (ref[0], ref[2]) if ref[2] != boundary else None

        def blocking(*, sf=None, sb=None, rf=None, rb=None):
            if use_async_pp_comm:
                builder.append_async_blocking_comms(sf=sf, sb=sb, rf=rf, rb=rb)
                return
            builder.append_blocking_comms(
                send_next_op=builder.send_next(*sf) if sf else None,
                send_prev_op=builder.send_prev(*sb) if sb else None,
                recv_prev_op=builder.recv_prev(*rf) if rf else None,
                recv_next_op=builder.recv_next(*rb) if rb else None,
            )

        initial = builder.initial_recv_spec(True)
        if initial:
            # recv_forward is blocking even when overlap is enabled.
            if use_async_pp_comm:
                job.append(FwdQue(que=[builder.async_wait_recv_prev(*initial)]))
            else:
                blocking(rf=initial)

        for k in range(num_warmup_microbatches):
            rf = builder.next_recv_spec(k, True)
            if overlap_flush:
                if k != 0:
                    wait(k, True)
                # Only non-first physical ranks prefetch before FWD.
                if pp_rank != 0:
                    builder.append_async_bundle(recv_prev_spec=rf)
            compute(k, True)
            sf = send_spec(k, True)
            last_warmup = k == num_warmup_microbatches - 1 and remaining > 0
            rb = builder.initial_recv_spec(False) if last_warmup else None
            if overlap_flush:
                builder.append_async_bundle(
                    send_next_spec=sf, recv_prev_spec=rf if pp_rank == 0 else None,
                )
                builder.finish_send(True, sf)
            else:
                blocking(sf=sf, rf=rf, rb=rb if not use_async_pp_comm else None)
            if last_warmup and use_async_pp_comm:
                builder.append_async_bundle(recv_next_spec=rb)

        if remaining == 0:
            initial_bwd = builder.initial_recv_spec(False)
            blocking(rb=initial_bwd)

        for k in range(remaining):
            f = k + num_warmup_microbatches
            rf = builder.next_recv_spec(f, True, enabled=k != remaining - 1)
            rb = builder.next_recv_spec(k, False)
            sf, sb = send_spec(f, True), send_spec(k, False)
            if ep_overlap:
                from simumax.core.ep_overlap import combined_1f1b
                wait(f, True)
                pending_grads = builder.pending_gradient_width()
                wait(k, False)
                fmb, fc, _, fv = plan.fwd_ref(f)
                bmb, bc, _, bv = plan.bwd_ref(k)
                fmodel = builder.make_model(fc, fmb, fv)
                bmodel = builder.make_model(bc, bmb, bv)
                combined = combined_1f1b(fmodel.prefill_fwd(), bmodel.prefill_bwd())
                refs.forward(combined, fc, fmb, pending_grads)
                refs.backward(bc, bmb, self.models[bc].input_sequence_factor if plan.bwd_ref(k)[2] else 0)
                job.append(combined)
                builder.append_async_bundle(send_next_spec=sf, recv_prev_spec=rf,
                                            send_prev_spec=sb, recv_next_spec=rb)
                builder.finish_send(True, sf)
                builder.finish_send(False, sb)
                continue
            if use_async_pp_comm:
                wait(f, True)
            compute(f, True)
            if use_async_pp_comm:
                builder.append_async_bundle(send_next_spec=sf, recv_prev_spec=rf)
                builder.finish_send(True, sf)
                wait(k, False)
            compute(k, False, rf, builder.pending_sends[True] if use_async_pp_comm else sf)
            if use_async_pp_comm:
                builder.append_async_bundle(send_prev_spec=sb, recv_next_spec=rb)
                builder.finish_send(False, sb)
            else:
                blocking(sf=sf, sb=sb, rf=rf, rb=rb)

        builder.retire_forward()
        for k in range(remaining, total_virtual_microbatches):
            if use_async_pp_comm and k != 0:
                wait(k, False)
            rb = builder.next_recv_spec(k, False)
            if overlap_flush and pp_rank != pp_size - 1:
                builder.append_async_bundle(recv_next_spec=rb)
            compute(k, False, rb if overlap_flush and pp_rank != pp_size - 1 else None)
            sb = send_spec(k, False)
            if overlap_flush:
                builder.append_async_bundle(
                    send_prev_spec=sb, recv_next_spec=rb if pp_rank == pp_size - 1 else None,
                )
                builder.finish_send(False, sb)
            else:
                blocking(sb=sb, rb=rb)
        if use_async_pp_comm:
            builder.append_send_wait(False, builder.pending_sends[False])
        self.optimizer_refs = refs.optimizer_profile()
        return job

    def prefill_batch(self, args, com_buff=None):
        self.optimizer_refs = None
        jobs = self._prefill_batch(args, com_buff)
        if self.strategy.pp_overlap_wgrad:
            from simumax.core.pp_wgrad import insert_pp_wgrad_tails
            jobs = insert_pp_wgrad_tails(jobs)
        return jobs

    def _prefill_batch(self, args, com_buff=None):
        if self.strategy.wgrad_delay_enabled():
            return self._prefill_batch_zbh1(args, com_buff=com_buff)
        if self.vp_size > 1:
            return self._prefill_batch_interleaved(args, com_buff=com_buff)

        job = []
        rank_info = get_rank_group(args.rank, self.strategy)
        pp_comm_size = get_pp_p2p_comm_size(
            self.strategy,
            self.model.model_config.hidden_size,
            self.dtype_to_element_size[self.strategy.dtype],
        )
        plan = _BasicPpPlan(
            strategy=self.strategy,
            rank_info=rank_info,
            pp_comm_size=pp_comm_size,
        )
        builder = _BasicPpJobBuilder(
            self,
            args,
            job,
            plan,
            com_buff=com_buff,
        )

        if self.strategy.overlap_moe_expert_parallel_comm:
            from simumax.core.ep_overlap import combined_1f1b
            # Megatron's no-pipeline path: F0, (F1,B0), ..., B_last.
            args.microbatch = 0
            previous = builder.make_model()
            job.append(previous.prefill_fwd())
            for microbatch in range(1, self.strategy.micro_batch_num):
                args.microbatch = microbatch
                current = builder.make_model()
                job.append(combined_1f1b(current.prefill_fwd(), previous.prefill_bwd()))
                previous = current
            job.append(previous.prefill_bwd())
            return job

        fwd_queue = []
        refs = _PipelineInputRefs(pp_comm_size)
        input_width = 0 if plan.is_first_pipeline_rank else self.model.input_sequence_factor
        output_width = 0 if plan.is_last_pipeline_rank else self.model.output_sequence_factor

        def append_backward(model, index):
            backward = model.prefill_bwd()
            backward.pipeline_refs = _backward_refs(index, pp_comm_size, output_width, refs.live_width)
            refs.backward(0, index, input_width)
            job.append(backward)

        fwd_idx = 0  #increase happened immediately after send forward, even no need to send in rank pp-1
        bwd_idx = 0  #increase happened immediately after send bwd, even no need to send in rank 0
        args.microbatch = 0
        for i in range(plan.num_warmup_microbatches):
            if not plan.is_first_pipeline_rank:
                builder.append_wait_recv_prev_forward(fwd_idx)
            model = builder.make_model()
            args.microbatch += 1
            forward = model.prefill_fwd()
            refs.forward(forward, 0, fwd_idx)
            job.append(forward)
            fwd_queue.append(model)

            if not plan.is_last_pipeline_rank:
                builder.append_send_next_forward(fwd_idx)
            if (
                plan.use_async_pp_comm
                and i == (plan.num_warmup_microbatches - 1)
                and plan.num_microbatches_remaining > 0
                and not plan.is_last_pipeline_rank
            ):
                builder.append_post_recv_next_backward(bwd_idx)
            fwd_idx += 1
        for i in range(plan.num_microbatches_remaining):
            last_iteration = plan.is_last_steady_iteration(i)
            # In sync 1F1B, steady-state recv_prev for fwd_idx>0 is already bundled
            # with the previous iteration's send_prev/recv_prev pair.
            if not plan.is_first_pipeline_rank and (plan.use_async_pp_comm or i == 0):
                builder.append_wait_recv_prev_forward(fwd_idx)
            model = builder.make_model()
            args.microbatch += 1
            forward = model.prefill_fwd()
            refs.forward(forward, 0, fwd_idx, output_width if i > 0 else 0)
            job.append(forward)
            fwd_queue.append(model)

            if not plan.is_last_pipeline_rank:
                if plan.use_async_pp_comm:
                    builder.append_send_next_forward(fwd_idx)
                    if not last_iteration:
                        builder.append_post_recv_next_backward(bwd_idx + 1)
                else:
                    builder.append_forward_backward_blocking_pair(fwd_idx, bwd_idx)
            fwd_idx += 1

            # In sync 1F1B, recv_next for the current backward step is already bundled
            # together with send_next in the steady-state communication pair above.
            if not plan.is_last_pipeline_rank and plan.use_async_pp_comm:
                builder.append_wait_recv_next_backward(bwd_idx)
            model = fwd_queue.pop(0)
            append_backward(model, bwd_idx)


            if last_iteration:
                if not plan.is_first_pipeline_rank:
                    builder.append_send_prev_backward(bwd_idx)
                bwd_idx += 1
            else:
                if not plan.is_first_pipeline_rank:
                    if plan.use_async_pp_comm:
                        builder.append_send_prev_backward(bwd_idx)
                        builder.append_post_recv_prev_forward(fwd_idx)
                    else:
                        builder.append_backward_forward_blocking_pair(bwd_idx, fwd_idx)
                bwd_idx += 1

        for i in range(plan.num_warmup_microbatches):
            if not plan.is_last_pipeline_rank:
                builder.append_wait_recv_next_backward(bwd_idx)

            model = fwd_queue.pop(0)
            append_backward(model, bwd_idx)

            if not plan.is_first_pipeline_rank:
                builder.append_send_prev_backward(bwd_idx)

            bwd_idx += 1
        self.optimizer_refs = refs.optimizer_profile()
        return job
