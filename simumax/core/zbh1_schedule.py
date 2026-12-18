"""ZB-H1 order, with cyclic interleaving as in PyTorch's ZB1P schedule.

The ordinal offsets are scheduling rules, not pending-GEMM memory limits.
One W action owns all selected FC1 GEMMs of one (microbatch, chunk) backward.
Reference: torch/distributed/pipelining/schedules.py, PyTorch e2c2673d,
ScheduleInterleavedZeroBubble and _get_1f1b_rank_ops.
"""

from collections import deque
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class H1Action:
    kind: str
    microbatch: int
    chunk: int = 0
    drain: bool = False


def zbh1_order(pp_size, pp_rank, microbatches, vp_size=1, group_size=None, warmup_rank_multiplier=1):
    if not 0 <= pp_rank < pp_size or min(microbatches, vp_size) < 1:
        raise ValueError('invalid ZB-H1 pipeline dimensions')
    if warmup_rank_multiplier not in (1, 2) or type(warmup_rank_multiplier) is not int:
        raise ValueError('warmup_rank_multiplier must be 1 or 2')
    group_size = group_size or pp_size
    if vp_size > 1 and (group_size < pp_size or group_size > microbatches
                       or 0 < microbatches % group_size < pp_size):
        raise ValueError('ZB-H1 VPP requires complete groups or a final group >= pp_size')
    table = [(mb, chunk) for first in range(0, microbatches, group_size)
             for chunk in range(vp_size)
             for mb in range(first, min(first + group_size, microbatches))]
    total = len(table)
    # Match Megatron: the configurable rank factor applies only to VPP.
    rank_factor = warmup_rank_multiplier if vp_size > 1 else 1
    warmup = min((vp_size - 1) * group_size
                 + rank_factor * (pp_size - pp_rank - 1), total)
    actions, pending = [], deque()

    def forward(index):
        mb, chunk = table[index]
        actions.append(H1Action('F', mb, chunk))

    def backward(index):
        mb, forward_chunk = table[index]
        chunk = vp_size - forward_chunk - 1
        actions.append(H1Action('B', mb, chunk))
        pending.append((mb, chunk))
        if index >= pp_rank:
            mb, chunk = pending.popleft()
            actions.append(H1Action('W', mb, chunk))

    for index in range(warmup):
        forward(index)
    for index in range(total - warmup):
        forward(index + warmup)
        backward(index)
    for index in range(total - warmup, total):
        backward(index)
    for mb, chunk in pending:
        actions.append(H1Action('W', mb, chunk, drain=True))
    return actions


def pending_operand_peak(order, chunk_specs):
    """Byte bound at B/W boundaries; descriptor-only, with no runtime replay."""
    sizes = [sum(spec['input_bytes'] + spec['dy_bytes'] for spec in specs)
             for specs in chunk_specs]
    live = peak = 0
    for action in order:
        if action.kind == 'B':
            live += sizes[action.chunk]
        elif action.kind == 'W':
            live -= sizes[action.chunk]
        peak = max(peak, live)
    if live:
        raise RuntimeError('ZB-H1 plan has unfinished W operands')
    return peak


@lru_cache(maxsize=32)
def zbh1_recv_posts(pp_size, microbatches, vp_size=1, group_size=None, warmup_rank_multiplier=1):
    """Receive-post boundaries for the H1 compute DAG, including cyclic wraps.

    Like PyTorch's _add_send_recv, the producer determines the peer receive
    placement; it is not tied to the next local F/B consumer. Use unit-cost
    DAG completion levels to place each receive before the producer's send
    join can block progress. A boundary is AFTER a local compute action and
    BEFORE its send joins (zero means before the first compute).

    These levels only determine communication order, never execution times.
    Hoist receive posts across preceding W actions: W neither produces nor
    consumes PP data, and must not prevent the peer from completing a send.
    Runtime producer/consumer Work still determines readiness and waits.
    """
    orders = [zbh1_order(pp_size, rank, microbatches, vp_size, group_size,
                         warmup_rank_multiplier)
              for rank in range(pp_size)]
    positions, clocks = [0] * pp_size, [0] * pp_size
    completed, ends = {}, [[] for _ in orders]
    total_stages = pp_size * vp_size
    remaining = sum(map(len, orders))
    while remaining:
        progressed = False
        for rank, order in enumerate(orders):
            index = positions[rank]
            if index == len(order):
                continue
            action = order[index]
            stage = action.chunk * pp_size + rank
            key = action.kind, action.microbatch, stage
            deps = []
            if action.kind == 'F' and stage:
                deps.append(('F', action.microbatch, stage - 1))
            elif action.kind == 'B':
                deps.append(('F', action.microbatch, stage))
                if stage < total_stages - 1:
                    deps.append(('B', action.microbatch, stage + 1))
            elif action.kind == 'W':
                deps.append(('B', action.microbatch, stage))
            if any(dep not in completed for dep in deps):
                continue
            end = max([clocks[rank]] + [completed[dep] for dep in deps]) + 1
            completed[key] = clocks[rank] = end
            ends[rank].append(end)
            positions[rank] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            raise RuntimeError('ZB-H1 compute dependency cycle')

    posts = []
    for rank, order in enumerate(orders):
        boundaries = [[] for _ in range(len(order) + 1)]
        for index, action in enumerate(order):
            stage = action.chunk * pp_size + rank
            if action.kind == 'F' and stage:
                producer = ('F', action.microbatch, stage - 1)
            elif action.kind == 'B' and stage < total_stages - 1:
                producer = ('B', action.microbatch, stage + 1)
            else:
                continue
            boundary = bisect_right(ends[rank], completed[producer])
            if boundary > index:
                raise RuntimeError('ZB-H1 receive would follow its consumer')
            while boundary and order[boundary - 1].kind == 'W':
                boundary -= 1
            boundaries[boundary].append(action)
        posts.append(tuple(tuple(items) for items in boundaries))
    return tuple(posts)
