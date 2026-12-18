"""Lightweight EP overlap approximation; not a layer replay or memory model."""
from simumax.core.runtime_jobs import FwdQue
from simumax.core.runtime import iter_prefill_records


def ep_transfer_times(model):
    """Sum only original EP communication (exclude TP/CP and recompute)."""
    cached = getattr(model, 'ep_transfer_ms', None)
    if cached is not None:
        return cached
    forward = backward = 0.0
    for record in iter_prefill_records(model):
        if record.kind == 'module':
            f, b = ep_transfer_times(record.module)
            forward += f
            backward += b
        elif record.kind == 'comm' and record.metadata.get('group') in {'ep', 'deepep'}:
            for phase in ('fwd', 'bwd'):
                attr = record.metadata.get(phase + '_cost_attr')
                value = (getattr(model, attr) if attr else record.metadata.get(phase + '_cost', 0))
                if phase == 'fwd':
                    forward += value
                else:
                    backward += value
    return forward, backward


class CoarseCombined1F1B(FwdQue):
    _perf_kind = 'FB'

    def __init__(self, forward, backward):
        super().__init__()
        f = sum(getattr(leaf, 'fwd_cost', 0.0) for leaf in forward.que)
        b = sum(getattr(leaf, 'bwd_cost', 0.0) for leaf in backward.stk)
        fe = min(f, getattr(forward, '_perf_ep_ms', 0.0))
        be = min(b, getattr(backward, '_perf_ep_ms', 0.0))
        # Budget each communication against independent opposite-direction
        # compute. Keep the shared compute and EP service floors. P2P and
        # warmup/cooldown are still replayed by the common PP schedule.
        self.duration = f + b - min(fe, b-be) - min(be, f-fe)
        self._perf_mb = forward._perf_mb
        self._perf_chunk_idx = forward._perf_chunk_idx
        self._perf_label = forward._perf_label + '_combined_1f1b'
        self.backward_identity = backward._perf_mb, backward._perf_chunk_idx
