"""Simulator rendezvous backends and communication entry records."""

from dataclasses import dataclass, field

from simumax.core.overlap_engine import Arrival, complete_p2p, complete_simple_collective

class BarrierBackend:
    """Rendezvous backend for symmetric blocking collectives.

    The backend keeps participant arrivals and delegates completion-time
    semantics to the shared overlap scheduler policy helpers. This keeps the
    simulator's legacy barrier path aligned with the event-scheduler
    abstraction without changing PP/VPP scheduling behavior.
    """

    def __init__(self):
        # gid -> state
        self.st = {}
        self.done = {}  # gid -> (end_t, set(waiters))

    def arrive(self, gid, rank, ready_t, expected, cost):
        # If this gid already completed and the same rank participated in that
        # completion, return the cached done state directly.
        d = self.done.get(gid)
        if d is not None:
            end_t, waiters = d
            if rank in waiters:
                return True, list(waiters), end_t

        s = self.st.get(gid)
        if s is None:
            s = {
                "expected": expected,
                "arrived": 0,
                "waiters": [],
                "cost": cost,
                "arrivals": [],
            }
            self.st[gid] = s
        elif rank in s["waiters"]:
            # Blocking comm jobs may be retried locally while still waiting for
            # their peer. Keep the original arrival instead of double-counting
            # the same rank and spuriously completing the barrier.
            return False, None, None

        s["arrived"] += 1
        s["waiters"].append(rank)
        s["arrivals"].append(
            Arrival(
                rank=rank,
                stream="comm",
                issue_t=ready_t,
                ready_t=ready_t,
                duration_ms=cost,
                op_id=str(gid),
            )
        )

        if s["arrived"] == s["expected"]:
            end_t = complete_simple_collective(s["arrivals"], duration_ms=s["cost"])
            waiters = set(s["waiters"])
            del self.st[gid]
            self.done[gid] = (end_t, waiters)  # Cache completion for local retries.
            return True, list(waiters), end_t

        return False, None, None


class P2PBackend:
    """Dedicated backend for point-to-point send_recv-* rendezvous."""

    def __init__(self):
        self.st = {}
        self.done = {}

    def arrive(self, gid, rank, ready_t, cost):
        d = self.done.get(gid)
        if d is not None:
            end_t, waiters = d
            if rank in waiters:
                return True, list(waiters), end_t

        s = self.st.get(gid)
        if s is None:
            s = {"arrived": 0, "waiters": [], "arrivals": []}
            self.st[gid] = s
        elif rank in s["waiters"]:
            return False, None, None

        s["arrived"] += 1
        s["waiters"].append(rank)
        s["arrivals"].append(
            Arrival(
                rank=rank,
                stream="comm",
                issue_t=ready_t,
                ready_t=ready_t,
                duration_ms=cost,
                op_id=str(gid),
            )
        )

        if s["arrived"] == 2:
            end_t = complete_p2p(s["arrivals"][0], s["arrivals"][1])
            waiters = set(s["waiters"])
            del self.st[gid]
            self.done[gid] = (end_t, waiters)
            return True, list(waiters), end_t

        return False, None, None


@dataclass
class CommEntry:
    eid: int
    rank: int
    gid: tuple
    cost: float
    issue_t: float
    stream: str
    mode: str
    backend_kind: str
    expected: int | None = None
    status: str = "queued"
    ready_t: float | None = None
    launch_t: float | None = None
    end_t: float | None = None
    log_call_stk: str | None = None
    log_id: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class TensorCommRecord:
    """Debug tensor record for schedule-owned communication entries.

    This record is observational only.  Timing, rendezvous, overlap, and
    simulator behavior remain owned by CommEntry plus the rendezvous backends.
    """

    eid: int
    rank: int
    gid: tuple
    primitive: str
    group_size: int | None
    tensor_shape: tuple = ()
    tensor_dtype: str | None = None
    phase: str | None = None
    stream: str = "comm"
    mode: str = "sync"
    backend_kind: str = "barrier"
    net: str | None = None
    issue_t: float = 0.0
    launch_t: float | None = None
    end_t: float | None = None
    schedule_id: str | None = None
    log_id: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class AsyncP2PState:
    gid: tuple
    cost: float = 0.0
    ready_t: float | None = None
    pair_logged: bool = False
    finalize_enqueued: bool = False
    post_unblock_enqueued: bool = False
    send_rank: int | None = None
    recv_rank: int | None = None
    send_eid: int | None = None
    recv_eid: int | None = None
    send_post_t: float | None = None
    recv_post_t: float | None = None
    send_post_order: int | None = None
    recv_post_order: int | None = None
    send_meta: dict = field(default_factory=dict)
    recv_meta: dict = field(default_factory=dict)
