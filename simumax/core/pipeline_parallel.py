"""Pipeline-parallel simulator leaf helpers.

This module keeps PP schedule code independent from the concrete simulator leaf
classes in ``base_struct``.  It is intentionally small: the schedule still owns
ordering, while this facade owns the existing send/recv leaf constructors.
"""

from simumax.core.simu_models import (
    async_wait_send,
    async_recv_next as _async_recv_next,
    async_recv_prev as _async_recv_prev,
    async_send_next as _async_send_next,
    async_send_prev as _async_send_prev,
    async_wait_recv_next as _async_wait_recv_next,
    async_wait_recv_prev as _async_wait_recv_prev,
    recv_next as _recv_next,
    recv_prev as _recv_prev,
    send_next as _send_next,
    send_prev as _send_prev,
)


def recv_prev(*args, **kwargs):
    return _recv_prev(*args, **kwargs)


def send_next(*args, **kwargs):
    return _send_next(*args, **kwargs)


def recv_next(*args, **kwargs):
    return _recv_next(*args, **kwargs)


def send_prev(*args, **kwargs):
    return _send_prev(*args, **kwargs)


def async_recv_prev(*args, **kwargs):
    return _async_recv_prev(*args, **kwargs)


def async_send_next(*args, **kwargs):
    return _async_send_next(*args, **kwargs)


def async_recv_next(*args, **kwargs):
    return _async_recv_next(*args, **kwargs)


def async_send_prev(*args, **kwargs):
    return _async_send_prev(*args, **kwargs)


def async_wait_recv_prev(*args, **kwargs):
    return _async_wait_recv_prev(*args, **kwargs)


def async_wait_recv_next(*args, **kwargs):
    return _async_wait_recv_next(*args, **kwargs)


def pp_net_op_time(
    system,
    strategy,
    comm_size,
    *,
    comm_stage="p2p",
):
    if strategy.pp_size <= 1:
        return 0.0
    op_name = "p2p"
    if strategy.pp_backend == "mooncake":
        networks = getattr(system, "networks", None) or {}
        network = networks.get(strategy.pp_net)
        if strategy.pp_net == "inter_node" or "mooncake_pp" in getattr(network, "op", {}):
            op_name = "mooncake_pp"
    return system.compute_net_op_time(
        op_name,
        comm_size,
        2,
        net=strategy.pp_net,
        comm_stage=comm_stage or "p2p",
    )


__all__ = [
    "async_wait_send",
    "async_recv_next",
    "async_recv_prev",
    "async_send_next",
    "async_send_prev",
    "async_wait_recv_next",
    "async_wait_recv_prev",
    "pp_net_op_time",
    "recv_next",
    "recv_prev",
    "send_next",
    "send_prev",
]
