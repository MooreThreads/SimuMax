"""Local runtime declarations for forward-driven SimuMax code."""

from __future__ import annotations

from simumax.core.runtime import record_atom


def action(
    name,
    *,
    fwd_cost=0.0,
    bwd_cost=0.0,
    recompute_cost=None,
    fwd_cost_attr=None,
    bwd_cost_attr=None,
    recompute_cost_attr=None,
    stream=None,
    skip_if_zero=False,
    enabled=True,
):
    """Declare a local compute/action region in a torch-like forward body."""

    return record_atom(
        fwd_cost=fwd_cost,
        bwd_cost=bwd_cost,
        recompute_cost=recompute_cost,
        fwd_cost_attr=fwd_cost_attr,
        bwd_cost_attr=bwd_cost_attr,
        recompute_cost_attr=recompute_cost_attr,
        stream=stream,
        name=name,
        skip_if_zero=skip_if_zero,
        enabled=enabled,
    )


__all__ = ["action"]
