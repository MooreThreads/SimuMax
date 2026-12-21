"""Weight identity and Megatron native linear's AccumulateGrad allocation.

Core 0.19 tensor_parallel/layers.py returns a parameter-shaped dummy even
with fused accumulation. Before TE provides get_dummy_wgrad this is a fresh
allocation per backward. Autograd InputBuffer retains the first returned gradient for a shared
weight until all branches are ready for AccumulateGrad; the incoming last
gradient briefly overlaps it. It is not persistent optimizer/model state.
"""

from itertools import count

_weight_ids = count()


def init_weight_identity(module):
    # Immutable strings survive runtime-call deepcopy. Equal shapes alone do
    # not imply shared storage; only explicit tying shares this identity.
    module.weight_identity = f"weight_{next(_weight_ids)}"


def share_weight(module, owner):
    module.weight_identity = owner.weight_identity


def transient_dummy_wgrad_bytes(module):
    strategy = module.strategy
    if not (
        getattr(module, "tp_overlap_impl", None) == "megatron_native"
        and strategy.use_fused_grad_accumulation
        and not strategy.te_dummy_wgrad_memory_enabled
    ):
        return 0
    return int(module.input_size * module.output_size * module.a_element_size)


def pooled_dummy_wgrad_bytes(module):
    """Returned aliases of TE's persistent dummy pool can need an autograd sum."""
    strategy = module.strategy
    if (getattr(module, "tp_overlap_impl", None) == "megatron_native"
            and strategy.use_fused_grad_accumulation
            and strategy.te_dummy_wgrad_memory_enabled):
        return int(module.input_size * module.output_size * module.a_element_size)
    return 0
