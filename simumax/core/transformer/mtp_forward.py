"""Forward helpers for multi-token prediction modules."""

from simumax.core.tensor import TensorSize
from simumax.core.transformer.tensor_shape_helpers import as_tensor


def mtp_token_input_for_hidden(module, hidden_states):
    hidden_states = as_tensor(hidden_states)
    seq_len = hidden_states.size(1)
    if module.strategy.enable_sequence_parallel:
        seq_len *= module.strategy.tp_size
    return TensorSize(
        shape=(hidden_states.size(0), seq_len),
        dtype="int64",
    )
