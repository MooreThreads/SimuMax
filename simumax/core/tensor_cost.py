"""Transitional adapters from tensor helpers to existing runtime fields.

This module is not the target Primitive/Composite/Custom Function runtime.  The
runtime contract dataclasses keep the old ModuleComputeInfo/ActivationInfo
consumption points working while we migrate selected dataflow and materialized
tensor movement onto SimuTensor semantics.
"""

from dataclasses import dataclass

from simumax.core.model_struct import ActivationInfo, ModuleComputeInfo
from simumax.core.tensor import (
    FunctionTraceContext,
    as_simu_tensor,
    cat as tensor_cat,
    elementwise_binary,
    split as tensor_split,
    split_sections,
    suspend_function_trace_recording,
    tensor,
    use_function_trace_context,
)


def tensor_cost_modeling_enabled(strategy) -> bool:
    return bool(getattr(strategy, "enable_tensor_cost_modeling", False))


def tensor_modeling_coverage_required(strategy) -> bool:
    return bool(
        getattr(strategy, "enable_tensor_cost_modeling", False)
        and getattr(strategy, "require_tensor_modeling_coverage", False)
    )


def _module_name(module):
    return (
        getattr(module, "full_name", "")
        or getattr(module, "name", "")
        or getattr(module, "specific_name", "")
        or module.__class__.__name__
    )


def _contract_name(contract):
    return getattr(contract, "contract_name", contract.__class__.__name__)


def mark_tensor_modeling_compute(module, contract_name=None):
    module._tensor_modeling_compute_ready = True
    if contract_name is not None:
        module._tensor_modeling_compute_contract = contract_name


def mark_tensor_modeling_activation(module, contract_name=None):
    module._tensor_modeling_activation_ready = True
    if contract_name is not None:
        module._tensor_modeling_activation_contract = contract_name


def reset_tensor_modeling_coverage(module):
    module._tensor_modeling_compute_ready = False
    module._tensor_modeling_activation_ready = False
    module._tensor_modeling_compute_contract = None
    module._tensor_modeling_activation_contract = None


def assert_tensor_modeling_coverage(module, aspect):
    if not tensor_modeling_coverage_required(module.strategy):
        return
    if aspect == "activation":
        ready = getattr(module, "_tensor_modeling_activation_ready", False)
    elif aspect == "compute":
        ready = getattr(module, "_tensor_modeling_compute_ready", False)
    else:
        raise ValueError(f"unknown tensor modeling coverage aspect: {aspect}")
    if ready:
        return
    raise NotImplementedError(
        "Tensor modeling replacement coverage is required, but "
        f"{module.__class__.__name__}({_module_name(module)}) did not provide "
        f"{aspect} fields through the tensor-modeling path. "
        "Keep require_tensor_modeling_coverage=False for mixed legacy mode, "
        "or migrate this leaf before enabling strict replacement."
    )


def apply_function_contract_compute(module, contract) -> bool:
    compute_info = contract.to_module_compute_info(
        enable_recompute=module.enable_recompute
    )
    module._compute_info.fwd_accessed_mem = compute_info.fwd_accessed_mem
    module._compute_info.recompute_accessed_mem = compute_info.recompute_accessed_mem
    module._compute_info.bwd_grad_act_accessed_mem = compute_info.bwd_grad_act_accessed_mem
    module._compute_info.bwd_grad_w_accessed_mem = compute_info.bwd_grad_w_accessed_mem
    mark_tensor_modeling_compute(module, _contract_name(contract))
    return True


def apply_function_contract_activation(module, contract) -> bool:
    act_info = contract.to_activation_info()
    module._act_info.activation_mem_cache = act_info.activation_mem_cache
    module._act_info.fwd_peak_mem_no_cache = act_info.fwd_peak_mem_no_cache
    module._act_info.bwd_peak_mem_no_cache = act_info.bwd_peak_mem_no_cache
    mark_tensor_modeling_activation(module, _contract_name(contract))
    return True


def apply_function_runtime_contract(module, contract, *, compute=True, activation=True) -> bool:
    """Write a Function-level runtime contract into existing module fields.

    The current runtime still consumes `_compute_info` and `_act_info`.  This
    helper keeps the contract writeback in one place while preserving the
    older per-aspect adapters during the transition.
    """

    if compute:
        apply_function_contract_compute(module, contract)
    if activation:
        apply_function_contract_activation(module, contract)
    return True


@dataclass(frozen=True)
class LinearFunctionRuntimeContract:
    input_tensor: object
    weight_tensor: object
    output_tensor: object
    input_mem: int
    weight_mem: int
    output_mem: int
    main_grad_mem: int
    fwd_accessed_mem: int
    bwd_grad_act_accessed_mem: int
    bwd_grad_w_accessed_mem: int
    fwd_peak_mem_no_cache: int
    bwd_peak_mem_no_cache: int
    activation_mem_cache: int = 0
    contract_name: str = "LinearFunction"

    def to_module_compute_info(self, enable_recompute=False):
        return ModuleComputeInfo(
            fwd_accessed_mem=self.fwd_accessed_mem,
            recompute_accessed_mem=self.fwd_accessed_mem if enable_recompute else 0,
            bwd_grad_act_accessed_mem=self.bwd_grad_act_accessed_mem,
            bwd_grad_w_accessed_mem=self.bwd_grad_w_accessed_mem,
        )

    def to_activation_info(self):
        act_info = ActivationInfo(
            activation_mem_cache=self.activation_mem_cache,
            fwd_peak_mem_no_cache=self.fwd_peak_mem_no_cache,
        )
        act_info.bwd_peak_mem_no_cache = self.bwd_peak_mem_no_cache
        return act_info


@dataclass(frozen=True)
class ActivationFunctionRuntimeContract:
    input_tensor: object
    output_tensor: object
    input_mem: int
    output_mem: int
    fwd_accessed_mem: int
    bwd_grad_act_accessed_mem: int
    fwd_peak_mem_no_cache: int
    bwd_peak_mem_no_cache: int
    activation_mem_cache: int = 0
    contract_name: str = "ActivationFunction"

    def to_module_compute_info(self, enable_recompute=False):
        return ModuleComputeInfo(
            fwd_accessed_mem=self.fwd_accessed_mem,
            recompute_accessed_mem=self.fwd_accessed_mem if enable_recompute else 0,
            bwd_grad_act_accessed_mem=self.bwd_grad_act_accessed_mem,
            bwd_grad_w_accessed_mem=0,
        )

    def to_activation_info(self):
        act_info = ActivationInfo(
            activation_mem_cache=self.activation_mem_cache,
            fwd_peak_mem_no_cache=self.fwd_peak_mem_no_cache,
        )
        act_info.bwd_peak_mem_no_cache = self.bwd_peak_mem_no_cache
        return act_info


@dataclass(frozen=True)
class LeafFunctionRuntimeContract:
    """Temporary adapter for old leaf-module compute and activation fields."""

    input_tensor: object
    output_tensor: object
    fwd_accessed_mem: int
    bwd_grad_act_accessed_mem: int
    bwd_grad_w_accessed_mem: int
    fwd_peak_mem_no_cache: int
    bwd_peak_mem_no_cache: int
    activation_mem_cache: int = 0
    recompute_accessed_mem: int | None = None
    contract_name: str = "LeafFunction"

    def to_module_compute_info(self, enable_recompute=False):
        return ModuleComputeInfo(
            fwd_accessed_mem=self.fwd_accessed_mem,
            recompute_accessed_mem=(
                self.recompute_accessed_mem
                if self.recompute_accessed_mem is not None
                else self.fwd_accessed_mem if enable_recompute else 0
            ),
            bwd_grad_act_accessed_mem=self.bwd_grad_act_accessed_mem,
            bwd_grad_w_accessed_mem=self.bwd_grad_w_accessed_mem,
        )

    def to_activation_info(self):
        act_info = ActivationInfo(
            activation_mem_cache=self.activation_mem_cache,
            fwd_peak_mem_no_cache=self.fwd_peak_mem_no_cache,
        )
        act_info.bwd_peak_mem_no_cache = self.bwd_peak_mem_no_cache
        return act_info


def _zero_leaf_contract(output_tensor, input_tensor=None):
    input_tensor = output_tensor if input_tensor is None else input_tensor
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=0,
        bwd_grad_act_accessed_mem=0,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=0,
        bwd_peak_mem_no_cache=0,
        activation_mem_cache=0,
    )


def float8_quantizer_function_contract(input_info, input_dtype="bf16"):
    raw_tensors = getattr(input_info, "tensors", None)
    if raw_tensors is None:
        raw_tensors = [input_info]

    input_tensors = []
    output_tensors = []
    input_mem = 0
    output_mem = 0
    for raw_tensor in raw_tensors:
        source_dtype = getattr(raw_tensor, "dtype", input_dtype)
        input_tensor = as_simu_tensor(raw_tensor, dtype=source_dtype)
        output_tensor = tensor(tuple(input_tensor.shape), dtype="fp8")
        input_tensors.append(input_tensor)
        output_tensors.append(output_tensor)
        input_mem += input_tensor.mem_size
        output_mem += output_tensor.mem_size

    input_payload = tuple(input_tensors) if len(input_tensors) != 1 else input_tensors[0]
    output_payload = tuple(output_tensors) if len(output_tensors) != 1 else output_tensors[0]
    return LeafFunctionRuntimeContract(
        input_tensor=input_payload,
        output_tensor=output_payload,
        fwd_accessed_mem=input_mem + output_mem,
        bwd_grad_act_accessed_mem=0,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=input_mem + output_mem,
        bwd_peak_mem_no_cache=0,
        activation_mem_cache=0,
        recompute_accessed_mem=0,
        contract_name="Float8QuantizerFunction",
    )


def linear_function_contract(
    input_tensor,
    input_size,
    output_size,
    weight_dtype="bf16",
    activation_dtype="bf16",
    output_dtype="bf16",
    main_grad_dtype="fp32",
    use_fused_grad_accumulation=True,
    use_accm_weight=True,
    include_weight_in_bwd_w=True,
    activation_mem_cache=0,
    output_shape=None,
    accessed_output_shape=None,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=activation_dtype)
    weight_tensor = tensor((input_size, output_size), dtype=weight_dtype)
    output_shape = (
        tuple(input_tensor.shape[:-1]) + (int(output_size),)
        if output_shape is None
        else tuple(output_shape)
    )
    accessed_output_shape = (
        output_shape
        if accessed_output_shape is None
        else tuple(accessed_output_shape)
    )
    output_tensor = tensor(output_shape, dtype=output_dtype)
    accessed_output_tensor = tensor(accessed_output_shape, dtype=output_dtype)

    input_mem = input_tensor.mem_size
    weight_mem = weight_tensor.mem_size
    output_mem = accessed_output_tensor.mem_size
    main_grad_element_size = tensor((1,), dtype=main_grad_dtype).element_size()
    main_grad_mem = (
        int(input_size) * int(output_size) * main_grad_element_size
        if use_fused_grad_accumulation
        else 0
    )
    peak_weight_mem = 0 if use_accm_weight else weight_mem

    return LinearFunctionRuntimeContract(
        input_tensor=input_tensor,
        weight_tensor=weight_tensor,
        output_tensor=output_tensor,
        input_mem=input_mem,
        weight_mem=weight_mem,
        output_mem=output_mem,
        main_grad_mem=main_grad_mem,
        fwd_accessed_mem=input_mem + weight_mem + output_mem,
        bwd_grad_act_accessed_mem=input_mem + weight_mem + output_mem,
        bwd_grad_w_accessed_mem=(
            output_mem
            + input_mem
            + (weight_mem if include_weight_in_bwd_w else 0)
            + main_grad_mem
        ),
        fwd_peak_mem_no_cache=input_mem + output_mem + peak_weight_mem,
        bwd_peak_mem_no_cache=input_mem + output_mem + peak_weight_mem,
        activation_mem_cache=activation_mem_cache,
        contract_name="LinearFunction",
    )


def embedding_function_contract(
    input_tensor,
    output_shape,
    vocab_size,
    hidden_size,
    dtype="bf16",
    use_accm_weight=True,
    compact_embedding_wgrad=False,
):
    input_tensor = as_simu_tensor(input_tensor, dtype="int32")
    output_tensor = tensor(output_shape, dtype=dtype)
    elem_size = output_tensor.element_size()
    input_mem = input_tensor.numel() * tensor((1,), dtype="int32").element_size()
    weight_mem = int(vocab_size) * int(hidden_size) * elem_size
    output_mem = input_tensor.numel() * int(hidden_size) * elem_size
    main_grad_mem = int(vocab_size) * int(hidden_size) * tensor((1,), dtype="fp32").element_size()
    # Gather reads referenced rows, rather than scanning the whole vocabulary.
    rows = min(input_tensor.numel(), int(vocab_size))
    lookup_mem = rows * int(hidden_size) * elem_size
    selected_main_grad_mem = rows * int(hidden_size) * tensor((1,), dtype="fp32").element_size()
    compact_traffic = output_mem + 2 * lookup_mem + 4 * selected_main_grad_mem
    # Major transient allocations only; assume all token IDs are distinct.
    # Compact peak: BF16 dense backing + possible sparse values copy + FP32
    # values for index_add_. This exceeds the segmented-kernel phase (2NH+4NH).
    # Native peak: dense BF16 wgrad plus FP32 partial sums on the >3072-token
    # MUSA segmented path. Sorting/index scratch and allocator reserve are omitted.
    fp32_token_mem = input_tensor.numel() * int(hidden_size) * 4
    bwd_workspace = (
        2 * output_mem + fp32_token_mem
        if compact_embedding_wgrad
        else weight_mem + (fp32_token_mem if input_tensor.numel() > 3072 else 0)
    )
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=input_mem + lookup_mem + output_mem,
        bwd_grad_act_accessed_mem=0,
        bwd_grad_w_accessed_mem=compact_traffic if compact_embedding_wgrad else 2 * main_grad_mem,
        fwd_peak_mem_no_cache=input_mem + output_mem + (0 if use_accm_weight else weight_mem),
        bwd_peak_mem_no_cache=bwd_workspace,
        contract_name="EmbeddingFunction",
    )


def layernorm_function_contract(
    input_tensor,
    norm_size,
    dtype="bf16",
    use_fused_norm=True,
    activation_input_already_saved=False,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    output_tensor = tensor(input_tensor.shape, dtype=dtype)
    elem_size = input_tensor.element_size()
    fp32_elem_size = tensor((1,), dtype="fp32").element_size()
    input_mem = input_tensor.mem_size
    output_mem = output_tensor.mem_size
    weight_mem = int(norm_size) * elem_size
    rstd_mem = input_tensor.numel() / int(norm_size) * elem_size

    if use_fused_norm:
        activation_mem_cache = input_mem
        if activation_input_already_saved:
            activation_mem_cache -= input_mem
        return LeafFunctionRuntimeContract(
            input_tensor=input_tensor,
            output_tensor=output_tensor,
            fwd_accessed_mem=input_mem + weight_mem + output_mem,
            bwd_grad_act_accessed_mem=input_mem + weight_mem + output_mem + rstd_mem,
            bwd_grad_w_accessed_mem=input_mem + 2 * weight_mem,
            fwd_peak_mem_no_cache=input_mem + output_mem,
            bwd_peak_mem_no_cache=input_mem + output_mem + rstd_mem,
            activation_mem_cache=activation_mem_cache,
            contract_name="LayerNormFunction",
        )

    input_fp32_mem = input_tensor.numel() * fp32_elem_size
    output_fp32_mem = input_fp32_mem
    rstd_fp32_mem = input_tensor.numel() / int(norm_size) * fp32_elem_size
    activation_mem_cache = (
        input_fp32_mem
        + rstd_fp32_mem
        + input_fp32_mem
        + rstd_fp32_mem
        + output_mem
    )
    fwd_accessed_mem = (
        input_mem
        + input_fp32_mem
        + output_fp32_mem
        + output_mem
        + 4 * input_fp32_mem
        + 4 * rstd_mem
        + output_mem
        + weight_mem
    )
    bwd_grad_act_accessed_mem = (
        output_mem
        + output_fp32_mem
        + input_mem
        + input_fp32_mem
        + 11 * input_fp32_mem
        + 5 * rstd_mem
        + input_mem
        + weight_mem
    )
    peak_mem = input_fp32_mem + rstd_fp32_mem + input_fp32_mem + output_fp32_mem + rstd_fp32_mem
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=fwd_accessed_mem,
        bwd_grad_act_accessed_mem=bwd_grad_act_accessed_mem,
        bwd_grad_w_accessed_mem=2 * output_mem + weight_mem,
        fwd_peak_mem_no_cache=peak_mem,
        bwd_peak_mem_no_cache=peak_mem,
        activation_mem_cache=activation_mem_cache,
        contract_name="LayerNormFunction",
    )


def elementwise_add_function_contract(lhs_tensor, rhs_tensor, dtype="bf16"):
    lhs_tensor = as_simu_tensor(lhs_tensor, dtype=dtype)
    rhs_tensor = as_simu_tensor(rhs_tensor, dtype=dtype)
    with suspend_function_trace_recording():
        output_tensor = elementwise_binary(
            "add",
            lhs_tensor,
            rhs_tensor,
        )
    primitive_cost = output_tensor.primitive_cost
    return LeafFunctionRuntimeContract(
        input_tensor=lhs_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=primitive_cost.accessed_mem,
        bwd_grad_act_accessed_mem=0,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=primitive_cost.peak_mem_no_cache,
        bwd_peak_mem_no_cache=0,
        activation_mem_cache=0,
        contract_name="AddFunction",
    )


def cat_function_contract(tensors, dim=0, dtype="bf16"):
    input_tensors = [as_simu_tensor(item, dtype=dtype) for item in tensors]
    with suspend_function_trace_recording():
        output_tensor = tensor_cat(input_tensors, dim=dim)
    primitive_cost = output_tensor.primitive_cost
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensors[0],
        output_tensor=output_tensor,
        fwd_accessed_mem=primitive_cost.accessed_mem,
        bwd_grad_act_accessed_mem=0,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=primitive_cost.peak_mem_no_cache,
        bwd_peak_mem_no_cache=0,
        activation_mem_cache=0,
        contract_name="ConcatFunction",
    )


def split_function_contract(input_tensor, split_size_or_sections, dim=0, dtype="bf16"):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    with suspend_function_trace_recording():
        if isinstance(split_size_or_sections, int):
            output_tensors = tensor_split(input_tensor, split_size_or_sections, dim=dim)
        else:
            output_tensors = split_sections(input_tensor, split_size_or_sections, dim=dim)
    output_grad_mem = sum(output.mem_size for output in output_tensors)
    grad_input_mem = input_tensor.mem_size
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensors[-1],
        fwd_accessed_mem=0,
        bwd_grad_act_accessed_mem=output_grad_mem + grad_input_mem,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=0,
        bwd_peak_mem_no_cache=grad_input_mem,
        activation_mem_cache=0,
        contract_name="SplitFunction",
    )


def rotary_embedding_function_contract(
    input_tensor,
    dtype="bf16",
    rotary_dim=None,
    use_fused_rope=False,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    output_tensor = tensor(input_tensor.shape, dtype=input_tensor.dtype)
    if input_tensor.ndim < 2:
        raise ValueError(f"rotary embedding expects at least 2D tensor, got {input_tensor.shape}")
    last_dim = input_tensor.shape[-1]
    rotated_dim = last_dim if rotary_dim is None else int(rotary_dim)
    if rotated_dim <= 0 or rotated_dim > last_dim:
        raise ValueError(f"rotary_dim {rotated_dim} invalid for input dim {last_dim}")
    rotated_numel = input_tensor.numel() // last_dim * rotated_dim
    rope_table_mem = 2 * rotated_numel * input_tensor.element_size()
    accessed_mem = input_tensor.mem_size + rope_table_mem + output_tensor.mem_size
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=accessed_mem,
        bwd_grad_act_accessed_mem=accessed_mem,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=accessed_mem,
        bwd_peak_mem_no_cache=accessed_mem,
        activation_mem_cache=0,
        contract_name="RotaryEmbeddingFunction",
    )


def fused_mla_kv_rotary_function_contract(
    kv_tensor,
    k_pos_tensor,
    qk_head_dim,
    qk_pos_emb_head_dim,
    v_head_dim,
    dtype="bf16",
):
    kv_tensor = as_simu_tensor(kv_tensor, dtype=dtype)
    k_pos_tensor = as_simu_tensor(k_pos_tensor, dtype=dtype)
    if kv_tensor.ndim != 4:
        raise ValueError(f"fused MLA KV RoPE expects 4D kv tensor, got {kv_tensor.shape}")
    if k_pos_tensor.ndim != 4:
        raise ValueError(f"fused MLA KV RoPE expects 4D k_pos tensor, got {k_pos_tensor.shape}")
    seq_len, batch_size, head_num, _ = kv_tensor.shape
    key_tensor = tensor(
        (seq_len, batch_size, head_num, int(qk_head_dim) + int(qk_pos_emb_head_dim)),
        dtype=kv_tensor.dtype,
    )
    value_tensor = tensor(
        (seq_len, batch_size, head_num, int(v_head_dim)),
        dtype=kv_tensor.dtype,
    )
    output_tensor = tensor(
        (
            seq_len,
            batch_size,
            head_num,
            int(qk_head_dim) + int(qk_pos_emb_head_dim) + int(v_head_dim),
        ),
        dtype=kv_tensor.dtype,
    )
    key_pos_numel = (
        int(seq_len)
        * int(batch_size)
        * int(head_num)
        * int(qk_pos_emb_head_dim)
    )
    rope_table_mem = 2 * key_pos_numel * kv_tensor.element_size()
    accessed_mem = (
        kv_tensor.mem_size
        + k_pos_tensor.mem_size
        + rope_table_mem
        + key_tensor.mem_size
        + value_tensor.mem_size
    )
    return LeafFunctionRuntimeContract(
        input_tensor=kv_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=accessed_mem,
        bwd_grad_act_accessed_mem=accessed_mem,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=accessed_mem,
        bwd_peak_mem_no_cache=accessed_mem,
        activation_mem_cache=0,
        contract_name="FusedMLAKVRotaryEmbeddingFunction",
    )


def parallel_ce_function_contract(
    input_tensor,
    dtype="bf16",
    cross_entropy_loss_fusion=False,
    tp_size=1,
    implementation="fp32_grad",
    overwrite_input=False,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    batch_size, seq_len, vocab_size = input_tensor.shape
    logits_numel = int(batch_size) * int(seq_len) * int(vocab_size)
    token_numel = int(batch_size) * int(seq_len)
    dtype_elem_size = input_tensor.element_size()
    fp32_elem_size = tensor((1,), dtype="fp32").element_size()
    output_tensor = tensor((1,), dtype="fp32")

    if cross_entropy_loss_fusion:
        if implementation not in {"inplace", "fp32_grad", "recompute"}:
            raise ValueError(f"Unsupported fused CE implementation: {implementation!r}")
        if overwrite_input and implementation != "recompute":
            raise ValueError("overwrite_input is only supported by recompute CE")
        logits_bytes = logits_numel * dtype_elem_size
        if implementation == "recompute":
            # Default upstream >=2.19 copies logits. overwrite_input=True
            # aliases the original instead. Backward overwrites either storage.
            activation_mem_cache = logits_bytes
            fwd_peak = logits_bytes if overwrite_input else 2 * logits_bytes
            bwd_peak = 0
            # Per-token statistics/labels/loss are intentionally omitted.
        else:
            # <=2.17 stores a gradient in the original logits dtype/storage.
            # 2.18 and rc6.post1 preserve logits and save an independent FP32 dX.
            activation_mem_cache = (
                logits_numel * fp32_elem_size
                if implementation == "fp32_grad" else logits_bytes
            )
            loss_buf = token_numel * fp32_elem_size
            mdxy_local = 3 * token_numel * fp32_elem_size
            mdxy_gather = mdxy_local * int(tp_size) if int(tp_size) > 1 else 0
            fwd_peak = activation_mem_cache + loss_buf + mdxy_local + mdxy_gather
            if implementation == "fp32_grad":
                fwd_peak += logits_bytes
            bwd_peak = (
                logits_bytes
                if implementation == "fp32_grad" and input_tensor.dtype != "fp32" else 0
            )
        # Preserve the ce_fusion timing calibration's logical byte convention.
        # Allocation semantics above do not imply new per-version calibration.
        accessed_mem = 2 * logits_numel * dtype_elem_size + token_numel * fp32_elem_size
        return LeafFunctionRuntimeContract(
            input_tensor=input_tensor,
            output_tensor=output_tensor,
            fwd_accessed_mem=accessed_mem,
            bwd_grad_act_accessed_mem=accessed_mem,
            bwd_grad_w_accessed_mem=0,
            fwd_peak_mem_no_cache=fwd_peak,
            bwd_peak_mem_no_cache=bwd_peak,
            activation_mem_cache=activation_mem_cache,
            contract_name="ParallelCrossEntropyFunction",
        )

    ce_cache = logits_numel * fp32_elem_size
    fwd_accessed_mem = logits_numel * fp32_elem_size + logits_numel * dtype_elem_size
    fwd_accessed_mem += (logits_numel + token_numel) * fp32_elem_size
    fwd_accessed_mem += (logits_numel + token_numel + logits_numel) * fp32_elem_size
    fwd_accessed_mem += 2 * logits_numel * fp32_elem_size
    fwd_accessed_mem += (logits_numel + int(batch_size)) * fp32_elem_size
    fwd_accessed_mem += (logits_numel + int(batch_size) + logits_numel) * fp32_elem_size
    bwd_grad_act_accessed_mem = (
        (logits_numel + int(batch_size) + logits_numel) * fp32_elem_size
        + logits_numel * fp32_elem_size
        + logits_numel * dtype_elem_size
    )
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=fwd_accessed_mem,
        bwd_grad_act_accessed_mem=bwd_grad_act_accessed_mem,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=ce_cache + logits_numel * dtype_elem_size,
        bwd_peak_mem_no_cache=0,
        activation_mem_cache=ce_cache,
        contract_name="ParallelCrossEntropyFunction",
    )


def router_function_contract(
    input_tensor,
    hidden_size,
    expert_num,
    dtype="bf16",
    output_dtype="fp32",
    activation_input_already_saved=False,
    enable_sequence_parallel=False,
    tp_size=1,
    aux_activation_mem_cache=0,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    batch_size, seq_len, hidden_size_from_input = input_tensor.shape
    elem_size = input_tensor.element_size()
    input_numel = int(batch_size) * int(seq_len) * int(hidden_size_from_input)
    local_logits_numel = int(batch_size) * int(seq_len) * int(expert_num)
    weight_mem = int(hidden_size) * int(expert_num) * elem_size
    input_mem = input_numel * elem_size
    output_mem = local_logits_numel * tensor((1,), dtype=output_dtype).element_size()
    linear_accessed_mem = weight_mem + input_mem + output_mem
    softmax_input_mem = output_mem
    if enable_sequence_parallel and int(tp_size) > 1:
        softmax_input_mem *= int(tp_size)
    activation_mem_cache = 0 if activation_input_already_saved else input_mem
    activation_mem_cache += aux_activation_mem_cache
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=tensor((batch_size, seq_len, expert_num), dtype=output_dtype),
        fwd_accessed_mem=linear_accessed_mem + 2 * softmax_input_mem,
        bwd_grad_act_accessed_mem=linear_accessed_mem + 3 * softmax_input_mem,
        bwd_grad_w_accessed_mem=linear_accessed_mem,
        fwd_peak_mem_no_cache=input_mem + output_mem + weight_mem,
        bwd_peak_mem_no_cache=input_mem + output_mem + weight_mem,
        activation_mem_cache=activation_mem_cache,
        contract_name="RouterFunction",
    )


def permutation_function_contract(
    input_tensor,
    probs_tensor,
    output_shape,
    dtype="bf16",
    accessed_mem=None,
    activation_mem_cache=None,
    contract_name="TokenPermutationFunction",
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    probs_tensor = as_simu_tensor(probs_tensor)
    output_tensor = tensor(output_shape, dtype=dtype)
    elem_size = input_tensor.element_size()
    input_act_mem = input_tensor.numel() * elem_size
    permuted_act_mem = output_tensor.numel() * elem_size
    if accessed_mem is None:
        accessed_mem = input_act_mem + 3 * permuted_act_mem
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=accessed_mem,
        bwd_grad_act_accessed_mem=accessed_mem,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=0,
        bwd_peak_mem_no_cache=0,
        activation_mem_cache=(
            probs_tensor.mem_size if activation_mem_cache is None else activation_mem_cache
        ),
        contract_name=contract_name,
    )


def unpermutation_function_contract(
    input_tensor,
    output_shape,
    dtype="bf16",
    dispatch_probs=False,
    accessed_mem=None,
    contract_name="TokenUnpermutationFunction",
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    output_tensor = tensor(output_shape, dtype=dtype)
    elem_size = input_tensor.element_size()
    before_mem = input_tensor.numel() * elem_size
    after_mem = output_tensor.numel() * elem_size
    if dispatch_probs:
        activation_mem_cache = 0
        fwd_peak_mem_no_cache = max(before_mem, after_mem)
        bwd_peak_mem_no_cache = 0
    else:
        activation_mem_cache = before_mem
        fwd_peak_mem_no_cache = before_mem + after_mem
        bwd_peak_mem_no_cache = before_mem + after_mem
    if accessed_mem is None:
        accessed_mem = 3 * before_mem + after_mem
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=accessed_mem,
        bwd_grad_act_accessed_mem=accessed_mem,
        bwd_grad_w_accessed_mem=0,
        fwd_peak_mem_no_cache=fwd_peak_mem_no_cache,
        bwd_peak_mem_no_cache=bwd_peak_mem_no_cache,
        activation_mem_cache=activation_mem_cache,
        contract_name=contract_name,
    )


def grouped_linear_function_contract(
    input_tensor,
    output_shape,
    input_size,
    output_size,
    local_expert_num,
    weight_dtype="bf16",
    activation_dtype="bf16",
    output_dtype="bf16",
    use_fused_grad_accumulation=True,
    use_accm_weight=True,
    activation_input_already_saved=False,
    offload_inputs=False,
    bwd_extra_peak_mem=0,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=activation_dtype)
    output_tensor = tensor(output_shape, dtype=output_dtype)
    input_mem = input_tensor.numel() * tensor((1,), dtype=activation_dtype).element_size()
    output_mem = output_tensor.mem_size
    weight_mem = (
        int(local_expert_num)
        * int(input_size)
        * int(output_size)
        * tensor((1,), dtype=weight_dtype).element_size()
    )
    # Preserve the current legacy grouped-GEMM formula: fused accumulation adds
    # one logical main-grad shard without multiplying by local_expert_num.
    main_grad_mem = int(input_size) * int(output_size) * tensor((1,), dtype="fp32").element_size()
    activation_mem_cache = input_mem
    if activation_input_already_saved or offload_inputs:
        activation_mem_cache = 0
    peak_weight_mem = 0 if use_accm_weight else weight_mem
    return LeafFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        fwd_accessed_mem=input_mem + weight_mem + output_mem,
        bwd_grad_act_accessed_mem=weight_mem + output_mem + input_mem,
        bwd_grad_w_accessed_mem=(
            output_mem
            + input_mem
            + weight_mem
            + (main_grad_mem if use_fused_grad_accumulation else 0)
        ),
        fwd_peak_mem_no_cache=input_mem + output_mem + peak_weight_mem,
        bwd_peak_mem_no_cache=input_mem + output_mem + bwd_extra_peak_mem,
        activation_mem_cache=activation_mem_cache,
        contract_name="GroupedLinearFunction",
    )


def swiglu_function_contract(
    input_tensor,
    dtype="bf16",
    is_fused=True,
    activation_input_already_saved=False,
    weighted_probs_tensor=None,
):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    hidden_size = input_tensor.shape[-1]
    if hidden_size % 2 != 0:
        raise ValueError(f"Swiglu hidden size must be even, got {hidden_size}")
    output_tensor = tensor(tuple(input_tensor.shape[:-1]) + (hidden_size // 2,), dtype=dtype)
    input_mem = input_tensor.mem_size
    output_mem = output_tensor.mem_size
    if is_fused:
        fwd_accessed_mem = input_mem + output_mem
        bwd_grad_act_accessed_mem = input_mem + output_mem
        activation_mem_cache = 2 * output_mem
    else:
        fwd_accessed_mem = 5 * output_mem
        bwd_grad_act_accessed_mem = 8 * output_mem
        activation_mem_cache = 3 * output_mem
    if activation_input_already_saved:
        activation_mem_cache -= 2 * output_mem
    weighted_probs_accessed_mem = 0
    weighted_probs_peak_mem = 0
    if weighted_probs_tensor is not None:
        weighted_probs_tensor = as_simu_tensor(weighted_probs_tensor)
        weighted_probs_accessed_mem = weighted_probs_tensor.mem_size
        weighted_probs_peak_mem = weighted_probs_tensor.mem_size
    return ActivationFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        input_mem=input_mem,
        output_mem=output_mem,
        fwd_accessed_mem=fwd_accessed_mem + weighted_probs_accessed_mem,
        bwd_grad_act_accessed_mem=bwd_grad_act_accessed_mem + weighted_probs_accessed_mem,
        bwd_peak_mem_no_cache=input_mem + output_mem + weighted_probs_peak_mem,
        fwd_peak_mem_no_cache=input_mem + output_mem + weighted_probs_peak_mem,
        activation_mem_cache=activation_mem_cache,
        contract_name="SwiGLUFunction",
    )


def gelu_function_contract(input_tensor, dtype="bf16", activation_input_already_saved=False):
    input_tensor = as_simu_tensor(input_tensor, dtype=dtype)
    output_tensor = tensor(input_tensor.shape, dtype=dtype)
    input_mem = input_tensor.mem_size
    output_mem = output_tensor.mem_size
    activation_mem_cache = 3 * output_mem
    if activation_input_already_saved:
        activation_mem_cache -= input_mem
    return ActivationFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        input_mem=input_mem,
        output_mem=output_mem,
        fwd_accessed_mem=2 * input_mem,
        bwd_grad_act_accessed_mem=2 * input_mem,
        fwd_peak_mem_no_cache=input_mem + output_mem,
        bwd_peak_mem_no_cache=input_mem + output_mem,
        activation_mem_cache=activation_mem_cache,
        contract_name="GELUFunction",
    )


def flash_attention_function_contract(
    input_tensor,
    head_size,
    head_num,
    kv_head_num,
    dtype="bf16",
    activation_input_already_saved=False,
    saved_output_cache_mem=0,
    v_head_dim=None,
    bwd_workspace_mem=0,
):
    if hasattr(input_tensor, "tensors"):
        input_tensors = input_tensor.tensors
    elif isinstance(input_tensor, (list, tuple)):
        input_tensors = input_tensor
    else:
        input_tensors = [input_tensor]

    input_tensors = [as_simu_tensor(item, dtype=dtype) for item in input_tensors]
    input_tensor = input_tensors[0]
    batch_size, seq_len = input_tensor.shape[:2]
    output_head_size = int(v_head_dim) if v_head_dim is not None else int(head_size)
    output_tensor = tensor((batch_size, seq_len, int(head_num) * output_head_size), dtype=dtype)
    elem_size = input_tensor.element_size()

    if len(input_tensors) == 3:
        q_tensor, k_tensor, v_tensor = input_tensors
        q_size = q_tensor.numel()
        # GQA modeling assumption:
        # - K/V storage, cache, and peak memory use actual K/V tensors.
        # - K/V accessed memory uses query head count, modeling per-Q-head K/V reads.
        accessed_k_size = q_size
        accessed_v_size = v_tensor.numel() * int(head_num) // int(kv_head_num)
        cache_k_size = k_tensor.numel()
        cache_v_size = v_tensor.numel()
    elif len(input_tensors) == 1:
        q_size = int(batch_size) * int(head_num) * int(seq_len) * int(head_size)
        accessed_k_size = q_size
        accessed_v_size = int(batch_size) * int(head_num) * int(seq_len) * output_head_size
        cache_k_size = int(batch_size) * int(kv_head_num) * int(seq_len) * int(head_size)
        cache_v_size = int(batch_size) * int(kv_head_num) * int(seq_len) * output_head_size
    else:
        raise ValueError(f"flash attention expects one packed QKV tensor or three Q/K/V tensors, got {len(input_tensors)}")

    lse_size = int(batch_size) * int(head_num) * int(seq_len)
    output_size = output_tensor.numel()

    qkv_mem = (q_size + cache_k_size + cache_v_size) * elem_size
    lse_mem = lse_size * 4  # log-sum-exp is FP32, also for BF16/FP16 inputs.
    out_mem = output_size * elem_size
    activation_mem_cache = qkv_mem + lse_mem + saved_output_cache_mem
    if activation_input_already_saved:
        activation_mem_cache -= qkv_mem

    return ActivationFunctionRuntimeContract(
        input_tensor=input_tensor,
        output_tensor=output_tensor,
        input_mem=input_tensor.mem_size,
        output_mem=out_mem,
        fwd_accessed_mem=(
            q_size + accessed_k_size + accessed_v_size + output_size
        )
        * elem_size + lse_mem,
        bwd_grad_act_accessed_mem=(
            2 * q_size
            + 2 * accessed_k_size
            + 2 * accessed_v_size
            + output_size
        )
        * elem_size + lse_mem,
        fwd_peak_mem_no_cache=qkv_mem + lse_mem + out_mem,
        bwd_peak_mem_no_cache=(
            2 * q_size + 2 * cache_k_size + 2 * cache_v_size + output_size
        )
        * elem_size
        + lse_mem
        - saved_output_cache_mem
        + int(bwd_workspace_mem or 0),
        activation_mem_cache=activation_mem_cache,
        contract_name="FlashAttentionFunction",
    )
