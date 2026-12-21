# Models and operators

<p align="center">
  <a href="models_and_operators.md">English</a>|
  <a href="models_and_operators-zh.md">中文版本</a>
</p>


SimuMax models dense and MoE transformers, including MLA and MTP. The model JSON describes architecture and tensor shapes; the strategy JSON selects runtime and operator behavior; the system JSON supplies calibrated compute and communication characteristics.

## Supported features

- Dense and MoE transformer layers
- MLA attention and MTP
- FlashAttention
- Fused RMSNorm and SwiGLU
- Fused RoPE, including supported MLA rotary paths
- Fused gradient accumulation
- Fused cross-entropy loss
- Fused MoE token permutation and unpermutation

## How to enable

Configure architecture in [`configs/models`](../../configs/models) or [model configuration](../model.md). Configure operator behavior in the **strategy JSON**:

```json
{
  "use_flash_sdp": true,
  "use_fused_norm": true,
  "use_fused_swiglu": true,
  "use_fused_grad_accumulation": true,
  "apply_rope_fusion": true,
  "cross_entropy_loss_fusion": true,
  "moe_permute_fusion": true
}
```

Provide operator efficiency in the **system JSON**, then pass model, system, and strategy together to `PerfLLM`.

## Modeling behavior

The model definition determines hidden size, layer count, attention shape, expert count, routing shape, and the placement of dense, MoE, MLA, and MTP components. Those shapes determine FLOPs, activation sizes, parameter ownership, and the payload of tensor, expert, and pipeline communication.

The FlashAttention option selects the supported attention path. Fused norm, SwiGLU, RoPE, gradient accumulation, and cross-entropy options change the modeled operator sequence and use the corresponding system efficiency entry. Fused CE follows the cross_entropy_loss_fusion contract; the repository shorthand ce_fusion maps to the same strategy option.

MoE permutation fusion models token movement and inverse movement as the fused path. Dispatcher policy, routing dtype, shared experts, and expert parallel size still determine surrounding dispatch and combine communication. A fusion flag does not remove those dependencies.
The tensor-cost modeling path adds the local permutation and unpermutation work as calibrated operator costs. In the covered validation scope, this changes local duration slightly while EP dispatch/combine communication and modeled memory remain unchanged; it should not be interpreted as an extra network transfer.

## Relative effects and constraints

Fused paths can reduce operator boundaries, launch overhead, or temporary movement, but the result depends on calibrated efficiency and tensor shape. Compare fused and unfused runs with the same model, system, batch, and parallel settings. Missing efficiency entries allow structural and memory checks but weaken timing conclusions.

The simulator validates supported combinations rather than assuming every runtime kernel exists. Use the same implementation assumptions as the target training code, especially for MLA, MTP, MoE dispatcher, FP8, and fused CE. A successful simulation is a modeled configuration, not proof that a target runtime has a matching kernel.

`use_flash_sdp` selects the supported FlashAttention path. Fused CE uses the `cross_entropy_loss_fusion` contract and requires a compatible implementation. Fused permutation uses dedicated forward and backward movement contracts; dispatcher policy, routing dtype, and shared experts still affect surrounding MoE communication and memory.

Fused paths can reduce modeled operator boundaries or temporary movement. Compare fused and unfused runs with the same model, system, batch, and parallel settings. Missing efficiency entries can support structural checks but limit timing conclusions.

## Feature details

### Dense and MoE transformer modeling

The model configuration determines layer composition, tensor shapes, expert count, routing, MLA/MTP placement, and parameter ownership. Changing these fields changes the amount of compute, activation storage, and parallel communication; it is a model change rather than an operator optimization. Compare a new architecture with a fixed system and strategy when isolating its effect.

### FlashAttention and fused attention paths

The FlashAttention path replaces the modeled attention operator sequence with the supported fused path and uses the corresponding calibrated efficiency. Its main expected benefit is lower attention operator overhead and temporary movement. The result depends on sequence length, head shape, and calibration; compare the fused and unfused paths with the same configuration.

### Fused RMSNorm, SwiGLU, RoPE, and gradient accumulation

These options reduce modeled operator boundaries or combine adjacent work where the target runtime supports the fused path. They can improve compute efficiency without changing the model's tensor shapes. No single on/off percentage applies across models; compare the same system efficiency entries and inspect operator-level timing.

### Fused cross-entropy

Fused cross-entropy follows the supported Transformer Engine implementation contract. The fusion changes the loss operator path and its calibrated duration, while logits, labels, and pipeline dependencies remain unchanged. Implementation coverage is the key boundary; the fusion does not imply a fixed end-to-end gain.

### MoE token permutation and unpermutation

The fused permutation option models local token movement and restoration as supported fused operators. Expert dispatch and combine communication remain separate. In the covered tensor-cost validation, the option added a small local operator cost in the modeled path while EP communication and modeled memory stayed unchanged; it should not be interpreted as an extra network cost.

For every operator switch, compare enabled and disabled runs with the same model, system, batch, parallel strategy, and calibration. Missing efficiency entries can validate structure and memory but cannot support a reliable timing gain.

## Related documentation

- [Model configuration](../model.md)
- [Strategy computation options](../strategy.md#computation-optimization)
- [System configuration](../system.md)
