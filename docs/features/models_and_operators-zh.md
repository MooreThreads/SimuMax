# 模型与算子

<p align="center">
  <a href="models_and_operators.md">English</a>|
  <a href="models_and_operators-zh.md">中文版本</a>
</p>

SimuMax 对 dense 和 MoE Transformer 层、张量形状，以及影响计算、通信和显存的算子路径进行建模。模型 JSON 描述架构，strategy JSON 选择运行时和融合行为，system JSON 提供校准后的算子效率。

## 支持的特性

- Dense 和 MoE Transformer 层
- MLA attention 和 MTP
- FlashAttention
- 融合 RMSNorm、SwiGLU、RoPE
- 融合梯度累积
- 融合交叉熵
- 融合 MoE token permutation/unpermutation

## 如何开启

在 configs/models 或模型配置中描述架构，在 strategy JSON 中选择算子行为：

~~~json
{
  "use_flash_sdp": true,
  "use_fused_norm": true,
  "use_fused_swiglu": true,
  "use_fused_grad_accumulation": true,
  "apply_rope_fusion": true,
  "cross_entropy_loss_fusion": true,
  "moe_permute_fusion": true
}
~~~

system JSON 提供计时模型使用的效率参数，然后将 model、system 和 strategy 一起传给 PerfLLM。

## 建模行为

模型配置决定 hidden size、层数、attention 形状、expert 数量、路由形状，以及 dense、MoE、MLA 和 MTP 的布局。这些形状进一步决定 FLOPs、激活大小、参数归属，以及 TP、EP、PP 通信载荷。

FlashAttention 选项切换到受支持的 attention 路径。norm、SwiGLU、RoPE、梯度累积和交叉熵融合会改变算子序列，并使用对应的 system efficiency。MoE permutation fusion 将 token 移动和逆移动建模为融合算子，但 dispatcher 策略、路由数据类型、shared experts 和 EP 大小仍决定外围通信。

tensor-cost 路径会把 permutation/unpermutation 的本地移动计入算子开销。在已覆盖的验证范围内，它只带来小幅本地时延变化，EP 通信和建模显存保持不变。

## 相对收益与约束

融合路径可以减少算子边界、launch 开销或临时数据移动，但没有适用于所有模型的固定加速比例。应在相同 model、system、batch、parallel 配置下比较。缺少效率参数时可以检查结构和显存，但不能支持可靠的计时结论。

## 相关文档

- [模型配置](../model.md)
- [Strategy 计算选项](../strategy.md#computation-optimization)
- [System 配置](../system.md)
