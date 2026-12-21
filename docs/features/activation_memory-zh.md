# 激活显存

<p align="center">
  <a href="activation_memory.md">English</a>|
  <a href="activation_memory-zh.md">中文版本</a>
</p>

SimuMax 建模 full recompute、selective recompute 和 fine-grained activation offload。这些策略会改变张量驻留、输入重建或预取时机，以及额外的计算或传输开销。

## 如何开启

recompute 和 offload 控制都在 strategy JSON 中。

Selective recompute：

~~~json
{
  "enable_recompute": true,
  "megatron_recompute": true,
  "recompute_granularity": "selective_recompute",
  "recompute_layer_num": 4,
  "megatron_recompute_modules": ["layernorm", "mlp"]
}
~~~

Fine-grained offload：

~~~json
{
  "enable_module_overlap": true,
  "overlap_scope": "module",
  "overlap_families": ["offload"],
  "fine_grained_activation_offloading": true,
  "offload_modules": ["expert_fc1", "moe_act"],
  "min_offloaded_tensor_size": 1048576
}
~~~

## 建模行为

Full recompute 对 layer block 做 checkpoint，并在反向重新计算激活。Selective recompute 按语义 group 选择 attention、MLP、MoE activation 或 shared expert，只重算被选中的部分。Fine-grained offload 将选中的 saved activation 放到 host storage，并在反向消费者使用前安排 prefetch。

group eligibility、tensor-size threshold、per-tensor opt-out、D2H/H2D 顺序和 consumer wait 共同决定调度。SimuMax 将 static bytes、cached activation、transfer buffer、operator workspace 和 allocated peak 分开统计。

## 各项特性与相对收益

### Full recompute

降低驻留激活显存，但增加反向计算。收益取决于 checkpoint 粒度、stage/chunk 布局以及额外计算能否被覆盖，没有通用固定比例。

### Selective recompute

比 full-block 更细粒度，可以只重算指定语义模块，也可以按 stage 或 virtual chunk 覆盖。开关对比时必须保持模块列表一致。

### Fine-grained activation offload

设备激活峰值可以下降几个百分点。它不保证 iteration time 一定下降；如果 H2D/D2H 无法被计算覆盖，时间可能持平或变慢。

### 与调度优化组合

和 PP Wgrad overlap 或 ZB-H1 组合时，offloaded activation 可能要等到 W consumer，而不是第一次 Dgrad consumer 才恢复。这会延长 host-transfer dependency 和 dY/X 生命周期。

Whole-MoE checkpoint 与内部 FC1/activation offload 冲突；full/layer recompute、FP8 和 CP offload 组合仍在支持边界之外。

## 相关文档

- [Recompute 设置](../strategy.md#recompute-related)
- [Fine-grained offload 设置](../strategy.md#fine-grained-activation-offload-controls)
- [显存优化](../strategy.md#memory-optimization)
- [PP Wgrad overlap](../strategy.md#pp_overlap_wgrad)
