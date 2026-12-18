# 调度与流水线优化

<p align="center">
  <a href="scheduling.md">English</a>|
  <a href="scheduling-zh.md">中文版本</a>
</p>

SimuMax 建模 1F1B、interleaved VPP、自定义 stage/chunk 布局，以及改变算子顺序、通信依赖和张量生命周期的流水线优化。

## 支持的特性

- **1F1B：** 基线流水线调度。
- **Interleaved VPP：** 将物理 stage 拆成 virtual chunk。
- **自定义 stage/chunk 布局：** 显式指定 layer 和 virtual chunk 的放置。
- **PP Wgrad overlap：** 将反向拆成 D/W，在本地 W 前发起可重叠的 PP 通信。
- **ZB-H1：** 将 routed expert FC1 W 移出普通 B 队列，放入延迟 H1 slot。
- **PP Wgrad overlap + ZB-H1：** 同时启用两种队列调整。
- **Deferred PP output deallocation：** 延迟 forward send 的 join 和源输出释放。

## 如何开启

所有调度控制都在 strategy JSON 中。建议先验证单 chunk 1F1B，再逐项开启优化，并固定 model、system、batch 和 PP 配置。

异步 VPP：

~~~json
{
  "pp_comm_async": true,
  "pp_backend": "mooncake",
  "interleaving_size": 2
}
~~~

PP Wgrad overlap：

~~~json
{
  "pp_overlap_wgrad": true
}
~~~

ZB-H1：

~~~json
{
  "wgrad_delay_schedule": "zbh1",
  "wgrad_delay_modules": ["expert_fc1"]
}
~~~

Deferred PP output deallocation：

~~~json
{
  "pp_deallocate_pipeline_outputs": true,
  "pp_defer_output_deallocation": true
}
~~~

## 执行与显存行为

PP Wgrad overlap 将支持的 B 拆成 D 和 W。D 完成后先发起 PP send，并在本地 W 尾部计算前推进 eligible receive。send Work join 和 receive consumer wait 仍然存在，优化不会删除必要依赖。

ZB-H1 只延迟 routed expert FC1 W；dense/shared FC1、FC2 和 router W 仍在普通队列。延迟 W 需要等待对应 X/dY ready，并可使用 W-order prefetch。pending dY 和未 offload 的 X 可能驻留更久。

Deferred output deallocation 会推迟 forward send 的等待和源输出释放。send token 仍需在匹配 send Work 完成后才释放，transport staging buffer 和 host submission overhead 不在模型内。
`n## 各项特性

### 1F1B

1F1B 是所有调度优化的基线。本身没有优化收益，用于比较 VPP、PP Wgrad overlap、ZB-H1 和 deferred output deallocation。

### Interleaved VPP

VPP 将物理 stage 拆成 virtual chunk，改变 warmup、steady-state、cooldown、receive prefetch 和张量生命周期。相比 1F1B 没有固定收益，取决于 stage imbalance、chunk 数、通信成本和 microbatch 数量。

### 自定义 stage/chunk 布局

自定义布局可以平衡 stage 计算，改变 embedding/MTP producer-consumer 的位置，并影响参数归属、PP payload、recompute 和显存。收益取决于具体布局，应比较 per-stage timeline 和峰值。

### PP Wgrad overlap

它的目标是在 PP 通信和本地 W 尾部之间形成重叠，减少暴露在关键路径上的通信等待；代价是 X/dY 可能驻留更久，stage-local 显存峰值可能移动。

![原生 1F1B 与 PP Wgrad overlap](../assets/scheduling/04_native_1F1B_PP_overlap.gif)

*展示 PP Wgrad overlap 在原生 1F1B 上的调度效果。*

### ZB-H1

它的目标是用 routed FC1 W 填充原本暴露的调度空隙；代价是 dY 释放延迟，并增加 H1 队列依赖。

![ZB-H1：延迟 routed expert FC1 W](../assets/scheduling/01_H1_optimization.gif)

*ZB-H1 将 routed expert FC1 W 移入延迟 H1 slot。*

### PP Wgrad overlap + ZB-H1

两种队列调整共享同一计算资源，必须同时满足 ready、prefetch、send、receive 和 drain 依赖；收益和显存代价取决于具体调度。

![ZB-H1 与 PP Wgrad overlap](../assets/scheduling/02_H1_PP_overlap.gif)

*展示 D/W 拆分与延迟 expert FC1 W 的组合调度。*

### Deferred PP output deallocation

当后续工作已经 ready 时，延迟释放可以减少暴露的 forward-send 等待；代价是 output token 要保留到匹配的 send Work 完成。

![Deferred PP output deallocation](../assets/scheduling/03_DEFER_PP_DEALLOC.gif)

*将 output release 推迟到安全时点。*



## 约束

VPP 需要异步 PP 和 Mooncake backend。Deferred output deallocation 需要异步 VPP 以及 pp_deallocate_pipeline_outputs。FP8、serial grouped-GEMM 和不兼容的 module-compute-overlap 组合会被拒绝。EP overlap 当前不能与 PP Wgrad overlap、ZB-H1 或 deferred output deallocation 组合。

## 相关文档

- [Strategy memory optimization](../strategy.md#memory-optimization)
- [异步流水线通信](../strategy.md#async-pipeline-communication)
- [自定义流水线布局](../strategy.md#custom-pipeline-layout)
- [Fine-grained activation offload](../strategy.md#fine-grained-activation-offload-controls)
