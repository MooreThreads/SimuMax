# 并行策略

<p align="center">
  <a href="parallelism.md">English</a>|
  <a href="parallelism-zh.md">中文版本</a>
</p>

SimuMax 通过 strategy 配置建模 tensor、data、pipeline、expert、sequence 和 ZeRO-1 并行。Context Parallelism 目前属于 Preview。并行维度会影响通信组、单卡工作量、通信载荷、流水线空泡和张量驻留。

## 如何开启

在 strategy JSON 中配置并行维度：

~~~json
{
  "world_size": 8,
  "tp_size": 1,
  "pp_size": 2,
  "ep_size": 1,
  "etp_size": 1,
  "enable_sequence_parallel": false,
  "zero_state": 1
}
~~~

架构放在 model JSON，硬件和链路校准放在 system JSON。单 chunk PP 验证通过后再增加 interleaving_size；自定义 stage/chunk 使用 pipeline_model_parallel_layout。

## 建模行为

SimuMax 根据 world_size 和并行维度推导 DP、TP、PP、EP、ETP 以及 sequence-parallel group。Dense 配置需要满足整除关系，MoE 还需要满足 expert 和 ETP 约束。EP 会改变 expert 归属、token dispatch、分组计算和 dispatch/combine 通信。

TP 拆分矩阵和 attention 计算，SP 在 TP 大于 1 时改变激活的本地维度，PP 产生 stage 间传输以及 warmup、steady-state、cooldown。micro_batch_num 会影响空泡、重叠机会和激活驻留。首尾 stage 层数和 interleaving_size 会改变 stage 工作量与 virtual chunk 顺序。

## ZeRO 与 Context Parallelism

zero_state 当前建模受支持的 ZeRO-0 和 ZeRO-1。ZeRO 会改变参数、梯度和优化器状态归属，应与 optimizer 和 shard layout 一起比较。

Context Parallelism Preview 需要匹配 cp_size、cp_comm_type 和 attention 实现。内部验证还会检查 saved-output 生命周期和通信假设。

## 相对收益与约束

更大的并行维度可能降低单卡计算或显存，同时增加 collective、dispatch 或 PP 通信。更多 PP stage 可能增加空泡，更多 virtual chunk 可能改善调度但引入额外依赖。没有通用固定收益比例，应观察 per-rank 工作量、通信时间、stage timeline 和显存峰值。

## 相关文档

- [分布式策略](../strategy.md#distributed-strategy)
- [自定义流水线布局](../strategy.md#custom-pipeline-layout)
- [异步流水线通信](../strategy.md#async-pipeline-communication)
- [Context Parallelism Preview](../strategy.md#context-parallelism-preview)
