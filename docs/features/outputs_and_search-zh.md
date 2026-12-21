# 输出与搜索

<p align="center">
  <a href="outputs_and_search.md">English</a>|
  <a href="outputs_and_search-zh.md">中文版本</a>
</p>

SimuMax 可以输出 iteration time、分析式 throughput 和 MFU、资源分解、多流 trace、tensor memory snapshot 以及 strategy search 结果。

## 如何开启

使用 simulate() 生成事件仿真的 timing summary；需要分析式 throughput 或 MFU 时调用 analysis_cost()。需要 trace 和 snapshot 时显式开启：

~~~python
perf.simulate(
    "tmp/training_trace",
    trace=True,
    memory_snapshot=True,
    memory_viz_snapshot=True,
)
~~~

运行 examples/search_strategy_llama3_8b.py 可执行受限 strategy search。

## 各项输出

### Timing summary

timing summary 报告事件仿真的 iteration time、pipeline work、通信、等待、optimizer work 和修正项。分析式 throughput 和 MFU 由 analysis_cost() 提供。

### Multi-stream trace

记录算子顺序、stream 归属、异步通信、copy 和依赖边，区分真正 overlap 与仅提前排列的工作。Trace 本身不带来性能收益，而是用于解释收益来源。

### Tensor memory snapshot

记录 allocation、驻留、prefetch、reload 和 release。static model bytes、cached tensor、operator workspace 和 allocated peak 是不同指标，不能直接相加。

### Strategy search

在指定 microbatch、accumulation、parallel 或 strategy 字段上筛选候选并按目标排序。它可以找到相对更优配置，但不会替代校准和真实训练验证。

## 相对收益与比较方法

这些输出工具没有独立的 on/off 性能收益，价值在于解释关键路径、通信重叠、张量生命周期和显存峰值。对比时固定 model、system、calibration、global batch、parallel dimensions 和其它 strategy 字段，只改变一个 feature，然后同时查看 summary、trace 和 snapshot。

## 相关文档

- [教程](../tutorial.md)
- [示例](../../examples/README.md)
- [Strategy search](../../examples/search_strategy_llama3_8b.py)
