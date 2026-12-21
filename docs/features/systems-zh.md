# 系统与慢卡建模

<p align="center">
  <a href="systems.md">English</a>|
  <a href="systems-zh.md">中文版本</a>
</p>

system 配置描述加速器计算、显存、算子效率和通信链路。SimuMax 可以使用内置 system，也可以为新平台提供自定义描述，并将相同假设用于性能估计、仿真、trace 和搜索。

## 如何开启

在 system JSON 中配置硬件和校准参数，在 strategy JSON 中配置慢卡修正：

~~~json
{
  "enable_straggler_model": true,
  "straggler_base_factor": 0.09
}
~~~

使用机器测量流程补充缺失的算子和通信效率，再将校准值写入 system JSON。比较两个 strategy 时固定同一个 system 文件。

## 建模内容

system 文件包含平台信息、计算与显存行为、算子效率、节点内外网络，以及 TP、PP、DP、EP 的网络选择。pp_backend 和网络配置决定 PP 通信成本。缺失校准仍可用于调度和显存检查，但计时结论必须说明覆盖范围。

## 慢卡行为

straggler 模型对受支持的计算、recompute、PP/layer 通信和 offload 传输施加机器级修正。依赖等待根据修正后的 lane 时间戳计算，DP 同步和 optimizer 开销不会被再次独立放大。设置系数为 0 或关闭开关可得到无慢卡基线。

## 相对收益与约束

校准改善绝对计时和 对比的可信度。慢卡建模可暴露长尾机器对关键路径的影响，但不会复现所有 host、网络或运行时故障，也没有通用固定的性能下降比例。比较优化时固定 system、校准参数和 straggler 设置。

## 相关文档

- [System 配置](../system.md)
- [机器测量](../../simu_tools/efficency_test/README.md)
- [网络策略](../strategy.md#network-strategy)
- [Straggler 配置](../strategy.md#enable_straggler_model)
