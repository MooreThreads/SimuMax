# 优化器与分片

<p align="center">
  <a href="optimizers_and_sharding.md">English</a>|
  <a href="optimizers_and_sharding-zh.md">中文版本</a>
</p>

SimuMax 建模 Adam、Muon、Muon expert distributed optimizer，以及参数和优化器状态的 shard layout。梯度同步、优化器计算和参数同步被拆分建模。

## 如何开启

所有 optimizer 和 sharding 控制都在 strategy JSON 中：

Adam：

~~~json
{
  "optimizer": "adam",
  "zero_state": 1
}
~~~

使用常驻 layer-wise 参数布局的 Muon：

~~~json
{
  "optimizer": "muon",
  "megatron_version": "0.19",
  "zero_state": 1,
  "use_layer_wise_param_layout": true
}
~~~

使用 expert distributed optimizer 的 Muon：

~~~json
{
  "optimizer": "muon",
  "megatron_version": "0.19",
  "zero_state": 1,
  "use_layer_wise_param_layout": false,
  "fully_reshardable": true,
  "overlap_grad_reduce": false,
  "expert_dist_opt": true,
  "adam_param_distopt": true
}
~~~


通过 optimizer 字段选择 adam 或 muon。expert_dist_opt 只应在受支持的 expert data-parallel 配置中开启。上面的两个 dist-opt 选项要求 legacy Muon 布局，因此应关闭 use_layer_wise_param_layout，设置 zero_state 至少为 1，并关闭梯度归约重叠。fully_reshardable 选择兼容的 checkpoint 格式；adam_param_distopt 选择 legacy Muon 下的 byte-sharded Adam fallback。

## 建模行为

Adam 使用分布式 optimizer-state shard 更新所拥有的参数；Muon 对所拥有的矩阵执行 Newton-Schulz 更新，对不适用 Muon 的参数使用 Adam fallback。

expert dist-opt 先将 expert 梯度 RS 到 owner-major 布局，在负责更新的 EDP rank 上执行 optimizer update，再通过参数 AG 回到参与 rank。通信仍包含 RS 和 AG，不能简化成一次 collective。

legacy Muon 使用离散参数的 whole-parameter ping-pong ownership。layer-wise layout 预先建立参数 bucket 并按大小平衡。常驻参数 buffer 让 optimizer 和 gather view 直接使用稳定存储；legacy 路径可能需要临时连续 buffer，再写回原离散参数。

## 各项特性与相对收益

### Adam

Adam 分片主要降低单卡 optimizer-state 显存。时间收益取决于 bucket、同步策略和网络校准，没有通用固定比例。

### Muon

Muon 将梯度同步、Muon/Adam 计算和参数 AG 分开建模，可以区分收益来自通信、optimizer 计算还是参数同步。

### Expert distributed optimizer

expert dist-opt 可以减少重复的 expert optimizer 工作，并将更新责任集中到 owner rank。收益取决于 expert size、EDP size 和 owner balance。

### Layer-wise 参数布局与 shard 算法

预计算 layout 通过持久参数 buffer 减少重复创建大型连续临时 buffer，按大小平衡 ownership 可以降低慢 owner 影响。

### Adam fallback parameter dist-opt

这是 legacy Muon 下的兼容路径，改变 fallback 参数和 optimizer 状态归属与显存统计，但不改变外围 FWD/BWD 和 offload 调度。应同时比较临时 buffer 驻留、RS/AG 和 optimizer time。

收益取决于模型规模、并行度、参数大小和通信校准，不存在适用于所有模型的固定比例。

## 相关文档

- [Strategy 配置](../strategy.md)
- [分布式策略](../strategy.md#distributed-strategy)
- [基础训练参数](../strategy.md#basic-training-parameters)
