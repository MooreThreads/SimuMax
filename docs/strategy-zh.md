<p align="center">
  <a href="strategy.md">English</a>| 
  <a href="strategy-zh.md">中文版本</a> 
</p>

# Strategy 配置
SimuMax 依赖三个核心输入文件：`system`、`strategy`、`model`。`strategy` 文件定义训练运行时选择，例如 TP / PP / EP、总卡数、batch、recompute、VPP 等。

相关文档：

- [docs/README.md](./README.md)
- [model.md](./model.md)
- [system.md](./system.md)

strategy 是 SimuMax 和 Megatron 运行时语义最直接对齐的一层。若 real run 和 strategy 在 PP / EP / TP、sequence parallel、recompute、VPP 等设置上不一致，timing 和 memory 都可能明显漂移。

## 最快起步方式

除非非常特殊，否则不要从空文件开始写。

推荐路径：

1. 从 [configs/strategy](../configs/strategy) 复制最接近的已有 JSON。
2. 先把 `seq_len`、`micro_batch_size`、`micro_batch_num` 配成最简单的版本。
3. 先保证并行规模合法，再考虑 recompute 或 VPP。
4. 只有普通 PP 跑通后，再启用 `interleaving_size > 1`。

示例起点：

- dense TP/PP 基线：
  [configs/strategy/tp1_pp2_dp4_mbs1.json](../configs/strategy/tp1_pp2_dp4_mbs1.json)
- MoE EP 基线：
  [configs/strategy/ep8_pp1_dp8_mbs1.json](../configs/strategy/ep8_pp1_dp8_mbs1.json)

## 什么时候适合先做 search

如果你已经有一份接近的 strategy JSON，通常更推荐：

1. 先固定并行策略，搜索 `micro_batch_size` / `micro_batch_num`
2. 再围绕最近的已有配置，小范围搜索 `tp/pp`

公共入口可参考：

- [tutorial.md](./tutorial.md)
- [examples/search_strategy_llama3_8b.py](../examples/search_strategy_llama3_8b.py)

补充说明：

- `gmi_error` 是按卡预留的 GiB 级显存余量，用来粗略覆盖 NCCL buffer、
  allocator/runtime 开销，以及其他没有显式建模的组件
- 在新机器上第一次做 search 时，可以先用较保守的 `10`，之后再结合 real
  显存结果收紧

## 最小可用 strategy 示例

```json
{
    "seq_len": 4096,
    "micro_batch_size": 1,
    "micro_batch_num": 8,
    "dtype": "bf16",
    "world_size": 8,
    "tp_size": 1,
    "pp_size": 1,
    "ep_size": 1,
    "etp_size": 1,
    "enable_sequence_parallel": false,
    "interleaving_size": 1,
    "zero_state": 1,
    "enable_dropout": false,
    "use_flash_sdp": true,
    "enable_recompute": false,
    "mem_factor": 0.94
}
```

## 单机 8 卡的起步心智模型

先从最简单的开始：

1. dense 模型，不开 VPP，不开 recompute
2. `world_size=8`，`tp=1`，`pp=1`，`ep=1`，`cp=1`
3. 这时剩余的并行就是纯 data parallel

然后逐步增加复杂度：

1. 单层太大，再增大 `tp_size`
2. 整体模型太大，再增大 `pp_size`
3. 只有 MoE 模型才引入 `ep_size`
4. 只有普通 PP 跑通后，才引入 `interleaving_size > 1`

## 自定义 pipeline layout

`pipeline_model_parallel_layout` 用来建模 Megatron 的
`--pipeline-model-parallel-layout` 语义。它适合 embedding、decoder block、
MTP block、loss 不按默认 PP 切分放置的模型。

支持的 layout 字符：

- `E`：embedding
- `t`：decoder transformer layer
- `m`：MTP layer
- `e`：MTP embedding lookup，是 SimuMax 的建模扩展；将 lookup 和权重副本
  放在 MTP transformer 前面的 stage。
- `L`：主 LM head / loss stage。为了兼容旧行为，如果没有写 `M`，`L`
  也会计算 MTP auxiliary loss。
- `M`：只放 MTP auxiliary loss 的 stage。这是把 MTP loss 和主 LM loss
  拆开的实验性初版支持。

layout 用 `|` 分隔 stage。开启 VPP 时，SimuMax 按 Megatron 的
virtual-stage-major 顺序解释 layout。例如 `pp_size=4` 时，
`E|ttt|ttt||t|t|m|L` 表示 4 个 PP rank 上的 2 个 virtual stage。

MTP layout 遵循 Megatron 约束：

- layout 必须恰好包含一个 `E` 和一个 `L`
- `M` 是可选的，且最多只能出现一次
- `t` 的总数必须等于 `model.layer_num`
- `m` 的总数必须等于 `model.mtp_num_layers`
- 按 virtual-stage-major 顺序，decoder layer 必须在 MTP layer 之前
- 所有 MTP layer 必须放在同一个 virtual stage
- 如果写了 `M`，它必须放在 `m` 之后、`L` 之前

当 MTP 和 `L` 分在不同 stage 时，MTP stage 会把主 hidden state 以及每个
MTP depth 的 hidden state 一起发给 loss stage。若 `mtp_num_layers=D`，
则 `m` 到 `L` 的 PP payload 会按 `1 + D` 份 hidden-state sequence 建模。
启用 MTP 时，final layernorm 严格跟随 Megatron：它放在最后一个 decoder
layer 所在 stage，而不一定放在 loss stage。

实验性 split-loss 示例：

- `...|m|L`：MTP block 和 loss stage 分开；`L` 同时计算主 LM loss 和
  MTP auxiliary loss。
- `...|m|M|L`：MTP block、MTP auxiliary loss、主 LM loss 分别放在不同
  stage。

`M` 形式目前只是简单初版建模。额外的跨 stage tied lm-head 通信、optimizer
sharding 变化，以及 Megatron 运行时的全部边界情况还没有完整覆盖。

需要拆分 MTP embedding 时，可在所有 decoder layer 之后、`m` 的前一个 stage
放置一个 `e`，两者须位于同一 VPP round；也允许 `e` 与 `m` 同 stage。例如 PP32/VPP2：

```text
Et|(t|)*59te|m|M|L
```

此时 MTP embedding 位于 PP28/v1，MTP transformer 保持在 PP29/v1。
`E` 仍表示主模型输入 embedding；省略 `e` 保持原有行为。producer 发送主 hidden state
和各 MTP depth 的 embedding activation，FWD/BWD 的 PP 通信均计入增大的 payload。
embedding 后的 normalization 保留在 MTP layer。

权重、梯度和 optimizer 状态跟随 embedding producer，并对整个 stage 重新计算分片归属，不能搬移 DP 平均数；在 PP0 的其他
虚拟 chunk 上会复用输入 embedding 权重。embedding 梯度同步组也跟随实际持有副本的
stage 更新。`e` 是用于评估布局的 SimuMax 扩展，不是 Megatron launcher 可直接使用的
token；目前不支持非相邻 stage 或跨 VPP round 的拆分。

## 常用必填字段和常见默认

通常需要明确设置的字段：

- `seq_len`
- `micro_batch_size`
- `micro_batch_num`
- `world_size`
- `tp_size`
- `pp_size`
- `ep_size`
- `etp_size`
- `dtype`

很多用户一开始可以保持默认的字段：

- `zero_state`
- `enable_dropout`
- `mem_factor`
- 大多数 `use_fused_*`
- 大多数 recompute 子开关

## world_size / tp / pp / ep / dp 的关系

dense 场景下最常见的关系是：

- `dp = world_size / (tp * pp * cp)`

也就是说，dense 配置至少要满足：

- `world_size` 能被 `tp * pp * cp` 整除

MoE 场景还需要满足：

- `world_size % (ep * etp * pp) == 0`

实际建议是：

- 先把 dense 的 `tp/pp/cp` 配合法
- 再加入 `ep`
- 再检查模型侧 expert 相关整除，例如 `expert_num % ep == 0`

# 参数说明
## 基础训练参数
### seq_len
序列长度（token数量）
### micro_batch_size
微批次大小（单词每次前向传播处理的样本数）
### micro_batch_num
梯度累积的微批次数量
### dtype
计算数据类型（bf16表示半精度浮点数），默认为bf16
### fp8
是否使用fp8混合精度训练，默认为false
## 分布式策略
### world_size
总GPU数量（默认8）
### tp_size
张量并行大小（Tensor Parallelism），默认为1
### pp_size
流水线大小（Pipeline Parallelism），表示按层进行纵向切分，默认为1
### ep_size
专家大小（Expert Parallelism），仅用于MOE模型，默认为1
### etp_size
专家张量大小（Expert Tensor Parallelism），默认为1
### moe_dispatcher_policy
MoE token dispatch 使用 `"all2all"`。

### moe_router_dtype
路由概率的 dtype，默认 `"fp32"`，可选 `"fp16"` 或 `"bf16"`。

### enable_sequence_parallel
是否启用序列并行，默认为true，当tp_size > 1时生效
### num_layers_in_first_pipeline_stage & num_layers_in_last_pipeline_stage
控制第一个和最后一个Pipeline Parallel stage包含的层数，默认为None
### interleaving_size
虚拟 pipeline 大小。第一次起步时保持 `1` 即可。`interleaving_size > 1` 时，`pp_size` 也必须大于 `1`。
### zero_state
ZeRO优化配置，目前只支持zero0和1，默认为1

## 上下文并行（CP Preview）

使用 Transformer Engine A2A 时，将 `cp_size` 和 `te_version` 设为与训练一致，并设置
`cp_comm_type="a2a"`、`cp_attention_impl="transformer_engine"`。

[B200 v1.2 结果](b200/b200_release_v1.2_summary.md)提供 dense TE CP A2A 的
32K 和 128K 对照。

## 内存优化
### grad_reduce_in_bf16
梯度归约是否使用bf16，默认为false
### use_accm_weight
是否使用累加权重融合（减少临时变量）, 默认为true
### cache_groupgemm_col_fp8_inputs
是否缓存groupgemm的FP8输入，默认为false
### offload_groupgemm_col_inputs
是否卸载groupgemm的输入到CPU，默认为false

### split_gemm_backward

默认 `false`。在 simulator 中将支持的 GEMM backward 拆成相邻的 dgrad（D）
和 wgrad（W），分别计入已有的耗时和显存生命周期。用于验证拆分前后计算量守恒；
单独开启不会改变流水线顺序，也不会启用 FC1 W 延后。

### pp_overlap_wgrad

布尔值，默认 `false`。拆分已建模的 weight backward，将 W 放到本次 B 的 PP send 发起后、
下一次计算或 receive consumer 前执行。涵盖 attention、dense/shared/routed
FC1/FC2、router、LM/MTP projection，以及已有独立成本项的 norm/embedding W。
这是模型侧 D/W 拆分；实机 fused norm kernel 要暴露同样的窗口仍需实现支持。开启后使用异步 PP Work，即使 1F1B 控制组为同步通信；
不改写用户的 `pp_comm_async` 或局部 offload 标定配置。保留 previous-send join
和 forward output deallocation fence。

与 `wgrad_delay_schedule="zbh1"` 组合时，选中的 routed FC1 W 继续使用独立的
H1 slot，其余 W 在本次 B 后清空。普通 W 保留原 B 阶段 offload 回载，H1 FC1
保留按 W 顺序回载与预取。支持 BF16/FP16 eager GEMM、1F1B/VPP 和重计算；
拒绝 FP8、TP/module compute overlap、串行 grouped GEMM 和旧 grouped-input
offload。该全局参数不能通过 stage/chunk override 修改。

Perf 保守增加一份 chunk 的 X+dY。Simulator 将局部 X/dY 保留到 W 完成；
对于原来由其他算子保存输入的 GEMM，增加保守的 borrowed-X 驻留量。

四种配置独立比较：

| 模式 | `pp_overlap_wgrad` | `wgrad_delay_schedule` | `wgrad_delay_modules` |
|---|---|---|---|
| baseline | false | `none` | `[]` |
| 仅本次 W / PP overlap | true | `none` | `[]` |
| 仅 routed FC1 H1 | false | `zbh1` | `["expert_fc1"]` |
| 组合 | true | `zbh1` | `["expert_fc1"]` |

`split_gemm_backward` 可以保持 `false`：PP overlap 自动拆分所支持的 W，H1 自动
拆分选中的 FC1。同一个 W 只进入一个队列；普通 W 不跨 microbatch 积压。
PP1 不产生 PP overlap 加速。逻辑 X+dY 保留量也不能直接当作额外 GPU 峰值。

### wgrad_delay_schedule / wgrad_delay_modules

默认 `"none"` / `[]`。分别选择 W 的调度策略与需要延后的 Linear 语义模块名。
目前支持调度 `"zbh1"`，模块列表只支持 `["expert_fc1"]`；未知名称、重复名称和
尚未支持的模块均报错。名称与 offload 的模块角色保持一致，不是 `GroupLinearCol`
等类名，也不含 microbatch、layer 或 virtual chunk 编号。`expert_fc1` 只选 routed
expert FC1，包含 MTP 内的 routed FC1，不会选中 dense/shared FC1。
这两个参数均为全局配置，不能通过 stage/chunk override 修改。

关闭使用 `"none"` + `[]`；开启使用 `"zbh1"` + 非空支持列表，不完整组合报错。
默认只拆分选中模块的 D/W。额外开启 `split_gemm_backward` 会将其他受支持的 GEMM
也拆开，但未选中模块的 D/W 仍相邻执行，W 仍属于 B。

在 1F1B 或 cyclic VPP 下按 ZB-H1 延后 routed expert FC1 的 W，
包含 MTP 内的 routed FC1。FC2、dense/shared experts、router 的 W 仍属于 B。
此参数隐式拆分 FC1 backward，无需另开 `split_gemm_backward`。没有 pending-W
数量上限：PP rank r 在稳态保留 r 个旧 W group；一个 group 对应一个具体的
`(microbatch, virtual chunk)`，可以包含多个 FC1 GEMM。

与细粒度 `expert_fc1` offload 组合时，X 留在 CPU，按实际 W 顺序回载。
第一个 W 输入保留在 GPU；W_i 预取下一份 FC1 输入，消费时等待自己的 H2D。
随 delay 数量增长的是 dY，当前/预取/尾部保留 X
增加常数量 GPU 驻留；未 offload 的输入则需要同时积压 X 和 dY。

支持非 FP8 eager GEMM 以及已有的 recompute/offload 合法组合。Serial grouped
GEMM、TP/module compute overlap、旧 `offload_groupgemm_col_inputs` 组合显式拒绝。
这些 GEMM 调度参数都是全局参数，不能通过 stage/chunk override 修改。
H1 在 W 前提交 producer send，并保留 send Work 等待：开启输出伪释放时立即
等待本次 forward send；backward 在 W 前等待上一笔 send，本次 send 可与 W
重叠；尾部等待剩余 Work。recv 按 H1 依赖图预投递，并提前到独立 W 之前，
避免 cyclic VPP 依赖环，以及发送方因接收方执行 W 而无谓等待。
常规 1F1B 对照使用 `pp_comm_async=false` 时，H1 仍采用上述显式异步提交协议。

```json
{
    "wgrad_delay_schedule": "zbh1",
    "wgrad_delay_modules": ["expert_fc1"]
}
```

### defer_routed_expert_fc1_wgrad

默认 `false`。旧配置兼容开关：当新参数保持默认 `"none"` + `[]` 时，`true`
等价于 `"zbh1"` + `["expert_fc1"]`。可以同时填写完整且等价的新配置；不完整或
冲突组合报错。旧开关为 `false` 不会覆盖已开启的新配置。新配置建议使用上面的
schedule/list 接口。

### 细粒度 activation offload 参数

| 参数 | 默认值 | 含义与支持边界 |
|---|---|---|
| `fine_grained_activation_offloading` | `false` | 启用支持的 saved activation group；需要 module overlap 和 `offload` family。 |
| `enable_module_overlap` / `overlap_scope` / `overlap_families` | `false` / `"module"` / `[]` | 细粒度 offload 使用 `true`、`"module"`、`["offload"]`。 |
| `offload_modules` | `[]` | 选择 group 类型，如 `expert_fc1`、`moe_act`；名称不包含 MB/layer 身份。 |
| `min_offloaded_tensor_size` | `1048576` | 单位是元素数，等于阈值可 offload；尊重 tensor 的禁止 offload 标记。 |
| `enable_offload_timing_modeling` | `null` | 自动为支持的调度解析默认值；显式 `true` 要求 timing 支持。`false` 保留显存建模，copy 耗时为零。 |
| `enable_offload_timing_modeling_auto` | `null` | timing 自动解析的兼容标记，通常不手工设置。 |
| `export_offload_schedule_summary` | `false` | 模拟时导出 group/copy 调度摘要。 |
| `activation_offload_fraction` | `1.0` | 目前只支持 `1.0`，其他值报错。 |
| `delta_offload_bytes_across_pp_ranks` | `0` | 目前只支持 `0`，不建模 discovery 后的 PP offload 预算。 |
| `fine_grained_offloading_max_inflight_offloads` | `null` | 目前只支持 `null`，未建模每个 name 的 inflight 上限。 |

整层 MoE checkpoint 与内部 FC1/activation offload 冲突。Full/layer recompute、
FP8、CP 与细粒度 offload 的组合仍不支持。

## 重计算

将 `enable_recompute` 和 `megatron_recompute` 设为 `true`，即可按 Megatron
的 activation checkpoint 方式建模。`recompute_layer_num` 表示每个流水线
stage 或虚拟 chunk 内的本地层数。

### 选择性重计算

设置 `recompute_granularity="selective_recompute"`，并使用
`megatron_recompute_modules` 选择 checkpoint 模块。常用模块包括
`layernorm`、`mlp`、`mla_up_proj`、`moe_act`、`moe` 和 `shared_experts`。
`recompute_method` 留空。

```json
{
  "enable_recompute": true,
  "megatron_recompute": true,
  "recompute_granularity": "selective_recompute",
  "recompute_layer_num": 4,
  "megatron_recompute_modules": ["layernorm", "mlp"]
}
```

### 全量重计算

设置 `recompute_granularity="full_block"`，再通过 `recompute_method` 选择方式。
`uniform` 按指定层数分组，每组建立一个 checkpoint。`block` 对前面指定数量的
本地层逐层建立 checkpoint。`megatron_recompute_modules` 留空。

包含 MTP 的 stage 使用 full `uniform` 重计算时，必须设置
`recompute_layer_num=1`，更大的值会触发 `ValueError`。Full `block`
只对 decoder layer 做 checkpoint，MTP 不重计算。
详见 [MTP 实现](../simumax/core/transformer/mtp_module.py)。
下面的示例适用于不含 MTP 的 stage，每四层建立一个 checkpoint；
MTP stage 应将 `recompute_layer_num` 改为 `1`。

```json
{
  "enable_recompute": true,
  "megatron_recompute": true,
  "recompute_granularity": "full_block",
  "recompute_method": "uniform",
  "recompute_layer_num": 4
}
```

### Stage 与 chunk 覆盖

`stage_recompute_overrides` 使用 `pp_stage_N` 或 `pp_stage_N.vK` 指定 stage
或虚拟 chunk。例如，`{"pp_stage_0": {"enable_recompute": false}}` 会关闭
第一个 stage 的重计算。`stage_strategy_overrides` 使用相同的键配置可覆盖的
本地策略字段。

## 计算优化
### attention_sparse_ratio
注意力稀疏比例（0.0为密集注意力），默认为0.0
### use_flash_sdp
使用FlashAttention加速
### cross_entropy_loss_fusion
是否启用 SimuMax 里的 fused cross entropy，默认是 `false`。

与 Megatron 的对应关系：

- SimuMax strategy 字段：`cross_entropy_loss_fusion=true`
- 本仓库常用简称：`ce_fusion`
- 结果表里常见的 case 后缀：`_cef`

对 Megatron real run，这个简称对应同时开启：

- `--cross-entropy-loss-fusion`
- `--cross-entropy-fusion-impl te`

因此仓库里的 `ce_fusion` / `_cef` 可以理解为：

- `cross_entropy_loss_fusion=True`
- 使用 TE 的 fused CE 实现
### use_fused_*
各种融合内核优化
### enable_dropout
是否启用Dropout正则化，默认为false


## 网络策略
### tp_net, pp_net, dp_net等
`tp_net`、`pp_net` 和 `dp_net` 等字段默认为 `"auto"`，按拓扑和并行规模自动选择网络。
若需要指定网络，填写 system config 中 `networks` 下的对应名称。

## 其他

### DDP 同步

| 参数 | 默认值 | 含义 |
|---|---|---|
| `overlap_grad_reduce` | `true` | 使用梯度归约重叠策略。 |
| `ddp_bucket_size` | `null` | DDP bucket 大小，单位为参数元素数。`null` 表示每个 buffer group 使用一个 bucket。 |
| `ddp_pad_buckets_for_high_nccl_busbw` | `false` | 应用模型中的 DDP bucket 对齐策略。 |

### enable_straggler_model

默认 `true`，在 perf 和 simulator 中使用相同的机器级 pipeline 放大系数。
计算、重算、PP/层内通信及 offload 传输乘以该系数，等待由依赖自然决定；
DP 同步和 optimizer 的耗时不乘系数。比较基线耗时时可关闭。
simulator 会在 `simu_timing_summary.json` 记录系数及端到端耗时。

### straggler_base_factor

默认 `0.09`，对应原生 `STRAGGLER_BASE_FACTOR`。在 strategy JSON 中设置：

```json
{
  "enable_straggler_model": true,
  "straggler_base_factor": 0.038910060
}
```

该值是公式中的基础系数 `c`，不是最终倍率 `r`：
`r = 1 + c * log2(n)/(log2(n)+1) * sqrt(log2(n))`，
其中 `n = min(ceil(world_size/num_per_node), dp_size, edp_size)`。
例如 `n=40` 时，默认值产生倍率 `1.174782`，上述示例产生约 `1.075564`。
要求有限且非负；设为 `0` 时倍率为 `1`，`n<=1` 或关闭
`enable_straggler_model` 时也不放大。关闭开关后的 on-reference 使用配置中的系数。
该配置对 perf、simulator 和搜索候选统一生效，旧配置不填此项仍使用 `0.09`。
Python 可直接设置 `strategy.straggler_base_factor`，无需修改模块全局常量。

### dispatch_probs
Megatron-LM 相关参数，用来决定 MoE 里 probs 的归属口径。

- Megatron-LM 0.14 及之后：用 `dispatch_probs=True`
- Megatron-LM 0.12 及更早：用 `dispatch_probs=False`

如果是中间过渡版本或本地 patch 版本，先确认实际走到的 MoE 路径，再决定这个开关。
### mem_factor
默认 `0.94`。用已分配显存峰值估算除以 `mem_factor`，得到预留显存的粗略估算。
接近单卡容量时，用目标硬件上的分配器和运行时开销实测确认余量。

## 异步流水线通信

启用 VPP 时，设置 `pp_comm_async=True` 和 `pp_backend="mooncake"`。由显式
pipeline layout 推导出多个虚拟 chunk 时也一样。同步 PP 只支持单个虚拟 chunk。
Async VPP 支持已覆盖配置下的细粒度 activation offload。单个虚拟 chunk 的
async PP 仍不支持 offload timing。

`pp_comm_async: true`（现有默认值）现在同时作用于 `analysis_cost()` 和
`simulate()`，包括 VPP。四条独立逻辑 stream 表达端点的 FIFO 顺序：
`pp_send_next`、`pp_recv_prev`、`pp_send_prev`、`pp_recv_next`。
发送依赖本地生产者完成；接收可以提前发起；计算在 Megatron VPP 对应位置
等待 receive Work 和 send Work。
这些是传输调度抽象，不表示 Mooncake 真实后端恰好有四条 GPU stream。

Async VPP 在 forward 后发起 activation 发送。perf 使用粗粒度阶段耗时回放，
通过 `export_pp_schedule_trace()` 导出流水线调度 trace。
要查看逐事件的依赖，调用 `simulate(..., trace=True)`。

通信耗时由 `pp_net` 和 `pp_backend` 决定。跨节点 NCCL（默认后端）使用
`networks.inter_node.op.p2p`，Mooncake 使用 `networks.inter_node.op.mooncake_pp`；
节点内两者均使用 `p2p`。不额外模拟 PP 各队列之间、PP 与 TP/EP
之间的带宽抢占，也不增加 SM 干扰、Mooncake credit/chunk 协议、staging
buffer 显存或 CPU 提交开销。VPP 遵循 Megatron 的分组约束：
`pp_size <= microbatch_group_size_per_vp_stage <= micro_batch_num`；尾组必须
为空或至少包含 `pp_size` 个 microbatch。支持合法的小 MBC，包含部分 rank
全部 forward 均位于 warmup 的情形。原有 async activation-offload timing
限制继续生效。

VPP 选项（默认均为 `true`）：

- `pp_overlap_p2p_comm_warmup_flush`：warmup/cooldown 使用异步预取；关闭后
  这两个阶段使用 blocking P2P join，steady 阶段仍然异步。
- `pp_deallocate_pipeline_outputs`：对齐 Megatron 在伪释放输出前立即等待
  forward send Work 的行为。关闭后，在提交下一次 send 后等待上一次 send。
  此选项控制调度中的 wait，不额外建模传输 staging-buffer 显存。

`pp_defer_output_deallocation` 默认关闭。开启后将 forward send 的等待和输出释放推迟到
下一次本地 forward 发起通信之后。若对应 backward 先到，则在 backward 前等待发送完成并
释放输出。要求 async VPP、
Mooncake 和 `pp_deallocate_pipeline_outputs=True`。可与 FC1 H1、PP W overlap
组合，EP overlap 组合会被拒绝。
