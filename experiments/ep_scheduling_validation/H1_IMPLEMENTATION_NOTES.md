# H1：官方策略与真实执行适配边界

核对日期：2026-10-24。此文件记录源码核对、CPU 策略测试和实现接口；GPU 测量及 H1 是否成立以正式运行报告为准。没有将 CPU 选择器测试当作服务性能验证。

## 上游版本

源码位于 [upstream/EasyInfra](upstream/EasyInfra/)，来自 [官方仓库](https://github.com/yize-wu/EasyInfra)，固定提交 `6327f7bf24086547de8f622f2a00fd763024b3e9`（2026-08-16 16:09:33 UTC，`update readme`）。浅克隆大小约 3.6 MB，保留 Apache-2.0 许可证，未修改上游工作树。未下载模型或升级环境。

## 原引擎在当前环境不能直接运行

当前沿用 `../dual_gpu_pipeline/.venv-vllm030/bin/python`：Python 3.11.15、torch 2.13.0、Transformers 5.17.0、vLLM 0.30.0、Triton 3.7.1。官方 `envs/easybalance.yml` 则声明 Python 3.14.6、Transformers 4.57.3、accelerate 1.12.0。

只读检查得到以下具体阻断：

- 103 个 Python 文件中，`run_easybalance.py:154` 和 `easyinfra/models/distributed/workers.py:260` 使用新版本 Python 才支持的同引号 f-string。Python 3.11 AST 检查均报错；实际 import `DistributedInferenceEngine` 在 `workers.py:260` 报 `SyntaxError: f-string: unmatched '['`。
- `easyinfra/modeling_utils/auto.py` 的首条 import 引用当前 Transformers 不再提供的约 20 个导出项，包括 `download_url`、`no_init_weights`、`dispatch_model` 等。其后还直接 import `accelerate`，当前环境未安装。更改两处引号不足以恢复整套装载器。
- 公开 driver 默认 `MOE_IMPL=cutlass`。`easyinfra/__init__.py` 从外部目录加载自定义 `.so`，并要求 `torch.ops.ops.cutlass_grouped_gemm_single`；`aten` 模式同样依赖自定义 `aten_grouped_gemm_single`。当前环境两个 op 均不存在，仓库内无编译源码、`.so` 或错误消息提到的 `install.sh`。
- 默认 Attention backend 为 SDPA，因此缺少 `flash_attn` 不是这条路径的必要阻断。该版本 `flash_attention2.py` 中的类仅为占位实现。不要为了跑通原型自行安装 FlashAttention 或变更现有环境。

因此本轮适合复用当前 HF 的真实 Qwen3 MoE Attention、归一化和 RoPE，以及已有 vLLM expert 后端。必须标明这是一套执行适配，不能称官方 EasyInfra 完整服务已经复现。若使用真实权重、合成 hidden/KV 和固定路由，也只能支持受控 block 级机制结论。

## 官方调度语义

固定版本的精确入口：

| 位置 | 行为 |
|---|---|
| `schedule/scheduler.py:MoeLayerScheduler.update_chunks`，178 行起 | 对一个既定 chunk 集合建立 Attention、routing、shared expert、compute/combine、epilogue 阶段池。 |
| `MoeLayerScheduler.run`，303 行起 | 先推进上轮 active chunks 的新层 Attention/routing/dispatch，再将原 deferred chunks 与新 ready chunks 交给选择器。 |
| `schedule/cross_layer_balancer.py:sync_decide_which_run`，246 行起 | 执行 `enumerate_max_util` 等同步策略。ready 数量不超过 `num_min_run_chunks` 时按原顺序全部执行。 |
| `_prepare_mask`，413 行起；`_enumerate_max_util`，474 行起 | 按递增二进制 mask 枚举大小至少为 minimum 的子集；最大化合计 rank token counts 的 `sum / max`，同分取第一个 mask。minimum 是下界，不是必须恰好运行的数量。 |
| `sync_decide_which_run`，333 行起 | 已有正数 defer cap：选择后把达到上限的 chunk 强制追加，再将曾延后的已选 chunks 放到其他已选 chunks 前面。 |
| `finalize_each_step`，100 行起 | 被选 age 清零，未选 ready age 加一。age 的单位是调度轮数。公开 driver 将 cap 设置为零，即关闭。 |

适配时须保留：

1. Ready 顺序为“上轮未执行的 deferred chunks”在前，“上轮 active、这轮刚完成新层准备的 chunks”在后。同分选择依赖此顺序。
2. Deferred chunk 已完成当前层 Attention/routing/dispatch，等待 FFN；下一轮不得再次执行该层 Attention、再次更新 KV 或重复 dispatch。
3. 每个 chunk 内的层顺序及 KV 位置保持不变，不能预先使用未计算层的路由作在线决策。
4. 官方 executor 按选中 chunk 依次调用各自 `run_compute()`；没有把不同层专家拼成虚拟 expert bank 后一次 grouped GEMM。适配应保留每层原 bank，避免 padding/bank 大小变化混淆。
5. 官方可重叠 compute/communication，或者先提交所有 compute 再提交 combine。若本轮适配使用串行 NCCL collectives、无该重叠机制，应明确这一差别及其结论限制。
6. 枚举 mask 在固定 batch 初始化时准备。适配器也缓存 mask，ready 数量下降时复用，不把反复建立 mask 作为算法固有成本。

## 已提供的 CPU/GPU 调度接口

[h1_policies.py](h1_policies.py) 用 AST 从固定上游文件加载原 `MoeCrossLayerBalancer` 类、原 mask 与选择函数、原 helper 和 age 更新函数体，绕开无关模型引擎导入。未复制改写 MaxUtil 算法。设备和 stream 建立由适配层连接；CPU 默认不初始化 CUDA。特别地，torch 2.13 的 `torch.cuda.stream(None)` 在 CUDA 可见时仍会查询当前设备，故 CPU 适配使用局部 torch 代理将该 context 接到 `nullcontext`，不修改全局 torch，也不改选择函数。

```python
from h1_policies import OfficialMaxUtilPolicy

policy = OfficialMaxUtilPolicy(min_run_chunks=2, max_deferred_steps=0)
selected = policy.select(
    [chunk["counts"] for chunk in ready],
    [chunk["defer_age"] for chunk in ready],
)
updated_ages = policy.last_deferred_steps
selected_chunk_ids = [ready[i]["id"] for i in selected]
```

`counts` 的形状为 `[ready_chunk, EP_rank]`，来自当前已完成的路由。设置 `max_deferred_steps=2/4` 即官方已有 defer2/defer4 对照。`run_all(counts)` 返回全部 ready 下标。`next_deferred_steps(ages, selected)` 提供同样的显式状态更新；不要与 `last_deferred_steps` 再次叠加更新。

本次测试只验证 CPU 路径；`device='cuda:N'` 未启动 GPU 验证，不据此宣称 GPU 选择器已经验证。在真实测量中，CPU/GPU count 传输、策略决策、同步和新策略额外读取的元数据均应纳入墙钟成本。AST 装载和策略构造可以在模型初始化时完成。

## 已完成的验证

运行命令：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
../dual_gpu_pipeline/.venv-vllm030/bin/python -B -m unittest -v test_h1_policies
```

测试覆盖：同分 mask 顺序、minimum 下界、defer cap 关闭/开启、强制追加及已延后优先顺序、连续等待到上限、剩余 chunk 较少时全执行、空输入和无效计数，以及 128 个固定随机小状态与独立穷举 oracle 对照。CPU 路径检查 `torch.cuda.is_initialized()` 前后均为 false。

这些测试证明适配选择与既定官方语义对齐。它们不证明任何请求的延迟改善，也不替代真实多层执行、KV 不变量和输出回归。
