# H1 实际执行器的范围与接口

此文件描述 `h1_execution.py` 的实现边界和验收接口。CPU 测试只检查接口与不变量；GPU 结果以独立运行目录为准。主脚本本身不会在导入时初始化 CUDA。

## 实际计算

默认使用 Qwen3-30B-A3B-Instruct-2507 的第 31–36 层（Python 层号 30–35）真实 BF16 权重。两张卡各保存每层 64 个静态连续分片专家，Attention、Norm、Router 复制。每个 chunk 依次执行官方 Transformers Qwen3MoeAttention、残差、Norm、实际 Router top-8、NCCL all-gather、该层原始 bank 的 vLLM BF16 fused_experts、NCCL reduce-scatter、残差。不同层不合成虚拟专家 bank。

输入 hidden 与 past KV 为固定随机种子的合成张量，不对应真实题目轨迹。默认使用实际 Router 输出，而不是把历史题目的路由套在合成 hidden 上。可选 `--routing historical` 只用于独立固定路由控制；它仍执行实际 Router，但 FFN 使用历史路由，输出不能称真实模型 block 的输出。

每 rank 一个 chunk 含 16 或 64 个 query token，batch 维为 1，四个 chunk。past 长度为统一 512 或 `[64,512,4096,16384]`；层深为统一六层或后缀 `[2,4,6,6]`。这是带 past 的 prefill block，不是单 token decode，也不是完整请求。当前 query 的 KV 写入实际计时，缓存只覆盖当前 chunk 槽位，重复测量不累积长度。mask 允许所有 past 加当前 chunk 下三角，避免 SDPA 普通上三角原点造成错误。

环境统一用现有 `.venv-vllm030`：PyTorch 2.13.0、Transformers 5.17.0、vLLM 0.30.0。未安装独立 flash-attn；Attention 走官方 HF SDPA，实际选中的 GPU kernel 需 trace 核对。显式 mask 下 HF 可能复制 KV heads，此成本不能代表原生 vLLM paged Attention。

## 调度与上游差异

官方 MaxUtil/defer 来自同目录 `h1_policies.py` 的 pinned 源码适配。比较默认、defer 2、defer 4，以及新写的轮转和剩余层数优先。最后两种只保证同一 minimum，不保证实际 RunSet 大小相同；官方 MaxUtil 允许选择更多 chunk。所有选择、ready 顺序、延后年龄保存在原始结果。

ready 顺序为上一轮未执行的 deferred chunks，再加执行后返回并完成新层 Attention/routing/dispatch 的 chunks。deferred chunk 不重做 Attention。进度策略只读取当前剩余层数、延后年龄和 chunk ID，不读取后续层路由。

执行器使用一条 compute stream、一条共享 NCCL comm stream。选中 chunk 逐个用原 bank 提交 FFN，并允许前一个 combine 与后一个 FFN 重叠。在线选择前，当前层 dispatch 完成且实际 assignment counts 已读回 CPU；等待、计数复制和选择都计入 block wall。此实现比上游完整多 stage pool 简化，没有重现其全部跨池 fast-forward、分离 expert-data stream、真实请求生命周期或服务批调度。结果应称“使用官方选择器的受控 block 执行”，不能称完整 EasyBalance 复现。

每个策略先合法在线 warmup 捕获实际决策，再运行相同决策的 replay。replay 保留真实 Attention、Router、FFN 和通信，但省去在线 count readback/选择，只能作为执行顺序诊断；不能拿 replay 当可部署净收益。两种模式分开记录。GPU event 完成时间仍含主机提交造成的 GPU 空隙，不能直接解释为纯算子执行时间。

## 结果与验收

`rank_0.json`、`rank_1.json` 保存每个 case/draw/repeat/method/mode 的 block wall、GPU event 间隔、各 chunk 最终残差完成时间、选择 CPU 时间、当前路由计数等待/复制时间和固定工作量。每个 draw 的第一测量轮保存逐层 Attention ready、dispatch、FFN、combine、residual event 时间线及延后年龄；其余轮保留功能依赖 events 和终点 events，不在每阶段添加额外计时节点。

每个 case/draw 的 warmup 保存实际本 rank 的逐层 token 路由和权重，以及参考最终 hidden。其他方法与测量轮必须通过同样的路由及权重核对，并报告最终 hidden 的 bitwise 一致和 BF16 容差；参考策略按冻结轮换顺序选取，参考不是另一个数学模型。每层还在计时外用直接 PyTorch FFN 计算独立核对局部 fused expert 实现。没有最终 LM head、完整答案或 greedy token 一致结论。

完成时间的 event 在最后一次 combine 被 compute stream 消费且最终 residual 已完成后记录，不使用 CPU 提交时间。跨 rank 汇总应取每卡相对本卡起点的对应 chunk 完成时间最大值；不要相减不同 GPU 的绝对时钟。阶段 combine 区间含排队等待，不能称纯网络耗时。

验收至少核对：两个 rank completion；每个方案所有 chunk 完成；Attention/FFN 次数等于深度和；每层实际路由与输出一致；无未来路由参与选择；正数 defer 组实际遵守上游选择规则；实际 RunSet 大小；online/replay 分列；所有失败/外部 GPU 冲突留存；独立输入 draw 而非重复 replay 作为统计样本。

## 运行接口

由根代理的 GPU guard 检查与监督，不在此自行启动。先小范围 smoke：

```bash
CUDA_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
  /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python \
  h1_execution.py --out results/h1_smoke_001 \
  --case-filter q16_kv_uniform_depth_uniform --draws 1 --repeats 1 --profile
```

正式默认包含八个 case、三个输入 draw、每方法五次测量与轮换顺序。`--max-seconds` 是 worker 自身上限，父 guard 仍须含加载/异常处理的硬超时；超时不自动扩容预算。新运行目录必须不存在。
