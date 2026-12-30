# 低成本草稿预测器探索

## 结论

当前单 token 双流方案的主要预测成本不是 LM Head，而是草稿路径重复执行的
Transformer 层。完整词表的 `norm + LM Head + argmax` 约为 0.73 ms，加入
softmax 约为 0.79 ms；执行前 20 层约为 15.21 ms。因此仅裁剪词表无法改变
pipeline 的盈亏关系。

未经早退训练的 Qwen3-8B 中间层不适合直接作为草稿模型。30 个项目提示词、
共 1440 个生成位置上的独立测试结果如下：

| 层数 | 前半模型成本 | 原始 Logit Lens 准确率 | 低秩 tuned lens 准确率 |
| ---: | ---: | ---: | ---: |
| 12 | 9.19 ms | 2.4% | 34.7% |
| 16 | 12.18 ms | 1.7% | 36.1% |
| 20 | 15.21 ms | 2.1% | 38.5% |
| 24 | 18.22 ms | 19.8% | 47.6% |

低秩 tuned lens 本身约 0.076 ms，加上完整 LM Head 和 top-2 约 0.81 ms。
第 24 层使用 logit margin 筛选时，可以在约 33.3% 的 token 覆盖率上达到约
80% 条件精度。这可以继续用于双 GPU 流水线研究，但当前准确率不足以支撑高效
的单 GPU、多 token 自推测。

## 建议顺序

1. **通用场景：独立小草稿模型。** 优先使用同 tokenizer、同模型家族的
   Qwen3-0.6B。它不需要修改 8B 权重，预测计算量远低于执行 12--24 个 8B
   层。使用 `benchmark_drafting.py` 的 `assistant` 模式验证真实接受率后再接入
   服务。
2. **输入依赖型任务：prompt lookup。** 它不运行预测模型，草稿成本接近零，
   适合摘要、文档问答、代码修改和重复结构输出。它必须按任务启用；开放式中文
   生成的本地实测为 0.958x，而 6 条短 QA 的中位数为 1.35x。
3. **需要单模型研究时：训练而不是继续调阈值。** LayerSkip 类型方案需要早退
   损失/层 dropout；EAGLE 或 Medusa 类型方案需要特征或多头蒸馏。普通模型的
   naive Logit Lens 即使置信度很高也会出现错误过置信。

## 基准命令

Prompt lookup：

```bash
DEVICE=cuda:0 DRAFT_STRATEGY=prompt_lookup MAX_NEW_TOKENS=64 ROUNDS=5 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python \
  benchmark_drafting.py
```

本地放置 Qwen3-0.6B 后：

```bash
DEVICE=cuda:0 DRAFT_STRATEGY=assistant \
  DRAFT_MODEL_PATH=/data1/workspace/jingzhe/models/Qwen3-0.6B \
  MAX_NEW_TOKENS=64 ROUNDS=5 \
  /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python \
  benchmark_drafting.py
```

基准始终使用 greedy decoding、预热、多轮交替顺序，并报告精确 token 是否一致。
BF16 下批量验证可能选择与逐 token 路径不同的近似并列 logit，因此即使算法上
无损，也必须保留实际的 `Exact token match` 检查。

## 参考方法

- [LayerSkip: early-exit training and self-speculative decoding](https://arxiv.org/abs/2404.16710)
- [EAGLE: low-cost feature drafting](https://arxiv.org/abs/2401.15077)
- [Medusa: multiple trained decoding heads](https://arxiv.org/abs/2401.10774)
- [Tuned Lens: affine translators for intermediate hidden states](https://arxiv.org/abs/2303.08112)
