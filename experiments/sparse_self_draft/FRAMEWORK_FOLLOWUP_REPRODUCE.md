# 框架后续实验复现

工作目录：`/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/sparse_self_draft`。
结果目录：`results/framework_followup_20260930`。
环境、模型、原生 vLLM、DFlash 沿用 `LONG_ROADMAP_REPRODUCE.md`，未升级依赖。
先检查 GPU；以下 GPU 6 只是本轮使用的编号，不代表复现时仍空闲。

## 新名字重跑，不覆盖旧结果

```bash
FRAMEWORK_PY=/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python

"$FRAMEWORK_PY" framework_followup_run.py --name reproduce_original \
  --mode original --gpu 6 --per-domain 8 --repeats 3
"$FRAMEWORK_PY" framework_followup_run.py --name reproduce_attention \
  --mode candidate --attention-w8 --gpu 6 --per-domain 8 --repeats 3

"$FRAMEWORK_PY" framework_followup_analyze.py \
  --base reproduce_original --candidate reproduce_attention --out reproduce_comparison.json
```

`original` 使用原有全宽 W8 FFN/head、BF16 Q/K/V/O、K8；
`candidate --attention-w8` 仅额外量化草稿 Q/K/V/O 为 group128 W8。
原生 BF16 目标、K、mask、norm、attention、KV 精度及评分不变。

对照：`--mode native` 与 `--mode dflash`；二者不用新增 proposer。
长输出：添加 `--tokens 256`。
自然 EOS 开发质量回归：添加 `--quality`，固定旧 112 题、512 上限、旧解析器，
不使用 `--per-domain` 缩减。质量回归不作为性能证据或独立质量验收。

## 诊断与原始证据

`--mode profile` 使用新插桩 proposer；可加 `--attention-w8` 对候选插桩。
插桩包的 wall/GPU stream spans 都不是正式测速，sample_tokens 包含 proposal，
`.tolist()` 的 CPU 等待与草稿 GPU 执行重叠，不能把这些字段相加。

```bash
"$FRAMEWORK_PY" framework_followup_run.py --name reproduce_profile \
  --mode profile --gpu 6 --per-domain 2
"$FRAMEWORK_PY" framework_followup_analyze.py \
  --profile reproduce_profile --out reproduce_profile_summary.json
```

本轮实际固定顺序记录在 `confirmation_plan.json` / `regression_plan.json`。
每组 `_status.json` 保存命令、开始结束、GPU 编号、退出码、FOLLOWUP 环境；
对应 `.log` 保留编译、失败与异常。driver 每两秒检查同卡外部进程，出现冲突
只终止本实验进程组，不处理其他用户进程。不能并行启动两个测速进程。

每个目录的 `records.json` 保存性能 token 与到达时间；`records.jsonl` 保存
质量输出、EOS、解析结果。`proposer_bind.json` / `proposer_status.json` 记录
新增量化字节、显存与诊断阶段。新 helper 代码快照位于结果根的运行名前缀文件。

GPU1 `original_screen8` 受外来进程干扰，排除性能比较。W8 tile 微测为负结果，
`w8_micro.json` 和对应 kernel/micro 脚本保留，但正式候选未启用 `--w8-bo`。

CPU 回归测试：

```bash
CUDA_VISIBLE_DEVICES='' "$FRAMEWORK_PY" -m unittest -v test_framework_followup
```

三个测试检查 full/multi-token 路径不改动、prompt 中位数聚合、以及真实块间
停顿与平均 TPOT 的区别。它们不替代 GPU 端到端、采样分布或质量验证。
