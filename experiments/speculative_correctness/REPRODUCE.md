# 复现与范围

在本目录运行。Python：
`/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python`。
目标模型 `/data1/hf_models/Qwen3-8B`；旧实验目录只读，现有环境不升级。
GPU 编号仅为示例，启动前检查空闲卡。所有 `--name` 和 `--out` 必须使用新名字，
脚本拒绝覆盖原始运行目录。以下 `python` 指上述绝对路径。

## CPU 与小型复现

```bash
python -m unittest test_recovery -v
python run_guarded.py --name repeat_smoke --stage A --gpu 3 -- \
  python phase_a.py --out repeat_smoke --limit 2 --diagnostics 2
```

冒烟使用历史上已分歧的两条题，不能当独立质量验证。每题保留原 AR、原块验证、
仅输出头逐行、全部线性投影逐行的原始 token。仅两题不能通过完整 A 阶段门槛。

## 完整 A 与成本门槛

```bash
python run_guarded.py --name repeat_a --stage A --gpu 3 -- \
  python phase_a.py --out repeat_a --diagnostics 24
python run_guarded.py --name repeat_state --stage A --gpu 3 -- \
  python phase_a_state.py --out repeat_state --regression repeat_a
python run_guarded.py --name repeat_b --stage B --gpu 3 -- \
  python phase_b_cost.py --out repeat_b
python analyze_cost.py --run repeat_b
python check_evidence.py --state repeat_state --cost repeat_b
```

根目录 `stage_a_gate.json` / `stage_b_gate.json` 是最新运行门槛指针；各次运行
子目录内的 `summary.json` 和原始记录独立保存。复测会更新根指针和证据检查，
不覆盖旧运行目录。正式结论必须引用明确的运行名，不混用指针指向的不同复测。
`check_evidence.py` 校验的是 A 通过、B 因成本而停止的结果；若复测结果不同，
其断言失败应触发重新解释，不得删除失败样本凑成原结果。

## 中断与时序

`run_guarded.py` 每两秒检查同卡外部进程及阶段/总预算。发生干扰只终止自己的
进程组；加载、编译、失败运行也按进程占用墙钟保守计入 GPU 小时。

A 可在新的 `--out` 下指定 `--resume-from 原运行名`。仅复用正确性记录，
保守丢弃最后两条完整记录重跑；来源链写入 design。跨卡恢复的 A 时间不作为
正式性能证据。B 正式时间必须来自成功、无干扰的独占运行，不拼接 A 的时间。

## 实现边界

- `row_linears` 仅改变多 token 目标验证时 Linear 的调用形状，保留原始参数；
  单 token AR 和 prefill 不变。没有新增量化或注意力内核。
- LoRA 合并与装载接口、训练、全新终测、vLLM 接入，仅在 A/B 门槛通过后进入；
  若 B 停止，不将这些未执行工作描述为已经完成。
- 自然 EOS 实现在 `natural_generate`，在块内第一次已提交 EOS 处立即停止，
  不先生成上限长度再事后裁剪。当前 A 的六题上限为 256，仅是功能回归；
  不等于计划 D 的新题 2048-token 完整答案质量验收。
- B 对 50/75/87.5% 做同前缀保真与 GPU 成本剖析；正式端到端对照聚焦预先固定
  的 75% 恢复宽度。计算成本上限前，不展开被停止配置的完整答案质量评测。
- `profiles.json` 的 GPU spans 是独立插桩，原始三次墙钟时序在 `records.jsonl`；
  理想接受率成本模型不是已实现的部署速度，也不是通用不可能性证明。
