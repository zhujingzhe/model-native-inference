# 复现说明

工作目录：`/data1/workspace/jingzhe/LLM/LLM-view/verification_efficiency_20261002`

Python：`/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python`
模型：`/data1/hf_models/Qwen3-8B`。沿用环境，不安装或升级包。
原 `task_neuron_recovery_20261001`、`task_neuron_specialization_20261001`、
`sparse_draft_probe` 是只读代码/掩码/历史数据依赖。

以下命令中的 GPU 3 必须事先空闲；守护进程检测同卡其他计算进程后只停止
自己的子进程组。每个 `--name`、`--out` 都必须是未存在的新名字，否则拒绝覆盖。
命令可在此目录执行；将 `PY` 设置为上面的绝对 Python 路径：

```bash
PY=/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python
$PY guard.py --name micro --gpu 3 -- $PY micro.py --out micro
$PY guard.py --name layout --gpu 3 -- $PY layout.py --out layout
$PY guard.py --name streams --gpu 3 -- $PY micro.py --out streams --streams
$PY guard.py --name real_screen --gpu 3 -- $PY real_screen.py --out real_screen --streams
$PY guard.py --name profile_ops --gpu 3 -- $PY profile_ops.py --out profile_ops
$PY guard.py --name lt_screen --gpu 3 -- $PY lt_screen.py --out lt_screen
$PY guard.py --name real_lt --gpu 3 -- $PY real_screen.py --out real_lt --lt
$PY guard.py --name regression --gpu 3 -- $PY regression.py --out regression
$PY guard.py --name state --gpu 3 -- $PY state.py --out state
$PY guard.py --name perf64 --gpu 3 -- $PY performance.py --out perf64 --tokens 64
$PY analyze.py --run perf64
$PY guard.py --name perf256 --gpu 3 -- $PY performance.py --out perf256 --tokens 256
$PY analyze.py --run perf256
$PY guard.py --name cost_gate --gpu 3 -- $PY cost_gate.py --out cost_gate
$PY check_results.py
CUDA_VISIBLE_DEVICES='' $PY -m unittest test_projections -v
CUDA_VISIBLE_DEVICES='' $PY -m unittest discover -s ../task_neuron_recovery_20261001 -p test_recovery.py -v
```

这些命令对应本轮实际执行接口；完成状态看 `runs/*_status.json` 中的
`ended/exit_code`、每项原始结果和最终报告。证据检查只读取已有 GPU 结果并
重跑 CPU 测试，不会重新启动 GPU 实验。

## 冻结和路径

`selective_lt` 固定读取 `results/lt_screen/chosen.json`。回归后正式性能还读取
`results/regression/summary.json` 并检查 96 条 AR 匹配及零分歧。改变运行名不会
自动更换这些冻结来源；另起算法筛选应明确修改依赖到新实验副本，不能覆盖已有结果。

`lt_ops.py` 使用当前进程实际加载的 `libcublasLt.so.13`。opaque 算法描述符只
在相同库版本/硬件上复用。本轮由 cuBLASLt 自身启发式生成，不硬猜算法编号，
也未使用测试答案选择算法。版本/硬件/模型变化时必须重新微测和回归。

## 计量和解读

- 微测和真实前缀测试的 CUDA Event 时间只解释组件成本；不是端到端 speedup。
- 正式固定长度忽略 EOS：P 是 prefill 加首 token，D 是剩余 n-1 token，
  P+D 单独按请求总耗时汇总。没有插入 profiler 或逐层输出拷贝。
- 每题三次先取中位数；按题 10,000 次配对 bootstrap，数学/代码分别报告，
  汇总两类等权。64/256 不混在一起。
- 原快速全宽 W8 可能与 AR 不同，保留为性能对照，不称其严格无损。
- 自然 EOS 输出单列，最多2048；截断单列。历史6题不是独立质量测评，
  不足以证明任务非劣界限。
- `budget.json` 是已结束/最近更新运行的账目；正在运行时查对应进程和起始时间。
  首批上限4 GPU小时，既往0.575 GPU小时另列，二者不重复计费。
