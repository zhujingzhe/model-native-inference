# 复现

在本目录运行。现成解释器为 `../dual_gpu_pipeline/.venv-vllm030/bin/python`。

先检查实际空卡，物理编号不能盲目照抄。每次使用新的 out/status 名，原始记录不覆盖。官方仓库固定提交见协议，上游无需升级。

## CPU

```bash
CUDA_VISIBLE_DEVICES='' ../dual_gpu_pipeline/.venv-vllm030/bin/python -B -m unittest discover -s . -p 'test_h*.py' -v
```

## H1 多层实际计算

```bash
../dual_gpu_pipeline/.venv-vllm030/bin/python -B run_guard.py --gpus 3,7 --seconds 1200 --status results/h1_reproduction_status.json -- ../dual_gpu_pipeline/.venv-vllm030/bin/python -B -u h1_execution.py --out results/h1_reproduction --draws 3 --repeats 5 --max-seconds 1100
../dual_gpu_pipeline/.venv-vllm030/bin/python -B analyze_h1.py results/h1_reproduction --out results/h1_reproduction/analysis.json
```

调试先缩成 `--case-filter q16_kv_uniform_depth_uniform --draws 1 --repeats 1 --profile`，不要用冒烟的单次计时差当策略收益。完整层区间是零基30–35；mixed depth 执行该区间的 suffix，不是完整模型请求。

online 包括选择、路由统计同步；replay 使用合法 online warmup 的同一轨迹，仅用于隔离开销，不是可部署的预知调度。

## H2 实际 Attention 与权重迁移

```bash
../dual_gpu_pipeline/.venv-vllm030/bin/python -B run_guard.py --gpus 3,7 --seconds 1200 --status results/h2_reproduction_status.json -- ../dual_gpu_pipeline/.venv-vllm030/bin/python -B -u h2_overlap.py --out results/h2_reproduction --seed 8401 --repeats 9 --calibration-repeats 5 --margin-ms 0.02 --seconds 1100
../dual_gpu_pipeline/.venv-vllm030/bin/python -B analyze_h2.py results/h2_reproduction --out results/h2_reproduction/analysis.json
```

其余冻结 draw 为8402、8403，余量控制为8401/0.05ms，均使用新目录。技术冒烟使用两个形状、两次校准/重复，与正式矩阵区分。

实际的无内部时间戳确认复用8401原计划，不重新校准改变交换数：

```bash
../dual_gpu_pipeline/.venv-vllm030/bin/python -B run_guard.py --gpus 3,7 --seconds 1200 --status results/h2_minimal_reproduction_status.json -- ../dual_gpu_pipeline/.venv-vllm030/bin/python -B -u h2_fixed_plan_confirmation.py --source-run results/h2_reproduction --out results/h2_minimal_reproduction --seconds 1100
```

若直接给主脚本 `--timing-components minimal`，它仍会重新校准，不能替代上述严格固定计划确认。无内部计时只确认 stage/wall，不补造细分计时。正式合并统计：

```bash
../dual_gpu_pipeline/.venv-vllm030/bin/python -B h2_results_stats.py --runs results/h2_run_8401 results/h2_run_8402 results/h2_run_8403 results/h2_margin_05 results/h2_minimal_fixed --out results/h2_analysis_reproduction
```

H2 固定逻辑路由、固定候选交换前缀，未实现正收益 planner 或正常服务。`frozen_reference_guard` 是跨 shape 外推的压力对照，`paper_same_shape_guard` 才保留同 shape/profile/安全余量规则。

每次实际命令、选卡、进程状态及资源用量在对应 `*_status.json`。图捕获失败、中断、未完成配置都不拼接进成功结果。GPU 实验结束后确认本项目进程已退出，不停止其他用户进程。
