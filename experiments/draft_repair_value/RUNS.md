# T02 执行记录

2026-12-30，北京时间。原始脚本、旧试验和旧权重只读。本轮用户授权为寻找空闲 GPU 判断首次拒绝修复的研究价值。使用当前节点可见的 H100，先确认没有其他计算进程、显存使用不超过 256 MiB、利用率不超过 3%。按 UUID 绑定单卡，监测到其他进程就结束本轮子进程。下表的秒数为守护程序保守计入的 GPU 预算，空等和纯 CPU 计算除外。新检查独立于 C02–C04 的历史预算。

| 运行 | 范围 | 结果 | 计入 GPU 秒 |
|---|---|---|---:|
| [run_001](results/run_001/end.json) | 0 号卡，首次启动 | 检查后其他进程进入，本轮尚未在 GPU 进程表出现，主动退出 | 3.38 |
| [run_002](results/run_002/historical.json) | 旧 8 题插桩、旧 16 题轮数 | CPU 复算，合并状态假设下的有条件上限 | 0 |
| [run_003](results/run_003/end.json) | 0 号卡，第二次启动 | 再次遇到其他进程，初始化前退出 | 3.61 |
| [run_004](results/run_004/) | 旧目标序列上的 CPU 近似窗口 | 原始预测有效。初版评分未计 K8 奖励 token，已[标为无效](results/run_004/STATUS.md) | 0 |
| [run_005](results/run_005/end.json) | 5 号卡，等待至少 20 秒空闲 | 模块导入期间其他进程进入，主动退出 | 7.33 |
| [run_006](results/run_006/analysis.json) | CPU 更正评分 | 在 run_004 的预测上补齐奖励 token，未重复执行模型 | 0 |
| [run_007](results/run_007/end.json) | 0 号卡，02:23:46 至 02:33:43 | 正式采集、静态计时与状态检查全部完成，独立运行 | 597.32 |
| [run_008](results/run_008/end.json) | 5 号卡，02:39:55 至 02:41:48 | 其他作业进入后退出。完成 4 题共 48 条可核对重放，原样保留，全部排除出正式计时 | 112.32 |
| [run_009](results/run_009/end.json) | 6 号卡，02:43:04 至 02:46:43 | 从头重放全部 16 题，4 种路径各 3 遍，共 192 条。与 0 号卡采集的路径逐轮一致 | 218.83 |

按未舍入值合计 942.805 秒，0.2618903 GPU 小时。包括中断，全部时间段互不重叠。run_007 与 run_009 的 PyTorch 显存分配峰值分别约 32.20、31.98 GiB。见[汇总与全量回读](results/run_007/analysis/readback.json)及各进程的释放记录 [001](results/run_001/release.json)、[003](results/run_003/release.json)、[005](results/run_005/release.json)、[007](results/run_007/release.json)、[008](results/run_008/release.json)、[009](results/run_009/release.json)。

## 启动方式和代码版本

- 早期仅在连续两次空闲检查后启动，见[最初版本](results/sources/guard_initial.py)。短间隙里两次遇到冲突后，改为[连续至少 20 秒](results/sources/guard_20sec.py)再导入依赖。仍在 GPU 初始化前出现其他进程。
- 之后用 [guard.py](guard.py) 的 `--prepare` 选项先在 CPU 上导入 PyTorch。首次空闲后按 UUID 约束子进程，父进程等 3 秒后再次检查，收到允许信号后子进程做第三次独立检查。任何检查失败都不初始化 CUDA。主实验有[三次检查记录](results/run_007/analysis/readback.json)、[节点采样](results/run_007/availability.jsonl)、[启动前复核](results/run_007/before_cuda.json)和[日志](results/run_007/cpu_prepare.log)。正式重放也有[节点采样](results/run_009/availability.jsonl)、[启动前复核](results/run_009/before_cuda.json)和[日志](results/run_009/cpu_prepare.log)。
- [采集命令和指纹](results/run_007/invocation.json)、[重放命令和指纹](results/run_009/invocation.json)与[分析版本](results/run_007/analysis/metadata.json)分别保存。主实验和重放均为本机 local_exact 目标验证，重新筛选后两次使用相同的 cuBLASLt 算法。未发生 q1 目标权重替换。各题未跨进程拼接。
- CPU 第一版[计分代码](results/sources/cpu_analysis_initial.py)与错误结果保留在案。修正仅涉及 CPU 计算使用的目标长度，详见[更正说明](results/run_004/STATUS.md)。[CPU 补充](CPU_FINDINGS.md)采用修正后的结果。
- [事前约定](PROTOCOL.md)的主数据、预算和指标没有根据结果更改。判定之后增加了同卡重放的相同路径计时波动、逐处重算解释，以及固定类别 K8 每修一次更新选取路径的事后对照。它们不进入主筛选。未触碰独立留出，未进行后续训练。

最终核验包含原始转移记录的交叉回读、预算和路径复算、重放的逐轮交付检查，以及 10 项 CPU 单元测试。见[完成记录与脚本指纹](COMPLETION.json)及[测试输出](results/run_007/analysis/tests.log)。

[主报告](REPORT.md) · [复现命令](REPRODUCE.md)
