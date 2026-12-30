# 实际覆盖与停止状态

2026-10-24。所有本轮GPU作业结束，未自动扩展实验；检查点为[总报告](REPORT.md)、[冻结协议](PROTOCOL.md)和[归档manifest](results/final_archive/manifest.json)。

| Run | 实际范围 | 状态 | 整session秒 | 保守GPU小时 |
|---|---|---|---:|---:|
| [001](results/run_001_static/meta.json) | 静态服务启动；0正式请求 | ninja路径缺失，失败保留 | 167.552 | 0.093084 |
| [002](results/run_002_static/meta.json) | 静态服务启动；0正式请求 | 系统cuda软链12.4编译不兼容，失败保留 | 68.471 | 0.038039 |
| [003](results/run_003_static/analysis.json) | 静态EP，6条件×128请求×2遍＋4warmup | 完整，正式1536/1536成功 | 797.608 | 0.443115 |
| [004](results/run_004_eplb/analysis.json) | 同请求EPLB＋4warmup，原生同步重排确实执行 | 完整，正式1536/1536成功 | 789.054 | 0.438363 |
| [005](results/run_005_routes/routes_analysis.json) | 16真实WildChat输入，各至多16输出token＋4warmup | 完整，路由16/16及P/D对齐全部有效 | 127.770 | 0.070983 |
| [006](results/run_006_profile/profile_analysis_v2.json) | To-B首64原速形状＋4warmup；两个GPU trace | 64/64成功，20CPU scope/rank；显著插桩扰动，不能作正式耗时 | 164.466 | 0.091370 |
| 合计 | 3072正式服务＋80独立诊断＋16warmup请求；失败启动另计 | 全部session结束 | 2114.919 | **1.174955** |

六条件为To-C/To-B原速与4倍压缩、WildChat1/4QPS。形状/usage计数无违例；HTTP成功不等于完整答案正确。WildChat自然EOS仍约61%–62%触512上限，输出并非bitwise复现；详见总报。

68项CPU单测通过，包括开放环假服务、SSE字节分片/多token/错误、进程组清理、缺失分母、路由sentinel与P/D对齐、CPU/GPU同名scope去重。mock测试不计入真实GPU请求数。

## 明确未覆盖

- MoE-CAP/MLPerf官方完整成绩，或DODOCO完整官方harness复现。
- 多节点/跨NVLink域Wide-EP、DeepEP/NIXL通信、EP与TP2的同资源比较。
- 默认异步EPLB、窗口/间隔/冗余专家预算搜索，或新的均衡策略。
- 完整生产集群和缓存历史；匿名形状不能恢复原文与原路由。
- 自然完整答案质量、输出严格一致、可持续最大QPS、SLO goodput置信结论。
- 低干扰GPU关键路径归因；原生日志Iteration详情未产出，以实际trace结构及明显profiler扰动为界。

没有删除失败或据本轮改写旧结果。GPU3/7已释放，仅清理本项目进程组，其他用户任务未修改。
