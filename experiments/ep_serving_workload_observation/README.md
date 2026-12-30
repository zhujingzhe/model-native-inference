# 真实负载的 EP 服务观测

已完成原生Qwen3-30B DP2+EP2的3,072条正式请求、16条真实内容路由及64条profile诊断。突发排队、无队列时decode变慢、同步EPLB周期成本分别保留；尚未确认新研究空白或净加速。约1.175 GPU小时（含失败），所有本轮GPU任务已结束。

入口：[总报告](REPORT.md) · [冻结协议](PROTOCOL.md) · [生产trace与benchmark核对](TRACE_REVIEW.md) · [真实内容来源](WORKLOAD_SOURCES.md) · [原生服务接口](SERVING_NOTES.md) · [复现](REPRODUCE.md) · [预算/源码归档](results/final_archive/manifest.json)。旧受控block实验仍保留在[上一轮](../ep_scheduling_validation/REPORT.md)，不能替代本轮。

正式服务结果：[静态EP](results/run_003_static/analysis.json)、[EPLB与配对](results/run_004_eplb/analysis.json)。独立诊断：[路由](results/run_005_routes/routes_analysis.json)、[profile v2](results/run_006_profile/profile_analysis_v2.json)。v1重复计CPU/GPU同名scope的raw事件，不当作独立iteration；原结果保留。run_001/run_002为正式请求前失败。

真实形状trace没有原文；真实WildChat没有可靠到达，二者不能拼为原生产复现。WildChat约61%–62%触512上限、输出并不逐token复现，profile明显扰动；本轮不是完整答案质量或GPU正常关键路径证明。未修改目标模型、均衡算法或推理kernel。
