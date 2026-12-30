# 自草稿路线图：首轮实际实验结果

已完成 **R00 数值/状态诊断＋R02 层间宽度预算**，实际使用单张A800运行，完整结论见：

[实验总报告](../../experiments/sparse_self_draft/ROADMAP_EXPERIMENT_REPORT.md)

R02 有可复现的小幅收益，但未过预注册的2%工程扩展门槛。
主方案相对均匀75草稿，D为9.5664→9.3952 ms/token，独立进程复测9.5663→9.3938，延迟下降1.79%和1.80%。
收益来自接受率改善和总轮数减少，草稿本身略贵、验证时间基本不变。
严格无损、完整任务质量、新留出测试尚未完成；本轮停止扩大R02，不将所有32个方向视作一次实施清单。

R00关闭稀疏/量化后仍复现原13题首次分歧；358个已检查块未见提交前缀改写或未来槽污染。四路交叉回放区分了当前q1/q3路径与历史KV数值差异的作用；13个首分歧至少有一条BF16 logits路径打平。

32题仅是对P原型新增的验证题，均在旧V验证清单出现过，不能称为全新留出。20个相关单元测试通过；原始记录、负结果、源代码、冻结配置和复现入口均已保存。R03/R07/R08与MoE尚未启动。

- [R00 详细诊断](../../experiments/sparse_self_draft/results/r00_audit_20260930/REPORT.md)
- [R00 首分歧归因](../../experiments/sparse_self_draft/results/r00_attribution_20260930_v2/REPORT.md)
- [R02 全部对照与独立进程复测](../../experiments/sparse_self_draft/results/r02_budget_20260930/REPORT.md)
- [实验协议](../../experiments/sparse_self_draft/ROADMAP_EXPERIMENT_PROTOCOL.md)
