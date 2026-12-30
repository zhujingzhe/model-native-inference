# EP 调度与迁移窗口验证

研究问题与运行前约束见 [PROTOCOL.md](PROTOCOL.md)。这是 [单层 EP 初测](../ep_execution_probe/REPORT.md) 之后的新实验，不重复把 token 均衡作为发现。

当前状态：双卡受控验证完成，未得到新服务加速或研究空白结论。H1呈现已有的平均完成时间与尾部取舍，H2额外校准没有超过正确同形状预算。正式结果、失败和资源都已保存；旧神经元/self-draft 研究不在本轮范围。

入口：[总报告](REPORT.md) · [H1 结果](H1_FINDINGS.md) · [H1 独立审核](H1_AUDIT.md) · [H2 结果](H2_FINDINGS.md) · [复现](REPRODUCE.md) · [预算](BUDGET.json)。

上游源码在 `upstream/EasyInfra/`，固定提交 `6327f7bf24086547de8f622f2a00fd763024b3e9`，未修改。
