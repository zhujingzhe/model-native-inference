# EP 执行成本探索

当前已完成文献/官方代码核对及双卡单 MoE 层局部重放，尚未确认新研究空白。token 装箱改善负载指标，但未观察到稳定的整层收益；后续优先验证跨层调度是否影响请求推进。

| 入口 | 内容 |
|---|---|
| [REPORT.md](REPORT.md) | 实际测量、结论、失败与未覆盖范围 |
| [LITERATURE.md](LITERATURE.md) | EP 当前研究覆盖、EasyBalance 代码边界与两个可证伪问题 |
| [PROTOCOL.md](PROTOCOL.md) | 固定模型、输入、对照、计时与资源上限 |
| [REPRODUCE.md](REPRODUCE.md) | CPU 检查、单层重放、分析和补测入口 |
| [results/run_002](results/run_002/) | 已完成的原始计时、配置、数值检查与 trace |

这是局部机制探索，不是完整模型服务加速结果。已有其他研究线保持暂停。
