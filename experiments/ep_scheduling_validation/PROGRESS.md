# 执行记录

## 准备与技术冒烟

- 固定 EasyInfra 提交、读取两篇原文；不把已有 defer cap 或同 shape profile 当成新设计。
- CPU 策略首次在可见 GPU 环境失败：上游 `torch.cuda.stream(None)` 触发 CUDA lazy init。局部 CPU 代理改用 nullcontext，未改上游选择逻辑；重新运行16项 CPU 测试全部通过。该次初始化测试已退出，没有占用已有任务。
- `results/h2_smoke`：GPU2/3、20条测量、两个形状、两次重复；复制字节与输出容差检查通过，部分交换非 bitwise。只作技术冒烟，不纳入正式研究结论。
- 冒烟暴露：首次 P2P 开通污染 copy profile，加单调包络后错误关闭所有同 shape 迁移；按每 count 固定预热修正。单 host 顺序发射造成明显提交间隙，需要记录真实 GPU 区间并精简启动，不能归因为资源竞争。
- H1 runner 正在构建：以 native router 为主，historical replay 独立；在线合法选择与固定同一合法 schedule 重放分别计量，不把无在线决策的重放速度称部署净收益。

所有失败和原始冒烟输出保留，正式运行另建目录。

## 多层正式验证与重叠图技术修复

- H1 smoke 完成：两 rank 共20条记录，输出逐位一致、路由相同。独立 trace 检查确有 GPU efficient SDPA、fused_experts 与 NCCL；不是 CPU 模拟。
- H1 `run_001` 因 GPU2 新外部进程中断，只停止自身组，残留记录不作为完整结果。尝试4/7时发现4已占用，启动前拒绝，没有占卡；正式 `run_002` 改用重新检查过的3/7。
- H2 `graph_smoke` 的 `cudaMemcpyPeerAsync` capture 返回900，同时检测到 GPU3 外部进程；失败保留。
- H2 `graph_smoke2` 中 UVA D2D memcpy 的图内校准已通过，但外部计时 event 用作捕获 fork 返回 IllegalState。改为单独的内部 dependency event；外部 event 只用于时间戳。下一次仍需新进程确认，不把修好代码当作跑通。
- H2 正式前补齐逐 rank 窗口约束及相同执行方式的 profile；另提供无内部时间戳版本用于必要的独立确认。

## 完成

- H1 run_002 全矩阵1,200配对trial完成，hidden/路由逐位一致；独立审核通过。没有稳定的整个block加速。
- H2图版smoke3正常通过后才启动正式三draw；主矩阵1,080条，加余量控制和冻结计划minimal各360条，全部搬运字节精确、输出容差通过，部分非逐位一致。
- 额外并发准入相对正确同形状guard无稳定收益，不继续扩大搜索。δ语义不同的边界见H2_FINDINGS，未按结果修改冻结策略。
- 12个守护作业全结束，保守记账0.70312 GPU小时；最终查询GPU3/7空闲，没有本项目GPU进程。其他用户GPU0/6任务未修改。
