# 三项工作的代码阅读记录

2026-10-12。阅读的是下面固定版本，不是仅根据摘要推断。没有安装这些仓库的
依赖、调用 Gemini API、运行其训练入口或修改现有推理环境。

## 1. CMoE：聚类的是神经元，不是题目

来源：[官方仓库](https://github.com/JarvisPei/CMoE)。本地
`upstream/CMoE`，commit `42dfc94777a0de3620a67bdb5000d7fec56e5b6a`。
阅读：README、`CMoE_utils.py`、`CMoE_model.py`、`run_cmoe.py`、`sft_utils.py`。

- `CMoE_utils.py:185 construct_moe` 先对输入以及 gate/up 权重行归一化，
  计算校准 token 上的 SwiGLU 分数。这不是直接保存原模型的原始激活。
- `analyze_neuron_activations` 每个 token 取绝对值 top-k（默认 10），得到
  token × neuron 的二值模式；按频率抽出共享神经元。
- 剩余神经元按激活模式 L1 距离分配到等容量专家，使用 `lap.lapjv`。
  当前代码 `max_iters=1`，不能称为多轮收敛后的通用 k-means。
- 切 gate/up 的行、down 的列，组成子 FFN；用代表神经元构建路由。
  这与“模型原生路由已经选中了某专家，该专家内部还有什么模块”不是同一问题。
- `CMoE_model.py` 的额外缩放初值为零，初始选择权重等效为 1，输出是选中
  子 FFN 与 shared 部分求和；不是照搬原生 MoE 的路由权重。

公开入口的边界：`get_llama` 硬编码 LlamaForCausalLM，构建函数访问 dense
gate/up/down；当前主路径不能直接运行 Qwen3 原生 MoE。README 提到
`--nsamples 0` 的 training-free 用法，但该入口创建零长度 `inps` 后访问
`inps[0]`，而 `cmoe_sequential` 随后无条件调用 `simple_sft`。这是静态代码
发现的复现障碍，不代表否定论文全部实验，也不在本轮擅自替作者修复。

本轮借鉴：神经元的跨样本激活轨迹值得聚类。**不**把 CMoE 聚类本身作为新颖性，
不声称复现了其平衡分配或 dense→MoE 改造。本轮保留原始权重与原生专家。

## 2. The Expert Strikes Back：必须区分三个不同对象

来源：[官方仓库](https://github.com/jerryy33/MoE_analysis)、
[论文](https://arxiv.org/abs/2604.02178)。本地 `upstream/MoE_analysis`，
commit `2e716c7c1306c3cfbaed31c440c342dcb69a392c`。
阅读：README、Reproduce、cluster.py、probe.py 的采集与拟合路径、spec.py、
causal.py、auto.py 的样本筛选段和 util.py。

1. `cluster.py` 聚类 **lm_head 词表向量**：去均值、单位化、FAISS spherical
   k-means。不能把这里的 cluster 理解成“专家内部神经元模块”或“问题类别”。
2. `probe.py` 在已路由专家中记录 down projection 前的 SwiGLU 激活，
   先划分数据，再在训练部分按两类均值差选 k 个神经元，拟合逻辑回归。
   其结果支持“少数神经元可读出概念”，不等同于“这些神经元对答案必要”。
   当前代码使用样本级随机切分，并不是本轮的题目+模板隔离设计。
3. `spec.py` 对比路由输入 token 与专家输出投影后的 top-token 簇分布，
   使用 JSD 和多项式抽样的随机基线描述专门化。

`auto.py` 筛选代表上下文并用外部 LLM 解释；我们不需要在本地复制外部 API。
尤其注意 `causal.py:82 calculate_expert_dla`：将专家输出乘路由权重、近似的
最终 RMSNorm 缩放再过 lm_head，得到 direct logit attribution。
阅读到的这条路径没有删除模块后重新前向，因此不能仅凭文件名当作消融因果证据。
作者论文的其他论证应另行评价，不能用这个发现一概否定。

本轮继承：**条件于专家已选中**采样；本轮新增控制：同题改写、统一末尾 token、
题目与模板隔离，以及真正重新前向的等激活预算抑制。仍不能宣称这是文献空白。

## 3. 专家内稀疏执行：有代码，但不是现成可直接安装的第三个仓库

标题：Uncovering Intra-expert Activation Sparsity for Efficient
Mixture-of-Expert Model Execution。
来源：[论文与 Appendix B](https://arxiv.org/html/2605.08575v1#A2)。
下载全文 HTML，并用 `extract_listing.py` 提取附录 **652 行**为
`upstream/intra_expert_appendix_B.txt`；原 HTML 保留，未运行该内核。
本轮没有核实到独立官方仓库，不能把三个来源说成三个 Git 仓库。

顺序是：沿用 vLLM 路由 → dense gate GEMM → 阈值+索引压缩 → 稀疏 up/down
融合 → 累加。提前拿到索引才能少读 up/down 权重；gate 仍然必须计算。
发布代码第 175 行附近实际条件是 **`g >= gate_cutoff`**，g 是原始 gate 投影；
SwiGLU 在后续融合核才构成。不是 `abs(silu(gate)*up)` top-k，更不是按题目类别
查预聚类模块。不能把论文的观测筛选和执行核筛选混为一谈。

还有需要原作者或专门复现核对的接口问题：`_estimate_k_total(N,K,block_k=32)`
在调用点却收到第三参数 `sigma`（浮点 gate 阈值），会把对齐量带成 float，
阈值为零还可能除零；片段引用 vLLM 私有接口，并要求在 layer.py 注入调用。
代码也缓存转置 down 权重，且有调试 CPU 同步。这里只做静态阅读，没有证明其
在任何具体 vLLM 版本上的性能、可运行性或图捕获正确性。

本轮启发：观察“激活能聚类”与“真能少算”之间隔着硬件可执行的选择机制。
当前先测前者的跨表达稳定性和作用；不把现有 Python 掩码当成加速内核。

## 已有本地工作的边界

`../神经元干预` 以前已覆盖 Qwen3 dense 与 MoE，不是首次观察 MoE。
既有报告未得到稳定超过随机/激活大小对照的质量增益。新试验不重复旧的大模块
筛选，聚焦“同一专家、同一 token 位置、跨题与跨模板”以及严格相同的实际干预预算。
