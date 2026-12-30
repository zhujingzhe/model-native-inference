# 早期探索

这里保存正式实验之前的原型、数据和检查点，按用途整理。它们不是经过统一验收的一组正式结果。[正式实验](../experiments/README.md)和[实验台账](../docs/EXPERIMENT_INDEX.md)另有入口。

| 目录 | 内容 |
|---|---|
| [activation_lens](activation_lens/) | 原 test0：逐层 hidden / lens 观察、FineWeb 数据与预测头检查点 |
| [early_exit](early_exit/) | 原 test1：早退和跳层脚本、示例输出 |
| [cuda_graph](cuda_graph/) | CUDA Graph 教学与演示 |
| [parallel_framework](parallel_framework/) | 早期并行框架设计、数据与 CSV 结果 |
| [parallel_decoder](parallel_decoder/) | 早期推测并行解码器 |
| [clean_decoder](clean_decoder/) | 自定义模型与 KV 的原型前身 |
| [baseline](baseline/) | 早期完整解码基线 |
| [token_prediction](token_prediction/) | 早期 token 观察脚本 |
| [prompt_generation](prompt_generation/) | 提示生成占位文件 |
| [misc](misc/) | 其他历史占位脚本 |
| [unused_placeholder](unused_placeholder/) | 原 earning 空目录，保留历史结构 |

原推理目录的导航保存在 [LEGACY_INFERENCE.md](LEGACY_INFERENCE.md)，其中标签对应旧目录名，链接指向迁移后位置。大体积数据和检查点随目录搬迁，不因名称含 test 就作为临时文件处理。
