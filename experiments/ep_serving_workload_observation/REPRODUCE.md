# 复现：真实负载下的原生 EP 服务

工作目录为本文件目录。使用既有 `.venv-vllm030`，不安装额外推理包；主模型为本机 Qwen3-30B-A3B-Instruct-2507 BF16。先阅读[协议](PROTOCOL.md)，确认两张卡空闲、总用量不超过本轮上限。以下是单次启动示例，不是自动追加预算的脚本。

## 数据与 CPU 检查

冻结数据已经在 `data/`，不必重新下载。Bailian token 文件是匿名生产形状的合成 token 重建；真实文本使用 `wildchat_content_v2/requests.jsonl`。`wildchat_content_v1` 因 tokenizer 返回对象计数错误而作废，保留原因，不能使用。

```bash
/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python -m unittest discover -p 'test_*.py' -v
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits
```

数据准备命令与revision见[生产trace核对](TRACE_REVIEW.md)和[真实内容来源](WORKLOAD_SOURCES.md)。准备器拒绝覆盖已有产物；没有必要删除旧文件来重跑。

## 服务与客户端

选择当前空闲的两个物理GPU索引，指定一个从未使用的run目录。例如（仅在3/7确实空闲时）：

```bash
/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python -u serve_session.py \
  --gpus 3,7 --variant static --seconds 1500 \
  --out /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/ep_serving_workload_observation/results/run_101_static \
  --client-script /data1/workspace/jingzhe/LLM/LLM-Inference/experiments/ep_serving_workload_observation/workload_client.py
```

静态/EPLB只将`--variant`改为`eplb`、选另一个新目录，仍须先检查余额。EPLB为同步torch_nccl、window32/interval64、16冗余专家，不宣称默认或最优参数。

路由诊断使用`--variant routes --client-args '["--mode","routes"]'`；profile使用`--variant profile --client-args '["--mode","profile"]'`，各自独立新目录、最多300秒且受总余额限制。两者包含插桩成本，不能作为正式性能结果。

`serve_session.py`自动为子进程设置已有venv/bin、CUDA13.0的PATH/CUDA_HOME/CUDA_PATH，解决先前全局cuda软链指12.4的编译不兼容；没有修改系统软链。它只绑定localhost，显式启用开发端点以清前缀缓存；保留compile/CUDA Graph、FlashAttention和原生MoE，日志记录实际选择。异常、超时或外部GPU进程冲突时只停止自己创建的进程组。

## 分析

```bash
/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python analyze_serving.py \
  --requests results/run_101_static/client/requests.jsonl \
  --metrics results/run_101_static/client/metrics.jsonl \
  --output results/run_101_static/analysis.json
```

对照分析可加`--compare-requests <另一个client>/requests.jsonl`，输出到新文件。路由分析使用`analyze_routes.py --requests <routes-client>/requests.jsonl --out <新文件>`。profile分析见脚本`--help`。

本轮profile最终使用v2，区分同名CPU/GPU scope镜像，不把raw40事件当40iteration；原v1保留。重新分析使用新输出名：

```bash
/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python analyze_profile.py \
  --trace results/run_006_profile/traces/*.pt.trace.json.gz \
  --log results/run_006_profile/server.log \
  --out results/run_006_profile/profile_analysis_recheck.json
```

全部session结束并完成报告/CPU测试后，`finalize.py --out <全新归档目录>`校验总预算、保存版本和脚本/文档快照。已交付归档为`results/final_archive/`，不要覆盖。运行期间所有GPU占用含失败共1.174955小时。

## 证据口径

- `meta.json/server.log/client.log/budget.json`包含启动、失败、清理和保守整session占用。所有session累加，不只计算成功请求GPU时间。
- `client/plan_*`列请求源ID、到达与输出上限；`requests.jsonl`含完整流事件、token IDs、usage、结束原因及错误。中断时不能把缺失记录解释为成功。
- `metrics.jsonl`每2秒原生采样，另有phase起止快照；engine异步刷新可能滞后。不得把SSE多token事件当作逐token内部ITL。
- 两次重复按请求ID配对，不把token或重复当独立题目。p99仅描述。天然EOS的输出长度/输出token发生变化时单列，不把少生成当同工作加速。
- 这是小窗口观测，不是MoE-CAP/MLPerf官方分数、整段生产集群复现、所有EPLB配置比较或新算法收益证明。
