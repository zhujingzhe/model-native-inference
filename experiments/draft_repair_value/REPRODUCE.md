# 复现 T02

从 LLM-Inference 项目目录进入实验目录。下列命令使用当前工作区的原始权重和依赖，模型和 C04 路径由 [paths.py](paths.py) 相对定位。历史源码从 类别草稿恢复、推测验证正确性、验证器优化 和 稀疏自推测 导入。本次只在当前运行的进程里重定向旧的模型常量。使用未关闭断言的 Python，启用本地离线模式。

```bash
cd experiments/draft_repair_value
PY=../../../../miniconda3/envs/llm_infer/bin/python
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$PY" -B -m unittest -v test_planning test_offline
```

## 文件和原始输入

| 输入 | 作用 |
|---|---|
| [C04 开发数据](../category_draft_recovery/data/dataset.json) | 只读 validation 的原顺序，每类前 8 条，保存原 input_ids |
| [训练后导出](../category_draft_recovery/training/) | math_category 和 code_category 下的 packed_w8.pt，训练 128 步，真实 W8 导出 |
| [掩码](../category_neuron_selection/masks/plans.pt) | 100:fullw8 的逐层通道 |
| [C04 自然轨迹](../category_draft_recovery/results/natural/records.jsonl) | 历史目标 token、静态轮数 |
| [旧插桩](../category_draft_recovery/results/profile_256/records.jsonl) 与 [旧价格](../speculative_trace_audit/results/run_006/summary.json) | CPU 辅助检查、价格敏感性 |
| [旧教师文件](../category_draft_recovery/teacher/index.json) | CPU 辅助窗口的真实前缀 KV |
| 工作区 models/Qwen3-8B | BF16 目标和全宽 W8 来源。H100 环境文件记录模型大小、配置指纹、版本、节点及卡 UUID |

## 新运行

以下编号仅作示例，每条写出命令都需使用未占用目录。guard.py 持有实验内的预算锁，累计上限包括本实验所有历史 GPU 工作进程。默认检查空闲至少 20 秒。正式运行使用 `--prepare`，第一次查到空卡时按 UUID 绑定子进程，只导入 CPU 端 PyTorch，等待 3 秒后第二次检查。通过后再由子进程在初始化 CUDA 前执行第三次检查。父进程保存 availability.jsonl，子进程保存 before_cuda.json，合并日志在 cpu_prepare.log。出现冲突时只退出本次推理子进程，保留所有中断和释放记录。在守护进程退出、release.json 写出后才能开始正式分析。

```bash
"$PY" -B -u guard.py --run run_101 --prepare --wait-seconds 7200
"$PY" -B analyze.py run_101
"$PY" -B robustness.py run_101
"$PY" -B explain.py run_101
"$PY" -B fixed_path.py run_101
```

已有完整和兼容的分题图可通过 `--resume run_101` 在新编号中复用。复用前检查设备型号、环境、输入、验证器、相关源码和逐 token 目标，所有价格在新卡上重测。不会从半道题接续。若运行中断，不能把不完整图计入 16 题的结果。

```bash
"$PY" -B -u guard.py --run run_102 --prepare --phase replay --resume run_101 --wait-seconds 7200
"$PY" -B check_replay.py run_102
"$PY" -B replay_variation.py run_102
```

静态计价运行只调用原自然结束函数。轨迹采集和依赖未来答案的重放各自单列。每题原始轨迹存在 qNN.json，timingNN.json 保存三遍交错静态计时，anchorsNN.jsonl 另存边的逐行日志。每个 D 位置 i 对应前缀长度 prompt_len+i，上一个 token 为 tokens[i]。qNN 的 edges[i] 存 full 与 cat 两个族；raw 和 fixed 按字符串 K 区分，draft、repair 与 verified 分别为实际候选、强制修正后候选和验证输出。wrong 是从 0 开始的首个拒绝，空值表示 EOS 前未拒绝。CPU 分析结果的 cost_ns 为纳秒，汇总中带 ms 后缀的量为毫秒，比值 0.02 表示 2%。

## 等卡时的独立 CPU 检查

[历史上限](historical.py) 仅从原始插桩计算，未执行模型。[CPU 窗口](CPU_PROTOCOL.md) 为另一个辅助检查，不使用 GPU。一次 CPU 模型执行限 6 线程、低优先级，执行期间若主实验工作进程启动则在计算块间避让。

```bash
"$PY" -B historical.py run_103
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  timeout 1790s nice -n 15 "$PY" -B -u cpu_windows.py run_104
"$PY" -B cpu_analysis.py run_104 --dest run_105
"$PY" -B explain.py run_105 --cpu
"$PY" -B verify_results.py run_101 --cpu run_104 --replay run_102
```

T02 主实验按 [PROTOCOL.md](PROTOCOL.md) 与 [ROBUSTNESS.md](ROBUSTNESS.md) 解读。CPU 用 BF16 解量化做近似，历史上限依赖跨历史状态能否合并，二者均不充当 H100 实测的主判据。explain.py 中用到达起点的成本解释个案，fixed_path.py 固定类别 K8 后在每次修复后更新路径，这两项均为事后分析。verify_results.py 重读原始轨迹和规划路径，复核费用、预算、同文本前缀的 CPU 偏差及 GPU 释放记录。
