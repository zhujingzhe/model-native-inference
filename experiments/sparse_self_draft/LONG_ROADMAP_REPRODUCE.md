# 本轮复现与证据索引

工作目录：`/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/sparse_self_draft`。
原始结果根：`results/longrun_20260930`，下称C。
逐项代码和证据映射见`C/coverage.json`；各阶段报告解释结果范围和停止条件。
先检查GPU占用，只选择空闲卡；不要结束GPU0服务或其他用户进程。
同一时段只执行一个性能实验。以下复测必须使用新输出目录，旧数据不可覆盖。

## 固定环境

```bash
PROBE_PY=/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python
FRAMEWORK_PY=/data1/workspace/jingzhe/LLM/LLM-Inference/experiments/dual_gpu_pipeline/.venv-vllm030/bin/python
ROADMAP_RUN=results/roadmap_reproduction_new
nvidia-smi
mkdir -p "$ROADMAP_RUN"
```

原型：torch2.12.1+cu130、transformers5.12.1。
框架：vLLM0.30.0、torch2.13.0+cu130、transformers5.17.0、Triton3.7.1，
上游checkout `ced6857afa0ea7b2e3f0846a62e1394e90f15607`。未升级环境/修改上游。
目标权重在`/data1/hf_models/Qwen3-8B`；MoE在
`/data1/hf_models/Qwen3-30B-A3B-Instruct-2507`；独立草稿在
`/data1/hf_models/Qwen3-4B`。实际MoE路径以运行脚本/metadata为准。

## 复现已冻结的开发主比较

```bash
CUDA_VISIBLE_DEVICES=1 "$PROBE_PY" roadmap_long_factors.py \
  --frozen results/longrun_20260930/factors --out "$ROADMAP_RUN/factors_repeat"
```

这个命令读取已保存的训练评分、R02预算、开发集与K选择；不会重选K或
重新划分数据。原始`factors/`包含8题筛查及32题三次验证；
`factors_repeat/`是独立进程复测。最终128留出只在`final_selection.json`
冻结全部开发决策后运行`roadmap_long_holdout.py`，不可把重复查看该测试的
结果用于再选参数。只重算统计时读取原始记录即可，不必重新推理。

## 框架复测

```bash
CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-13.0 \
PATH="$(dirname "$FRAMEWORK_PY"):/usr/local/cuda-13.0/bin:$PATH" \
VLLM_DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 \
VLLM_CACHE_ROOT=/tmp/roadmap_reproduction_cache \
VLLM_RPC_BASE_PATH=/tmp/roadmap_reproduction_rpc \
"$FRAMEWORK_PY" roadmap_long_framework.py --mode custom_sparse \
  --custom-width 100 --custom-k 8 --out "$ROADMAP_RUN/framework_full8"
```

同一环境先以`--mode native`跑默认V2、再以`--mode native --legacy`跑匹配旧
runner。custom模式自动使用旧runner。`--mode ngram --legacy`、
`--mode draft --legacy`、`--mode dflash`分别调用官方路径。DFlash从C下的
固定revision权重目录加载；没有运行下载来源中的远程代码。
`--tp 2`需两张空闲GPU；`--dp 2`只用于native TP1。

本轮实际顺序和完整命令保存在`framework_*_suite.json`及其`.status.json`。
`roadmap_long_framework_suite.py`按序执行，检查指定GPU是否已占用，保留失败
日志。复用清单前修改每项输出名称，脚本拒绝覆盖已有目录。
默认32请求、并发1/2/4/8/16、各3次；`--concurrency 1`用于独立进程确认。
logprob诊断的运行时间排除出性能证据。固定64输出，未测HTTP/随机到达。

## 其他方向的依赖顺序

| 方向 | 脚本与主要冻结输入 |
|---|---|
| R01 | calibration → calibration_eval；mixed_trace → mixed_scores → mixed_eval |
| R04/R05/R06 | groups、adapter_fit → static_eval；依赖C下训练校准与mixed trace |
| R08 | mechanism；沿用固定模型/评分，保存独立KV干预记录 |
| R09/R10 | locality；library先`--fit-only`再同目录闭环，使用训练聚类及匹配随机库 |
| R11/R16 | mixed_analysis；只对已存mixed trace作按提示训练/留出分析 |
| R12/R18/R19/R30 | cost、cost_repeat；factors与冻结复测，不相乘单项速度收益 |
| R13 | head；实际draft hidden及全W8头结果对齐检查 |
| R14/R15/R17 | components；context_eval读取完整long_context_dataset，不截断输入 |
| R20 | pipeline；既有instrumented trace关键路径重分析，非新计时 |
| R24/R26/R28 | moe_diagnostic、moe_analysis；`--calibration-from`可复用完整768训练位置 |
| R25/R27 | moe_eval的width768、width512/norm、width512/shrink；未过首轮不扩大 |
| R31/R32 | quality；固定112题及训练通道mask，完整输出与EOS保存在raw records |

表中脚本均带`roadmap_long_`前缀。部分分析脚本和依赖路径固定为C，
它们是本次研究的可复现实验脚本，不是任意输出根的一键训练框架。
各目录保存运行代码快照、配置、原始记录、环境与completion；
需要重建整条上游依赖时，必须明确指向新目录，不能混用新旧评分后沿用旧名称。

## 不重新生成也可重算的证据

```bash
"$PROBE_PY" roadmap_long_framework_analysis.py
"$PROBE_PY" roadmap_long_quality_analysis.py
"$PROBE_PY" roadmap_long_quality_sensitivity.py
```

前两个命令会更新各自分析汇总，不会覆盖原始推理记录。质量敏感性脚本
以显式19条解析纠正补充原评分，不改变原始主评分；先运行主分析、再运行
敏感性分析以保留最终审查状态。`roadmap_long_quality_merge.py`仅用于首次
分片恢复合并，已有总记录时会拒绝再次执行。

资源干扰中止的`framework_custom_full8/`、早期冒烟失败、MoE诊断初版
后处理错误和质量分片汇总错误全部保留。只将完成且符合协议的运行用于
性能门槛；未完成或诊断记录不以择优方式补入主表。

最终统计图使用独立临时环境`/tmp/roadmap_plot_venv`，继承原型numpy2.4.6/torch2.12.1，
仅在该环境安装matplotlib3.11.2及绘图依赖；两个推理环境保持原样。
版本与安装日志在C的`plot_environment.json`、`plot_environment_install.log`。

## 冻结的最终测试与汇总

冻结配置为 `C/final_selection.json`，实际首次打开时间为
`C/final_holdout/test_access.json`。字段 `test_opened:false` 记录的是冻结当时，
不是之后仍未打开测试；该冻结文件保持原样。框架六组顺序与精确参数在
`C/framework_final_suite.json`，实际命令、起止时间和退出码在对应 `.status.json`。

最终测试数据已经用于一次确认，后续重复运行不构成新的未见测试。
如需技术复现，在空闲 GPU 上用新的输出目录，保留已冻结输入与方案：

```bash
CUDA_VISIBLE_DEVICES=1 "$PROBE_PY" roadmap_long_holdout.py \
  --out "$ROADMAP_RUN/final_holdout"

CUDA_VISIBLE_DEVICES=1 CUDA_HOME=/usr/local/cuda-13.0 \
PATH="$(dirname "$FRAMEWORK_PY"):/usr/local/cuda-13.0/bin:$PATH" \
VLLM_DO_NOT_TRACK=1 VLLM_LOGGING_LEVEL=WARNING HF_HUB_DISABLE_PROGRESS_BARS=1 \
VLLM_CACHE_ROOT=/tmp/roadmap_reproduction_cache \
VLLM_RPC_BASE_PATH=/tmp/roadmap_reproduction_rpc \
"$FRAMEWORK_PY" roadmap_long_framework.py --mode custom_sparse \
  --custom-width 100 --custom-k 8 --split test --concurrency 1 --repeats 3 \
  --epoch reproduction_frozen_test \
  --inputs results/longrun_20260930/framework_holdout_inputs.json \
  --out "$ROADMAP_RUN/framework_test_full8"
```

这个示例只复现一个框架方法；完整对照使用冻结清单的六组参数并逐项换新名称，
不能只跑有利方法或把新的时间配旧的原生控制。

仅从本轮原始记录重算最终统计、PNG/PDF 图和总报告：

```bash
/tmp/roadmap_plot_venv/bin/python roadmap_long_final_analysis.py
"$PROBE_PY" roadmap_long_report.py
```

这两个分析脚本固定读取本轮 C，并更新派生统计/报告，不改推理原始记录、
候选选择或冻结文件。若临时绘图环境已清理，可新建独立 venv，按
`C/plot_environment.json` 安装绘图依赖；不需要升级任一推理环境。
最终原型与框架完整统计分别在 `C/final_analysis/prototype.json` 和
`framework.json`；`eos_scope.json` 保留所有提示的 EOS 位置，没有据此过滤计时。
