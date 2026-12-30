# 复现与产物接口

工作目录：`/data1/workspace/jingzhe/LLM/LLM-view/task_neuron_recovery_pilot_20261003`。
Python：`/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python`。
不升级环境。每个运行目录拒绝覆盖；复现实验应在新的同级实验目录保存代码副本与固定数据，保留相邻依赖目录。

## 固定依赖

- 完整目标：`/data1/hf_models/Qwen3-8B`。
- 掩码：`../task_neuron_specialization_20261001/masks/plans.pt`；不重选。
- 验证器：`../verification_efficiency_20261002/selective_runtime.py`。
- 验证算法：`../verification_efficiency_20261002/results/lt_screen/chosen.json`。
- 现有 W8 格式：`../sparse_draft_probe/quant_draft.py`。
- 教师与 AR：`../task_neuron_recovery_20261001/recovery_runtime.py`，完整 BF16 q1。

## 运行顺序

下列命令中的 `python` 必须替换为上面的绝对路径。
先核对 `nvidia-smi`，只使用空闲 GPU。`guard.py` 会记录命令、运行时长、冲突与失败；最多6 GPU小时，计入原48小时总预算。

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest -v test_pilot
python guard.py --name teacher --gpu 3 --hours 1 -- python teacher.py
python guard.py --name smoke_math --gpu 4 --hours 0.15 -- python train.py --domain math --mask category --smoke
python guard.py --name train_math_category --gpu 4 --hours 1 -- python train.py --domain math --mask category
python guard.py --name train_math_global --gpu 3 --hours 1 -- python train.py --domain math --mask global
python guard.py --name train_code_category --gpu 4 --hours 1 -- python train.py --domain code --mask category
python guard.py --name train_code_global --gpu 3 --hours 1 -- python train.py --domain code --mask global
```

同领域两组可以并行，但同时最多占两张卡。所有训练退出后，再独占一张卡做以下推理测量；不能和本项目训练并行。

```bash
python guard.py --name windows --gpu 3 --hours 0.3 -- python windows.py
python guard.py --name regression --gpu 3 --hours 0.5 -- python evaluate.py --mode regression
python guard.py --name performance_256 --gpu 3 --hours 2 -- python evaluate.py --mode performance --tokens 256
python guard.py --name performance_64 --gpu 3 --hours 0.6 -- python evaluate.py --mode performance --tokens 64
python guard.py --name natural --gpu 3 --hours 1 -- python evaluate.py --mode natural
python guard.py --name profile_256 --gpu 3 --hours 0.3 -- python evaluate.py --mode profile --tokens 256
CUDA_VISIBLE_DEVICES='' python analyze_pilot.py
CUDA_VISIBLE_DEVICES='' python audit.py
```

这些是顺序命令，不是授权跳过正确性门槛的自动脚本。任何 `failure.json` 都必须先调查，不得无视失败继续宣称加速通过。超过预算的部分不运行。

## 权重接口

- `training/{math,code}_{global,category}/checkpoint_128.pt`：LoRA、优化器和 RNG。
- `merged_bf16.pt`：训练后合并的保留 FFN 矩阵、实际掩码、元数据。
- `packed_w8.pt`：由这些合并矩阵打包出的36层 W8 bank。
- `student.load_packed` 只读导出的 W8 文件并赋给草稿 bank，不从原模型切片。
- `export_checks.json` 验证序列化一致、前30层变化、末6层不变。
- `results/*/load_checks.json` 验证部署加载后 W8 内容确实不同、目标参数版本及 AR 哨兵不变。

## 数据与计量

`data/dataset.json` 是本轮使用的冻结训练/开发数据；不要重新采样替代它。
`data_initial` 是收紧开发集排重前的未使用候选，没有用于教师生成、训练或评测。
`teacher` 保存原 q1 轨迹、logits 和目标 KV；每个四步训练窗口只读取窗口起点之前的目标 KV。
窗口内四步是 teacher forcing，注意力使用草稿生成的临时 K/V；目标输出分布不参与梯度。

P 包含首 token；D 为之后的 token。固定长度实验忽略 EOS，自然 EOS 实验另报、上限2048。
正式计时无插桩；每题三次、方法顺序交错。先按题取中位数，再按题做10000次配对 bootstrap。
数学和代码分别报告，汇总两类等权。所有这些是开发/回归材料，不是新的最终独立确认。

自然EOS每方法一次，统计的主D成本为总D时间；其bootstrap只重采样题目，不代表三次重复的稳定性确认。
`results/eos_coverage.json` 单独说明固定长度生成中首次EOS之后的位置占比。
`results/profile_256` 仅为冻结顺序中每领域前4题的插桩诊断，不进入正式速度统计。
完成结果和停止门槛见 `COMPLETION.json` 与 `REPORT.md`；本轮未启动第二种子、最终留出或框架适配。
