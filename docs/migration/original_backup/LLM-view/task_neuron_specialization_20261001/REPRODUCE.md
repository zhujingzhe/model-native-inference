# 复现实验

在本目录执行，Python为
`/data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python`。
模型为本地 `/data1/hf_models/Qwen3-8B`，默认空闲物理GPU6（A800 80GB）。
`run_guarded.py` 只在该卡无其他计算进程时启动；出现同卡外来进程会终止自己的
进程组并保留记录，不会终止别人。所有正式时序顺序执行。

以下 `python` 指上述环境。旧 `../sparse_draft_probe` 是只读实现依赖，不需
重做旧项目训练。新目录中的掩码和数据独立构建。不要覆盖现有结果路径；正式
运行实际命令保存在 `runs/*_status.json`。

```bash
python prepare_data.py
python audit_data_overlap.py
python -m unittest test_experiment -v
python code_sandbox.py
python run_guarded.py --name collect_train -- python collect_activation.py
python build_masks.py
python run_guarded.py --name screen -- python evaluate_masks.py --stage screen --out screen
python analyze_results.py screen --select
python run_guarded.py --name validation -- python evaluate_masks.py --stage validation --out validation --width 50 --variant category
python analyze_results.py validation
python run_guarded.py --name math_k -- python math_k_check.py
python freeze_policy.py
python confirm.py
python run_guarded.py --name collect_validation -- python collect_activation.py --split validation
python activation_diagnostics.py
python prepare_code_interface.py
python run_guarded.py --name quality_code_interface -- python evaluate_masks.py --stage quality --out quality_code_interface --width 50 --variant category --categories code --quality-inputs data/code_interface_supplement.json
python grade_quality.py quality_code_interface
python check_evidence.py
```

50%/category由初筛规则选出，并非一般固定结论；见 `development_choice.json`。
`confirm.py` 读取冻结方案，依次进行96题×3次固定64 token时序、统计、96题四种
直接解码的自然EOS（最多512 token）生成、质量评分及CPU测试。`frozen.json`
不存在时不得运行最终测试。数据/结果脚本默认拒绝覆盖；当前已有产物应直接
检查，复跑用新目录/结果路径，不删除旧证据。

当前 `prepare_data.py` 已修正历史清单格式的排重，因此干净重建会得到修正后的
留出；最初采样及冻结前替换证据保留在 `data/`。`--refresh-test` 仅用于这次
已记录的冻结前修正，冻结后禁止再次采样。

## 计量口径

- P包含原始BF16 prefill和首token；D为之后63个固定生成token的解码墙钟时间。
- warmup、离线掩码构建与graph capture不在热请求P/D中；冷启动单列。
- 同一题各方法交错顺序，三次取中位数，再按题比较；bootstrap按类别分层抽题。
- 最终时序中全部类别子网驻留，请求顺序打乱；无按请求搬运权重。类别查表
  成本单列，分类模型未接入且不假定已经测试过。
- direct为近似子网直接解码；spec为K4（数学另加K8）草稿＋完整BF16验证。
  BF16验证不同形状可能产生数值分歧，因此不称严格无损。
- 所有方法共用已存在的CUDA Graph、静态KV、W8草稿算子优化。新收益必须对比
  同宽global，也要对比full-width W8 K8，不能只对比原BF16。
- 完整输出质量单独测；开放任务的参考词重合/教师保真不等于准确率。
  MBPP在无网络、无工作区/家目录挂载、系统目录只读、资源受限的Linux namespace
  内执行；无法通过官方参考代码的测试环境样本单列，不当作模型失败。
- 本轮不对高并发、其他模型、中文、分类器成本、原生vLLM/DFlash宣称收益。

`manual_math_review.json` 是当前质量run的16题×4方法最终答案核对，不是新的
通用评分算法。原始末尾数字评分不变；人工核对仅对绑定的原始run生成辅助统计，
重新生成答案后必须重新核对，不能把旧人工标签套到新输出。开发激活诊断在
掩码冻结后采集，只分析能量保留，不反向修改掩码或测试选择。

代码接口补充评测在原评测暴露问题后追加，同样16道题补充函数签名与code-only
要求；不是新的独立留出。它不修改模型/掩码，也不覆盖原始提示及其评分。原64
token时序不能与新提示的质量拼接成一项已经实测的端到端服务收益。
