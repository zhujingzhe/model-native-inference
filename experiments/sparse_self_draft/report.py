"""Render the experiment report from audited completed artifacts."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    names = [('Dense','dense_main'),('MoE','moe_main')]
    runs = {}
    for name,folder in names:
        p = root/'results'/folder
        assert json.loads((p/'completion.json').read_text())['status']=='complete'
        runs[name] = json.loads((p/'analysis.json').read_text())
    lines = ['# 关键计算组恢复与稀疏草稿实验', '', '日期：2026-09-29。Dense 与原生 MoE 正式实验均已完成。', '',
             '## 结论与边界', '',
             '本轮没有得到可部署的净推理加速。离线选择恢复哪一组，能够改善草稿接受情况；但学习式选择还没有证明稳定超过简单对照，草稿加完整验证的实际成本也未回本。', '',
             '这是新做的 **HF 稀疏草稿机制实验**，不是此前双卡 vLLM 流水线的复测。窗口耗时比不能当作端到端 D speedup，也不能与旧报告的 vLLM 数值直接比较。', '',
             '## 设置', '',
             '- 冻结 Qwen3-8B 与 Qwen3-30B-A3B-Instruct-2507，BF16、SDPA，MoE eager 专家实现；A800 80GB。',
             '- GSM8K、MBPP、Dolly、Alpaca-ZH，各模型每域 8/4/12 条 train/validation/test 提示，共 96 条；按提示划分，正常非思考生成，无强制答案前缀、无正确答案监督。',
             '- 最多生成 24 token，在偏移 4、12、20 各提出 4 token 草稿。短回答/EOS 不足的窗口明确排除。这不是完整数学、代码答案的正确率评测。',
             '- Dense 按训练集激活选择 256 通道块；MoE 按路由权重保留 4 或 6 个专家，不重新归一化权重。所有 attention、norm、LM head 保留。',
             '- 模型分 6 个等深度组，每个候选恢复一个组内的完整 FFN，候选之间预算一致。不是逐个神经元的因果定位，也没有发现少量通用“关键神经元”的证明。',
             '- 全部训练/验证完成后冻结保留比例和 ridge 正则，再打开测试输出。MoE 的四 GPU 仅并行跑独立提示；每个样本仍是单卡执行。',
             '- 每个窗口从完整目标前缀 KV 出发；草稿在自己的近似 KV 上走四步；验证使用独立精确前缀 KV。无需、也没有把近似草稿 KV 当作目标 KV 提交。', '',
             '| 模型 | 测试提示：选入/有效 | 有效窗口 | 基础 FFN 保留 | 恢复一组后 FFN 保留 |',
             '|---|---:|---:|---:|---:|']
    for name,a in runs.items():
        lines.append(f'| {name} | {a["prompts"]}/{a["measured_prompts"]} | {a["windows"]} | {a["frozen_rate"]:.0%} | {a["retained_ffn_fraction_after_rescue"]:.2%} |')
    lines += ['', '保留比例只针对 FFN，不等于总参数/总延迟减少比例；Dense 预打包矩阵额外占显存。', '',
              '## 保留测试结果', '',
              '每格为 **接受的草稿数 / 确认输出数**，每轮最多 4。确认数包含首个拒绝处的目标纠正；全接受时本实现没有第五个 bonus token。', '',
              '| 策略 | Dense | MoE |', '|---|---:|---:|']
    labels = [('base','稀疏草稿，不恢复'),('uniform','均匀轮换恢复'),('random','随机恢复'),('static','训练集选择固定组'),
              ('magnitude','上一已验证位置的激活/路由量'),('learned','上一已验证位置特征＋ridge'),('oracle','离线理想选择（不可部署）')]
    for key,label in labels:
        cells = [f'{a["policies"][key]["accepted_per_window"]:.3f} / {a["policies"][key]["committed_per_window"]:.3f}' for a in runs.values()]
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines += ['', 'Oracle 查看六种恢复的真实验证结果；它有额外信息与搜索成本，优于对照只表明这个候选空间有潜力，不证明能在线选择出来。', '',
              '### 配对统计', '', '按整条提示词重采样 3,000 次；下表是每提示平均确认数差及 95% 区间。区间未作多重比较校正，属于探索性统计。', '',
              '| 比较 | Dense | MoE |','|---|---:|---:|']
    for key in ('learned_minus_random','learned_minus_static','learned_minus_magnitude','oracle_minus_static'):
        cells=[]
        for a in runs.values():
            s=a['paired'][key]
            cells.append(f'{s["prompt_mean_commit_difference"]:+.3f} [{s["ci95"][0]:+.3f}, {s["ci95"][1]:+.3f}]')
        lines.append('| '+key+' | '+' | '.join(cells)+' |')
    lines += ['', '## 成本：为何接受率提高不等于加速', '',
              '固定验证子集、各动作预热后重复 3 轮；以下是阶段耗时中位数（ms），并非 vLLM 性能。', '',
              '| 模型 | 完整模型连续4步 | 基础稀疏草稿4步 | 固定组恢复草稿4步 | 完整验证4-token块 |',
              '|---|---:|---:|---:|---:|']
    for name,a in runs.items():
        p=root/'results'/dict(names)[name]
        f=json.loads((p/'frozen_policy.json').read_text())
        t=a['timing_repeats']
        s=t[str(f['static_action'])]
        lines.append(f'| {name} | {t["full"]["draft_ms"]:.2f} | {t["base"]["draft_ms"]:.2f} | {s["draft_ms"]:.2f} | {s["verify_ms"]:.2f} |')
    lines += ['', '下表为独立测试窗口的 `(完整串行 ms/token)/(草稿＋验证 ms/确认token)`。小于 1 是更慢；未计入控制器及特征采集成本，因此仍偏乐观。', '',
              '| 模型 | 固定组 | 学习式 | 接受数 Oracle | 另按测试时延挑选的 Oracle |', '|---|---:|---:|---:|---:|']
    for name,a in runs.items():
        p=a['policies']
        lines.append(f'| {name} | {p["static"]["optimistic_window_speed_ratio"]:.3f}× | {p["learned"]["optimistic_window_speed_ratio"]:.3f}× | {p["oracle"]["optimistic_window_speed_ratio"]:.3f}× | {a["measured_cost_oracle"]["optimistic_window_speed_ratio"]:.3f}× |')
    lines += ['', '实测成本解释：Dense 恢复组后的四步草稿仅比完整四步减少约 4%，却新增约 33 ms 验证。MoE 四步草稿确实更便宜，但完整验证仍约 300 ms，相当于普通单 token 解码的约 2 倍。',
              'MoE 固定验证子集的直接路由记录显示：单 token 选 8 个专家，四-token 验证块每层平均涉及 17.25–21.52 个不同专家；eager 后端逐专家执行。专家调用计数不是 FLOPs 或延迟，但与验证成本高的现象一致。', '',
              '测试时延 Oracle 还使用了测试计时结果，容易受测量噪声乐观影响，不能作为算法成果。50% 与 75% 的完整验证集筛选结果在 `analysis.json: validation_budget_screen`。', '',
              '## 数值一致性', '',
              '每个测试窗口的完整单步分支重放均匹配原生串行生成，但 BF16 批量验证并非逐位相同。', '']
    for name,a in runs.items():
        lines.append(f'- {name}：7 种稀疏候选共 {a["windows"]*7} 个窗口-候选对，{a["native_vs_batched_prefix_disagreements"]} 个接受边界与串行参考不同；完整模型自身批量验证也有 {a["full_model_batch_prefix_disagreements"]}/{a["windows"]} 个边界差异。')
    lines += ['', 'Dense 同前缀诊断中，BF16 的最大 logit 差达到 0.25–0.5，部分 top-2 分数并列；FP32 对照降至约 10^-5，诊断位置 top-1 一致。这支持数值敏感性解释，但不证明正式 BF16 实现严格无损。',
              '原始记录没有删除或改成一致。按串行参考重新计算接受数的敏感性结果保存在 `native_acceptance_sensitivity`；未把 FP32 诊断当作正式速度测试。', '',
              '## 研究决策与限制', '',
              '- 不直接进入 vLLM 集成或自定义稀疏内核：当前冻结的在线选择未跨过净收益门槛。不能把离线 Oracle 当作真实加速。',
              '- 后层/特定深度组恢复有效，不等于其中每个神经元都重要，更不等于聚类已找到语义机制；这是组级的真实计算干预。',
              '- 后续若继续，应先降低草稿本身的真实阶段时间，并检查专家并集与验证成本；而不是只增加定位器复杂度。',
              '- 结论只覆盖当前结构化剪裁、单请求、短上下文、四-token窗口、HF eager 后端；不否定其他稀疏结构、较长草稿、bonus token、并行重叠或成熟推理内核。',
              '- 保留全部 attention/KV，未测多请求吞吐、长上下文、采样分布等价，也没有声称优于 vLLM、EAGLE/DFlash。',
              '- 遵循 stop-that-shit 的范围约束：本轮完成有限机制与成本实验，保留负结果，没有扩展到目标模型训练或重写服务框架。', '',
              '分析修正记录：分片 ordinal 编码原先使 MoE 的均匀轮换只落在偶数组。现按提示索引与窗口索引实现预定的六组轮换，并补回归测试。仅重算已有反事实结果的均匀对照；没有改原始模型输出、冻结策略或其他主要比较。', '',
              '## 产物', '', '`PROTOCOL.md`：预先固定的方案；`README.md`：复现命令；`test_probe.py`：缓存隔离、确认计数、无标签策略、时延 Oracle、分片冻结、轮换分组测试。', '',
              '`results/{dense_main,moe_main}/` 内包含完整提示、所有候选记录、冻结策略、覆盖率、重复计时、分数据集 CSV 和统计 JSON。',
              '诊断另见 Dense 的 `precision_diagnostic_matched_cache.json` 与 MoE 的 `expert_union_diagnostic.json`。', '']
    (root/'REPORT.md').write_text('\n'.join(lines))
    print(root/'REPORT.md')


if __name__=='__main__':
    main()
