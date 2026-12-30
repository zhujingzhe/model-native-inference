"""Assemble the completed campaign report from frozen final-test evidence."""
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
C = ROOT / 'results/longrun_20260930'


def read(path):
    return json.loads(path.read_text())


def ci(row):
    return '[' + ', '.join(f'{v:.4f}' for v in row['speedup_ci95']) + ']'


def main():
    assert read(C / 'final_analysis/completion.json')['status'] == 'complete'
    policy = read(C / 'final_selection.json')
    assert policy['status'] == 'frozen'
    p = read(C / 'final_analysis/prototype.json')
    f = read(C / 'final_analysis/framework.json')
    eos = read(C / 'final_analysis/eos_scope.json')
    acceptance = read(C / 'final_holdout/matched_comparisons.json')['r02']
    suite = read(C / 'framework_final_suite.status.json')
    assert len(suite) == 6 and all(r['exit_code'] == 0 for r in suite)
    pd = p['full_best']['r02']['all']['decode_ms']
    full = f['framework_test_full8']['comparisons']['framework_test_native_v2']['all']
    df = f['framework_test_dflash']['comparisons']['framework_test_native_v2']['all']
    full_total, df_total = full['total_ms'], df['total_ms']
    passed = pd['latency_reduction'] >= .02 and pd['speedup_ci95'][0] > 1
    verdict = '通过' if passed else '未通过预定门槛'
    labels = {'ar': '原型 AR', 'uniform75': 'W75 K2', 'r02': 'R02 K2',
              'full2': '全宽 W8 K2', 'full_best': '全宽 W8 K8'}
    lines = [
        '# 自草稿全路线图：本轮探索完成报告', '',
        '2026-09-30；R01–R32 均有对应证据，另含 R00 可信性检查。', '',
        f"在本机 Qwen3-8B、单 GPU、greedy、固定 64 token 的范围，全宽 W8 K8 的性能假设在最终 128 题验证中{verdict}；多数其他候选按实测门槛停止。",
        f"原型相对 R02 的 D 从 {pd['baseline_ms_per_token']:.4f} 降至 {pd['spec_ms_per_token']:.4f} ms/token（降低 {pd['latency_reduction']:.3%}，速度比 {pd['speedup']:.4f}×，95% CI {ci(pd)}）；框架相对默认原生的总请求耗时降低 {full_total['latency_reduction']:.3%}。",
        '宽度控制与同全宽 K2/K8 对照表明，主要进展来自保留更完整的量化草稿及摊薄验证成本，不能归为新的神经元剪枝创新。',
        '完整答案中仍存在修复与新错；2 个百分点质量界限、严格无损、新模型泛化和生产到达过程均未证明，框架接入另占约 22.76 GB allocated 显存。', '',
        '## 完成范围与证据入口', '',
        'R02/R03/R07 沿用此前实测停止结论；本次逐项探索其余 29 个方向，并扩展 R00 检查。',
        '“完成探索”指完成约定的最小实验，或在实测前提/成本门槛失败后停止；不表示所有方向都实现了部署版本，更不表示普遍否定某个研究方向。', '',
        '- [逐项证据矩阵](results/longrun_20260930/COVERAGE.md)：全部 33 行的结论、原始数据、代码和未覆盖范围。',
        '- [原型与机制](LONG_ROADMAP_BATCH_AB_REPORT.md)、[MoE](LONG_ROADMAP_MOE_REPORT.md)、[框架与双 GPU](LONG_ROADMAP_FRAMEWORK_REPORT.md)、[完整答案质量](LONG_ROADMAP_QUALITY_REPORT.md)。',
        '- [固定协议](LONG_ROADMAP_PROTOCOL.md)、[复现入口](LONG_ROADMAP_REPRODUCE.md)、[冻结决策](results/longrun_20260930/final_selection.json)。', '',
        '## 最终性能测试：冻结后 128 题', '',
        '2026-09-30 16:12:59 +08:00 冻结所有开发决策后，才打开最终测试。',
        '四域 GSM8K/MBPP/Dolly/AlpacaZH 各 32 题；排除可发现的历史源 ID、规范化文本和指令组。',
        '各方案每题 3 次，固定 64 输出、ignore EOS；全部题目保留。每题中位数聚合，按域分层、按提示 bootstrap 10,000 次。',
        '下述 95% 区间未作多重比较校正；主比较已在冻结文件声明，分域和其余两两比较是解释性统计。',
        '它验证同四域新提示的性能，不是未见任务域泛化。没有根据测试结果换方法、K 或 mask。', '',
        '### 原型', '',
        '“全宽”指保留 FFN 通道；W8 沿用原有草稿 FFN/head 量化路径。验证目标为 BF16，没有因全宽候选重新训练目标模型。', '',
        '| 冻结方案 | D ms/token | P ms/request | P+D ms/request | 对 R02 的 D 降低 | D 速度比 95% CI | 与 R02 输出相同 |',
        '|---|---:|---:|---:|---:|---|---:|',
    ]
    for name in policy['prototype_methods']:
        r = p[name]['r02']['all']
        d, pre, total = (r[k] for k in ('decode_ms', 'prefill_ms', 'total_ms'))
        lines.append(f"| {labels[name]} | {d['spec_ms_per_token']:.4f} | {pre['spec_ms_per_token']:.3f} | {64*total['spec_ms_per_token']:.3f} | {d['latency_reduction']:.3%} | {ci(d)} | {d['identical_prompts']}/128 |")
    width = p['full2']['r02']['all']['decode_ms']
    k = p['full_best']['full2']['all']['decode_ms']
    lines += ['', f"同 K2 的全宽 W8 相对 R02 降低 D {width['latency_reduction']:.3%}（CI {ci(width)}）；同全宽下 K8 相对 K2 再降低 {k['latency_reduction']:.3%}（CI {ci(k)}）。",
              'P 是原型实际 prefill 阶段，D 分母为之后的 63 token；总耗时直接对每次 P+D 求提示中位数，因此不必等于两个独立中位数之和。', '',
              '接受记录提供成本解释（全部 3 次重复汇总，仅作描述，不把轮次当独立统计样本）：', '',
              '| 方案 | 每轮平均提交 token | 草稿整块接受比例 |', '|---|---:|---:|']
    for name in ('uniform75', 'r02', 'full2', 'full_best'):
        a = acceptance[name]['acceptance']
        lines.append(f"| {labels[name]} | {a['mean_committed']:.4f} | {a['survival'][-1]:.3%} |")
    lines += ['',
              '| 域（各 32 题） | 全宽 K8 对 R02 的 D 降低 | 速度比 95% CI |', '|---|---:|---|']
    for domain, r in p['full_best']['r02'].items():
        if domain != 'all':
            d = r['decode_ms']
            lines.append(f"| {domain} | {d['latency_reduction']:.3%} | {ci(d)} |")
    lines += ['', '### 同一批输入上的 vLLM 框架', '',
              '固定 vLLM 0.30.0，目标 BF16，单 GPU、C1、每 GPU 3 GiB KV；启动/编译/warmup 与记录 IO 不计入请求耗时。',
              'custom proposer 与独立 4B 使用旧 runner，默认原生和 DFlash 使用 V2；旧原生作为匹配控制另列。总耗时是主要实际净收益，避免草稿工作转移到 TTFT 后夸大 D。', '',
              '| 冻结方案 | D ms/token | TTFT p50 ms | 总耗时 ms/request | 对默认原生总耗时降低 | 总速度比 95% CI | 与默认原生输出相同 |',
              '|---|---:|---:|---:|---:|---|---:|']
    for job in policy['framework_test_runs']:
        r = f[job['name']]
        q = r['comparisons']['framework_test_native_v2']['all']
        d, total = q['decode_ms'], q['total_ms']
        lines.append(f"| {job['label']} | {d['spec_ms_per_token']:.4f} | {r['summary']['1']['ttft_ms']['0.5']:.3f} | {64*total['spec_ms_per_token']:.3f} | {total['latency_reduction']:.3%} | {ci(total)} | {total['identical_prompts']}/128 |")
    lines += ['', f"全宽 W8 K8 对默认原生总耗时速度比为 {full_total['speedup']:.4f}×；DFlash 为 {df_total['speedup']:.4f}×（降低 {df_total['latency_reduction']:.3%}，CI {ci(df_total)}）。",
              'DFlash 是约 1.05B 新增训练参数的现有强替代，使用 15 proposals；与全宽 K8 的比较不是同 K 的架构消融，收益不属于免训练剪枝。', '',
              '| 域（各 32 题） | 全宽 K8 总耗时降低 | 速度比 95% CI | DFlash 总耗时降低 | 速度比 95% CI |',
              '|---|---:|---|---:|---|']
    for domain in p['full_best']['r02']:
        if domain == 'all':
            continue
        a = f['framework_test_full8']['comparisons']['framework_test_native_v2'][domain]['total_ms']
        b = f['framework_test_dflash']['comparisons']['framework_test_native_v2'][domain]['total_ms']
        lines.append(f"| {domain} | {a['latency_reduction']:.3%} | {ci(a)} | {b['latency_reduction']:.3%} | {ci(b)} |")
    lines += ['', '输出稳定性和 EOS 范围：', '']
    proto_stability = {name:p[name]['ar']['all']['decode_ms']['spec_repeat_stable'] for name in policy['prototype_methods']}
    framework_stability = {name:r['summary']['1']['repeat_stable_prompts'] for name,r in f.items()}
    if all(v==128 for v in [*proto_stability.values(), *framework_stability.values()]):
        lines.append('- 五种原型与六组框架方案，各自均有 128/128 提示在三次重复中输出相同；这不表示不同方案之间相同。')
    else:
        lines.append(f'- 各方案重复稳定提示数：原型 {proto_stability}；框架 {framework_stability}。')
    for group, rows in [('原型', eos['prototype']), ('框架', eos['framework'])]:
        counts = '、'.join(f"{labels.get(n,n)} {v['eos_before_last_token']}/128" for n, v in rows.items())
        lines.append(f'- {group}首次重复中，64 token 最后一位前已出现 EOS 的提示数：{counts}。')
    lines += ['- 原始 token、重复稳定性、每域全部比较和 EOS 位置保存在 [最终统计](results/longrun_20260930/final_analysis)。未过滤 EOS 提示，也不把截断固定长度计时当自然 EOS 延迟。', '',
        '## 开发阶段揭示的适用边界', '',
        '| 分支 | 实测结论及停止原因 |', '|---|---|',
        '| R01/R04/R05 校准、联合通道、小补偿 | 当前等量校准、局部 swap、hidden-MSE/ridge 候选未超过强对照门槛；不扩大训练。 |',
        '| R08–R11/R16 机制与预测 | KV 中介有有限案例，但没有可靠评分/控制器增量；匹配随机 mask 库 oracle 同样好，加入模块摘要反而降低留出 AUC。 |',
        '| R13/R15/R18/R19 组件 | 词表候选准确率下降、复用净成本上界不利、固定融合收益约 0.05%；不以 FLOPs/oracle 代替实际净收益。 |',
        '| R14/R17 长上下文 | 16 个完整 LongBench 输入，512 窗口使 2k/8k D 增加约 35.2%/27.2%；额外 INT8 KV 读副本仅改善约 0.18%/0.57%。 |',
        '| R20/R23 多 GPU | 旧取消点节省工作未缩短关键路径；新 TP2 独立 4B 草稿对默认 TP2 总耗时反而慢 2.323%。 |',
        '| R24–R28 MoE | 校准覆盖不足，局部重建优势未成为闭环延迟优势；8 题门槛未过。权重全部单卡驻留，没有专家跨卡/offload 传输前提，不人为制造预取场景。 |',
        '| R30 组合 | n-gram 混合在 W75 K2 有效，但加到最佳全宽 K8 上慢 0.459%；官方 n-gram 未胜默认 V2。 |',
        '| R31/R32 行为改变 | 两种近似远超 2pp 质量损失预算；数学通道增强未胜匹配随机/高激活对照。 |', '',
        '高并发数据属于 32 题开发曲线：C16 默认原生 1322.26 token/s/GPU、全宽 K8 139.26、独立 4B 1023.12、DFlash 1200.00。',
        'custom 草稿逐请求串行；W75 的 batch>1 关闭策略从 174.66 恢复到 1136.66，仍未超过原生。',
        '双 GPU 同资源下，TP2/DP2 的 C16 总吞吐为 1926.03/1351.35 token/s；TP2 相对单卡吞吐增加 45.66%，但每 GPU 吞吐降低 27.17%。',
        '这些都是固定输出、同步 wave、全局并发至 16 的描述性结果，不是生产服务 SLA、随机到达或更高负载 DP2 的结论。', '',
        '## 完整答案质量与可信性', '',
        '112 个独立开发任务（64 GSM8K、32 中英文合成算术、16 精确复制），自然 EOS、512 token 上限；所有截断判失败。',
        '原型 10 方法和实际框架 3 方法均已完成；数值/复制评分并不等于全面任务质量或严格指令遵循。', '',
        '| 实际框架方法 | 原冻结解析器正确 /112 | 显式事后解析复核 /112 | 相对原生修复 / 新错 |',
        '|---|---:|---:|---:|',
        '| 默认原生 | 105 | 107 | — |',
        '| 全宽 W8 K8 | 104 | 107 | 1 / 1 |',
        '| DFlash | 106 | 108 | 3 / 2 |', '',
        '保留原始评分，不作覆盖；复核只作为事后敏感性分析，处理明确答案后附带数字造成的解析错误，非盲评或完整推理审查。',
        '全宽/DFlash 的质量损失上界仍约 4.73/5.36 个百分点，不能据净正确数相近证明 2pp 质量界限。',
        '合成算术按数值可判正确，但要求“只输出整数”的严格格式得分三种框架均为 0/32。',
        'R31 纯压缩/隔块验证的复核正确数仅 22/77，对原型 AR 的 106 有明显损失；R32 数学增强/抑制 107/108，匹配随机/高激活 108/109，没有特异优势。',
        'R00 的前缀、未来清理、K8 状态及框架 KV 只读检查通过；有限精度/执行形状仍可改变 greedy 轨迹。框架关闭 proposer 的 10 个首次分歧均有至少一侧 top2 并列，其中 9 例确认两个实际不同 token 并列，不能外推全部差异无害。', '',
        '未覆盖采样分布等价、MBPP 代码执行正确性、框架 W75/4B 的自然 EOS 质量、其他模型/硬件以及更广任务泛化。', '',
        '## 产物与复现', '',
        '![实验统计图](results/longrun_20260930/final_analysis/campaign_results.png)', '',
        '[可导出 PDF](results/longrun_20260930/final_analysis/campaign_results.pdf)。图 A/B 为冻结测试，图 C/D 为开发曲线/质量，不能混作同一评估阶段。',
        '原始记录、冻结决策、失败日志、独立进程复测与脚本快照均保留；[复现文档](LONG_ROADMAP_REPRODUCE.md)说明环境、依赖和只重算统计的方法。',
        '没有修改公共原型推理文件或 vLLM 上游，也未提交/推送代码；新增实验脚本与报告留在工作区。', '',
    ]
    (ROOT / 'LONG_ROADMAP_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    coverage = read(C / 'coverage.json')
    assert [r['id'] for r in coverage['rows']] == [f'R{i:02d}' for i in range(33)]
    by_id = {r['id']: r for r in coverage['rows']}
    for name in ('R00', 'R02', 'R06', 'R12', 'R21', 'R29'):
        by_id[name]['evidence'].append('final_analysis')
    by_id['R06'].update(status='四格及全宽最终确认完成',
        finding=f"跳层四格失败；最终128同K2全宽比R02降低D {width['latency_reduction']:.3%}。",
        scope_and_uncovered='冻结后128题确认；W8为既有量化路径，强控制收益不称剪枝创新。')
    by_id['R12'].update(status='固定K独立复测及最终确认完成',
        finding=f"最终128题：全宽K8比同全宽K2降低D {k['latency_reduction']:.3%}，比R02降低 {pd['latency_reduction']:.3%}。",
        scope_and_uncovered='K在开发集选择后冻结；廉价动态未过门槛；同四域新提示，不代表新任务域泛化。')
    by_id['R21'].update(status='框架复测、完整答案及最终128完成',
        finding=f"最终128 C1全宽K8对默认原生总耗时降低 {full_total['latency_reduction']:.3%}，CI {ci(full_total)}；开发C16退化保留。")
    by_id['R29'].update(status='强替代复测、完整答案及最终128完成',
        finding=f"最终128 C1 DFlash对默认原生总耗时降低 {df_total['latency_reduction']:.3%}，CI {ci(df_total)}；4B同列最终对照。")
    coverage.update(status='complete', updated_at=time.time(),
        completion_definition='Every direction has bounded empirical exploration or evidence-based prerequisite stop; not universal refutation or deployment completion.')
    for row in coverage['rows']:
        row['evidence'] = list(dict.fromkeys(row['evidence']))
        assert all((C / rel).exists() for rel in row['evidence']), row['id']
        assert all((ROOT / rel).exists() for rel in row['code']), row['id']
    (C / 'coverage.json').write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + '\n')
    table = ['# 全路线图证据矩阵（本轮探索完成）', '', coverage['scope'], '',
             '完成表示当前有限experiments/前提检查已收尾；未覆盖范围逐项列出，不能把停止等同普遍否定。', '',
             '| 方向 | 状态 | 结论 | 范围与未覆盖 | 证据 / 代码 |', '|---|---|---|---|---|']
    for row in coverage['rows']:
        links = [f'[{rel}]({rel})' for rel in row['evidence']] + [f'[{rel}](../../{rel})' for rel in row['code']]
        table.append(f"| {row['id']} {row['title']} | {row['status']} | {row['finding']} | {row['scope_and_uncovered']} | {'<br>'.join(links)} |")
    (C / 'COVERAGE.md').write_text('\n'.join(table) + '\n')
    print('REPORT_COMPLETE', ROOT / 'LONG_ROADMAP_REPORT.md')


if __name__ == '__main__':
    main()
