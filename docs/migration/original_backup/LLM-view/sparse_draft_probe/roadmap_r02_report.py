"""Rebuild the R02 validation report from saved prompt-level measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(root, name):
    return json.loads((root/name).read_text())


def table(rows):
    lines = ['| 方案 | D ms/token | 相对均匀75速度比 | 95%配对区间 | 草稿成本比 | a1 | 条件a2 | 提交/轮 |',
             '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in rows:
        s,a = r['vs_uniform75']['overall'],r['acceptance']
        ci = s['speedup_ci95']
        lines.append(f'| {r["policy"]["name"]} | {s["spec_ms_per_token"]:.4f} | {s["speedup"]:.4f}× | '
                     f'[{ci[0]:.4f}, {ci[1]:.4f}] | {r["draft_cost_ratio"]:.4f} | {a["a1"]:.4f} | '
                     f'{a["conditional_a2"]:.4f} | {a["mean_committed"]:.4f} |')
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--repeat',type=Path);args=p.parse_args()
    root=args.root
    screen=load(root,'screen_summary.json');validation=load(root,'validation_summary.json')
    completion=load(root,'completion.json');meta=load(root,'metadata.json');policy=load(root,'policy.json')
    primary=validation[0];s=primary['vs_uniform75']['overall'];ar=primary['vs_ar']['overall']
    repeat=load(args.repeat,'validation_summary.json')[0] if args.repeat else None
    passed=completion['primary_validation_gate'] and bool(args.repeat) and load(args.repeat,'completion.json')['primary_validation_gate']
    c=primary['policy']['groups'];ci=s['speedup_ci95']
    first = '通过验证阶段扩展门槛；最终留出测试仍需完成' if passed else '未通过预注册扩展门槛，保留负结果并停止扩大 R02'
    lines=[f'# R02 层间实际成本分配：{first}', '',
      f'在本轮五组、小网格、固定激活评分的范围内，{("候选通过预设工程门槛" if passed else "候选未通过预设工程门槛；这不等于否证所有非均匀预算收益")}。',
      f'冻结方案相对均匀75的 D 为 {s["spec_ms_per_token"]:.4f} 对 {s["baseline_ms_per_token"]:.4f} ms/token，速度比 {s["speedup"]:.4f}×，95%区间 [{ci[0]:.4f}, {ci[1]:.4f}]。',
      '公共内核、目标、K2、W8 头和评分数据均固定；差异仅来自层组宽度与由此改变的接受前缀，阶段计时单独保存。',
      '严格 greedy 等价、完整任务质量、独立新题测试、跨模型与成熟框架尚未完成；本报告仅为固定64-token验证筛查。', '',
      '## 冻结协议与数据', '',
      'GPU 1，Qwen3-8B，batch1，BF16目标，W8组128草稿FFN和头，K=2；首token后63个D间隔，忽略EOS。',
      '沿用24个训练提示、192位置的激活排序。32个验证提示四域均衡，前8个用于筛查；32题复测包含这8题，因此不是独立数据确认。',
      '按源ID与规范化文本排除所有P历史清单；跨分支审计发现32题均见于旧V验证清单，故不能称为全新留出。独立进程复测只检查运行稳定性，不增加独立提示数。',
      '主比较在8题筛查后冻结，再运行32题、题内三次轮转顺序计时。置信区间按提示分层bootstrap，三次计时先取题内中位数；筛查区间不校正多重比较。',
      '门槛：两次独立运行均需相对均匀75延迟下降至少2%、区间下界>1、草稿实测成本在±2%内；不足则停止，不根据大验证集另选赢家。', '',
      f'冻结方案：`{policy["chosen"]["name"]}`，五组通道数 `{c}`，每组六层，末六层12288。',
      f'对应宽度：`{[n/12288 for n in c]}`；所有层仍为W8草稿，不将末六层误写成BF16。', '',
      '## 32题主验证及必要对照', '', table(validation), '',
      f'主方案相对完整AR：{ar["spec_ms_per_token"]:.4f} / {ar["baseline_ms_per_token"]:.4f} ms/token，{ar["speedup"]:.4f}×。这是已有推测方案与本轮宽度方案的总体结果，不能把全部收益归到本轮R02。', '',
      '每个候选都有邻接重测的uniform75与AR；表内速度比来自各自配对记录，不能用不同候选行的绝对时间直接相除。', '',
      '## 各域与失败样本', '',
      '| 域 | 基线 ms/token | 候选 ms/token | 速度比 | 95%区间 |',
      '|---|---:|---:|---:|---|']
    for domain,stats in primary['vs_uniform75']['by_dataset'].items():
        interval=stats['speedup_ci95']
        lines.append(f'| {domain} | {stats["baseline_ms_per_token"]:.4f} | {stats["spec_ms_per_token"]:.4f} | '
                     f'{stats["speedup"]:.4f}× | [{interval[0]:.4f}, {interval[1]:.4f}] |')
    a,b=primary['acceptance'],primary['baseline_acceptance']
    lines += ['',f'首草稿接受 a1：{b["a1"]:.4f} → {a["a1"]:.4f}；条件第二草稿接受：'
              f'{b["conditional_a2"]:.4f} → {a["conditional_a2"]:.4f}；提交/轮：'
              f'{b["mean_committed"]:.4f} → {a["mean_committed"]:.4f}。',
              '逐题下降最多的三个样本（保留在主统计中）：', '']
    worst=sorted(primary['vs_uniform75']['per_prompt'],key=lambda r:r['baseline_ms']/r['spec_ms'])[:3]
    for r in worst:
        lines.append(f'- `{r["id"]}`：速度比 {r["baseline_ms"]/r["spec_ms"]:.4f}×。')
    lines += ['', '## 独立进程复测', '']
    if repeat:
        lines += [table([repeat]), '', '复测沿用已冻结主方案与同一32题，不重新筛选。', '']
    else:
        lines += ['尚未完成，不能据单次运行宣布通过。', '']
    lines += ['## 首轮8题全部候选（探索性）', '', table(screen), '',
      '组合预测采用实测单组草稿成本和实测q3验证成本；提交量的可加性只作为选三个组合的启发式，最终判断依赖闭环复测。',
      '随机对照使用固定seed；全局激活对照仅用训练校准中保留的激活总量选择同通道预算的层组交换。参数预算相同不代表毫秒相同。', '',
      '## 阶段成本与资源', '']
    profiles=load(root,'stage_profiles.json')
    for action in ('uniform75',primary['policy']['name']):
        stages=[s for r in profiles if r['action']==action for s in r['result']['stages']]
        lines.append(f'- `{action}`：profile轮数 {len(stages)}，两个草稿token GPU中位数 '
          f'{np.median([s["draft_gpu_ms"] for s in stages]):.4f} ms，q3验证 '
          f'{np.median([s["verify_gpu_ms"] for s in stages]):.4f} ms，轮wall '
          f'{np.median([s["round_wall_ms"] for s in stages]):.4f} ms。')
    lines += ['',f'草稿FFN打包：基线 {meta["baseline_ffn_bytes"]:,} bytes，主候选 {primary["ffn_bytes"]:,} bytes；W8头 {meta["head_bytes"]:,} bytes。',
      f'本轮搜索进程峰值 allocated {completion["peak_allocated_gib"]:.3f} GiB / reserved {completion["peak_reserved_gib"]:.3f} GiB，墙钟 {completion["seconds"]:.1f}s。这是同时保留比较用权重和Graph的研究进程峰值，不是单方案最低显存。',
      '每个候选打包/capture耗时保存在summary的setup_seconds；GPU0预存vLLM进程未改动，GPU1计时期间没有并行实验，设备状态记录于metadata和system_observations。', '',
      '## 结论边界与复现', '',
      first+'。',
      '本结果不能否证所有非均匀剪枝；仅覆盖五组、三个配对组合和本轮校准/任务分布。未通过时不继续扩展层级搜索、训练selector或打开最终测试。',
      '[FLAP](https://arxiv.org/abs/2312.11983)已有非均匀结构化剪枝与偏置补偿，本轮不作新颖性声明。', '',
      '从 sparse_draft_probe 运行，先检查GPU空闲，输出目录必须新建：', '',
      '```bash',
      'CUDA_VISIBLE_DEVICES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u roadmap_r02.py --out results/r02_reproduction --dataset results/r02_budget_20260930/dataset.json',
      'CUDA_VISIBLE_DEVICES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u roadmap_r02.py --out results/r02_repeat_reproduction --frozen results/r02_budget_20260930',
      '```', '',
      '第一条在相同验证题上重新跑筛查；第二条精确复现冻结主比较，读取已保存的dataset和chosen.pt。不指定--dataset会尝试从P历史清单外另取32题，剩余池可能不足。--dataset是实验完成后补充的复现入口，不改变本轮已运行记录。',
      '原始screen.jsonl/validation.jsonl保留所有tokens、P/D时间、接受计数及失败；阶段profile不混入主计时。配置policy.json在32题复测之前保存。', '']
    (root/'REPORT.md').write_text('\n'.join(lines))
    with (root/'summary.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['phase','candidate','ms_per_token','speedup_vs_uniform75','ci_low','ci_high','draft_cost_ratio','a1','conditional_a2','committed'])
        for phase,rows in [('screen',screen),('validation',validation),('replication',[repeat] if repeat else [])]:
            for r in rows:
                s=r['vs_uniform75']['overall'];a=r['acceptance']
                writer.writerow([phase,r['policy']['name'],s['spec_ms_per_token'],s['speedup'],*s['speedup_ci95'],r['draft_cost_ratio'],a['a1'],a['conditional_a2'],a['mean_committed']])
    print(root/'REPORT.md')


if __name__=='__main__':main()
