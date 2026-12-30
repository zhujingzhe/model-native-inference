"""Render all R03/R07 observations; selection stays in the saved policy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(root,name):return json.loads((root/name).read_text())


def table(summary,costs,names):
    lines=['| 方法 | D ms/token | vs均匀75 | 95%区间 | vsR02 | 草稿GPU时间比 | a1 | 条件a2 | 提交/轮 |',
           '|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for name in names:
        r=summary[name];s=r['vs_uniform75'];a=r['acceptance'];lo,hi=s['speedup_ci95']
        ratio=costs[name]['median_ms']/costs['uniform75']['median_ms'] if name in costs else None
        f=lambda x:'—' if x is None else f'{x:.4f}'
        lines.append(f'| {name} | {s["spec_ms_per_token"]:.4f} | {s["speedup"]:.4f}× | [{lo:.4f}, {hi:.4f}] | '
                     f'{r["vs_r02"]["speedup"]:.4f}× | {f(ratio)} | {f(a["a1"] if a else None)} | '
                     f'{f(a["conditional_a2"] if a else None)} | {f(a["mean_committed"] if a else None)} |')
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path)
    parser.add_argument('--repeat',type=Path);args=parser.parse_args();root=args.root
    policy=read(root,'policy.json');summary=read(root,'validation_summary.json')
    screen=read(root,'screen_summary.json');costs=read(root,'draft_costs.json')
    meta=read(root,'metadata.json');completion=read(root,'completion.json')
    repeat=read(args.repeat,'validation_summary.json') if args.repeat else None
    repeat_cost=read(args.repeat,'draft_costs.json') if args.repeat else None
    repeat_completion=read(args.repeat,'completion.json') if args.repeat else None
    lines=['# R03 / R07：补偿与块内位置预算实验结果（2026-09-30）','']
    for direction in ('r03','r07'):
        name=policy[direction];s=summary[name]['vs_uniform75']
        gate=completion['gates'][direction]['passed'] and bool(repeat_completion) and repeat_completion['gates'][direction]['passed']
        status='通过验证扩展门槛，仍需新留出确认' if gate else '未通过预注册扩展门槛'
        lines += [f'**{direction.upper()}：{status}。** 冻结主候选 `{name}` 的D为 '
                  f'{s["spec_ms_per_token"]:.4f} ms/token，相对均匀75速度比{s["speedup"]:.4f}×，'
                  f'95%配对区间[{s["speedup_ci95"][0]:.4f}, {s["speedup_ci95"][1]:.4f}]，'
                  f'延迟下降{s["latency_reduction"]*100:.4f}%。']
        r=summary[name]['vs_r02']
        lines += [f'相对冻结R02速度比{r["speedup"]:.4f}×，区间'
                  f'[{r["speedup_ci95"][0]:.4f}, {r["speedup_ci95"][1]:.4f}]。']
        if repeat:
            r=repeat[name]['vs_uniform75'];v=repeat[name]['vs_r02']
            lines += [f'独立进程复测：相对均匀75延迟下降{r["latency_reduction"]*100:.4f}%，'
                      f'速度比区间[{r["speedup_ci95"][0]:.4f}, {r["speedup_ci95"][1]:.4f}]；'
                      f'相对R02为{v["speedup"]:.4f}× '
                      f'[{v["speedup_ci95"][0]:.4f}, {v["speedup_ci95"][1]:.4f}]。']
        lines += ['']
    lines += ['运行时公共路径、目标和排名冻结；补偿仅改变草稿FFN写回，位置日程仅改变两次草稿使用的宽度。收益/损失按阶段耗时与接受前缀区分。',
              '这是复用历史32题的验证筛查，含8题选型；没有完整任务质量、采样分布、跨模型或新留出结论，不能宣称严格无损。','',
              '## 协议与冻结','',
              'Qwen3-8B / A800 GPU1 / batch1 / BF16目标 / W8草稿FFN和头，固定64token、D分母63、ignore EOS。',
              '训练沿用24提示×8位置，192位置，与激活评分使用相同提示/位置。验证明确复用上一轮32题；它们也在旧V验证清单中。训练/验证按源ID和规范化文本分离。',
              '候选、主比较、停止门槛见PROTOCOL.md。8题筛查后分别冻结bias625/bias75之一及两个相反日程之一；32题三次题内轮转计时后不重新选主方案。',
              '扩展要求两次独立进程均比均匀75延迟下降≥2%、区间下界>1，且比旧R02固定方案的区间下界>1；R07还需两个草稿token的实测GPU成本在±2%内。',
              '区间对题内重复取中位数，再按提示分域bootstrap；不把多次计时当独立提示。多候选验证/选择偏差仍存在。','',
              '## 32题全部结果','',table(summary,costs,list(summary)),'',
              '草稿时间比来自独立GPU事件微测，K1只生成一个草稿token，不能把其时间比与K2当成同样每轮工作量。',
              '所有方法在每题内共享、轮转AR/均匀75/R02对照，所有输出和计数保留；本表不排除变慢或输出不同的样本。','',
              '## 独立进程复测','']
    if repeat:
        lines += [table(repeat,repeat_cost,list(repeat)), '',
                  '复测从保存的plans.pt、coefficients.pt和policy读取，不重新校准/选型，使用同一32题。它检验运行稳定性，不是新的提示样本。','']
    else:lines += ['尚未执行，不能据单轮结果宣布通过扩展门槛。','']
    lines += ['## R03：局部拟合与闭环收益','',
              '均值偏置 `W_removed @ mean(a_removed)` 与[FLAP](https://arxiv.org/abs/2312.11983)的均值补偿机制一致，是已知机制的draft-only实现，不是新的方法。',
              '偏置/缩放融合到现有第三个FFN kernel的写回；gate/up和down kernel均复用。没有额外kernel启动，仍应计入额外读数据/运算的真实成本。',
              'scalar是每层单一最小二乘系数，拟合原训练位置的真实W8局部FFN输出到native输出。末六层保持全宽W8且不补偿。',
              '以下为前30层“各层相对MSE”的平均值，训练位置、native输入、最后BF16写回舍入之前的局部代理；不是任务质量或rollout误差。','',
              '| 宽度 | 无补偿 | 均值偏置 | 最小二乘缩放 |','|---|---:|---:|---:|']
    diag=read(root,'calibration_diagnostics.json')
    for name in ('w625','w75'):
        rs=[r for r in diag if r['width']==name and r['layer']<30]
        v=[np.mean([r[key] for r in rs]) for key in ('uncorrected_relative_mse','bias_relative_mse','scale_relative_mse')]
        lines.append(f'| {name} | {v[0]:.6f} | {v[1]:.6f} | {v[2]:.6f} |')
    b=summary['bias625']['vs_bare625'];sc=summary['scale625']['vs_bare625']
    lines += ['',f'同宽62.5%比较：均值偏置速度比 {b["speedup"]:.4f}× '
              f'[{b["speedup_ci95"][0]:.4f}, {b["speedup_ci95"][1]:.4f}]；缩放 {sc["speedup"]:.4f}×。',
              'bare6354在前30层保留7808通道（比bare625每层多128），是直接稍加宽对照；实际矩阵形状效率可非单调，不用FLOPs代替时间。',
              '本轮未进入低秩adapter/LoRA训练，因此不声称优于同参数LoRA或补偿方法之间的新颖性。若未过净收益门槛，按协议在此停止。','',
              '## R07：接受前缀与代价','',
              'high_low=(87.5%,62.5%)，low_high反向；都只作用于前30层，末六层全宽W8。',
              '块内使用两个预捕获Graph；每块从第一种预算开始。混合草稿KV由完整目标验证覆盖，不作为目标状态直接提交。',
              '在首条验证提示上，uniform(75,75)与原单一75的64token和接受计数逐位相同；两个日程、偏置两种宽度均检查已提交前缀不变、清空未来槽后logits相同。这是有限状态检查。','',
              '上述微测包含真实顺序Graph调用及输入/游标重置。宽度形状和切换一起计入总成本，没有把差值单独归因于纯切换开销。','',
              '## 输出与执行检查','',
              '主验证32题×3次×12方法，共1152条完整生成记录；全部64token、63个D间隔及接受/拒绝分支计数检查通过。',
              '本轮全部草稿方法与均匀75在32/32题输出相同；它们与AR只在20/32题相同。每个方法题内三次重复均稳定。',
              'AR、均匀75、R02各96条记录与上一轮R02验证的对应输出逐token一致；详见artifact_checks.json。',
              '这仅说明本轮没有新增这些已测输出分歧，不会消除R00已确认的q1/q3 BF16数值路径差异。','',
              '## 阶段profile与逐域结果','']
    profiles=read(root,'stage_profiles.json')
    for name in dict.fromkeys(['uniform75','r02',policy['r03'],policy['r07']]):
        stages=[s for r in profiles if r['method']==name for s in r['result']['stages']]
        lines.append(f'- `{name}`：两个草稿token {np.median([s["draft_gpu_ms"] for s in stages]):.4f} ms；'
                     f'q3验证 {np.median([s["verify_gpu_ms"] for s in stages]):.4f} ms；'
                     f'轮wall {np.median([s["round_wall_ms"] for s in stages]):.4f} ms。')
    for direction in ('r03','r07'):
        name=policy[direction]
        lines += ['',f'### {direction.upper()} `{name}`','',
                  '| 域 | 速度比vs均匀75 | 95%区间 |','|---|---:|---|']
        for domain,s in summary[name]['by_dataset'].items():
            lines.append(f'| {domain} | {s["speedup"]:.4f}× | [{s["speedup_ci95"][0]:.4f}, {s["speedup_ci95"][1]:.4f}] |')
        worse=sorted(summary[name]['per_prompt'],key=lambda r:r['baseline_ms']/r['spec_ms'])[:3]
        lines += ['','最慢的三个相对样本（均保留在主统计）：','']
        for r in worse:lines.append(f'- `{r["id"]}`：{r["baseline_ms"]/r["spec_ms"]:.4f}×。')
    lines += ['','## 资源与离线成本','',
              f'校准耗时 {read(root,"calibration_metadata.json")["seconds"]:.2f}s，192位置；运行进程总墙钟 '
              f'{completion["seconds"]:.1f}s；峰值allocated {completion["peak_allocated_gib"]:.3f} GiB / '
              f'reserved {completion["peak_reserved_gib"]:.3f} GiB。进程同时保留所有比较用权重/Graph，不能当单方法最低显存。',
              f'W8头 {meta["head_bytes"]:,} bytes；单一75 FFN {meta["packed_ffn_bytes"]["w75"]:,} bytes。',
              f'R07两套FFN合计 {meta["packed_ffn_bytes"]["w625"]+meta["packed_ffn_bytes"]["w875"]:,} bytes，'
              f'相对单75多 {meta["packed_ffn_bytes"]["w625"]+meta["packed_ffn_bytes"]["w875"]-meta["packed_ffn_bytes"]["w75"]:,} bytes；两位置共享同一个W8头。',
              '偏置、scale与同宽无补偿动作共享打包权重，额外张量bytes：'+json.dumps(meta['affine_bytes'])+'。',
              'GPU1顺序执行，GPU0保留既有vLLM进程。设备与软件版本、代码状态、本轮实验源文件快照保留于目录。','',
              '## 8题筛查完整记录','',table(screen,costs,list(screen)),'',
              '## 复现','',
              '在sparse_draft_probe目录，先检查GPU空闲；输出目录必须新建。默认明确复用已保存训练/验证集，不将重跑称为新测试。','',
              '```bash',
              'CUDA_VISIBLE_DEVICES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u roadmap_r03_r07.py --out results/r03_r07_reproduction',
              'CUDA_VISIBLE_DEVICES=1 HF_HUB_DISABLE_PROGRESS_BARS=1 /data1/workspace/jingzhe/miniconda3/envs/llm_infer/bin/python -u roadmap_r03_r07.py --out results/r03_r07_repeat_reproduction --frozen results/r03_r07_20260930',
              '```','',
              '原始screen.jsonl、validation.jsonl保留每次、每方法的P/D、tokens、分支计数；profile不混入主计时。policy在32题计时前保存。','']
    (root/'REPORT.md').write_text('\n'.join(lines))
    with (root/'summary.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['phase','method','ms_per_token','speedup_vs_uniform75','ci_low','ci_high','speedup_vs_r02'])
        for phase,rs in [('screen',screen),('validation',summary),('replication',repeat or {})]:
            for name,r in rs.items():
                s=r['vs_uniform75'];writer.writerow([phase,name,s['spec_ms_per_token'],s['speedup'],*s['speedup_ci95'],r['vs_r02']['speedup']])
    print(root/'REPORT.md')


if __name__=='__main__':main()
