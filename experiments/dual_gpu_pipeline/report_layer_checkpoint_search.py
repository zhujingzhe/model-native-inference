"""Publish the joint-search outcome, including no-improvement outcomes."""

import argparse
import csv
import json
from pathlib import Path

from benchmark_layer_checkpoint_search import spec_for
from benchmark_multidata_predictor import summarize
from layer_checkpoint_search import LAYERS
from report_multidata_predictor import accuracy_interval


def report_decode(root):
    """Publish the locked configuration's remeasurement, not a new search."""
    output = root / "DECODE_REPORT.md"
    csv_path = root / "decode_speed.csv"
    if output.exists() or csv_path.exists():
        raise FileExistsError("decode report exists; do not overwrite")
    measured = json.loads((root / "performance_decode.json").read_text())
    if not measured["completed"]:
        raise ValueError("decode measurement has not completed")
    selection = measured["selection"]
    lines = ["# D 阶段独立计时", "",
             f"冻结配置：K={selection['layer']}、C={selection['checkpoint']}、rank=128、CE+KL；不根据本次结果重选。", "",
             "- 复用上一轮测试提示词：短任务每数据集8条、较长任务每数据集4条，各3轮；这是计时补测，不是新独立测试集。",
             "- 每条请求分别运行无插桩 P+D 对照和分阶段计时，轮换配置及两种计时的先后顺序；两次都逐 token 核验。",
             "- P：请求准备、prefill、首 token 选择并准备好该 token；在首 token 边界同步两卡。",
             "- D：上述同步边界到生成结束、两卡工作全部完成；包含预测、拒绝重算、通信、主机调度和最终设备输出整理。",
             "- 输出 N 个 token，D 只计 N-1 个。D ms/token = ΣD秒 × 1000 / Σ(N-1)；D speedup = Σ单卡D秒 / Σ双卡D秒。",
             "- P+D 来自另外一次无边界插桩运行，不把它减去另一轮的 P 推算 D；加载、Graph capture、分词、CPU输出复制均不计时。",
             "- 95%CI按提示词配对重采样；重复轮次和token不是独立样本。", "",
             "## 纯 D 指标", "",
             "| 范围 | 单卡 D ms/token | K17 D ms/token | K18/选定 D ms/token | 选定 D speedup | D速度提升 | D倍率95%CI | P+D速度提升（另测） |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    scopes = []
    formal = []
    for block in measured["blocks"]:
        records = block["records"]
        formal.extend(records)
        for dataset in sorted({r["dataset"] for r in records}):
            scopes.append((dataset, [r for r in records if r["dataset"] == dataset]))
        scopes.append(("短任务汇总" if block["phase"] == "test" else "较长输入汇总", records))
        if block["phase"] == "test":
            scopes.append(("英文短任务汇总", [r for r in records if r["dataset"] in ("gsm8k", "mbpp", "dolly")]))
    csv_rows, prefill_lines = [], []
    for scope, records in scopes:
        decoded = summarize(records, decode=True)["overall"]
        total = summarize(records, bootstraps=0)["overall"]
        base, old, new = (decoded[name] for name in ("single_graph", "reference17", "selected"))
        lo, hi = new["prompt_bootstrap_95ci"]
        lines.append(f"| {scope} | {base['decode_ms_per_token']:.3f} | {old['decode_ms_per_token']:.3f} | {new['decode_ms_per_token']:.3f} | {new['speedup']:.4f}× | {new['speedup'] - 1:.2%} | [{lo:.3f}, {hi:.3f}] | {total['selected']['speedup'] - 1:.2%} |")
        prefill_lines.append(f"| {scope} | {base['prefill_mean_ms']:.3f} | {new['prefill_mean_ms']:.3f} |")
        for name, row in decoded.items():
            variant_records = [r for r in records if r["name"] == name]
            phased_total_ratio = (sum(r["phase_timing"]["total_seconds"] for r in variant_records) /
                                  sum(r["seconds"] for r in variant_records))
            ci = row.get("prompt_bootstrap_95ci", [1.0, 1.0])
            csv_rows.append({"scope": scope, "name": name, "decode_ms_per_token": row["decode_ms_per_token"],
                             "decode_tok_s": row["tok_s"], "decode_speedup": row["speedup"],
                             "decode_speed_gain": row["speedup"] - 1, "ci95_low": ci[0], "ci95_high": ci[1],
                             "prefill_mean_ms": row["prefill_mean_ms"], "total_speedup": total[name]["speedup"],
                             "phased_to_uninstrumented_total_ratio": phased_total_ratio,
                             "runs": row["runs"], "unique_prompts": row["unique_prompts"],
                             "decode_tokens": row["tokens"], "all_exact": row["all_exact"]})
    lines += ["", "## 首 token 边界前的 P 耗时（每请求平均）", "",
              "| 范围 | 单卡 P ms | 选定双卡 P ms |", "|---|---:|---:|", *prefill_lines,
              "", "## 正确性与边界", "",
              f"- 共 {len(formal)} 对计时运行（无插桩/分阶段合计 {2 * len(formal)} 次），每种计时核验 {sum(r['tokens'] for r in formal)} 个输出token。",
              f"- 无插桩输出全部一致：{all(r['exact_match'] for r in formal)}；分阶段输出全部一致：{all(r['phase_timing']['exact_match'] for r in formal)}。",
              "- 本次基线仍为自定义 CleanQwen3 BF16 单卡 CUDA Graph，不是 vLLM。目标模型的 bias/RMSNorm 与官方实现存在已知差异，本次未更改；一致性仅针对同一自定义 greedy 参考，不认证官方模型等价性。",
              "- batch=1、最多64个输出、无在线EOS判定，不代表多请求吞吐或每GPU效率，也不是HTTP服务端到端计时。",
              "- 分阶段计时多一次首token边界同步，可能影响执行；CSV保留分阶段运行总耗时/无插桩运行总耗时之比，此差异同时含计时扰动和运行波动。",
              "- `performance_decode.json` 保存逐提示词、逐轮次 P/D/P+D 与正确性；`decode_speed.csv` 保存各范围汇总。旧报告和旧选定配置不覆盖。"]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    output.write_text("\n".join(lines) + "\n")
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--decode-only", action="store_true", help="report performance_decode.json separately")
    args = parser.parse_args()
    root = args.directory
    if args.decode_only:
        report_decode(root)
        return
    output = root / "REPORT.md"
    if output.exists():
        parser.error("report exists")
    manifest = json.loads((root / "manifest.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    validation = json.loads((root / "performance_select.json").read_text())
    test = json.loads((root / "performance_test.json").read_text())
    accuracy = json.loads((root / "accuracy_test.json").read_text())
    training = [json.loads((root / f"training_layer{layer}.json").read_text()) for layer in LAYERS]
    assert all(r["completed"] for r in training + [validation, test, accuracy])
    lines = ["# 第 14–20 层与 B 停止点联合搜索", "",
             f"锁定配置：K={selection['layer']}，C={selection['checkpoint']}，rank=128，CE+KL，argmax。C=0 表示完整前段，不是关闭推测。", "",
             "## 范围与实验规则", "",
             "- 冻结同一自定义 CleanQwen3-8B、BF16、batch=1、greedy；目标权重、调度、注意力、KV 与旧默认配置均不修改。",
             "- 沿用上轮 1856 条混合语言训练、320 条验证，rank=128、0.5 CE+0.5 全词表 KL、温度1、6 epochs、lr=0.001、batch=64。",
             "- 第17层直接复用上轮自己的预测器；其余六层分别训练。每层按验证宏平均 token 一致率选择 epoch。不是跨层搬运同一个预测器。",
             "- 训练/验证沿已保存的真实目标 token 轨迹逐 token 重放前20层，不是批量 teacher forcing；每一个第17层 hidden 元素必须与原完整模型缓存完全相同。教师末层特征直接复用。",
             "- 43个层/停止点组合，每个验证数据集2条筛查；前三配置加当前 K17/C0，使用每数据集8条、两轮确认，按六数据集速度宏平均锁定。",
             "- 新测试336条（短256、较长80），与前两轮提示词、来源ID及可用指令/材料组去重；锁定配置后才采集测试轨迹与评测。",
             "- 英文LongBench经两轮排除并按材料去重只剩1条，本轮不纳入新的独立测试；保留英文较长Dolly、中文CMRC/LongBench和四类短任务。",
             "- 正式测速每短任务8条、每较长任务4条，各3轮，交替单卡、原K17/C0和选定方案；若选定C非0，还测同层完整前段对照。",
             "- 计时含prefill+decode，不含加载/capture/分词/CPU输出复制；最多64个输出、参考长度等同提供各路径，不含在线EOS判定开销。", "",
             "## 各层训练结果", "", "| 层 | 最佳epoch | 验证宏平均一致率 |", "|---:|---:|---:|"]
    for row in training:
        result = row["result"]
        lines.append(f"| {row['layer']} | {result['best_epoch']} | {result['validation']['macro_accuracy']:.2%} |")
    scan_rows = []
    for name, score in validation["scan_macro_speedups"].items():
        scan_rows.append({**spec_for(name), "validation_macro_speedup": score})
    with (root / "checkpoint_scan.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scan_rows[0]))
        writer.writeheader()
        writer.writerows(scan_rows)
    lines += ["", "## 初筛每层最快候选（验证结果，不是独立测试）", "",
              "| 层 | C | 验证宏平均提升 |", "|---:|---:|---:|"]
    for layer in LAYERS:
        best = max((r for r in scan_rows if r["layer"] == layer), key=lambda r: r["validation_macro_speedup"])
        lines.append(f"| {layer} | {best['checkpoint']} | {best['validation_macro_speedup'] - 1:.2%} |")
    lines += ["", "## 更大验证子集、两轮确认", "", "| 配置 | 验证宏平均提升 |", "|---|---:|"]
    for name, score in selection["validation_macro_speedups"].items():
        lines.append(f"| {name} | {score - 1:.2%} |")
    lines += ["", "## 新独立测试", "", "以下原方案和新方案在本轮相同提示词/缓存下比较；不能跨轮直接相减。"]
    relative, speed_rows = {}, []
    for block in test["blocks"]:
        paired = [{**r, "name": "single_graph" if r["name"] == "reference17" else r["name"]}
                  for r in block["records"] if r["name"] in ("reference17", "selected")]
        rel = summarize(paired)
        relative[block["phase"]] = rel
        lines += ["", "| 数据集 | 单卡tok/s | 原K17/C0 tok/s | 新配置tok/s | 原对单卡提升 | 新对单卡提升 | 新对原提升 | 新对原倍率95%CI |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        for dataset, variants in block["summary"]["datasets"].items():
            base, old, new = (variants[n] for n in ("single_graph", "reference17", "selected"))
            ratio = rel["datasets"][dataset]["selected"]
            lo, hi = ratio["prompt_bootstrap_95ci"]
            lines.append(f"| {dataset} | {base['tok_s']:.3f} | {old['tok_s']:.3f} | {new['tok_s']:.3f} | {old['speedup'] - 1:.2%} | {new['speedup'] - 1:.2%} | {ratio['speedup'] - 1:.2%} | [{lo:.3f}, {hi:.3f}] |")
            for name, row in variants.items():
                speed_rows.append({"split": block["phase"], "dataset": dataset, "name": name,
                                   "tok_s": row["tok_s"], "speedup": row["speedup"], "hit_rate": row["hit_rate"],
                                   "early_stops": row["early_stops"], "all_exact": row["all_exact"]})
        overall = block["summary"]["overall"]
        lo, hi = rel["overall"]["selected"]["prompt_bootstrap_95ci"]
        lines += ["", f"{block['phase']} 汇总：原对单卡提升 {overall['reference17']['speedup'] - 1:.2%}，新对单卡提升 {overall['selected']['speedup'] - 1:.2%}；",
                  f"新对原提升 {rel['overall']['selected']['speedup'] - 1:.2%}，倍率95%CI [{lo:.3f}, {hi:.3f}]。",
                  f"原/新命中率：{overall['reference17']['hit_rate']:.2%} / {overall['selected']['hit_rate']:.2%}。新方案提前停止次数：{overall['selected']['early_stops']}。"]
        if "selected_full_front" in overall:
            lines.append(f"同层完整前段对照：{overall['selected_full_front']['tok_s']:.3f} tok/s；分段选定方案：{overall['selected']['tok_s']:.3f} tok/s。")
        if block["phase"] == "test":
            english = summarize([r for r in block["records"] if r["dataset"] in ("gsm8k", "mbpp", "dolly")])
            relative["english_short_vs_single"] = english
            old, new = (english["overall"][n] for n in ("reference17", "selected"))
            lines += ["", f"原有三类英文短任务单独汇总：原对单卡 {old['speedup'] - 1:.2%}，新对单卡 {new['speedup'] - 1:.2%}，新对原 {new['tok_s'] / old['tok_s'] - 1:.2%}。"]
    with (root / "speed_test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(speed_rows[0]))
        writer.writeheader()
        writer.writerows(speed_rows)
    save = []
    for block in accuracy["results"]:
        for dataset, row in block["datasets"].items():
            lo, hi = accuracy_interval([r for r in block["per_prompt"] if r["dataset"] == dataset])
            save.append({"split": block["split"], "layer": block["layer"], "dataset": dataset,
                         **row, "ci95_low": lo, "ci95_high": hi})
    with (root / "accuracy_by_layer.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(save[0]))
        writer.writeheader()
        writer.writerows(save)
    lines += ["", "## 独立测试逐层预测一致率", "", "一致率是与目标greedy token一致，不是任务正确率。测试逐层结果不用于重选配置。", "",
              "| 数据集 | " + " | ".join(str(k) for k in LAYERS) + " |", "|---|" + "---:|" * len(LAYERS)]
    for dataset in sorted({r["dataset"] for r in save}):
        values = {r["layer"]: r["accuracy"] for r in save if r["dataset"] == dataset}
        lines.append("| " + dataset + " | " + " | ".join(f"{values[k]:.2%}" for k in LAYERS) + " |")
    formal = [r for b in validation["blocks"] + test["blocks"] for r in b["records"]]
    prefix_meta = [json.loads(p.read_text()) for split in ("train", "validation") for p in root.glob(f"{split}_*.json")]
    positions = sum(sum(r["positions"] for r in p["records"]) for p in prefix_meta)
    lines += ["", "## 正确性和限制", "",
              f"- 补采的 {positions} 个位置，第17层 hidden 共 {positions * 4096} 个BF16元素全部与旧完整模型缓存相同：{all(p['layer17_hidden_exact'] for p in prefix_meta)}。",
              f"- 正式测速 {len(formal)} 次、{sum(r['tokens'] for r in formal)} 个输出token全部一致：{all(r['exact_match'] for r in formal)}；含配置/轮次重复，不是独立样本数。",
              "- 每任务测速样本较少；置信区间按完整提示词配对重采样，不把token或重复轮次视为独立样本。若区间跨1，不声称已证明增益或退化。",
              "- 搜索只覆盖预设43个组合，不是每个整数停止点的穷举，也不证明全局最优；仅一个训练种子、一个模型、固定短输出。",
              "- 第17层和训练超参数来自此前实验，因此验证集被多轮使用；新的未见测试仍需保留，不能把验证排名当最终收益。",
              "- 无损仅针对同一自定义模型greedy参考，不是HF原模型等价性认证，不涵盖采样；双卡单请求收益不是每GPU吞吐收益。",
              "- 按stop-that-shit范围约束，本轮仅补采/训练预测器和搜索已有停止点，不修改推理引擎或旧默认配置。", "",
              "完整配置、来源、样本ID和排除原因见 `manifest.json`；全部43个组合见 `checkpoint_scan.csv`；逐层一致率见 `accuracy_by_layer.csv`；正式速度见 `speed_test.csv`。"]
    output.write_text("\n".join(lines) + "\n")
    (root / "relative_to_reference17.json").write_text(json.dumps(relative, indent=2))
    print(output, flush=True)


if __name__ == "__main__":
    main()
