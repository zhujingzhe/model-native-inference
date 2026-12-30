"""Export the fixed-layer bilingual ablation, including negative results."""

import argparse
import csv
import json
from pathlib import Path

from benchmark_multidata_predictor import summarize
from report_multidata_predictor import accuracy_interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    output = root / "REPORT.md"
    if output.exists():
        parser.error("report already exists")
    manifest = json.loads(args.manifest.read_text())
    training = [json.loads((root / f"training_rank{rank}.json").read_text()) for rank in (64, 128)]
    validation = json.loads((root / "performance_select.json").read_text())
    performance = json.loads((root / "performance_test.json").read_text())
    accuracy = json.loads((root / "accuracy_test.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    assert all(r["completed"] for r in training + [validation, performance, accuracy])
    chosen = selection["name"]
    lines = ["# 第 17 层混合语言预测器：数据、容量与目标函数对照", "",
             f"锁定候选：`{chosen}`；K=17、checkpoint=0（完整前段）、argmax、BF16、batch=1。",
             "目标模型、双卡调度、Graph、注意力、KV 实现均未修改；没有量化或层数搜索。", "",
             "## 数据和预先固定的实验规则", "",
             "| 划分 | 数据集 | 提示词数 |", "|---|---|---:|"]
    for split, counts in manifest["counts"].items():
        lines += [f"| {split} | {name} | {count} |" for name, count in counts.items()]
    lines += ["", "- 旧训练/验证样本保留；新测试提示词与上轮所有已用提示词不重叠，旧测试不用于本轮训练、验证或配置选择。",
              "- 新样本按来源 ID、归一化提示词/指令及可用上下文去重；CMRC 每篇上下文只取一个问题。保留 GSM8K/MBPP 官方测试边界。",
              "- 短输入不超过 448 token，缓存 512；长输入完整保留 512–4032 token，缓存 4096。未截断、未使用 chat template。",
              "- 原目标模型自行生成最多 64 token，遇 EOS 截断；只收集有下一轮推测机会的位置。数据集参考答案不用于预测器训练。",
              "- rank=64/128 × CE/CE+KL，共四个候选。CE+KL 为 0.5 CE + 0.5 全词表 KL(target || predictor)，温度 1；不是 top-k 近似。",
              "- 相同 rank 的两种目标函数使用相同初始化和 minibatch 顺序；均训练 6 epochs、lr=0.001、batch=64，按六数据集验证宏平均一致率选 epoch。",
              "- 最终候选只按六数据集验证端到端速度宏平均选择（每数据集 4 条、1 轮）；锁定后才采集/查看新测试。没有根据测试重选候选。",
              "- 正式测试短任务每数据集 8 条、长任务每数据集 4 条，各 3 轮；每条交替测单卡 Graph、旧预测器、新预测器，逐 token 检查一致。",
              "- 此次数据配比、epoch 上限与上一轮不同；旧/新对比衡量整套训练方案的净效果，不声称单独识别数据量的因果贡献。四个新候选之间才是容量/目标函数的受控对照。", "",
              "## 四个候选的验证结果", "",
              "| 候选 | 最佳 epoch | 验证宏平均一致率 | 验证宏平均吞吐提升 |",
              "|---|---:|---:|---:|"]
    for run in training:
        for row in run["results"]:
            gain = selection["validation_macro_speedups"][row["name"]] - 1
            lines.append(f"| {row['name']} | {row['best_epoch']} | {row['validation']['macro_accuracy']:.2%} | {gain:.2%} |")
    lines += ["", "## 新独立测试：单卡、旧预测器、新预测器", "",
              "下面各列使用本轮同一批提示词和缓存设置，不能直接与上轮 20.75% 相减。"]
    relative = {}
    for block in performance["blocks"]:
        lines += ["", "| 数据集 | 单卡 tok/s | 旧预测器 tok/s | 新预测器 tok/s | 旧对单卡提升 | 新对单卡提升 | 新对旧提升 | 新对旧倍率 95% CI |",
                  "|---|---:|---:|---:|---:|---:|---:|---|"]
        renamed = [{**r, "name": "single_graph" if r["name"] == "old_r64_ce" else r["name"]}
                   for r in block["records"] if r["name"] != "single_graph"]
        rel = summarize(renamed)
        relative[block["phase"]] = rel
        for dataset, rows in block["summary"]["datasets"].items():
            base, old, new = rows["single_graph"], rows["old_r64_ce"], rows[chosen]
            ratio = rel["datasets"][dataset][chosen]
            lo, hi = ratio["prompt_bootstrap_95ci"]
            lines.append(f"| {dataset} | {base['tok_s']:.3f} | {old['tok_s']:.3f} | {new['tok_s']:.3f} | {old['speedup'] - 1:.2%} | {new['speedup'] - 1:.2%} | {ratio['speedup'] - 1:.2%} | [{lo:.3f}, {hi:.3f}] |")
        rows = block["summary"]["overall"]
        lo, hi = rows[chosen]["prompt_bootstrap_95ci"]
        lines += ["", f"{block['phase']} 汇总：单卡 {rows['single_graph']['tok_s']:.3f}、旧 {rows['old_r64_ce']['tok_s']:.3f}、新 {rows[chosen]['tok_s']:.3f} tok/s；",
                  f"新对单卡提升 {rows[chosen]['speedup'] - 1:.2%}，倍率 95% CI [{lo:.3f}, {hi:.3f}]；新对旧提升 {rel['overall'][chosen]['speedup'] - 1:.2%}。",
                  f"旧/新运行时命中率：{rows['old_r64_ce']['hit_rate']:.2%} / {rows[chosen]['hit_rate']:.2%}。", ""]
        if block["phase"] == "test":
            legacy = summarize([r for r in block["records"] if r["dataset"] in ("gsm8k", "mbpp", "dolly")])
            stats = legacy["overall"]
            relative["english_short_control"] = legacy
            lines += [f"原有三类英文短任务单独汇总（仍为新提示词）：旧对单卡 {stats['old_r64_ce']['speedup'] - 1:.2%}，新对单卡 {stats[chosen]['speedup'] - 1:.2%}；",
                      f"新相对旧提升 {stats[chosen]['tok_s'] / stats['old_r64_ce']['tok_s'] - 1:.2%}。这与新增中文后的四任务总体不同。", ""]
    # Compact standalone per-dataset table is also available as CSV.
    speed_rows = []
    for block in performance["blocks"]:
        for dataset, variants in block["summary"]["datasets"].items():
            for name, r in variants.items():
                speed_rows.append({"split": block["phase"], "dataset": dataset, "name": name,
                                   "tok_s": r["tok_s"], "speedup": r["speedup"], "hit_rate": r["hit_rate"],
                                   "prompts": r["unique_prompts"], "all_exact": r["all_exact"]})
    with (root / "speed_test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(speed_rows[0]))
        writer.writeheader()
        writer.writerows(speed_rows)
    rows = []
    for block in accuracy["results"]:
        for dataset, r in block["datasets"].items():
            lo, hi = accuracy_interval([p for p in block["per_prompt"] if p["dataset"] == dataset])
            rows.append({"split": block["split"], "name": block["name"], "dataset": dataset,
                         **r, "ci95_low": lo, "ci95_high": hi})
    with (root / "accuracy_test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines += ["## 新测试全样本的 token 一致率", "", "一致率不是任务答题正确率。四个候选全部公开，但不按测试结果重选。", "",
              "| 数据集 | 旧 rank64 CE | 新 rank64 CE | 新 rank64 CE+KL | 新 rank128 CE | 新 rank128 CE+KL |",
              "|---|---:|---:|---:|---:|---:|"]
    variants = ["old_r64_ce", "mixed_r64_ce", "mixed_r64_ce_kl", "mixed_r128_ce", "mixed_r128_ce_kl"]
    for dataset in sorted({r["dataset"] for r in rows}):
        metrics = {r["name"]: r["accuracy"] for r in rows if r["dataset"] == dataset}
        lines.append("| " + dataset + " | " + " | ".join(f"{metrics[n]:.2%}" for n in variants) + " |")
    lines += ["", "## 独立预测开销微基准", "", "这些 GPU 时间可能与验证重叠，不可直接从端到端延迟中相减。", "",
              "| 缓存分组 | 预测器 | 小适配器 ms | 完整预测 ms |", "|---|---|---:|---:|"]
    for block in performance["blocks"]:
        for name, timing in block["predictor_timings"].items():
            lines.append(f"| {block['group']} | {name} | {timing['adapter_ms']:.4f} | {timing['trained_head_argmax_ms']:.4f} |")
    all_records = [r for b in validation["blocks"] + performance["blocks"] for r in b["records"]]
    metadata = [r for split in ("train", "validation", "test", "long_test") for p in root.glob(f"{split}_*.json") for r in json.loads(p.read_text())["records"]]
    lines += ["", "## 正确性与限制", "",
              f"- 正式测速 {len(all_records)} 次、{sum(r['tokens'] for r in all_records)} 个输出 token，全部一致：{all(r['exact_match'] for r in all_records)}。包含重复轮次，不是独立样本数。",
              f"- 采集轨迹 {len(metadata)} 条，其中 {sum(r['terminated_eos'] for r in metadata)} 条在 64 token 内 EOS；测速给所有路径相同的参考长度，不含在线 EOS 判定开销。",
              "- 正式时间含 prefill+decode，不含加载、Graph capture、分词和 CPU 输出复制；置信区间按完整提示词配对重采样，不把 token/重复轮次作为独立样本。",
              "- 仅对冻结的项目自定义 CleanQwen3 greedy 路径检查无损，不是 Hugging Face 原模型等价性认证，不涵盖随机采样。",
              "- 双卡单请求收益不代表每 GPU 吞吐提升；没有多 batch/并发测试。仅一个训练种子，小验证测速子集的候选排名有不确定性。",
              "- LongBench 使用未在上轮出现的剩余长度合格样本；英文只剩较小样本池。中文 CMRC/Alpaca 的提升不能自动推广到所有中文长文本。",
              "- 本轮按 stop-that-shit 范围约束仅扩展预测器训练和评测，保留旧默认配置与历史结果。", "",
              "## 数据来源", "",
              "- 中文指令：https://huggingface.co/datasets/hfl/alpaca_zh_51k",
              "- 中文阅读：https://github.com/ymcui/cmrc2018",
              "- 英文数学：https://github.com/openai/grade-school-math",
              "- 英文代码：https://github.com/google-research/google-research/tree/master/mbpp",
              "- 英文指令：https://huggingface.co/datasets/databricks/databricks-dolly-15k",
              "- 跨域长文本：https://huggingface.co/datasets/zai-org/LongBench", "",
              "来源版本/URL、提示词、ID、划分与规则见 `../data/manifest.json`；训练、验证、测试和选择记录均保存在本目录。"]
    output.write_text("\n".join(lines) + "\n")
    (root / "relative_to_old.json").write_text(json.dumps(relative, ensure_ascii=False, indent=2))
    print(output, flush=True)


if __name__ == "__main__":
    main()
