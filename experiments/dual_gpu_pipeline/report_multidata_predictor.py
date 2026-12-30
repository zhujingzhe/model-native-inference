"""Export complete layer/dataset accuracy tables and a concise experiment report."""

import argparse
import csv
import json
from pathlib import Path
import random


def accuracy_interval(rows, repeats=1000):
    rows = [r for r in rows if r["positions"]]
    rng = random.Random(20260923)
    values = []
    for _ in range(repeats):
        sample = [rng.choice(rows) for _ in rows]
        values.append(sum(r["correct"] for r in sample) / sum(r["positions"] for r in sample))
    values.sort()
    return values[int(repeats * 0.025)], values[int(repeats * 0.975)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    output = root / "REPORT.md"
    if output.exists():
        parser.error("report exists")
    training = json.loads((root / "training.json").read_text())
    validation = json.loads((root / "performance_validation.json").read_text())
    accuracy = json.loads((root / "accuracy_test.json").read_text())
    performance = json.loads((root / "performance_test.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    if not all(r["completed"] for r in (training, validation, accuracy, performance)):
        parser.error("experiment phases incomplete")
    rows = []
    for source, blocks in (("validation", training["results"]), ("held_out", accuracy["results"])):
        for block in blocks:
            for variant in ("raw", "trained"):
                metrics = block[variant]
                for dataset, aggregate in metrics["datasets"].items():
                    prompts = [r for r in metrics["per_prompt"] if r["dataset"] == dataset]
                    lo, hi = accuracy_interval(prompts)
                    rows.append({"split": source, "layer": block["layer"], "variant": variant,
                                 "dataset": dataset, "prompts": aggregate["prompts"],
                                 "positions": aggregate["positions"], "correct": aggregate["correct"],
                                 "accuracy": aggregate["accuracy"], "ci95_low": lo, "ci95_high": hi})
    with (root / "accuracy_by_layer_dataset.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    records = [r for b in validation["blocks"] + performance["blocks"] for r in b["records"]]
    short = next(b for b in performance["blocks"] if b["phase"] == "test")
    trained = short["summary"]["overall"]["trained"]
    baseline = short["summary"]["overall"]["single_graph"]
    lines = ["# 多数据集、逐层预测器与双卡收益平衡实验", "",
             f"锁定配置：K={selection['layer']}，B checkpoint={selection['checkpoint']}，mode={selection['mode']}，threshold={selection['threshold']}。",
             "checkpoint=0 表示完整 speculative front，不是跳过 B。", "",
             f"独立短上下文测速：{baseline['tok_s']:.3f} → {trained['tok_s']:.3f} tok/s；总时间汇总提升 {(trained['speedup'] - 1) * 100:.2f}%；数据集宏平均相对提升 {(trained['dataset_macro_speedup'] - 1) * 100:.2f}%。", "",
             f"短任务汇总净提升的配对提示词 bootstrap 95% 区间为 {(trained['prompt_bootstrap_95ci'][0]-1)*100:.2f}%–{(trained['prompt_bootstrap_95ci'][1]-1)*100:.2f}%。点估计达到 20%，但不能保证换一批请求仍超过 20%。", "",
             "## 设计与适用范围", "",
             "- 冻结项目自定义 CleanQwen3-8B，seed=20260923；BF16、batch=1。没有更新目标模型权重。",
             "- GSM8K、MBPP、Dolly 各 192 train / 64 validation / 128 test；按完整题目/指令去重划分。保留官方 GSM8K、MBPP 测试集边界。",
             "- 短输入限制为 448 token，缓存 512。LongBench multifieldqa_en/zh 各 24 条，完整输入 512–4032 token，缓存 4096；均未参加训练或配置选择。",
             "- 全部第 16–32 层用同一轨迹训练 rank=64 预测头，每头 528,384 参数，8 epochs，按验证集选择 epoch。",
             "- 验证测速：17 层各 4 提示词/数据集扫描；前三层各 8 提示词/数据集搜索 checkpoint 和阈值，再以两轮确认锁定全局配置。",
             "- 独立准确率使用全部测试提示词；短上下文测速每数据集预定 16 条，长上下文每任务 8 条，各 3 轮。",
             "- 输出到 EOS 截断，最多 64 token；测速将参考轨迹长度预先等同提供给各路径，不计在线 EOS 检测开销，不计任何 EOS 后续 token。",
             "- 无观测开销的正式 wall time 含 prefill+decode；排除加载、capture、分词、CPU 输出复制。prefill/decode 及命中/失败诊断另跑，不混入正式速度。",
             "- 所有层、停止点、阈值与 epoch 只用验证集选择。查看测试逐层结果后不重新挑配置。", "",
             "## 独立测试各层准确率（训练预测头）", "",
             "这里的准确率是与完整目标模型下一个 greedy token 的一致率，不是数学答题正确率或代码 pass@1。", "",
             "| 层 | GSM8K | MBPP | Dolly | LongBench EN | LongBench ZH |",
             "|---:|---:|---:|---:|---:|---:|"]
    datasets = ("gsm8k", "mbpp", "dolly", "multifieldqa_en", "multifieldqa_zh")
    for layer in range(16, 33):
        entries = [next(r for r in rows if r["split"] == "held_out" and r["layer"] == layer and r["variant"] == "trained" and r["dataset"] == d) for d in datasets]
        lines.append(f"| {layer} | " + " | ".join(f"{r['accuracy'] * 100:.2f}%" for r in entries) + " |")
    lines += ["", "原始预测头、各层有效位置数和按完整提示词重采样的 95% 区间见 `accuracy_by_layer_dataset.csv`。", "",
              "## 锁定配置的独立测速", "",
              "| 数据集 | 独立提示词 | 单卡 Graph tok/s | 原始预测 tok/s | 训练预测 tok/s | 净提升 | 95% 配对提示词区间（倍率） |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for block in performance["blocks"]:
        for dataset, summary in block["summary"]["datasets"].items():
            b, raw, tr = summary["single_graph"], summary["raw"], summary["trained"]
            lo, hi = tr["prompt_bootstrap_95ci"]
            lines.append(f"| {dataset} | {tr['unique_prompts']} | {b['tok_s']:.3f} | {raw['tok_s']:.3f} | {tr['tok_s']:.3f} | {(tr['speedup']-1)*100:.2f}% | [{lo:.3f}, {hi:.3f}] |")
    lines += ["", "置信区间按提示词配对重采样，重复轮次和同一序列 token 不作为独立样本；小规模筛查与验证选择仍存在不确定性。", "",
              "## 独立诊断（不计入正式速度）", "",
              "仅在每数据集一条提示词上分解 prefill/decode；这些不是全数据集平均。decode 包含验证、推测、通信与控制开销。", "",
              "| 数据集 | 路径 | Prefill ms | Decode ms/token |", "|---|---|---:|---:|"]
    for block in performance["blocks"]:
        if block["phase"] != "test":
            lines += ["| 数据集 | 路径 | Prefill ms | Decode ms/token |", "|---|---|---:|---:|"]
        for row in block["diagnostics"]:
            decode = f"{row['decode_ms_per_token']:.3f}" if row["decode_ms_per_token"] is not None else "N/A"
            lines.append(f"| {row['dataset']} | {row['name']} | {row['prefill_ms']:.3f} | {decode} |")
        lines += ["", f"{block['phase']} 预测 GPU 微基准：`{json.dumps(block['predictor_gpu_timings'])}`。", ""]
        for hit in (False, True):
            values = [r["resolve_host_ms"] for r in block["resolve_profile"] if r["hit"] == hit]
            if values:
                lines.append(f"- {'命中' if hit else '失败'}：确认阶段平均壁钟 {sum(values)/len(values):.4f} ms（{len(values)} 次，单提示词诊断）。")
        lines += ["", "确认阶段壁钟包含决策比较、必要的等待以及命中时的剩余分段，不等同于纯 GPU 计算或可直接相加的失败成本。", ""]
    lines += [
              "## 验证层扫描（不是独立测试速度）", "",
              "| 层 | B 停止点 | 三数据集宏平均净提升 |", "|---:|---:|---:|"]
    for block in validation["blocks"]:
        if block["phase"] == "scan":
            speedup = block["summary"]["overall"]["trained"]["dataset_macro_speedup"]
            lines.append(f"| {block['layer']} | {block['checkpoint']} | {(speedup-1)*100:.2f}% |")
    lines += ["", "## 联合搜索后的验证确认（两轮）", "",
              "| 预测层 | B 停止点 | 模式 | 汇总净提升 | 数据集宏平均净提升 |",
              "|---:|---:|---|---:|---:|"]
    for block in validation["blocks"]:
        if block["phase"] == "confirm":
            row = block["summary"]["overall"]["trained"]
            lines.append(f"| {block['layer']} | {block['checkpoint']} | {block['mode']} | {(row['speedup']-1)*100:.2f}% | {(row['dataset_macro_speedup']-1)*100:.2f}% |")
    lines += ["", "第 17 层在这些候选中选中了完整前段；第 19 层则选中先算 17 层、验证后再算剩余 2 层。提前停止机制仍保留，不能据此断言它在所有分割点都更快或更慢。", ""]
    lines += ["", "## 正确性、限制与数据来源", "",
              f"正式运行共 {len(records)} 次，比较 {sum(r['tokens'] for r in records)} 个输出 token；全部一致：{all(r['exact_match'] for r in records)}。数量包括不同配置和重复轮次，并非独立样本数量。",
              "",
              "无损检查仅相对于同一份自定义模型 greedy 路径，不是 Hugging Face 原模型等价性认证，不涵盖随机采样。保留旧配置与旧实验；本轮不涉及 vLLM、多 batch、目标模型量化或双完整副本角色交换。",
              "",
              "净加速是两张 GPU 对单请求相对单卡的收益，不是每 GPU 吞吐或资源效率提升。此次每层只有一个训练随机种子；分层扫描采用预设初始停止点，再只对前三候选联合搜索，因此不是全配置空间最优性的证明。",
              "",
              "LongBench 是未参与选择的跨域检查，未为长上下文另调停止点。实际预填充、KV 读取开销与短上下文不同，不能把它与短任务混成一个收益数字。",
              "",
              "本轮为公开数据集的固定、长度筛选子集，不是全量官方任务分数；不能据此声称适用于所有任务或生产负载。",
              "",
              "本轮短缓存为 512，提示词也不同于此前手写 pilot（缓存 256）；不能把两轮净提升直接相减，声称是同一负载的改进幅度。有效对照是本轮同提示词、同缓存的单卡/原始预测/训练预测结果。",
              "",
              "- GSM8K: https://github.com/openai/grade-school-math",
              "- MBPP: https://github.com/google-research/google-research/tree/master/mbpp",
              "- Dolly: https://huggingface.co/datasets/databricks/databricks-dolly-15k",
              "- LongBench: https://huggingface.co/datasets/zai-org/LongBench",
              "",
              "来源修订版本、样本 ID、筛选数、固定提示词见 `../data/manifest.json`。",
              "全部训练记录见 `training.json`；逐 token 验证、全部耗时与独立诊断见 `performance_validation.json`、`performance_test.json`；锁定记录见 `selection.json`。",
              "",
              "复现命令见项目 README 的 Multi-dataset layer/checkpoint/gate experiment。按 stop-that-shit 范围约束，本轮只扩展预测器评测，没有修改目标模型或旧默认推理配置。", ""]
    output.write_text("\n".join(lines))
    print(output)
    print(json.dumps({"selection": selection, "short_test": short["summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
