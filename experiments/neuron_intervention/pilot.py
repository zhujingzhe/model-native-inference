"""Frozen dense/MoE neuron interventions on held-out, one-digit reasoning tasks.

Research harness, NOT a fast inference implementation. Only the last prompt
position is intervened on. Prefix KV and unmodified lower layers are reused for
counterfactual suffixes. A no-op replay must match the native forward exactly.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def make_data(counts, seed=20260926):
    """Independent programs and disjoint prompt wrappers across splits."""
    result, seen = {}, set()
    for si, (split, count) in enumerate(counts.items()):
        rng = random.Random(seed + si * 100003)
        rows = []
        for i in range(count):
            task = (i // 2) % 2
            language = "zh" if i % 2 else "en"
            steps = (1, 2, 4, 8)[(i // 4) % 4]
            while True:
                if task == 0:
                    initial = [rng.randrange(10) for _ in range(3)]
                    values = dict(zip("abc", initial))
                    ops = []
                    for _ in range(steps):
                        dst, src = rng.sample(list("abc"), 2)
                        if rng.random() < 0.25:
                            ops.append(["swap", dst, src])
                            values[dst], values[src] = values[src], values[dst]
                        else:
                            mul, bias = rng.choice([1, 2, 3, 7]), rng.randrange(10)
                            ops.append(["set", dst, src, mul, bias])
                            values[dst] = (values[dst] + mul * values[src] + bias) % 10
                    target = rng.choice(list("abc"))
                    signature = json.dumps([task, initial, ops, target])
                    answer = values[target]
                    program = "; ".join(f"{k}={v}" for k, v in zip("abc", initial)) + "\n"
                    for op in ops:
                        if op[0] == "swap":
                            program += f"{op[1]}, {op[2]} = {op[2]}, {op[1]}\n"
                        else:
                            _, dst, src, mul, bias = op
                            program += f"{dst} = ({dst} + {mul}*{src} + {bias}) % 10\n"
                    question = f"Final {target}?" if language == "en" else f"最后的 {target} 是多少？"
                else:
                    initial = rng.randrange(10)
                    answer, expression, ops = initial, str(initial), []
                    for _ in range(steps):
                        op, val = rng.choice(["+", "-", "*"]), rng.randrange(1, 10)
                        ops.append([op, val])
                        answer = {"+": lambda: answer + val, "-": lambda: answer - val,
                                  "*": lambda: answer * val}[op]() % 10
                        expression = f"({expression} {op} {val})"
                    signature = json.dumps([task, initial, ops])
                    program = expression + " % 10"
                    question = "Value?" if language == "en" else "结果是多少？"
                if signature not in seen:
                    seen.add(signature)
                    break
            en = ["Solve exactly. Return just one digit (0-9), without explanation.",
                  "Work out the answer internally; output a single decimal digit only.",
                  "Give only the final digit, with no reasoning or other text.",
                  "Answer this exercise using exactly one digit and nothing else."]
            zh = ["请准确计算，只输出一个数字（0到9），不要解释。",
                  "请在心中计算，回答只能包含一位十进制数字。",
                  "仅给出最终的一位数字，不要推理过程或其他文字。",
                  "完成下面的题目，只用一个数字作答。"]
            rules = ("Execute assignments in order; swaps are simultaneous. % 10 means the nonnegative remainder."
                     if language == "en" else "按顺序执行赋值，交换为同时交换。% 10 表示取0到9之间的非负余数。")
            prompt = (en if language == "en" else zh)[si % 4] + "\n" + rules + "\n" + program + "\n" + question
            rows.append(dict(id=f"{split}-{i:04d}", split=split,
                             task="tracking" if task == 0 else "arithmetic", language=language,
                             steps=steps, answer=answer, prompt=prompt, program_signature=signature))
        result[split] = rows
    return result


def trajectory_category(predictions, answer_id):
    flags = [p == answer_id for p in predictions]
    if all(flags):
        return "always_correct"
    if not any(flags):
        return "always_wrong"
    if flags[-1]:
        return "eventually_correct"
    return "correct_then_wrong"


def cluster_groups(acts, size, seed):
    """Four fixed-size neighborhoods of co-activation patterns, train only.

    Select variable channels (not correctness-correlated channels); fit four
    spherical k-means centers; take the nearest `size` channels to each center.
    Neighborhoods may overlap. No semantic-module or causal claim from this step.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(acts, dtype=np.float32)
    variance = a.var(axis=0)
    pool_size = min(a.shape[1], size * 4)
    pool = np.argsort(variance)[-pool_size:]
    x = a[:, pool].T.copy()
    x -= x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x /= np.maximum(norms, 1e-6)
    centers = x[rng.choice(len(x), 4, replace=False)].copy()
    for _ in range(20):
        assignment = (x @ centers.T).argmax(axis=1)
        new = centers.copy()
        for k in range(4):
            if (assignment == k).any():
                new[k] = x[assignment == k].mean(axis=0)
                new[k] /= max(np.linalg.norm(new[k]), 1e-6)
        if np.max(np.abs(new - centers)) < 1e-5:
            break
        centers = new
    return [pool[np.argsort(x @ c)[-size:]].astype(int).tolist() for c in centers]


def ridge_fit(x, y, alpha=10.0):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mean, std = x.mean(0), x.std(0).clip(1e-5)
    z = np.column_stack([np.ones(len(x)), (x - mean) / std])
    reg = np.eye(z.shape[1]) * alpha
    reg[0, 0] = 0
    coef = np.linalg.solve(z.T @ z + reg, z.T @ y)
    return dict(mean=mean.tolist(), std=std.tolist(), coef=coef.tolist())


def ridge_predict(fit, x):
    x = np.asarray(x, dtype=np.float64)
    z = (x - fit["mean"]) / fit["std"]
    return fit["coef"][0] + z @ np.asarray(fit["coef"])[1:]


def stats(rows, key):
    base = np.array([r["baseline"]["correct"] for r in rows], dtype=int)
    pred = np.array([r[key]["correct"] for r in rows], dtype=int)
    repairs = int(((base == 0) & (pred == 1)).sum())
    regressions = int(((base == 1) & (pred == 0)).sum())
    n = len(rows)
    discordant = repairs + regressions
    p = min(1.0, 2 * sum(math.comb(discordant, j) for j in range(min(repairs, regressions) + 1)) / 2**discordant) if discordant else 1.0
    rng = np.random.default_rng(1701)
    boot = (pred - base)[rng.integers(0, n, size=(5000, n))].mean(1) * 100
    return dict(n=n, correct=int(pred.sum()), accuracy=float(pred.mean()),
                repaired=repairs, broken=regressions, net=repairs-regressions,
                delta_pp=float((pred-base).mean()*100),
                paired_bootstrap_95ci_pp=np.quantile(boot, [.025, .975]).tolist(),
                mcnemar_exact_p=p,
                changed_tokens=sum(r[key]["token_id"] != r["baseline"]["token_id"] for r in rows))


class Harness:
    def __init__(self, model_path, answer_prefix="Final answer: "):
        self.answer_prefix = answer_prefix
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.moe = config.model_type == "qwen3_moe"
        assert config.model_type in ("qwen3", "qwen3_moe")
        kwargs = dict(dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa",
                      local_files_only=True)
        if self.moe:
            kwargs["experts_implementation"] = "eager"
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs).eval()
        self.model.requires_grad_(False)
        self.body = self.model.model
        self.config = config
        self.device = next(self.model.parameters()).device
        self.layers = [int(config.num_hidden_layers * f) - 1 for f in (0.5, 2/3, 5/6)]
        self.digit_ids = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
        assert all(len(v) == 1 for v in self.digit_ids), self.digit_ids
        self.digit_ids = [v[0] for v in self.digit_ids]
        self.digit_weight = self.model.lm_head.weight[self.digit_ids]
        self.capture = False
        self.handles = []
        for li, layer in enumerate(self.body.layers):
            self.handles.append(layer.register_forward_hook(self.layer_hook(li)))
            if li in self.layers:
                self.handles.append(layer.post_attention_layernorm.register_forward_pre_hook(self.pre_hook(li)))
                self.handles.append(layer.mlp.register_forward_hook(self.mlp_hook(li)))

    def layer_hook(self, li):
        def hook(module, args, output):
            if self.capture:
                self.hidden[li] = output.detach().clone()
        return hook

    def pre_hook(self, li):
        def hook(module, args):
            if self.capture:
                self.pre[li] = args[0].detach().clone()
        return hook

    def mlp_hook(self, li):
        def hook(module, args, output):
            if self.capture:
                self.mlp_inputs[li] = args[0].detach().clone()
                self.mlp_outputs[li] = output.detach().clone()
        return hook

    def score(self, logits, answer):
        v = logits.reshape(-1).float()
        token = int(v.argmax())
        target = self.digit_ids[answer]
        return dict(token_id=token, text=self.tokenizer.decode([token]), correct=token == target,
                    logp=float(v[target] - torch.logsumexp(v, dim=0)),
                    digit_only_correct=int(v[self.digit_ids].argmax()) == answer,
                    valid_digit=token in self.digit_ids)

    @torch.inference_mode()
    def begin(self, row, observe=False):
        self.capture = False
        prompt = self.tokenizer.apply_chat_template([dict(role="user", content=row["prompt"])],
                                                   tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False) + self.answer_prefix
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        assert ids.shape[0] == 1 and ids.shape[1] > 1
        self.answer = row["answer"]
        self.prefix_len = ids.shape[1] - 1
        self.cache = self.body(input_ids=ids[:, :-1], use_cache=True).past_key_values
        self.position_ids = torch.tensor([[self.prefix_len]], device=self.device)
        self.pre, self.mlp_inputs, self.mlp_outputs, self.hidden, self.acts = {}, {}, {}, {}, {}
        self.capture = True
        final = self.body(input_ids=ids[:, -1:], past_key_values=self.cache,
                          position_ids=self.position_ids, use_cache=True).last_hidden_state
        self.capture = False
        self.logits = self.model.lm_head(final)
        self.cache.crop(self.prefix_len)
        self.position_embeddings = self.body.rotary_emb(final, self.position_ids)
        result = dict(id=row["id"], task=row["task"], language=row["language"], steps=row["steps"],
                      answer=row["answer"], prompt_tokens=int(ids.shape[1]),
                      baseline=self.score(self.logits, row["answer"]))
        if observe:
            hs = torch.cat([self.hidden[i] for i in range(self.config.num_hidden_layers)], dim=1)
            # Decoder-layer hooks are BEFORE final norm. Normalize exactly once.
            lens = self.model.lm_head(self.body.norm(hs)).float()[0]
            candidates = lens.argmax(-1).tolist()
            assert candidates[-1] == result["baseline"]["token_id"], "final logit-lens normalization mismatch"
            top = lens.topk(2, dim=-1).values
            result.update(layer_token_ids=candidates, layer_top2_margin=(top[:, 0]-top[:, 1]).tolist(),
                          trajectory=trajectory_category(candidates, self.digit_ids[row["answer"]]),
                          layer_digit_predictions=lens[:, self.digit_ids].argmax(-1).tolist())
        return result

    @torch.inference_mode()
    def activations(self, li):
        if li in self.acts:
            return self.acts[li]
        m, x = self.body.layers[li].mlp, self.mlp_inputs[li]
        if not self.moe:
            a = (m.act_fn(m.gate_proj(x)) * m.up_proj(x)).reshape(-1)
            obj = dict(flat=a, per_expert=None)
        else:
            flat_x = x.reshape(-1, x.shape[-1])
            _, rw, selected = m.gate(flat_x)
            expert = m.experts
            weighted = torch.zeros(expert.num_experts * expert.intermediate_dim, device=self.device, dtype=x.dtype)
            values = {}
            for e in sorted(selected[0].tolist()):
                k = int((selected[0] == e).nonzero()[0])
                g, up = F.linear(flat_x, expert.gate_up_proj[e]).chunk(2, -1)
                a = expert.act_fn(g) * up
                values[e] = (a, rw[0, k])
                weighted[e*expert.intermediate_dim:(e+1)*expert.intermediate_dim] = (a * rw[0, k]).reshape(-1)
            obj = dict(flat=weighted, per_expert=values)
        self.acts[li] = obj
        return obj

    @torch.inference_mode()
    def features(self, li, indices):
        # All inputs exist before this layer's intervention; no final logits or labels.
        h = self.pre[li]
        logits = F.linear(self.body.norm(h), self.digit_weight).float().reshape(-1)
        p = logits.softmax(-1)
        top = p.topk(2).values
        basic = [float(top[0]), float(top[0]-top[1]), float(-(p*p.clamp_min(1e-12).log()).sum()),
                 float(h.float().square().mean().sqrt())]
        basic += F.one_hot(p.argmax(), 10).float().tolist()
        a = self.activations(li)["flat"].float()
        chosen = a[indices]
        extra = [float(chosen.mean()), float(chosen.abs().mean()), float(chosen.abs().max()),
                 float((chosen != 0).float().mean()),
                 float(chosen.square().sum() / a.square().sum().clamp_min(1e-12))]
        return basic + extra

    @torch.inference_mode()
    def modified_mlp(self, li, indices, gain):
        acts = self.activations(li)
        m = self.body.layers[li].mlp
        if not self.moe:
            a = acts["flat"].clone()
            a[indices] *= gain
            return F.linear(a.reshape(1, 1, -1), m.down_proj.weight)
        expert = m.experts
        result = torch.zeros_like(self.mlp_inputs[li]).reshape(1, -1)
        mask = torch.ones(expert.num_experts * expert.intermediate_dim, device=self.device, dtype=result.dtype)
        mask[indices] = gain
        mask = mask.view(expert.num_experts, expert.intermediate_dim)
        for e, (a, weight) in acts["per_expert"].items():
            out = F.linear(a * mask[e], expert.down_proj[e]) * weight
            result.index_add_(0, torch.zeros(1, dtype=torch.long, device=self.device), out.to(result.dtype))
        return result.reshape(1, 1, -1)

    @torch.inference_mode()
    def replay(self, policy, return_logits=False):
        li = policy["layer"]
        if policy["kind"] == "neurons":
            mlp = self.modified_mlp(li, policy["indices"], policy["gain"])
            h = self.pre[li] + mlp
        elif policy["kind"] == "steer":
            h = self.hidden[li].clone()
            direction = torch.tensor(policy["direction"], dtype=h.dtype, device=self.device)
            h = h + policy["gain"] * h.float().square().mean().sqrt().to(h.dtype) * direction
        else:
            raise ValueError(policy["kind"])
        self.cache.crop(self.prefix_len)
        for layer in self.body.layers[li+1:]:
            h = layer(h, position_ids=self.position_ids, attention_mask=None,
                      past_key_values=self.cache, use_cache=True, position_embeddings=self.position_embeddings)
        logits = self.model.lm_head(self.body.norm(h))
        self.cache.crop(self.prefix_len)
        return logits if return_logits else self.score(logits, self.answer)

    def check_noop(self):
        errors = []
        for li in self.layers:
            p = dict(kind="neurons", layer=li, indices=[0], gain=1.0)
            logits = self.replay(p, return_logits=True)
            diff = float((logits-self.logits).abs().max())
            errors.append(diff)
            assert diff == 0.0, f"no-op suffix replay differs at layer {li+1}: {diff}"
        return errors


def rank_outputs(outputs):
    return (sum(x["correct"] for x in outputs), float(np.mean([x["logp"] for x in outputs])))


def choose_gate(fit, x, base, treated):
    scores = ridge_predict(fit, x)
    thresholds = [float("inf"), float("-inf"), 0.] + np.quantile(scores, [.2, .4, .6, .8]).tolist()
    ranks = []
    for threshold in thresholds:
        out = [t if s > threshold else b for s, b, t in zip(scores, base, treated)]
        ranks.append(rank_outputs(out))
    best = max(range(len(ranks)), key=lambda i: ranks[i])
    threshold = thresholds[best]
    # JSON must stay standards-compliant: infinities encoded as named choices.
    return "never" if threshold == float("inf") else "always" if threshold == float("-inf") else threshold


def gate_active(fit, x, threshold):
    if threshold in ("never", "always"):
        return threshold == "always"
    return float(ridge_predict(fit, [x])[0]) > threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--sizes", nargs=4, type=int, default=[96, 64, 64, 128])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1701)
    np.random.seed(1701)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise RuntimeError("Completed run exists; choose a new output directory")
    counts = dict(zip(["discovery", "calibration", "validation", "test"], args.sizes))
    if args.smoke:
        counts = dict.fromkeys(counts, 4)
    # Production seed differs from the initial plumbing-only smoke run.
    data = make_data(counts, seed=args.seed)
    dump(out / "dataset.json", data)
    started = time.monotonic()
    print("Loading", args.model, flush=True)
    h = Harness(args.model)
    size = 2048 if h.moe else 128
    metadata = dict(model=args.model, torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(), dtype="bfloat16", attention="sdpa",
                    experts="eager" if h.moe else None, counts=counts,
                    layers_one_based=[i+1 for i in h.layers], group_size=size,
                    num_experts=getattr(h.config, "num_experts", None),
                    experts_per_token=getattr(h.config, "num_experts_per_tok", None),
                    protocol="answer_prefix_unconstrained_greedy_first_token_v2",
                    assistant_answer_prefix=h.answer_prefix,
                    seed=args.seed)
    dump(out / "metadata.json", metadata)

    def log(message):
        print(f"[{time.monotonic()-started:.1f}s] {message}", flush=True)

    # Independent development examples check that the target is an answer token,
    # not a chat-format token. They never enter group discovery or gate fitting.
    dev = make_data(dict.fromkeys(counts, 16), seed=1029)
    dev_records = [h.begin(rows[i]) for rows in dev.values() for i in (0, 5, 10, 15)]
    dump(out / "prefix_development_check.json", dev_records)
    compliance = np.mean([r["baseline"]["valid_digit"] for r in dev_records])
    log(f"independent answer-prefix check: {compliance:.1%} digit compliance")
    if compliance < .9:
        raise RuntimeError("Answer-prefix development check failed; do not run a misleading first-token experiment")

    # 1. Unsupervised neuron neighborhoods and ordinary representation direction.
    acts, hidden, disc = {li: [] for li in h.layers}, {li: [] for li in h.layers}, []
    for i, row in enumerate(data["discovery"]):
        record = h.begin(row, observe=True)
        if i == 0:
            metadata["noop_max_abs_logit_diff"] = h.check_noop()
            dump(out / "metadata.json", metadata)
        disc.append(record)
        for li in h.layers:
            acts[li].append(h.activations(li)["flat"].float().cpu().numpy())
            hidden[li].append(h.hidden[li].float().cpu().reshape(-1).numpy())
        if (i+1) % 8 == 0 or i+1 == len(data["discovery"]):
            log(f"discovery {i+1}/{len(data['discovery'])}, correct={sum(r['baseline']['correct'] for r in disc)}")
    dump(out / "discovery.json", disc)
    candidates, neighborhoods, magnitudes, directions = [], {}, {}, {}
    correct = np.array([r["baseline"]["correct"] for r in disc])
    for li in h.layers:
        signed_a = np.stack(acts[li])
        a = np.abs(signed_a)
        np.savez_compressed(out / f"discovery_layer_{li+1}.npz", signed_activations=signed_a.astype(np.float16),
                            hidden=np.stack(hidden[li]).astype(np.float16))
        neighborhoods[li] = cluster_groups(a, size, 1701+li)
        magnitudes[li] = np.argsort(a.mean(0))[-size:].astype(int).tolist()
        hs = np.stack(hidden[li])
        if correct.any() and (~correct).any():
            direction = hs[correct].mean(0) - hs[~correct].mean(0)
            direction /= max(float(np.sqrt(np.mean(direction**2))), 1e-6)
        else:
            direction = np.zeros(hs.shape[1], dtype=np.float32)
        directions[li] = direction.tolist()
        for ci, group in enumerate(neighborhoods[li]):
            for gain in (.75, 1.25):
                candidates.append(dict(name=f"L{li+1}_cluster{ci}_g{gain}", kind="neurons",
                                       layer=li, indices=group, gain=gain))
    dump(out / "candidates.json", candidates)
    del acts, hidden
    # 2. Validation selects one fixed neighborhood/layer/gain, not test labels.
    val_rows, val_features = [], []
    for i, row in enumerate(data["validation"]):
        record = h.begin(row, observe=True)
        feats = {}
        for policy in candidates:
            record[policy["name"]] = h.replay(policy)
            feats[policy["name"]] = h.features(policy["layer"], policy["indices"])
        val_rows.append(record)
        val_features.append(feats)
        if (i+1) % 8 == 0 or i+1 == len(data["validation"]):
            log(f"candidate validation {i+1}/{len(data['validation'])}")
    selected = max(candidates, key=lambda p: rank_outputs([r[p["name"]] for r in val_rows]))
    li, indices = selected["layer"], selected["indices"]
    dump(out / "validation_candidates.json", val_rows)
    dump(out / "selected_uniform.json", selected)
    log(f"selected {selected['name']}: {rank_outputs([r[selected['name']] for r in val_rows])}")

    # 3. Fit a small benefit gate ONLY on independent calibration examples.
    cal_rows, xs, ys = [], [], []
    for i, row in enumerate(data["calibration"]):
        record = h.begin(row, observe=True)
        record["uniform"] = h.replay(selected)
        xs.append(h.features(li, indices))
        # Continuous supervised benefit; validation gates use actual accuracy.
        ys.append(float(np.clip(record["uniform"]["logp"]-record["baseline"]["logp"], -2., 2.)))
        cal_rows.append(record)
        if (i+1) % 8 == 0 or i+1 == len(data["calibration"]):
            log(f"calibration {i+1}/{len(data['calibration'])}")
    dump(out / "calibration.json", cal_rows)
    vx = np.array([f[selected["name"]] for f in val_features])
    basic_dim = 14
    fits, thresholds = {}, {}
    for name, dim in (("confidence_gate", basic_dim), ("module_gate", len(xs[0]))):
        fits[name] = ridge_fit(np.array(xs)[:, :dim], ys)
        thresholds[name] = choose_gate(fits[name], vx[:, :dim], [r["baseline"] for r in val_rows],
                                       [r[selected["name"]] for r in val_rows])

    # Random controls match neuron count AND expert-wise allocation in the MoE.
    controls = []
    width = h.config.moe_intermediate_size if h.moe else h.config.intermediate_size
    for ri in range(3):
        rng = np.random.default_rng(911 + ri)
        random_indices = []
        for expert, count in Counter(j // width for j in indices).items():
            random_indices.extend((rng.choice(width, count, replace=False) + expert*width).astype(int).tolist())
        for gain in (.75, 1.25):
            controls.append(dict(name=f"random{ri}_g{gain}", family=f"random{ri}", kind="neurons",
                                 layer=li, indices=random_indices, gain=gain))
    for gain in (.75, 1.25):
        controls.append(dict(name=f"magnitude_g{gain}", family="magnitude", kind="neurons", layer=li,
                             indices=magnitudes[li], gain=gain))
    for gain in (-.05, -.02, .02, .05):
        controls.append(dict(name=f"steer_g{gain}", family="representation_steer", kind="steer", layer=li,
                             direction=directions[li], gain=gain))
    for i, row in enumerate(data["validation"]):
        record = h.begin(row)
        assert record["baseline"] == val_rows[i]["baseline"], "baseline reproducibility failure"
        for policy in controls:
            val_rows[i][policy["name"]] = h.replay(policy)
        if (i+1) % 8 == 0 or i+1 == len(data["validation"]):
            log(f"control validation {i+1}/{len(data['validation'])}")
    chosen_controls = {}
    for family in sorted({p["family"] for p in controls}):
        p = max([p for p in controls if p["family"] == family],
                key=lambda p: rank_outputs([r[p["name"]] for r in val_rows]))
        chosen_controls[family] = p
    policy_bundle = dict(selected=selected, controls=chosen_controls, gates=fits, thresholds=thresholds,
                         basic_feature_dim=basic_dim,
                         online_features="pre-intervention digit confidence/token identity/residual RMS + selected neuron statistics")
    # Frozen artifact written BEFORE accessing any test outputs.
    dump(out / "frozen_policy.json", policy_bundle)
    dump(out / "validation_all.json", val_rows)
    log(f"frozen policy; gate thresholds={thresholds}; starting held-out test")

    # 4. Held-out evaluation; gates multiplex baseline/treatment counterfactuals.
    test = []
    for i, row in enumerate(data["test"]):
        record = h.begin(row, observe=True)
        record["uniform"] = h.replay(selected)
        x = h.features(li, indices)
        for name, dim in (("confidence_gate", basic_dim), ("module_gate", len(x))):
            active = gate_active(fits[name], x[:dim], thresholds[name])
            record[name] = record["uniform"] if active else record["baseline"]
            record[name + "_active"] = active
        for name, policy in chosen_controls.items():
            record[name] = h.replay(policy)
        a = h.activations(li)["flat"]
        record["targeted_active_neurons"] = int((a[indices] != 0).sum())
        if h.moe:
            record["routed_experts_at_intervention"] = list(h.activations(li)["per_expert"])
        test.append(record)
        if (i+1) % 8 == 0 or i+1 == len(data["test"]):
            dump(out / "test_progress.json", test)
            log(f"test {i+1}/{len(data['test'])}, base={sum(r['baseline']['correct'] for r in test)}, uniform={sum(r['uniform']['correct'] for r in test)}")
    dump(out / "test.json", test)
    names = ["baseline", "uniform", "confidence_gate", "module_gate"] + list(chosen_controls)
    summary = dict(metadata=metadata, selected={k:v for k,v in selected.items() if k != "indices"},
                   metrics={name: stats(test, name) for name in names},
                   per_task={task:{name:stats([r for r in test if r['task']==task], name) for name in names}
                             for task in sorted({r['task'] for r in test})},
                   per_language={lang:{name:stats([r for r in test if r['language']==lang], name) for name in names}
                                 for lang in sorted({r['language'] for r in test})},
                   test_trajectory_counts=dict(Counter(r["trajectory"] for r in test)),
                   baseline_digit_compliance=float(np.mean([r["baseline"]["valid_digit"] for r in test])),
                   baseline_digit_restricted_accuracy=float(np.mean([r["baseline"]["digit_only_correct"] for r in test])),
                   mean_targeted_active_neurons=float(np.mean([r['targeted_active_neurons'] for r in test])),
                   gate_activation_rate={name:float(np.mean([r[name+'_active'] for r in test])) for name in fits},
                   elapsed_seconds=time.monotonic()-started)
    dump(out / "summary.json", summary)
    log(json.dumps(summary["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
