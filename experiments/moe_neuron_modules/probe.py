"""Training-free, conditional MoE observation. Instrumentation is NOT timed inference."""
import argparse
import json
import os
from pathlib import Path
import random
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 20261012
LAYERS = [23, 31, 39]
MODEL = "/data1/hf_models/Qwen3-30B-A3B-Instruct-2507"
OPS = ["sum", "product", "maximum", "minimum"]


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def dataset():
    rng = random.Random(SEED)
    pairs = [(a, b) for a in range(10) for b in range(a + 1, 10)]
    rng.shuffle(pairs)
    rows = []
    for group, pair in enumerate(pairs[:40]):
        a, b = pair if rng.random() < .5 else pair[::-1]
        answers = [(a + b) % 10, (a * b) % 10, max(a, b), min(a, b)]
        en_a = ["add the values and take the remainder modulo 10",
                "multiply the values and take the remainder modulo 10",
                "select the larger value", "select the smaller value"]
        zh_a = ["求两数之和除以10的余数", "求两数之积除以10的余数", "选择较大的数", "选择较小的数"]
        en_b = ["the last decimal digit of their sum", "the last decimal digit of their product",
                "the highest entry", "the lowest entry"]
        zh_b = ["它们相加所得结果的个位数字", "它们相乘所得结果的个位数字", "这两个值中的最大值", "这两个值中的最小值"]
        for op in range(4):
            prompts = [
                f"The two values are {a} and {b}. Please {en_a[op]}. Return only one digit, with no explanation.",
                f"有两个数：{a}和{b}。请{zh_a[op]}。只输出一个数字，不要解释。",
                f"<record>first: {a}; second: {b}</record>\nQuery: What is {en_b[op]}?\nThe response must be a single decimal digit.",
                f"【记录】第一项={a}；第二项={b}【记录结束】\n查询：{zh_b[op]}是多少？\n回复格式：仅一个十进制数字。",
            ]
            for variant, prompt in enumerate(prompts):
                rows.append(dict(id=f"p{group:02d}_o{op}_v{variant}", group=group, operands=[a,b],
                                 op=op, operation=OPS[op], variant=variant,
                                 language="en" if variant % 2 == 0 else "zh",
                                 split="discovery" if group < 20 else "heldout",
                                 role="fit" if group < 20 and variant < 2 else
                                      "test" if group >= 20 and variant >= 2 else "descriptive",
                                 answer=answers[op], prompt=prompt))
    return rows


def observed_experts(self, hidden_states, top_k_index, top_k_weights, *, observer, li, native):
    if not observer.enabled:
        return native(hidden_states, top_k_index, top_k_weights)
    # Matches transformers 5.12.1 eager Qwen3MoeExperts, including operation order.
    final = torch.zeros_like(hidden_states)
    mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    layer_acts = {}
    for expert_idx in hit:
        e = expert_idx[0]
        if e == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(mask[e])
        current = hidden_states[token_idx]
        gate, up = F.linear(current, self.gate_up_proj[e]).chunk(2, dim=-1)
        activation = self.act_fn(gate) * up
        ei = int(e)
        layer_acts[ei] = activation[0].detach().float().cpu().numpy()
        if observer.intervention is not None and li == observer.intervention["layer"]:
            indices = observer.intervention["channels"].get(ei)
            if indices is not None:
                activation = activation.clone()
                activation[:, indices] *= observer.intervention["gain"]
        output = F.linear(activation, self.down_proj[e])
        output = output * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, output.to(final.dtype))
    observer.acts[li] = layer_acts
    return final


class Observer:
    def __init__(self, model_path=MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
            attn_implementation="sdpa", experts_implementation="eager").eval().requires_grad_(False)
        self.body = self.model.model
        self.enabled = False
        self.intervention = None
        self.routes, self.acts = {}, {}
        self.digits = [self.tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
        assert all(len(d) == 1 for d in self.digits)
        self.digits = [d[0] for d in self.digits]
        self.common_token = None
        for li, layer in enumerate(self.body.layers):
            def hook(module, inputs, outputs, li=li):
                if self.enabled:
                    _, weights, experts = outputs
                    self.routes[li] = (experts[-1].detach().cpu().numpy(),
                                       weights[-1].detach().float().cpu().numpy())
            layer.mlp.gate.register_forward_hook(hook)
            if li in LAYERS:
                experts = layer.mlp.experts
                native = experts.forward
                def forward(module, h, ix, w, li=li, native=native):
                    return observed_experts(module, h, ix, w, observer=self, li=li, native=native)
                experts.forward = MethodType(forward, experts)

    @torch.inference_mode()
    def begin(self, row):
        self.enabled = False
        self.intervention = None
        self.cache = None
        text = self.tokenizer.apply_chat_template([dict(role="user", content=row["prompt"])],
                 tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Answer: "
        self.ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
        current_token = int(self.ids[0, -1])
        if self.common_token is None:
            self.common_token = current_token
        assert self.common_token == current_token
        self.prefix_len = self.ids.shape[1] - 1
        self.cache = self.body(input_ids=self.ids[:, :-1], use_cache=True).past_key_values
        self.pos = torch.tensor([[self.prefix_len]], device="cuda")
        self.answer = row["answer"]

    @torch.inference_mode()
    def last(self, enabled=True, intervention=None):
        self.enabled, self.intervention = enabled, intervention
        self.routes, self.acts = {}, {}
        self.cache.crop(self.prefix_len)
        final = self.body(input_ids=self.ids[:, -1:], past_key_values=self.cache,
                          position_ids=self.pos, use_cache=True).last_hidden_state
        logits = self.model.lm_head(final).reshape(-1).float()
        self.cache.crop(self.prefix_len)
        self.enabled, self.intervention = False, None
        return logits

    def score(self, logits):
        token = int(logits.argmax())
        logp = logits.log_softmax(-1)
        top = logits.topk(2)
        return dict(token_id=token, token=self.tokenizer.decode([token]),
                    correct=token == self.digits[self.answer],
                    valid_digit=token in self.digits, logp=float(logp[self.digits[self.answer]]),
                    digit_logp=logp[self.digits].cpu().tolist(),
                    top2_ids=top.indices.tolist(), top2_margin=float(top.values[0]-top.values[1]))

    def packed(self):
        expert_ids = np.stack([self.routes[l][0] for l in range(len(self.body.layers))])
        weights = np.stack([self.routes[l][1] for l in range(len(self.body.layers))])
        activations = np.stack([np.stack([self.acts[l][int(e)] for e in expert_ids[l]]) for l in LAYERS])
        return expert_ids.astype(np.int16), weights.astype(np.float32), activations.astype(np.float32)


def collect(args):
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = dataset()
    if args.limit:
        rows = rows[:args.limit]
    dump(out / "dataset.json", rows)
    dump(out / "environment.json", dict(torch=torch.__version__, transformers=transformers.__version__,
         model=args.model, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), seed=SEED,
         layers_one_based=[l+1 for l in LAYERS], model_training=False, time_limit_seconds=5400))
    observer = Observer(args.model)
    smoke = []
    for row in (rows[0], rows[min(3, len(rows)-1)]):
        observer.begin(row)
        native = observer.last(enabled=False)
        captured = observer.last(enabled=True)
        agreement = torch.equal(native, captured)
        # Additional native replay verifies crop/reuse does not drift.
        again = observer.last(enabled=False)
        replay = torch.equal(native, again)
        smoke.append(dict(id=row["id"], exact_logits=agreement, exact_native_replay=replay,
                          max_abs_logit=float((native-captured).abs().max())))
        dump(out / "smoke.json", smoke)
        assert agreement and replay, smoke
    ids, weights, acts, results = [], [], [], []
    with (out / "outputs.jsonl").open("w") as f:
        for i, row in enumerate(rows):
            if time.monotonic() - start > 5400:
                raise TimeoutError("Collection reached the 1.5 GPU-hour stop rule; 0.5 reserved for interventions")
            observer.begin(row)
            logits = observer.last()
            e, w, a = observer.packed()
            ids.append(e); weights.append(w); acts.append(a)
            result = dict(**row, input_ids=observer.ids[0].cpu().tolist(),
                          prompt_tokens=observer.ids.shape[1], baseline=observer.score(logits))
            results.append(result)
            f.write(json.dumps(result, ensure_ascii=False) + "\n"); f.flush()
            if (i+1) % 32 == 0 or i+1 == len(rows):
                np.savez_compressed(out / "features.npz", expert_ids=np.stack(ids),
                                    weights=np.stack(weights), activations=np.stack(acts), layers=np.array(LAYERS))
                print(json.dumps(dict(completed=i+1, total=len(rows), elapsed=time.monotonic()-start,
                                      correct=sum(r["baseline"]["correct"] for r in results))), flush=True)
    dump(out / "run_summary.json", dict(n=len(results), elapsed_seconds=time.monotonic()-start,
         device=torch.cuda.get_device_name(), gpu_hours=(time.monotonic()-start)/3600,
         common_probe_token=observer.common_token, max_memory_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--limit", type=int, default=0)
    collect(parser.parse_args())
