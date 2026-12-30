"""Counterfactual order/binding programs with exact token-bag controls."""
from collections import Counter
from itertools import combinations
import random

SEED = 20261013


def canonical(pattern):
    swapped = "".join("1" if x == "0" else "0" for x in pattern)
    return min(pattern, swapped)


def skeletons():
    values = set()
    for positions in combinations(range(8), 4):
        pattern = "".join("0" if i in positions else "1" for i in range(8))
        values.add(canonical(pattern))
    return sorted(values)


def execute(initial, instructions):
    registers = list(initial)
    trace = [registers.copy()]
    for reg, operator, constant in instructions:
        if operator == "+":
            registers[reg] = (registers[reg] + constant) % 10
        else:
            assert operator == "*"
            registers[reg] = (registers[reg] * constant) % 10
        trace.append(registers.copy())
    return registers, trace


def dataset():
    rng = random.Random(SEED)
    patterns = skeletons()
    rng.shuffle(patterns)
    rows = []
    for group, pattern in enumerate(patterns[:20]):
        names = ("a", "b") if group < 10 else ("x", "y")
        multiplier = rng.choice([3, 7, 9])
        candidates = [(a,b,c) for a in range(1,10) for b in range(1,10) for c in range(1,10)
                      if ((a+b+c)*(multiplier-1)) % 10 == 2]
        additions = rng.choice(candidates)
        for case in range(2):
            targets = [(group % 10 + case*5) % 10, (group % 10 + case*5 + 3) % 10]
            initial = [(pow(multiplier, -1, 10)*target - sum(additions)) % 10 for target in targets]
            for order in range(2):
                chains = []
                for register in range(2):
                    adds = [(register,"+",c) for c in additions]
                    mul = [(register,"*",multiplier)]
                    chains.append(adds+mul if (order ^ register)==0 else mul+adds)
                counters = [0,0]
                instructions = []
                for r in map(int,pattern):
                    instructions.append(chains[r][counters[r]])
                    counters[r] += 1
                final, trace = execute(initial, instructions)
                code = "\n".join(f"{names[r]} = ({names[r]} {op} {c}) % 10;" for r,op,c in instructions)
                for query in range(2):
                    label = order ^ query
                    assert final[query] == (targets[query] - 2*label) % 10
                    for variant in range(2):
                        if variant==0:
                            prompt = ("Execute the following assignments from top to bottom. Each assignment immediately "
                              "replaces that variable. % 10 means remainder modulo 10.\n"
                              f"Initially: {names[0]} = {initial[0]}; {names[1]} = {initial[1]};\n"
                              f"Program:\n{code}\n"
                              f"What is the final value of {names[query]}? Return one digit only, with no explanation.")
                        else:
                            prompt = ("【执行规则】按显示顺序从上到下执行赋值，每一步立即更新对应变量；% 10 表示除以10取余数。\n"
                              f"【初始状态】{names[0]} = {initial[0]}; {names[1]} = {initial[1]};\n"
                              f"【程序开始】\n{code}\n【程序结束】\n"
                              f"查询变量 {names[query]} 的最终值。只回复一个数字，不要解释。")
                        rows.append(dict(id=f"g{group:02d}_c{case}_o{order}_q{query}_v{variant}",
                          group=group, skeleton=pattern, case=case, order=order, query=query,
                          label=label, operation_order="AAAM" if label==0 else "MAAA",
                          variant=variant, language="en" if variant==0 else "zh", names=list(names),
                          initial=initial, additions=list(additions), multiplier=multiplier,
                          instructions=instructions, trace=trace, code=code, prompt=prompt,
                          answer=final[query], role="fit" if group<10 and variant==0 else
                          "test" if group>=10 and variant==1 else "descriptive"))
    return rows


def full_prompt(tokenizer, row):
    return tokenizer.apply_chat_template([dict(role="user",content=row["prompt"])],
              tokenize=False,add_generation_prompt=True,enable_thinking=False)+"Answer: "


def audit_tokens(rows, tokenizer):
    indexed={}
    for row in rows:
        tokens=tokenizer.encode(full_prompt(tokenizer,row),add_special_tokens=False)
        indexed[(row["group"],row["case"],row["order"],row["query"],row["variant"])]=(row,tokens)
    comparisons=[]
    for key,(row,tokens) in indexed.items():
        if row["order"]!=0:
            continue
        peer,other=indexed[(key[0],key[1],1,key[3],key[4])]
        assert Counter(tokens)==Counter(other),(row["id"],peer["id"],"different token multisets")
        assert tokens!=other
        assert row["answer"]!=peer["answer"] and row["label"]!=peer["label"]
        comparisons.append(dict(first=row["id"],second=peer["id"],token_count=len(tokens),
                                exact_token_multiset=True,changed_answer=True))
    assert len({tokens[-1] for row,tokens in indexed.values()})==1
    histograms={}
    for role in ("fit","test"):
        a=Counter(r["answer"] for r in rows if r["role"]==role and r["label"]==0)
        b=Counter(r["answer"] for r in rows if r["role"]==role and r["label"]==1)
        assert a==b and len(a)==10 and len(set(a.values()))==1
        histograms[role]=dict(a)
    return dict(n=len(rows),exact_counterfactual_pairs=len(comparisons),comparisons=comparisons,
                label_answer_histograms=histograms,common_probe_token=next(iter(indexed.values()))[1][-1],
                min_prompt_tokens=min(len(v[1]) for v in indexed.values()),
                max_prompt_tokens=max(len(v[1]) for v in indexed.values()))
