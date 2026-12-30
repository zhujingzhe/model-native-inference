"""Test the optional patch in temporary source copies, using no GPU."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'sparse_self_draft/decode_attention.py'
PATCH = HERE/'empty_split.patch'
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1')
D = 128


def module(folder, name, source):
    # Keep the original decorators and bodies. No need to load the model APIs.
    source = source[source.index('@triton.jit\ndef _attention_parts'):source.index('def rope_cache(')]
    f = folder/(name+'.py')
    f.write_text('import triton\nimport triton.language as tl\n'+source)
    spec = importlib.util.spec_from_file_location(name, f)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def compare(modules):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(1229)
    cases = []
    for cap in (1024, 4096):
        for n in (1, 5, 9):
            starts = [0, 127, 128, cap-n] if n == 1 else [0, 128-n//2, cap-n]
            for start in starts:
                hq = 32 if (cap, n, start) == (1024, 1, 127) else 8
                hk, splits = hq//4, cap//128
                q = torch.randn((n, hq, D), dtype=torch.bfloat16)
                k = torch.randn((hk, cap, D), dtype=torch.bfloat16)
                v = torch.randn_like(k)
                pos = torch.tensor([start], dtype=torch.int64)
                def execute(mod):
                    parts = torch.full((n, hq, splits, D), float('nan'))
                    stats = torch.full((n, hq, splits, 2), float('nan'))
                    out = torch.full_like(q, float('nan'))
                    mod._attention_parts[(n,hq,splits)](
                        q,k,v,pos,parts,stats,n,hq,hk,D,cap,splits,128,D**-0.5,num_warps=8)
                    mod._attention_finish[(n*hq,)](parts,stats,out,hq,D,splits,splits,num_warps=4)
                    return parts, stats, out
                original, candidate = [execute(mod) for mod in modules]
                for a, b in zip(original, candidate):
                    assert torch.isfinite(a).all() and torch.isfinite(b).all()
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (cap, n, start, a.shape)
                cases.append(dict(capacity=cap, q=n, start=start, hq=hq, equal_bytes=True))
    return dict(cases=cases, torch=str(torch.__version__), seed=1229)


def compile_sm80(modules):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    cases = []
    for cap in (1024, 4096):
        for n in (1, 5, 9):
            for mod in modules:
                fn = mod._attention_parts
                params = dict(N=n, HQ=32, HK=8, D=D, CAP=cap, SPLITS=cap//128, BS=128, SCALE=D**-0.5)
                signature = dict(Q='*bf16', K='*bf16', V='*bf16', Start='*i64', Parts='*fp32', Stats='*fp32')
                signature.update({k:'constexpr' for k in params})
                src = ASTSource(fn, signature, constexprs=params,
                                attrs={(i,): [['tt.divisibility', 16]] for i in range(6)})
                kernel = triton.compile(src, target=GPUTarget('cuda', 80, 32), options={'num_warps': 8})
                assert kernel.asm['cubin']
                cases.append(dict(capacity=cap, q=n, version=mod.__name__,
                                  cubin_bytes=len(kernel.asm['cubin'])))
    return dict(cases=cases, target='SM80, offline, no launch')


def check(mode):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ.update(TRITON_INTERPRET='1' if mode == 'interpret' else '0',
                          TRITON_CACHE_DIR=str(root/'cache'))
        import triton
        source = BASE.read_text()
        local = root/'decode_attention.py'
        local.write_text(source)
        subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(PATCH)], cwd=root,
                       check=True, stdout=subprocess.PIPE)
        modules = [module(root,'original',source), module(root,'candidate',local.read_text())]
        result = (compare if mode == 'interpret' else compile_sm80)(modules)
        return dict(triton=triton.__version__, **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['interpret', 'compile'])
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    args.out.mkdir(parents=True, exist_ok=True)
    start, cpu = time.perf_counter(), time.process_time()
    result = check(args.mode)
    result.update(date='2026-12-29', gpu_hours=0, python=sys.version, mode=args.mode,
                  sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (BASE, PATCH, Path(__file__), HERE/'KERNEL_CHECK.md')},
                  wall_seconds=time.perf_counter()-start, cpu_seconds=time.process_time()-cpu)
    with (args.out/(args.mode+'.json')).open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(args.mode, 'passed:', len(result['cases']))
