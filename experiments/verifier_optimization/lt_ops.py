"""Explicit choice among installed cuBLASLt algorithms; no custom GPU kernel.

ABI follows the locally installed CUDA 13 cublasLt.h. The PyTorch q1 path and
global precision flags are never modified. Descriptors/workspace are warmed
before capture. This prototype is deliberately scoped to BF16 bias-free linear.
"""
import ctypes as C
from pathlib import Path
import torch

P = C.c_void_p
I = C.c_int
Z = C.c_size_t


class Algo(C.Structure):
    _fields_ = [('data', C.c_uint64*8)]


class Heuristic(C.Structure):
    _fields_ = [('algo',Algo),('workspaceSize',Z),('state',I),
                ('wavesCount',C.c_float),('reserved',I*4)]


class Lt:
    def __init__(self):
        torch.cuda.current_blas_handle()
        paths={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
               if '/libcublasLt.so.' in line}
        assert len(paths)==1, paths
        self.library=next(iter(paths));self.lib=C.CDLL(self.library)
        signatures={
            'cublasLtCreate':[P],
            'cublasLtMatmulDescCreate':[P,I,I],
            'cublasLtMatmulDescSetAttribute':[P,I,P,Z],
            'cublasLtMatrixLayoutCreate':[P,I,C.c_uint64,C.c_uint64,C.c_int64],
            'cublasLtMatmulPreferenceCreate':[P],
            'cublasLtMatmulPreferenceSetAttribute':[P,I,P,Z],
            'cublasLtMatmulAlgoGetHeuristic':[P,P,P,P,P,P,P,I,P,P],
            'cublasLtMatmul':[P,P,P,P,P,P,P,P,P,P,P,P,P,P,Z,P],
        }
        for name,args in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=I
        self.handle=P();self.call('cublasLtCreate',C.byref(self.handle))
        self.desc=P();self.call('cublasLtMatmulDescCreate',C.byref(self.desc),68,0)
        transpose=I(1);self.call('cublasLtMatmulDescSetAttribute',self.desc,3,C.byref(transpose),C.sizeof(transpose))
        self.pref=P();self.call('cublasLtMatmulPreferenceCreate',C.byref(self.pref))
        workspace_size=Z(64*1024*1024)
        self.call('cublasLtMatmulPreferenceSetAttribute',self.pref,1,C.byref(workspace_size),C.sizeof(workspace_size))
        self.workspace=torch.empty(workspace_size.value,device='cuda',dtype=torch.uint8)
        self.alpha=C.c_float(1.);self.beta=C.c_float(0.)
        self.layouts={}

    def call(self,name,*args):
        status=getattr(self.lib,name)(*args)
        if status:raise RuntimeError(f'{name}: cuBLAS status {status}')

    def layout(self,q,n,k):
        key=(q,n,k)
        if key not in self.layouts:
            result=[]
            for rows,cols,ld in ((k,n,k),(k,q,k),(n,q,n)):
                ptr=P();self.call('cublasLtMatrixLayoutCreate',C.byref(ptr),14,rows,cols,ld);result.append(ptr)
            self.layouts[key]=result
        return self.layouts[key]

    def heuristics(self,q,n,k,count=64):
        a,b,c=self.layout(q,n,k)
        results=(Heuristic*count)();returned=I()
        self.call('cublasLtMatmulAlgoGetHeuristic',self.handle,self.desc,a,b,c,c,self.pref,count,results,C.byref(returned))
        return [Algo.from_buffer_copy(results[i].algo) for i in range(returned.value) if results[i].state==0]

    def linear(self,x,w,algo):
        assert x.dtype==w.dtype==torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
        k=w.shape[1];n=w.shape[0];q=x.numel()//k
        a,b,c=self.layout(q,n,k)
        out=torch.empty((*x.shape[:-1],n),device=x.device,dtype=x.dtype)
        self.call('cublasLtMatmul',self.handle,self.desc,C.byref(self.alpha),P(w.data_ptr()),a,
                  P(x.data_ptr()),b,C.byref(self.beta),P(out.data_ptr()),c,P(out.data_ptr()),c,
                  C.byref(algo),P(self.workspace.data_ptr()),self.workspace.numel(),P(torch.cuda.current_stream().cuda_stream))
        return out


def serialize(algo): return list(algo.data)


def deserialize(values):
    algo=Algo();algo.data[:]=values;return algo
