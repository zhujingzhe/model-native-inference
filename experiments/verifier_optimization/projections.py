"""Existing PyTorch operations only; no parameter or precision changes."""
import torch
import torch.nn.functional as F

_streams = []


def project(x, w, style):
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    q = flat.shape[0]
    if style == 'native':
        out = F.linear(flat, w)
    elif style == 'row':
        out = torch.cat([F.linear(flat[j:j+1], w) for j in range(q)])
    elif style == 'stream_rows':
        while len(_streams) < q:
            _streams.append(torch.cuda.Stream())
        parent = torch.cuda.current_stream()
        values = []
        for j in range(q):
            stream = _streams[j]
            stream.wait_stream(parent)
            with torch.cuda.stream(stream):
                values.append(F.linear(flat[j:j+1], w))
        for stream in _streams[:q]: parent.wait_stream(stream)
        out = torch.cat(values)
    elif style == 'bmm_row':
        out = torch.bmm(flat[:, None, :], w.t()[None].expand(q, -1, -1)).squeeze(1)
    elif style == 'bmm_col':
        out = torch.bmm(w[None].expand(q, -1, -1), flat[:, :, None]).squeeze(-1)
    elif style == 'mm_transposed':
        out = torch.mm(w, flat.t()).t()
    elif style.startswith('chunk'):
        width = int(style[5:])
        out = torch.cat([F.linear(flat, w[j:j+width]) for j in range(0,w.shape[0],width)], dim=-1)
    elif style.startswith('padq'):
        size = int(style[4:])
        padded = F.pad(flat, (0,0,0,size-q))
        out = F.linear(padded,w)[:q]
    else:
        raise ValueError(style)
    return out.reshape(*shape, w.shape[0])


def compare(y, ref):
    delta = y.float()-ref.float()
    return dict(exact=bool(torch.equal(y, ref)), different_elements=int((y != ref).sum()),
                elements=y.numel(), max_abs=float(delta.abs().max()),
                top1_equal=bool(torch.equal(y.argmax(-1), ref.argmax(-1))))


def bench(fn, rounds=15):
    stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): result = fn()
    for _ in range(3): graph.replay()
    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    a.record()
    for _ in range(rounds): graph.replay()
    b.record(); b.synchronize()
    return a.elapsed_time(b)/rounds
