import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPBlock(nn.Module):
    def __init__(self, hidden_size: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size * 4)
        self.fc2 = nn.Linear(hidden_size * 4, hidden_size)

    def forward(self, x):
        x = self.fc1(x)
        x = F.silu(x)
        x = self.fc2(x)
        return x


def run_eager(model, x, n_steps: int = 1000):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        y = model(x)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return t1 - t0


def run_with_graph(model, x, n_steps: int = 1000):
    device = x.device
    static_x = torch.empty_like(x, device=device)

    # 预热，避免在 capture 内部触发 cudnn/cublas 选择
    for _ in range(3):
        _ = model(static_x)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_y = model(static_x)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        static_x.copy_(x)
        g.replay()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return t1 - t0


def main():
    if not torch.cuda.is_available():
        print("CUDA 不可用，退出。")
        return

    device = torch.device("cuda")
    hidden_size = 256
    batch_size = 1

    model = MLPBlock(hidden_size=hidden_size).to(device).eval()
    x = torch.randn(batch_size, hidden_size, device=device)

    n_warmup = 10
    n_steps = 5000

    # 简单 warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    with torch.no_grad():
        t_eager = run_eager(model, x, n_steps=n_steps)
        t_graph = run_with_graph(model, x, n_steps=n_steps)

    print(f"Eager: {t_eager:.4f}s for {n_steps} steps, {t_eager/n_steps*1e3:.3f} ms/step")
    print(f"Graph: {t_graph:.4f}s for {n_steps} steps, {t_graph/n_steps*1e3:.3f} ms/step")


if __name__ == "__main__":
    main()
