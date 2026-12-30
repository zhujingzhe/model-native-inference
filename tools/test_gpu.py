import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device count: {torch.cuda.device_count()}")
try:
    t = torch.tensor([1.0]).to("cuda:2")
    print("Successfully moved tensor to cuda:2")
except Exception as e:
    print(f"Error moving to cuda:2: {e}")
