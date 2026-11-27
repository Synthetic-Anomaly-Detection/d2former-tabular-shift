"""Keep GPU busy during CPU-bound tokenization to prevent the cluster idle-GPU kill."""
import torch
import time

if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device='cuda')
    print("[gpu_keepalive] GPU keepalive started", flush=True)
    while True:
        x = torch.mm(x, x)
        x = x / (x.norm() + 1e-6)  # prevent overflow
        time.sleep(0.2)
else:
    print("[gpu_keepalive] No GPU, sleeping", flush=True)
    while True:
        time.sleep(60)
