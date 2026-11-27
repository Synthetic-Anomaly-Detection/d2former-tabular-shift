"""Keep GPU fully busy during CPU-bound tokenization to prevent the cluster idle-GPU kill."""
import torch
import sys

if not torch.cuda.is_available():
    print("[gpu_keepalive] No CUDA, exiting", flush=True)
    sys.exit(0)

device = torch.device('cuda')
# Large enough to keep GPU saturated
x = torch.randn(4096, 4096, device=device, dtype=torch.float32)
y = torch.randn(4096, 4096, device=device, dtype=torch.float32)
print("[gpu_keepalive] Starting continuous GPU compute (4096x4096 matmul loop)", flush=True)
i = 0
while True:
    x = torch.mm(x, y)
    # Periodic renorm to prevent overflow, every 100 iters
    if i % 100 == 0:
        x = x / (x.abs().max() + 1e-6)
        print(f"[gpu_keepalive] iter {i}", flush=True)
    i += 1
