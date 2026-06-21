import torch

if torch.backends.mps.is_available():
    print("✅ MPS (Metal Performance Shaders) is available. Training will be hardware-accelerated.")
else:
    print("❌ MPS not found. Check your PyTorch installation.")