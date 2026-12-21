# testing mps backend for torch
import torch

device = torch.device("mps")

x = torch.randn(3000, 3000, device=device)
y = torch.randn(3000, 3000, device=device)

z = x @ y

print("Device:", z.device)
print("Shape:", z.shape)
print("Result:", z.mean().item())