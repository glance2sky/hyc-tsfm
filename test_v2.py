"""Quick test of V2 heads."""
import torch
import torch.nn as nn
import sys
sys.path.insert(0, '.')

from src.hyp_head_v2 import HypHeadV2Model

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Test attention version
print("Testing Attention Aggregation Head...")
model_att = HypHeadV2Model(
    n_features=7,
    context_length=96,
    horizon=96,
    head_version='attention',
    fixed_curvature=True
).to(device)

x = torch.randn(2, 96, 7).to(device)
with torch.no_grad():
    out = model_att(x)
print(f"Output shape: {out.shape}")
print(f"Trainable params: {model_att.count_trainable():,}")

# Test no-aggregation version
print("\nTesting No Aggregation Head...")
model_noagg = HypHeadV2Model(
    n_features=7,
    context_length=96,
    horizon=96,
    head_version='no_aggregation',
    fixed_curvature=True
).to(device)

with torch.no_grad():
    out = model_noagg(x)
print(f"Output shape: {out.shape}")
print(f"Trainable params: {model_noagg.count_trainable():,}")

print("\nV2 implementations ready!")
