"""EDITABLE by the agent. Contract: build() returns an nn.Module whose forward(I) takes (B,3,256,256) in [0,1]
and returns (J, t, A, t_logits, A_logits). Keep it ONNX-exportable (no custom ops)."""
import torch, torch.nn as nn
from config import MODEL

class TBlock(nn.Module):
    def __init__(s, dim, heads=4):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        s.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        s.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
    def forward(s, x):
        nx = s.n1(x)
        x = x + s.attn(nx, nx, nx, need_weights=False)[0]
        return x + s.mlp(s.n2(x))

class PhysDehazeNetV3(nn.Module):
    def __init__(s, dim=48):
        super().__init__()
        s.enc1 = nn.Sequential(nn.Conv2d(3, dim, 3, padding=1), nn.ReLU(), nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU())
        s.down = nn.Sequential(nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(dim * 2, dim * 2, 3, stride=2, padding=1))
        s.tblocks = nn.ModuleList([TBlock(dim * 2) for _ in range(2)])
        s.up = nn.Sequential(nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False), nn.Conv2d(dim * 2, dim, 3, padding=1), nn.ReLU())
        s.fuse = nn.Sequential(nn.Conv2d(dim * 2, dim, 3, padding=1), nn.ReLU())
        s.head_t = nn.Conv2d(dim, 1, 3, padding=1)
        s.head_A = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(dim, 3))
    def forward(s, I):
        B, C, H, W = I.shape
        e1 = s.enc1(I); e2 = s.down(e1)
        f = e2.flatten(2).transpose(1, 2)
        for b in s.tblocks: f = b(f)
        f = f.transpose(1, 2).reshape(B, -1, H // 4, W // 4)
        d = s.fuse(torch.cat([s.up(f), e1], 1))
        lt, la = s.head_t(d), s.head_A(d)
        t = 0.1 + 0.9 * torch.sigmoid(lt)
        A = 0.5 + 0.5 * torch.sigmoid(la)
        J = (I - A.view(B, 3, 1, 1) * (1 - t)) / t
        return J, t, A, lt, la

def build():
    return PhysDehazeNetV3(**MODEL)
