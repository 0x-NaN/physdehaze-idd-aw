"""Contract: build() returns an nn.Module whose forward(I) takes (B,3,256,256) in [0,1]
and returns (J, t, A, t_logits, A_logits). Pure standard ops for ONNX export."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import MODEL


class TBlock(nn.Module):
    def __init__(self, dim, heads=4, spatial_bias=True):
        super().__init__()
        self.spatial_bias = spatial_bias
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.dwconv = (
            nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2)
            if spatial_bias else nn.Identity()
        )

    def forward(self, x, hw):
        nx = self.n1(x)
        x = x + self.attn(nx, nx, nx, need_weights=False)[0]
        h = self.mlp[0](self.n2(x))
        if self.spatial_bias:
            B, N, C = h.shape
            H, W = hw
            h = self.dwconv(h.transpose(1, 2).reshape(B, C, H, W)).flatten(2).transpose(1, 2)
        h = self.mlp[1](h)
        return x + self.mlp[2](h)


class PhysDehazeNetV3(nn.Module):
    def __init__(self, dim=48, spatial_bias=True, use_gate=False, soft_clamp=False):
        super().__init__()
        self.use_gate = use_gate
        self.soft_clamp = soft_clamp
        self.last_gate_logits = None

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(),
        )
        self.down = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim * 2, dim * 2, 3, stride=2, padding=1),
        )
        self.tblocks = nn.ModuleList([TBlock(dim * 2, spatial_bias=spatial_bias) for _ in range(2)])
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(dim * 2, dim, 3, padding=1),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, padding=1),
            nn.ReLU(),
        )
        self.head_t = nn.Conv2d(dim, 1, 3, padding=1)
        self.head_A = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, 3),
        )
        if use_gate:
            self.head_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(dim * 2, 1),
            )

    def load_state_dict(self, state_dict, strict=True):
        mapped = {}
        for key, value in state_dict.items():
            if '.fc1.' in key:
                key = key.replace('.fc1.', '.mlp.0.')
            elif '.fc2.' in key:
                key = key.replace('.fc2.', '.mlp.2.')
            mapped[key] = value
        return super().load_state_dict(mapped, strict=strict)

    @staticmethod
    def _soft_rolloff(x, margin=0.05):
        # Smooth C1 roll-off near [0, 1] at inference to reduce hard highlight/shadow clipping
        lo = margin * F.softplus(x / margin)
        hi = 1.0 - margin * F.softplus((1.0 - lo) / margin)
        return hi

    def forward(self, I):
        B, C, H, W = I.shape
        e1 = self.enc1(I)
        e2 = self.down(e1)
        hw = (H // 4, W // 4)
        f = e2.flatten(2).transpose(1, 2)
        for b in self.tblocks:
            f = b(f, hw)
        f = f.transpose(1, 2).reshape(B, -1, hw[0], hw[1])
        d = self.fuse(torch.cat([self.up(f), e1], 1))

        lt, la = self.head_t(d), self.head_A(d)
        t_raw = 0.1 + 0.9 * torch.sigmoid(lt)
        A = 0.5 + 0.5 * torch.sigmoid(la)

        if self.use_gate:
            lg = self.head_gate(e2)
            self.last_gate_logits = lg
            p_fog = torch.sigmoid(lg).view(B, 1, 1, 1)
            t = 1.0 - p_fog * (1.0 - t_raw)
        else:
            self.last_gate_logits = None
            t = t_raw

        J = (I - A.view(B, 3, 1, 1) * (1.0 - t)) / t
        if self.soft_clamp and not self.training:
            J = self._soft_rolloff(J)
        return J, t, A, lt, la


def build():
    return PhysDehazeNetV3(**MODEL)
