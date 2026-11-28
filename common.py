"""FROZEN (hash-checked): data, haze synthesis, classical baseline, metrics. Do not edit."""
import os, json, time, random
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchmetrics.functional.image import peak_signal_noise_ratio as psnr_f, structural_similarity_index_measure as ssim_f

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('DEHAZE_DATA', ROOT / 'data' / 'iddaw_organized'))
RUNS = ROOT / 'runs'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = DEV == 'cuda'

class IDDawPair(Dataset):
    def __init__(self, split):
        self.h, self.c = f'{DATA}/{split}/hazy', f'{DATA}/{split}/clean'
        self.files = sorted(f for f in os.listdir(self.h) if f.endswith('_rgb.png'))
        self.tf = transforms.ToTensor()
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        n = self.files[i]
        rgb = self.tf(Image.open(f'{self.h}/{n}').convert('RGB'))
        nir = self.tf(Image.open(f"{self.c}/{n.replace('_rgb.png', '_nir.png')}").convert('RGB'))
        return rgb, nir

def pick(ds, prefix, n, spread=True):
    idx = [i for i, f in enumerate(ds.files) if f.startswith(prefix)]
    step = max(1, len(idx) // n) if spread else 1
    return idx[::step][:n]
def stack(ds, idx, k=0): return torch.stack([ds[i][k] for i in idx])

def luma(x): return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
def sobel(x):
    gx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return torch.cat([F.conv2d(x, gx, padding=1), F.conv2d(x, gx.transpose(2, 3), padding=1)], 1)
def dark_map(x, k=15): return -F.max_pool2d(-x.min(1, keepdim=True)[0], k, 1, k // 2)
def tv_loss(x): return torch.diff(x, dim=2).abs().mean() + torch.diff(x, dim=3).abs().mean()
def color_ratio(x):
    m = x.mean((2, 3)); return m / (m.mean(1, keepdim=True) + 1e-6)

def synth_haze(J, beta, A, rand=False):
    B, _, H, W = J.shape
    top, bot = (random.uniform(1.0, 2.0), random.uniform(0.05, 0.3)) if rand else (1.5, 0.1)
    d = torch.linspace(top, bot, H, device=J.device).view(1, 1, H, 1)
    if rand:
        n = F.interpolate(torch.rand(B, 1, 8, 8, device=J.device), size=(H, W), mode='bicubic', align_corners=False)
        d = (d + 0.5 * n).clamp(min=0.05)
    t = torch.exp(-beta * d)
    return J * t + A * (1 - t), t

def load_model(tag):
    import model as M
    p = RUNS / tag / 'last.pth'
    if not p.exists(): return None
    sd = torch.load(p, map_location=DEV)
    m = M.build().to(DEV); m.load_state_dict(sd.get('state_dict', sd)); return m.eval()

@torch.no_grad()
def run(m, x, bs=8):
    outs = [m(x[i:i + bs].to(DEV))[:3] for i in range(0, len(x), bs)]
    return [torch.cat([o[k].float().cpu() for o in outs]) for k in range(3)]   # J, t, A

# classical baseline: dark channel prior (He et al.), no learning
def _dcp1(I, omega=0.95, t0=0.1):
    dark = dark_map(I); idx = dark.flatten().topk(max(1, int(0.001 * dark.numel()))).indices
    A = I.flatten(2)[0][:, idx].mean(1).view(1, 3, 1, 1).clamp(min=1e-3)
    t = F.avg_pool2d(1 - omega * dark_map(I / A), 15, 1, 7, count_include_pad=False).clamp(t0, 1)
    return ((I - A * (1 - t)) / t).clamp(0, 1)
def dcp(I): return torch.cat([_dcp1(x[None]) for x in I])

_IQA = {}
def iqa(name):
    if name not in _IQA:
        import pyiqa; _IQA[name] = pyiqa.create_metric(name, device=DEV)
    return _IQA[name]
def stats(x):   # NIQE/BRISQUE: lower = better. NOTE: both can be fooled by saturation/contrast artifacts (see sky_cast)
    x = x.to(DEV)
    return dict(niqe=iqa('niqe')(x).mean().item(), brisque=iqa('brisque')(x).mean().item(), rms_contrast=luma(x).std().item())
def saturation(x): return (x.max(1)[0] - x.min(1)[0]) / (x.max(1)[0] + 1e-3)
def sky_cast(I, J, frac=0.3):   # change in mean saturation of the top 30% rows (sky). DCP-style magenta skies score high.
    h = max(1, int(I.shape[-2] * frac))
    return (saturation(J[..., :h, :]).mean() - saturation(I[..., :h, :]).mean()).item()

@torch.no_grad()
def probe_scores(fn, loader, beta=1.0, A=0.85):
    ps, ss = [], []
    for _, nir in loader:
        nir = nir.to(DEV); I, _ = synth_haze(nir, beta, A); x = fn(I).float()
        ps.append(psnr_f(x, nir, data_range=1.0, reduction='none', dim=(1, 2, 3)).cpu())
        ss.append(ssim_f(x, nir, data_range=1.0, reduction='none').cpu())
    return torch.cat(ps).mean().item(), torch.cat(ss).mean().item()
