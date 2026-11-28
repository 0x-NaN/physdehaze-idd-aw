"""EDITABLE. Objective: compute_loss(model, rgb, nir, fog, alpha, CFG) -> (loss, parts).
fog: float tensor (B,), 1.0 for FOG frames, 0.0 otherwise (train.py builds it from the filename prefix).
FOG frames: the dark-channel and brightness terms are OFF. Instead, J's normalized local contrast is matched to NIR's.
Non-FOG frames keep the previous objective (dark-channel hinge + brightness anchor)."""
import random
import torch, torch.nn.functional as F
from common import synth_haze, luma, sobel, dark_map, tv_loss, color_ratio

def local_contrast(x, k=15):
    """x: (B,1,H,W) in [0,1]. Normalized local contrast = local std / local mean, clamped to keep dark patches from blowing up."""
    p = k // 2
    m = F.avg_pool2d(x, k, 1, p, count_include_pad=False)
    m2 = F.avg_pool2d(x * x, k, 1, p, count_include_pad=False)
    std = (m2 - m * m).clamp(min=0).add(1e-8).sqrt()
    return (std / (m + 1e-3)).clamp(max=3.0)

def wmean(x, w):
    """Mean of x over pixels, weighted per sample by w (B,1,1,1)."""
    return (x * w).sum() / (w.expand_as(x).sum() + 1e-6)

def compute_loss(model, rgb, nir, fog, alpha, CFG):
    dev = rgb.device
    f = fog.view(-1, 1, 1, 1).to(dev, rgb.dtype)   # 1 = FOG
    nf = 1.0 - f                                    # 1 = non-FOG

    # paired phase: synthetic haze on NIR (t and A known)
    A_gt = torch.rand(1, 3, 1, 1, device=dev) * 0.3 + 0.7
    I_s, t_s = synth_haze(nir, random.uniform(0.5, 2.0), A_gt, rand=True)
    J_s, t_p, *_ = model(I_s)
    warm = F.l1_loss(J_s.clamp(0, 1), nir) + 1e-2 * tv_loss(t_p) + F.l1_loss(t_p, t_s)

    # real phase: unpaired RGB
    J_r, t_r, _, lt_r, la_r = model(rgb)
    Jc = J_r.clamp(0, 1)

    struct = F.l1_loss(sobel(luma(Jc)), sobel(luma(nir)))                        # edges vs NIR, all frames
    color = F.l1_loss(color_ratio(Jc), color_ratio(rgb))                         # cast penalty, all frames
    rng = F.relu(-J_r).mean() + F.relu(J_r - 1).mean()
    logit = 1e-3 * (lt_r.pow(2).mean() + la_r.pow(2).mean())

    # non-FOG only: dark-channel hinge and brightness anchor
    dcp_nf = wmean(F.relu(dark_map(Jc) - CFG['dcp_target']), nf)
    anchor_nf = wmean(F.l1_loss(Jc.mean((2, 3)), rgb.mean((2, 3)), reduction='none').mean(1).view(-1, 1, 1, 1), nf)

    # FOG only: match J's normalized local contrast to NIR's (NIR sees through fog)
    cJ = local_contrast(luma(Jc)); cN = local_contrast(luma(nir))
    contrast_f = wmean((cJ - cN).abs(), f)

    # consistency: a further-hazed copy of the same frame must dehaze to the same J
    A_c = (torch.tensor([[0.85, 0.75, 0.85]], device=dev) + torch.rand(1, 3, device=dev) * torch.tensor([[0.15, 0.2, 0.15]], device=dev)).view(1, 3, 1, 1)
    I_c, _ = synth_haze(rgb, random.uniform(0.8, 2.5), A_c, rand=True)
    cons = F.l1_loss(model(I_c)[0].clamp(0, 1), Jc.detach())

    main = (CFG['lam_struct'] * struct + CFG['lam_tv_t'] * tv_loss(t_r)
            + CFG['lam_dcp'] * dcp_nf + CFG['lam_anchor'] * anchor_nf
            + CFG['lam_contrast'] * contrast_f
            + CFG['lam_color'] * color + rng + logit + CFG['lam_cons'] * cons)
    loss = (1 - alpha) * warm + alpha * main
    parts = dict(warm=warm, struct=struct, dcp_nf=dcp_nf, anchor_nf=anchor_nf, contrast_f=contrast_f, color=color, cons=cons)
    return loss, {k: v.detach() for k, v in parts.items()}
