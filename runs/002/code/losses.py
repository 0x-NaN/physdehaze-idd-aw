"""EDITABLE by the agent: the training objective. compute_loss must return (loss, dict_of_detached_scalar_tensors)."""
import random
import torch, torch.nn.functional as F
from common import synth_haze, luma, sobel, dark_map, tv_loss, color_ratio

def compute_loss(model, rgb, nir, alpha, CFG, wl=None):
    dev = rgb.device
    # paired phase: synthetic haze on NIR (t and A known)
    A_gt = torch.rand(1, 3, 1, 1, device=dev) * 0.3 + 0.7
    I_s, t_s = synth_haze(nir, random.uniform(0.5, 2.0), A_gt, rand=True)
    J_s, t_p, *_ = model(I_s)
    warm = F.l1_loss(J_s.clamp(0, 1), nir) + 1e-2 * tv_loss(t_p) + F.l1_loss(t_p, t_s)
    # real phase: unpaired RGB
    J_r, t_r, _, lt_r, la_r = model(rgb)
    Jc = J_r.clamp(0, 1)
    struct = F.l1_loss(sobel(luma(Jc)), sobel(luma(nir)))
    dcp = F.relu(dark_map(Jc) - CFG['dcp_target']).mean()          # hinge: stops pushing once dark channel is low enough
    anchor = F.l1_loss(Jc.mean((2, 3)), rgb.mean((2, 3)))
    color = F.l1_loss(color_ratio(Jc), color_ratio(rgb))
    rng = F.relu(-J_r).mean() + F.relu(J_r - 1).mean()
    logit = 1e-3 * (lt_r.pow(2).mean() + la_r.pow(2).mean())
    A_c = (torch.tensor([[0.85, 0.75, 0.85]], device=dev) + torch.rand(1, 3, device=dev) * torch.tensor([[0.15, 0.2, 0.15]], device=dev)).view(1, 3, 1, 1)
    I_c, _ = synth_haze(rgb, random.uniform(0.8, 2.5), A_c, rand=True)
    cons = F.l1_loss(model(I_c)[0].clamp(0, 1), Jc.detach())
    main = (CFG['lam_struct'] * struct + CFG['lam_tv_t'] * tv_loss(t_r) + CFG['lam_dcp'] * dcp + CFG['lam_anchor'] * anchor
            + CFG['lam_color'] * color + rng + logit + CFG['lam_cons'] * cons)
    extra = {}
    if wl is not None and CFG.get('lam_weather', 0.0) > 0:
        wl = wl.to(dev).view(-1, 1, 1, 1)
        tm = t_r.mean((1, 2, 3), keepdim=True)
        sep = (wl * (1 - tm)).mean() + ((1 - wl) * F.relu(tm - CFG.get('weather_fog_target', 0.85))).mean()
        main = main + CFG['lam_weather'] * sep
        extra['weather'] = sep
    loss = (1 - alpha) * warm + alpha * main
    parts = dict(warm=warm, struct=struct, dcp=dcp, anchor=anchor, color=color, cons=cons, **extra)
    return loss, {k: v.detach() for k, v in parts.items()}
