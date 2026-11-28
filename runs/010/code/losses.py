"""Training objectives for both supervised clear-RGB (synth_bdd) and weak-NIR (weak_nir) modes.
compute_loss returns (loss, dict_of_detached_scalar_tensors)."""
import random
import torch
import torch.nn.functional as F
from common import synth_haze, luma, sobel, dark_map, tv_loss


def _sample_airlight(device, mode='mixed'):
    use_warm = (mode == 'warm') or (mode == 'mixed' and random.random() < 0.5)
    if use_warm:
        base = torch.tensor([[[[0.85]], [[0.70]], [[0.75]]]], device=device)
        span = torch.tensor([[[[0.15]], [[0.18]], [[0.15]]]], device=device)
        return base + torch.rand(1, 3, 1, 1, device=device) * span
    return torch.rand(1, 3, 1, 1, device=device) * 0.3 + 0.7


def _synth_batch(imgs, beta_range, airlight_mode='mixed', id_prob=0.0):
    """Per-sample haze synthesis via common.synth_haze so each image gets unique beta and A."""
    B, _, H, W = imgs.shape
    dev = imgs.device
    hazy_list, t_list = [], []
    for i in range(B):
        img_i = imgs[i : i + 1]
        if id_prob > 0.0 and random.random() < id_prob:
            hazy_list.append(img_i)
            t_list.append(torch.ones((1, 1, H, W), device=dev, dtype=img_i.dtype))
        else:
            beta_i = random.uniform(*beta_range)
            A_i = _sample_airlight(dev, airlight_mode)
            I_i, t_i = synth_haze(img_i, beta_i, A_i, rand=True)
            hazy_list.append(I_i)
            t_list.append(t_i)
    return torch.cat(hazy_list, dim=0), torch.cat(t_list, dim=0)


def _gray_world_chroma(img):
    """Penalizes global R/G/B channel imbalance without forcing input haze tint onto J."""
    ch_mean = img.mean(dim=(2, 3))                        # (B, 3)
    gray_mean = ch_mean.mean(dim=1, keepdim=True)         # (B, 1)
    return F.l1_loss(ch_mean, gray_mean.expand_as(ch_mean))


def _multiscale_edge(a, b):
    """Gradient L1 at full and half resolution; preserves vehicle/foliage boundaries."""
    loss = F.l1_loss(sobel(luma(a)), sobel(luma(b)))
    a2 = F.interpolate(a, scale_factor=0.5, mode='bilinear', align_corners=False)
    b2 = F.interpolate(b, scale_factor=0.5, mode='bilinear', align_corners=False)
    return loss + F.l1_loss(sobel(luma(a2)), sobel(luma(b2)))


def _nir_t_proxy(rgb, nir, is_fog=None):
    """Weak fog-only transmission proxy from NIR/RGB global contrast, capped below identity."""
    c_rgb = luma(rgb).std(dim=(2, 3), keepdim=True)
    c_nir = luma(nir).std(dim=(2, 3), keepdim=True)
    t = ((c_rgb + 0.02) / (c_nir + 0.02)).clamp(0.65, 0.98)
    if is_fog is not None:
        t = torch.where(is_fog.view(-1, 1, 1, 1) > 0.5, t, torch.ones_like(t))
    return t.detach()


def compute_loss(model, rgb, nir, alpha, CFG, clear_rgb=None, is_fog=None, epoch=0):
    mode = CFG.get('mode', 'weak_nir')

    if mode in ('synth_bdd', 'synth_real'):
        if clear_rgb is None:
            clear_rgb = nir
        n_syn = max(1, int(clear_rgb.shape[0] * CFG.get('synth_frac', 1.0)))
        I_b, t_gt = _synth_batch(
            clear_rgb[:n_syn],
            beta_range=(0.5, 2.2),
            airlight_mode=CFG.get('airlight_mode', 'mixed'),
            id_prob=CFG.get('id_prob', 0.25),
        )
        J_b, t_b, _, lt_b, la_b = model(I_b)
        Jc = J_b.clamp(0.0, 1.0)

        rec = F.l1_loss(Jc, clear_rgb[:n_syn])
        edge = _multiscale_edge(Jc, clear_rgb[:n_syn])
        t_loss = F.l1_loss(t_b, t_gt)
        tv = tv_loss(t_b)
        rng = F.relu(-J_b).mean() + F.relu(J_b - 1.0).mean()
        logit = 1e-3 * (lt_b.pow(2).mean() + la_b.pow(2).mean())
        reg_scale = CFG.get('synth_reg_cap', 1.0) * min(1.0, (epoch + 1) / max(1, CFG.get('synth_ramp_epochs', 20)))

        loss = (
            rec
            + CFG.get('lam_edge', 0.0) * edge
            + CFG.get('lam_t', 1.0) * reg_scale * t_loss
            + CFG['lam_tv_t'] * reg_scale * tv
            + rng
            + logit
        )
        parts = dict(rec=rec, edge=edge, t_loss=t_loss, tv=tv, rng=rng)

        if mode == 'synth_real':
            n_real = max(1, rgb.shape[0] - n_syn)
            real_rgb, real_nir = rgb[:n_real], nir[:n_real]
            real_fog = is_fog[:n_real] if is_fog is not None else None
            J_r, t_r, A_r, _, _ = model(real_rgb)
            Jc_r = J_r.clamp(0.0, 1.0)
            phys = F.l1_loss(Jc_r * t_r + A_r.view(-1, 3, 1, 1) * (1.0 - t_r), real_rgb)
            real_struct = F.l1_loss(sobel(luma(Jc_r)), sobel(luma(real_nir)))
            t_proxy = _nir_t_proxy(real_rgb, real_nir, real_fog)
            t_cons = F.l1_loss(t_r, t_proxy.expand_as(t_r))
            dcp_real = Jc_r.new_zeros(())
            if real_fog is not None and bool((real_fog > 0.5).any()):
                dcp_real = F.relu(dark_map(Jc_r[real_fog > 0.5]) - CFG.get('dcp_target', 0.15)).mean()
            real_loss = (
                CFG.get('lam_real_phys', 0.0) * phys
                + CFG.get('lam_real_struct', 0.0) * real_struct
                + CFG.get('lam_real_t', 0.0) * t_cons
                + CFG.get('lam_real_dcp', 0.0) * dcp_real
            )
            loss = loss + real_loss
            parts.update(phys=phys, real_struct=real_struct, t_cons=t_cons, dcp_real=dcp_real)

        # Optional weather-gate supervision on real IDD-AW frames (isolated from shared t-head)
        if getattr(model, 'use_gate', False) and is_fog is not None:
            _ = model(rgb)
            gate_logits = getattr(model, 'last_gate_logits', None)
            if gate_logits is not None:
                gate_bce = F.binary_cross_entropy_with_logits(
                    gate_logits.squeeze(-1), is_fog.float().to(rgb.device)
                )
                loss = loss + CFG.get('lam_gate', 0.5) * gate_bce
                parts['gate'] = gate_bce

        return loss, {k: v.detach() for k, v in parts.items()}

    # Fallback: weak_nir mode (Run 001-003 objective with per-sample haze & physical anchors)
    I_s, t_s = _synth_batch(nir, beta_range=(0.5, 2.0), airlight_mode='neutral', id_prob=0.0)
    J_s, t_p, *_ = model(I_s)
    warm = F.l1_loss(J_s.clamp(0.0, 1.0), nir) + CFG['lam_tv_t'] * tv_loss(t_p) + F.l1_loss(t_p, t_s)

    J_r, t_r, _, lt_r, la_r = model(rgb)
    Jc = J_r.clamp(0.0, 1.0)
    struct = F.l1_loss(sobel(luma(Jc)), sobel(luma(nir)))
    dcp = F.relu(dark_map(Jc) - CFG['dcp_target']).mean()
    chroma = _gray_world_chroma(Jc)
    rng = F.relu(-J_r).mean() + F.relu(J_r - 1.0).mean()
    logit = 1e-3 * (lt_r.pow(2).mean() + la_r.pow(2).mean())

    I_c, _ = _synth_batch(rgb, beta_range=(0.8, 2.5), airlight_mode='warm', id_prob=0.0)
    cons = F.l1_loss(model(I_c)[0].clamp(0.0, 1.0), Jc.detach())

    main = (
        CFG['lam_struct'] * struct
        + CFG['lam_tv_t'] * tv_loss(t_r)
        + CFG['lam_dcp'] * dcp
        + CFG.get('lam_chroma', 0.25) * chroma
        + rng
        + logit
        + CFG['lam_cons'] * cons
    )
    loss = (1.0 - alpha) * warm + alpha * main
    parts = dict(warm=warm, struct=struct, dcp=dcp, chroma=chroma, cons=cons)
    return loss, {k: v.detach() for k, v in parts.items()}
