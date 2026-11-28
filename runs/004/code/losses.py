"""EDITABLE. Supervised objective on synthesized fog over clear RGB (NEXT_DIRECTION.txt Step 4).
compute_loss(model, clean, _, alpha, CFG) -> (loss, parts). The second arg is unused; kept for the train.py call site.
J is penalized directly against the clear frame, so dimming or identity cannot satisfy the loss."""
import random
import torch, torch.nn.functional as F
from common import synth_haze, tv_loss

def compute_loss(model, clean, _, alpha, CFG):
    dev = clean.device
    A_gt = torch.rand(1, 3, 1, 1, device=dev) * 0.3 + 0.7
    I_s, t_s = synth_haze(clean, random.uniform(0.5, 2.0), A_gt, rand=True)
    J_s, t_p, _, lt, la = model(I_s)
    recon = F.l1_loss(J_s.clamp(0, 1), clean)
    loss = (recon
            + 1e-2 * tv_loss(t_p)
            + F.l1_loss(t_p, t_s)
            + 1e-3 * (lt.pow(2).mean() + la.pow(2).mean()))
    parts = dict(recon=recon.detach(),
                 t_sup=F.l1_loss(t_p, t_s).detach())
    return loss, parts
