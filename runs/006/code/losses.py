"""EDITABLE. Supervised objective on synthesized fog over clear RGB, with warm/pink IDD-AW fog airlight.
compute_loss(model, clean, _, alpha, CFG) -> (loss, parts). The second arg is unused; kept for the train.py call site."""
import random
import torch, torch.nn.functional as F
from common import synth_haze, tv_loss

def compute_loss(model, clean, _, alpha, CFG):
    dev = clean.device
    r = random.uniform(*CFG.get('fog_A_r', (0.7, 1.0)))
    g = random.uniform(*CFG.get('fog_A_g', (0.7, 1.0)))
    b = random.uniform(*CFG.get('fog_A_b', (0.7, 1.0)))
    A_gt = torch.tensor([[[[r]], [[g]], [[b]]]], device=dev)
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
