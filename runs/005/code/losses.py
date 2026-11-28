"""EDITABLE. Supervised objective on synthesized fog over clear RGB (NEXT_DIRECTION.txt Step 4).
Exp 005: synthetic airlight is warm/pink to match real IDD-AW fog colour (004 used neutral grey).
compute_loss(model, clean, _, alpha, CFG) -> (loss, parts). The second arg is unused; kept for the train.py call site."""
import random
import torch, torch.nn.functional as F
from common import synth_haze, tv_loss

def compute_loss(model, clean, _, alpha, CFG):
    dev = clean.device
    # exp 005: warm/pink fog matching IDD-AW's actual fog appearance (was neutral grey 0.7-1.0 in 004)
    r = random.uniform(0.85, 1.0)
    g = random.uniform(0.70, 0.88)
    b = random.uniform(0.75, 0.90)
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
