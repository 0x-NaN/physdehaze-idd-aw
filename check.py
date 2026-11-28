"""Fast sanity check: python check.py [--mem].  Run after every code edit, before run_exp.py."""
import sys, time, torch
import common as C
from common import DEV, AMP
import model as M, losses as L
from config import CFG

def step(bs):
    m = M.build().to(DEV).train(); rgb = torch.rand(bs, 3, 256, 256, device=DEV); nir = torch.rand(bs, 3, 256, 256, device=DEV)
    with torch.autocast(device_type=DEV, enabled=AMP): loss, parts = L.compute_loss(m, rgb, nir, 0.7, CFG)
    loss.backward(); return loss.item()

def main():
    print('device:', DEV, torch.cuda.get_device_name(0) if AMP else '')
    if not AMP: sys.exit('ABORT: no CUDA GPU visible. Fix the PyTorch CUDA install before any run. CPU runs are disabled.')
    if AMP: print('VRAM total GB:', round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2))
    m = M.build().to(DEV).eval(); out = m(torch.rand(2, 3, 256, 256, device=DEV))
    assert len(out) == 5, 'model.forward must return (J, t, A, t_logits, A_logits)'
    assert out[0].shape == (2, 3, 256, 256) and out[1].shape == (2, 1, 256, 256) and out[2].shape == (2, 3), 'bad output shapes'
    print('model interface ok | params (M):', round(sum(p.numel() for p in m.parameters()) / 1e6, 3))
    print('loss step ok (bs 2):', round(step(2), 4))
    print('data:', C.DATA, 'exists' if C.DATA.exists() else 'MISSING (run prep.py)')
    if '--mem' in sys.argv and AMP:
        tot = torch.cuda.get_device_properties(0).total_memory; rec = None
        for bs in (4, 8, 12, 16):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try: step(bs); pk = torch.cuda.max_memory_allocated(); print(f'bs {bs:2d}: peak {pk / 1024 ** 3:.2f} GB'); rec = bs if pk < 0.75 * tot else rec
            except torch.cuda.OutOfMemoryError: print(f'bs {bs:2d}: OUT OF MEMORY'); break
        print('recommended bs (peak < 75% of VRAM):', rec, '-> set CFG["bs"] in config.py')
    print('CHECK OK')

if __name__ == '__main__': main()
