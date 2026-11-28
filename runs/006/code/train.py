"""EDITABLE by the agent (but run it through run_exp.py). Saves into runs/<tag>/: last.pth (EMA), best.pth, resume.pth, history.json, status.json."""
import os, sys, json, time, copy, random, argparse
from pathlib import Path
from itertools import cycle
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
from torchvision import transforms, utils as vu
import common as C
from common import DEV, AMP, IDDawPair, pick, stack, luma, probe_scores, run
from config import CFG, STOP_AFTER
import model as M
import losses as L

def atomic_save(obj, path):
    tmp = str(path) + '.tmp'; torch.save(obj, tmp); os.replace(tmp, path)

class ClearDataset(torch.utils.data.Dataset):
    def __init__(self, folder):
        self.files = sorted(
            str(p) for p in Path(folder).rglob('*.png')
            if 'nir' not in p.name.lower()
        ) + sorted(
            str(p) for p in Path(folder).rglob('*.jpg')
        )
        self.tf = transforms.ToTensor()
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        img = self.tf(Image.open(self.files[i]).convert('RGB').resize((256, 256)))
        return img   # clean RGB, no pair needed

class NonFogDataset(torch.utils.data.Dataset):
    """RAIN/SNOW/LOWLIGHT hazy frames. Model must NOT lower t on these."""
    PREFIXES = ('RAIN_', 'SNOW_', 'LOWLIGHT_')
    def __init__(self, files_pool):
        self.files = [str(Path(C.DATA / 'train' / 'hazy') / f)
                      for f in files_pool if f.startswith(self.PREFIXES)]
        self.tf = transforms.ToTensor()
    def __len__(self): return max(1, len(self.files))
    def __getitem__(self, i):
        if not self.files: return torch.zeros(3, 256, 256)
        return self.tf(Image.open(self.files[i % len(self.files)]).convert('RGB'))

def train(tag, epochs, smoke=False, resume=False, bs=None, wall_minutes=0):
    run_dir = C.RUNS / tag; run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
    tr_ds, va_ds = ClearDataset(CFG['clear_data']), IDDawPair('val')
    if smoke:
        n = int(os.environ.get('DEHAZE_SMOKE_N', 64)); epochs = 2
        tr_ds.files = tr_ds.files[::max(1, len(tr_ds.files) // n)][:n]
        fg = [f for f in va_ds.files if f.startswith('FOG_')]
        va_ds.files = (fg[::max(1, len(fg) // 16)] or va_ds.files)[:16]
    bs = bs or CFG['bs']
    _all_tr = IDDawPair('train').files
    nf_ds = NonFogDataset(_all_tr)
    if smoke: nf_ds.files = nf_ds.files[:max(1, min(8, len(nf_ds.files)))]
    nf_loader = DataLoader(nf_ds, batch_size=max(2, bs // 2), shuffle=True, num_workers=0, drop_last=False)
    nf_cycle = cycle(nf_loader)
    nw = CFG['workers'] if AMP else 0
    tr = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=AMP, drop_last=True, persistent_workers=nw > 0)
    va = DataLoader(va_ds, batch_size=min(bs, 8), shuffle=False, num_workers=0)
    model = M.build().to(DEV)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), CFG['lr'], weight_decay=CFG['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)
    fog_i = pick(va_ds, 'FOG_', 32)
    fog_x = stack(va_ds, fog_i) if fog_i else None
    nf_i = [i for i, f in enumerate(va_ds.files) if f.startswith(('RAIN_', 'SNOW_', 'LOWLIGHT_'))]
    nf_x = stack(va_ds, nf_i[::max(1, len(nf_i) // 32)][:32]) if nf_i else None
    hist = dict(loss=[], probe_psnr=[], probe_ssim=[], fog_t=[], nf_t=[], luma_ratio=[], parts=[], sec=[])
    best, start, status, reason = -1.0, 0, 'ok', ''
    rp = run_dir / 'resume.pth'
    if resume and rp.exists():
        ck = torch.load(rp, map_location=DEV)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        hist, best, start = ck['hist'], ck['best'], ck['epoch']
        if ck.get('epochs') == epochs: sched.load_state_dict(ck['sched'])
        else:   # epochs changed (e.g. 12 -> 60): warm restart, new cosine over the remaining epochs at the full lr
            for pg in opt.param_groups: pg['lr'] = CFG['lr']
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs - start))
        print(f'resumed {rp} at epoch {start}', flush=True)
    elif resume: print('resume requested but no resume.pth: starting fresh', flush=True)
    print(f'train {tag} | {len(tr_ds)} train / {len(va_ds)} val | non-fog {len(nf_ds.files)} | bs {bs} | epochs {epochs} | dev {DEV} | FOG monitor frames {len(fog_i)}', flush=True)
    t_start = time.perf_counter()

    for ep in range(start, epochs):
        model.train(); t_ep = time.perf_counter(); el, nb, acc = 0.0, 0, {}
        alpha = min(0.7, 0.7 * ep / max(1, CFG['ramp_epochs']))
        for clean in tr:
            clean = clean.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            nf_rgb = next(nf_cycle).to(DEV, non_blocking=True)
            with torch.autocast(device_type=DEV, enabled=AMP):
                loss, parts = L.compute_loss(model, clean, None, alpha, CFG)
                if nf_rgb.shape[0] > 0:
                    _, t_nf, *_ = model(nf_rgb)
                    t_pen = CFG.get('lam_tneg', 0.5) * F.relu(0.95 - t_nf).mean()
                    loss = loss + t_pen
                    parts['t_neg'] = t_pen.detach()
            if not torch.isfinite(loss): status, reason = 'nan', f'non-finite loss at epoch {ep + 1}'; break
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(CFG['ema']).add_(pm, alpha=1 - CFG['ema'])
                for k, v in parts.items(): acc[k] = acc.get(k, 0) + v
            el += loss.item(); nb += 1
        if status == 'nan': print('STOP:', reason, flush=True); break
        sched.step(); hist['loss'].append(el / max(nb, 1))
        hist['parts'].append({k: round(float(v) / max(nb, 1), 4) for k, v in acc.items()})

        msg, ratio, tmed = '', None, None
        if fog_x is not None:
            Je, te, Ae = run(ema, fog_x)
            ratio = luma(Je.clamp(0, 1)).mean().item() / luma(fog_x).mean().item(); tmed = te.median().item()
            hist['fog_t'].append(tmed); hist['luma_ratio'].append(ratio)
            msg = f' | FOG t {tmed:.3f} | A {Ae.mean().item():.3f} | J/I luma {ratio:.2f}'
        if nf_x is not None:
            _, tnf_v, _ = run(ema, nf_x)
            nf_med = tnf_v.median().item(); hist['nf_t'].append(nf_med)
            msg += f' | nf t {nf_med:.3f}'
        psnr, ssim = probe_scores(lambda x: ema(x)[0].clamp(0, 1), va)
        hist['probe_psnr'].append(psnr); hist['probe_ssim'].append(ssim); hist['sec'].append(round(time.perf_counter() - t_ep, 1))
        atomic_save({'state_dict': ema.state_dict(), 'tag': tag}, run_dir / 'last.pth')
        if psnr > best: best = psnr; atomic_save({'state_dict': ema.state_dict(), 'tag': tag}, run_dir / 'best.pth')
        atomic_save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), hist=hist, best=best, epoch=ep + 1, epochs=epochs), rp)
        json.dump(hist, open(run_dir / 'history.json', 'w'))
        if fog_x is not None and ep % 3 == 2:
            Jv, tv_, _ = run(ema, fog_x[:4])
            vu.save_image(torch.cat([fog_x[:4], Jv.clamp(0, 1), tv_.repeat(1, 3, 1, 1)]), run_dir / f'real_ep{ep + 1}.png', nrow=4)
        pr = ' '.join(f'{k}={v:.3f}' for k, v in hist['parts'][-1].items())
        print(f'Epoch {ep + 1}/{epochs} | {hist["sec"][-1]:.0f}s | lr {opt.param_groups[0]["lr"]:.1e} | a {alpha:.2f} | loss {hist["loss"][-1]:.4f} | probe {psnr:.2f}dB/{ssim:.3f}{msg}', flush=True)
        print(f'    parts: {pr}', flush=True)
        if ratio is not None and ep >= STOP_AFTER:
            if ratio < 0.45: status, reason = 'stopped_early', 'over-dark (J/I luma < 0.45)'
            elif tmed > 0.97: status, reason = 'stopped_early', 'identity (FOG t > 0.97)'
        if not status == 'ok': print('STOP:', reason, flush=True); break
        if wall_minutes and (time.perf_counter() - t_start) / 60 > wall_minutes:
            status, reason = 'timeout', f'wall clock > {wall_minutes} min'; print('STOP:', reason, flush=True); break
    json.dump(dict(status=status, reason=reason, epochs_done=len(hist['loss']), minutes=round((time.perf_counter() - t_start) / 60, 2)), open(run_dir / 'status.json', 'w'))
    print('done:', run_dir / 'last.pth', flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--epochs', type=int, default=CFG['epochs']); ap.add_argument('--bs', type=int)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--resume', action='store_true'); ap.add_argument('--wall-minutes', type=float, default=0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit('REFUSED: no CUDA GPU visible to PyTorch. Training on CPU is disabled. Fix the CUDA install and run check.py.')
    train(a.tag, a.epochs, a.smoke, a.resume, a.bs, a.wall_minutes)

if __name__ == '__main__': main()
