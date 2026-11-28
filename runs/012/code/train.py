"""Training loop with source snapshotting, deterministic seeding, and cross-weather monitoring.
Saves into runs/<tag>/: code/, last.pth (EMA), best_probe.pth, resume.pth, history.json, status.json."""
import os
import sys
import json
import time
import copy
import shutil
import random
import argparse
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import utils as vu
from torchvision.transforms import functional as TF

import common as C
from common import DEV, AMP, IDDawPair, pick, stack, luma, probe_scores, run
from config import CFG, STOP_AFTER
import model as M
import losses as L


class ClearFolderDataset(Dataset):
    """Loads clear daytime RGB frames resized to 256x256 in [0, 1] for supervised haze compositing."""
    EXTS = {'.jpg', '.jpeg', '.png', '.webp'}

    def __init__(self, root):
        root_p = Path(root)
        if not root_p.exists():
            raise FileNotFoundError(f"Clear dataset directory not found: {root_p}")
        self.files = sorted(p for p in root_p.rglob('*') if p.suffix.lower() in self.EXTS)
        if not self.files:
            raise RuntimeError(f"No image files found in {root_p}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with Image.open(self.files[idx]) as im:
            im = im.convert('RGB').resize((256, 256), Image.BILINEAR)
            return TF.to_tensor(im)


class WeatherPair(Dataset):
    """Adds a fog flag to IDDawPair samples for fog-only real-image regularizers."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        rgb, nir = self.base[idx]
        return rgb, nir, Path(self.base.files[idx]).name.startswith('FOG_')


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = (CFG['seed'] + worker_id) % (2**32)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def atomic_save(obj, path):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def snapshot_code(run_dir):
    code_dst = run_dir / 'code'
    code_dst.mkdir(parents=True, exist_ok=True)
    src_dir = Path(__file__).resolve().parent
    for fname in ('config.py', 'model.py', 'losses.py', 'train.py'):
        src = src_dir / fname
        if src.exists():
            shutil.copy2(src, code_dst / fname)


def collect_nonfog_indices(ds, max_n=64):
    nf = [i for i, f in enumerate(ds.files) if not Path(f).name.startswith('FOG_')]
    if not nf:
        return []
    step = max(1, len(nf) // max_n)
    return nf[::step][:max_n]


def train(tag, epochs, smoke=False, resume=False, bs=None, wall_minutes=0):
    run_dir = C.RUNS / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot_code(run_dir)
    seed_everything(CFG['seed'])

    mode = CFG.get('mode', 'weak_nir')
    tr_ds, va_ds = IDDawPair('train'), IDDawPair('val')
    clear_ds = ClearFolderDataset(CFG['clear_dir']) if mode in ('synth_bdd', 'synth_real') else None

    if smoke:
        n = int(os.environ.get('DEHAZE_SMOKE_N', 64))
        epochs = 2
        tr_ds.files = tr_ds.files[::max(1, len(tr_ds.files) // n)][:n]
        if clear_ds is not None:
            clear_ds.files = clear_ds.files[::max(1, len(clear_ds.files) // n)][:n]
        fg = [f for f in va_ds.files if Path(f).name.startswith('FOG_')]
        va_ds.files = (fg[::max(1, len(fg) // 16)] or va_ds.files)[:16]

    bs = bs or CFG['bs']
    nw = CFG['workers'] if AMP else 0
    gen = torch.Generator().manual_seed(CFG['seed'])

    tr = DataLoader(
        WeatherPair(tr_ds), batch_size=bs, shuffle=True, num_workers=nw,
        pin_memory=AMP, drop_last=True, persistent_workers=nw > 0,
        worker_init_fn=seed_worker, generator=gen,
    )
    va = DataLoader(va_ds, batch_size=min(bs, 8), shuffle=False, num_workers=0)

    clear_tr = None
    if clear_ds is not None:
        clear_tr = DataLoader(
            clear_ds, batch_size=bs, shuffle=True, num_workers=nw,
            pin_memory=AMP, drop_last=True, persistent_workers=nw > 0,
            worker_init_fn=seed_worker, generator=gen,
        )

    model = M.build().to(DEV)
    init_from = CFG.get('init_from')
    if init_from:
        p = Path(init_from)
        if not p.is_absolute():
            p = C.ROOT / p
        ck = torch.load(p, map_location=DEV)
        sd = ck.get('state_dict', ck.get('model'))
        model.load_state_dict(sd)
        print(f'init from {p}', flush=True)
    if CFG.get('freeze_encoder', False):
        for p in model.enc1.parameters():
            p.requires_grad_(False)
        print('frozen enc1', flush=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], CFG['lr'], weight_decay=CFG['wd'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=AMP)

    fog_i = pick(va_ds, 'FOG_', 32)
    fog_x = stack(va_ds, fog_i) if fog_i else None
    nf_i = collect_nonfog_indices(va_ds, 64)
    nf_x = stack(va_ds, nf_i) if nf_i else None

    hist = dict(loss=[], probe_psnr=[], probe_ssim=[], fog_t=[], nonfog_t=[], luma_ratio=[], parts=[], sec=[])
    best, start, status, reason = -1.0, 0, 'ok', ''
    rp = run_dir / 'resume.pth'
    if resume and rp.exists():
        ck = torch.load(rp, map_location=DEV)
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        scaler.load_state_dict(ck['scaler'])
        hist, best, start = ck['hist'], ck['best'], ck['epoch']
        if ck.get('epochs') == epochs:
            sched.load_state_dict(ck['sched'])
        else:
            for pg in opt.param_groups:
                pg['lr'] = CFG['lr']
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs - start))
        print(f'resumed {rp} at epoch {start}', flush=True)
    elif resume:
        print('resume requested but no resume.pth: starting fresh', flush=True)

    extra_info = f' | clear {len(clear_ds)}' if clear_ds is not None else ''
    print(
        f'train {tag} [{mode}] | {len(tr_ds)} train{extra_info} / {len(va_ds)} val | '
        f'bs {bs} | epochs {epochs} | dev {DEV} | FOG {len(fog_i)} / non-FOG {len(nf_i)}',
        flush=True,
    )
    t_start = time.perf_counter()

    for ep in range(start, epochs):
        model.train()
        t_ep = time.perf_counter()
        el, nb, acc = 0.0, 0, {}
        alpha = min(0.7, 0.7 * ep / max(1, CFG['ramp_epochs']))
        clear_iter = iter(clear_tr) if clear_tr is not None else None

        for idx_batch in tr:
            # Support IDDawPair returning (rgb, nir) or (rgb, nir, fname)
            rgb, nir = idx_batch[0], idx_batch[1]
            rgb = rgb.to(DEV, non_blocking=True)
            nir = nir.to(DEV, non_blocking=True)

            clear_rgb = None
            if clear_iter is not None:
                try:
                    clear_rgb = next(clear_iter)
                except StopIteration:
                    clear_iter = iter(clear_tr)
                    clear_rgb = next(clear_iter)
                clear_rgb = clear_rgb.to(DEV, non_blocking=True)

            # Run 012: WeatherPair labels are bool tensors after collation; keep filename fallback.
            is_fog = None
            if len(idx_batch) >= 3:
                if torch.is_tensor(idx_batch[2]):
                    is_fog = idx_batch[2].to(DEV, dtype=torch.float32, non_blocking=True)
                elif isinstance(idx_batch[2], (list, tuple)):
                    is_fog = torch.tensor(
                        [1.0 if Path(f).name.startswith('FOG_') else 0.0 for f in idx_batch[2]],
                        device=DEV,
                    )

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEV, enabled=AMP):
                loss, parts = L.compute_loss(
                    model, rgb, nir, alpha, CFG, clear_rgb=clear_rgb, is_fog=is_fog, epoch=ep
                )
            if not torch.isfinite(loss):
                status, reason = 'nan', f'non-finite loss at epoch {ep + 1}'
                break
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(CFG['ema']).add_(pm, alpha=1.0 - CFG['ema'])
                for k, v in parts.items():
                    acc[k] = acc.get(k, 0.0) + float(v)
            el += loss.item()
            nb += 1

        if status == 'nan':
            print('STOP:', reason, flush=True)
            break

        sched.step()
        hist['loss'].append(el / max(nb, 1))
        hist['parts'].append({k: round(v / max(nb, 1), 4) for k, v in acc.items()})

        msg, ratio, tmed, nf_tmed = '', None, None, None
        if fog_x is not None:
            Je, te, Ae = run(ema, fog_x)
            ratio = luma(Je.clamp(0, 1)).mean().item() / luma(fog_x).mean().item()
            tmed = te.median().item()
            hist['fog_t'].append(tmed)
            hist['luma_ratio'].append(ratio)
            msg += f' | FOG t {tmed:.3f} | A {Ae.mean().item():.3f} | J/I luma {ratio:.2f}'
        if nf_x is not None:
            _, t_nf, _ = run(ema, nf_x)
            nf_tmed = t_nf.median().item()
            hist['nonfog_t'].append(nf_tmed)
            msg += f' | nf_t {nf_tmed:.3f}'

        psnr, ssim = probe_scores(lambda x: ema(x)[0].clamp(0, 1), va)
        hist['probe_psnr'].append(psnr)
        hist['probe_ssim'].append(ssim)
        hist['sec'].append(round(time.perf_counter() - t_ep, 1))

        atomic_save({'state_dict': ema.state_dict(), 'tag': tag, 'cfg': CFG}, run_dir / 'last.pth')
        if psnr > best:
            best = psnr
            atomic_save({'state_dict': ema.state_dict(), 'tag': tag, 'cfg': CFG}, run_dir / 'best_probe.pth')
        atomic_save(
            dict(
                model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                sched=sched.state_dict(), scaler=scaler.state_dict(),
                hist=hist, best=best, epoch=ep + 1, epochs=epochs,
            ),
            rp,
        )
        json.dump(hist, open(run_dir / 'history.json', 'w'))

        if fog_x is not None and ep % 3 == 2:
            Jv, tv_, _ = run(ema, fog_x[:4])
            vu.save_image(
                torch.cat([fog_x[:4], Jv.clamp(0, 1), tv_.repeat(1, 3, 1, 1)]),
                run_dir / f'real_ep{ep + 1}.png',
                nrow=4,
            )

        pr = ' '.join(f'{k}={v:.3f}' for k, v in hist['parts'][-1].items())
        print(
            f'Epoch {ep + 1}/{epochs} | {hist["sec"][-1]:.0f}s | lr {opt.param_groups[0]["lr"]:.1e} | '
            f'a {alpha:.2f} | loss {hist["loss"][-1]:.4f} | probe {psnr:.2f}dB/{ssim:.3f}{msg}',
            flush=True,
        )
        print(f'    parts: {pr}', flush=True)

        if ratio is not None and ep >= STOP_AFTER:
            if ratio < 0.45:
                status, reason = 'stopped_early', 'over-dark (J/I luma < 0.45)'
            elif tmed > 0.97:
                status, reason = 'stopped_early', 'identity (FOG t > 0.97)'
        if status != 'ok':
            print('STOP:', reason, flush=True)
            break
        if wall_minutes and (time.perf_counter() - t_start) / 60 > wall_minutes:
            status, reason = 'timeout', f'wall clock > {wall_minutes} min'
            print('STOP:', reason, flush=True)
            break

    json.dump(
        dict(
            status=status, reason=reason, epochs_done=len(hist['loss']),
            minutes=round((time.perf_counter() - t_start) / 60, 2),
        ),
        open(run_dir / 'status.json', 'w'),
    )
    print('done:', run_dir / 'last.pth', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--epochs', type=int, default=CFG['epochs'])
    ap.add_argument('--bs', type=int)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--wall-minutes', type=float, default=0)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit('REFUSED: no CUDA GPU visible to PyTorch. Training on CPU is disabled.')
    train(a.tag, a.epochs, a.smoke, a.resume, a.bs, a.wall_minutes)


if __name__ == '__main__':
    main()
