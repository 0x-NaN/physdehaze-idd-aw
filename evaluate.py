"""FROZEN (hash-checked). `python evaluate.py --baseline` once; `python evaluate.py --tag <run>` after each run."""
import os, sys, json, random, argparse
import numpy as np, torch
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C
from common import DEV, IDDawPair, pick, stack, luma, dcp, stats, sky_cast, probe_scores, run, load_model

# validity guards: a run whose numbers beat the baseline but violates any guard is INVALID (metric gaming / artifacts)
GUARDS = dict(luma_ratio=(0.60, 1.05), fog_t=(0.50, 0.90), other_weather_t_min=0.90, sky_cast_max=0.15)

def fog_metrics(fn, ds, idx, with_t=False):
    acc, n = {}, 0
    for i in range(0, len(idx), 8):
        x = stack(ds, idx[i:i + 8]); J = fn(x).cpu().float(); b = len(x)
        s = stats(J); s['luma_ratio'] = (luma(J).mean() / luma(x).mean()).item(); s['sky_cast'] = sky_cast(x, J)
        for k, v in s.items(): acc[k] = acc.get(k, 0) + v * b
        n += b
    return {k: round(v / n, 4) for k, v in acc.items()}

def baseline():
    ds = IDDawPair('val'); idx = pick(ds, 'FOG_', 10 ** 6, spread=False); va = DataLoader(ds, batch_size=8)
    out = dict(n_fog=len(idx))
    for name, fn in (('identity', lambda x: x), ('dcp', dcp)):
        p, s = probe_scores(fn, va)
        out[name] = dict(fog=fog_metrics(fn, ds, idx), probe_psnr=round(p, 3), probe_ssim=round(s, 4))
        print(name, out[name], flush=True)
    json.dump(out, open(C.ROOT / 'baseline.json', 'w'), indent=2); print('wrote baseline.json (now run: python freeze.py)')

def evaluate(tag):
    base = json.load(open(C.ROOT / 'baseline.json'))
    m = load_model(tag); assert m is not None, f'runs/{tag}/last.pth not found'
    ds = IDDawPair('val'); idx = pick(ds, 'FOG_', 10 ** 6, spread=False); va = DataLoader(ds, batch_size=8)
    fn = lambda x: m(x.to(DEV))[0].clamp(0, 1).float()
    with torch.no_grad(): fog = fog_metrics(fn, ds, idx)
    p, s = probe_scores(fn, va)
    rng = random.Random(0); sel = rng.sample(range(len(ds)), min(300, len(ds))); ts = {}
    for i in range(0, len(sel), 8):
        ch = sel[i:i + 8]; _, t, _ = run(m, stack(ds, ch))
        for j, tv in zip(ch, t.mean((1, 2, 3)).tolist()): ts.setdefault(ds.files[j].split('_')[0], []).append(tv)
    wt = {w: round(float(np.median(v)), 3) for w, v in ts.items()}
    _, t_fog, _ = run(m, stack(ds, pick(ds, 'FOG_', 64)))
    fog_t = round(t_fog.median().item(), 3)
    others = [v for w, v in wt.items() if w != 'FOG']
    reasons = []
    lo, hi = GUARDS['luma_ratio']
    if not lo <= fog['luma_ratio'] <= hi: reasons.append(f"luma_ratio {fog['luma_ratio']} outside [{lo},{hi}]")
    lo, hi = GUARDS['fog_t']
    if not lo <= fog_t <= hi: reasons.append(f'FOG t median {fog_t} outside [{lo},{hi}]')
    if others and min(others) < GUARDS['other_weather_t_min']: reasons.append(f"non-fog t median {min(others)} < {GUARDS['other_weather_t_min']} (fires on rain/snow/lowlight)")
    if fog['sky_cast'] > GUARDS['sky_cast_max']: reasons.append(f"sky_cast {fog['sky_cast']} > {GUARDS['sky_cast_max']} (saturated sky)")
    valid = not reasons
    ident, dc = base['identity']['fog'], base['dcp']['fog']
    verdict = dict(valid=valid, reasons=reasons, beats_identity=bool(fog['niqe'] < ident['niqe'] and fog['brisque'] < ident['brisque']),
                   beats_dcp=bool(valid and fog['niqe'] < dc['niqe'] and fog['brisque'] < dc['brisque']), score_brisque=fog['brisque'])
    met = dict(fog=fog, fog_t=fog_t, per_weather_t=wt, probe_psnr=round(p, 3), probe_ssim=round(s, 4), baseline_identity=ident, baseline_dcp=dc,
               baseline_probe=dict(identity=[base['identity']['probe_psnr'], base['identity']['probe_ssim']], dcp=[base['dcp']['probe_psnr'], base['dcp']['probe_ssim']]))
    rd = C.RUNS / tag; json.dump(met, open(rd / 'metrics.json', 'w'), indent=2); json.dump(verdict, open(rd / 'verdict.json', 'w'), indent=2)
    fi = pick(ds, 'FOG_', 6); X = stack(ds, fi); D = dcp(X.to(DEV)).cpu(); J, t, _ = run(m, X)
    rows = [('Input', X), ('Classical DCP', D), ('Model J', J.clamp(0, 1)), ('Model t', t)]
    fig, ax = plt.subplots(len(rows), len(fi), figsize=(3 * len(fi), 3 * len(rows)), squeeze=False)
    for r, (nm, T) in enumerate(rows):
        for c in range(len(fi)):
            if T.shape[1] == 3: ax[r, c].imshow(T[c].permute(1, 2, 0).numpy())
            else: ax[r, c].imshow(T[c, 0], cmap='gray', vmin=0, vmax=1)
            ax[r, c].axis('off')
        ax[r, 0].set_title(nm, fontsize=9, loc='left')
    plt.tight_layout(); plt.savefig(rd / 'fig_fog_compare.png', dpi=80); plt.close()
    print(json.dumps(dict(fog=fog, fog_t=fog_t, per_weather_t=wt, probe=[round(p, 3), round(s, 4)], verdict=verdict), indent=1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--baseline', action='store_true'); ap.add_argument('--tag'); a = ap.parse_args()
    if a.baseline: baseline()
    else: evaluate(a.tag)
if __name__ == '__main__': main()
