"""FROZEN (hash-checked). The ONLY way to run an experiment:  python run_exp.py "<hypothesis>" [--full] [--epochs N] [--bs N] [--smoke]
Verifies frozen files, trains, evaluates with the frozen harness, appends a row to results.tsv, prints KEEP/REVERT advice."""
import os, sys, json, time, shutil, argparse, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
COLS = ['id', 'commit', 'dirty', 'desc', 'epochs', 'minutes', 'status', 'valid', 'beats_identity', 'beats_dcp', 'fog_niqe', 'fog_brisque',
        'luma_ratio', 'fog_t', 'sky_cast', 'probe_psnr', 'probe_ssim', 'human_review']
ENV = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')

def sh(args, log=None):
    p = subprocess.Popen(args, cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    for line in p.stdout:
        print(line, end='', flush=True)
        if log: log.write(line); log.flush()
    return p.wait()

def git(*a):
    try: return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception: return ''

def rows():
    f = ROOT / 'results.tsv'
    if not f.exists(): return []
    L = f.read_text().splitlines()
    return [dict(zip(L[0].split('\t'), l.split('\t'))) for l in L[1:] if l.strip()]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('desc'); ap.add_argument('--full', action='store_true'); ap.add_argument('--epochs', type=int)
    ap.add_argument('--bs', type=int); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--wall-minutes', type=float, default=90)
    a = ap.parse_args()
    if sh([sys.executable, 'freeze.py', '--check']) != 0: print('ABORT: frozen files changed or lock missing. Revert them (git checkout -- <file>) and retry.'); sys.exit(1)
    sys.path.insert(0, str(ROOT)); from config import CFG, FULL_EPOCHS
    epochs = a.epochs or (FULL_EPOCHS if a.full else CFG['epochs'])
    n = len(rows()) + 1
    tag = 'smoke' if a.smoke else f'{n:03d}'
    rd = ROOT / 'runs' / tag
    if rd.exists(): shutil.rmtree(rd)
    rd.mkdir(parents=True)
    (rd / 'code').mkdir()
    for f in ('config.py', 'model.py', 'losses.py', 'train.py'): shutil.copy(ROOT / f, rd / 'code' / f)
    t0 = time.time()
    cmd = [sys.executable, 'train.py', '--tag', tag, '--epochs', str(epochs), '--wall-minutes', str(a.wall_minutes)] + (['--smoke'] if a.smoke else []) + (['--bs', str(a.bs)] if a.bs else [])
    with open(rd / 'train.log', 'w', encoding='utf-8') as log:
        rc = sh(cmd, log)
        st = json.load(open(rd / 'status.json')) if (rd / 'status.json').exists() else dict(status='crash', reason=f'train.py exit {rc}')
        if rc != 0: st['status'] = 'crash'
        if st['status'] in ('ok', 'stopped_early', 'timeout') and (rd / 'last.pth').exists():
            if sh([sys.executable, 'evaluate.py', '--tag', tag], log) != 0: st['status'] = 'eval_crash'
    mins = round((time.time() - t0) / 60, 1)
    m = json.load(open(rd / 'metrics.json')) if (rd / 'metrics.json').exists() else {}
    v = json.load(open(rd / 'verdict.json')) if (rd / 'verdict.json').exists() else {}
    fg = m.get('fog', {})
    row = dict(id=tag, commit=git('rev-parse', '--short', 'HEAD') or 'nogit', dirty='1' if git('status', '--porcelain') else '0', desc=a.desc.replace('\t', ' '),
               epochs=epochs, minutes=mins, status=st['status'], valid=v.get('valid', ''), beats_identity=v.get('beats_identity', ''), beats_dcp=v.get('beats_dcp', ''),
               fog_niqe=fg.get('niqe', ''), fog_brisque=fg.get('brisque', ''), luma_ratio=fg.get('luma_ratio', ''), fog_t=m.get('fog_t', ''), sky_cast=fg.get('sky_cast', ''),
               probe_psnr=m.get('probe_psnr', ''), probe_ssim=m.get('probe_ssim', ''), human_review='pending')
    if not a.smoke:
        f = ROOT / 'results.tsv'
        prev = rows()
        if not f.exists(): f.write_text('\t'.join(COLS) + '\n')
        with open(f, 'a', encoding='utf-8') as fh: fh.write('\t'.join(str(row[c]) for c in COLS) + '\n')
    else: prev = []
    best = min([float(r['fog_brisque']) for r in prev if r.get('valid') == 'True' and r.get('fog_brisque')] or [float('inf')])
    print('\n===== RESULT', tag, '=====')
    print({k: row[k] for k in ('status', 'minutes', 'valid', 'beats_identity', 'beats_dcp', 'fog_niqe', 'fog_brisque', 'luma_ratio', 'fog_t', 'sky_cast', 'probe_psnr', 'probe_ssim')})
    if v.get('reasons'): print('INVALID because:', '; '.join(v['reasons']))
    if st['status'] != 'ok': print('RUN STATUS:', st['status'], st.get('reason', ''))
    ok = st['status'] in ('ok', 'timeout') and v.get('valid') is True and v.get('score_brisque', 1e9) < best
    print('ADVICE:', 'KEEP (valid and better BRISQUE than all previous valid runs: commit the code)' if ok else 'REVERT code files (not valid, not better, or failed). Keep results.tsv.')
    print('Human must open runs/%s/fig_fog_compare.png before any claim is made.' % tag)

if __name__ == '__main__': main()
