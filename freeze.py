"""Hash lock for the evaluation harness. `python freeze.py` writes FROZEN.sha256; `python freeze.py --check` verifies it."""
import sys, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parent
FROZEN = ['common.py', 'prep.py', 'evaluate.py', 'run_exp.py', 'freeze.py', 'baseline.json']
def digest(p): return hashlib.sha256((ROOT / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
def main():
    lock = ROOT / 'FROZEN.sha256'
    if '--check' in sys.argv:
        if not lock.exists(): print('FROZEN.sha256 missing: run baseline, then `python freeze.py`'); sys.exit(2)
        want = dict(l.split()[::-1] for l in lock.read_text().splitlines() if l.strip())
        bad = [f for f in FROZEN if f in want and digest(f) != want[f]]
        if bad: print('FROZEN FILE CHANGED:', bad); sys.exit(1)
        print('frozen files intact'); return
    lock.write_text(''.join(f'{digest(f)}  {f}\n' for f in FROZEN if (ROOT / f).exists()))
    print('wrote FROZEN.sha256')
if __name__ == '__main__': main()
