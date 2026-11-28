"""FROZEN. One-time: python prep.py --raw <folder containing train/ and val/>  -> data/iddaw_organized (256x256, paired)."""
import os, sys, shutil, argparse
from PIL import Image
from common import DATA

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); a = ap.parse_args()
    if DATA.exists(): shutil.rmtree(DATA)
    for s in ('train', 'val'):
        for c in ('hazy', 'clean'): os.makedirs(f'{DATA}/{s}/{c}', exist_ok=True)
    total = 0
    for s in ('train', 'val'):
        sdir = f'{a.raw}/{s}'
        if not os.path.isdir(sdir): continue
        for weather in os.listdir(sdir):
            rb, nb = f'{sdir}/{weather}/rgb', f'{sdir}/{weather}/nir'
            if not (os.path.isdir(rb) and os.path.isdir(nb)): continue
            for seq in os.listdir(rb):
                rp, npth = f'{rb}/{seq}', f'{nb}/{seq}'
                if not (os.path.isdir(rp) and os.path.isdir(npth)): continue
                for f in os.listdir(rp):
                    if not f.endswith('_rgb.png'): continue
                    nf = f.replace('_rgb.png', '_nir.png')
                    if os.path.exists(f'{npth}/{nf}'):
                        Image.open(f'{rp}/{f}').convert('RGB').resize((256, 256)).save(f'{DATA}/{s}/hazy/{weather}_{seq}_{f}')
                        Image.open(f'{npth}/{nf}').convert('RGB').resize((256, 256)).save(f'{DATA}/{s}/clean/{weather}_{seq}_{nf}')
                        total += 1
    print('prepared', total, 'pairs ->', DATA)

if __name__ == '__main__': main()
