"""python tools/export.py <tag> : ONNX (dynamic batch, 256x256) + plain weights, verified against PyTorch. Build the TensorRT engine ON the Jetson."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, torch, torch.nn as nn
import common as C
from common import IDDawPair, pick, stack

def main():
    tag = sys.argv[1]; size = 256
    m = C.load_model(tag); assert m is not None, f'runs/{tag}/last.pth not found'
    m = m.cpu().eval()
    class Wrap(nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, x): J, t, A, *_ = s.m(x); return J.clamp(0, 1), t, A
    w = Wrap(m).eval(); ds = IDDawPair('val'); x = stack(ds, (pick(ds, 'FOG_', 2) or [0, 1]))[:2]
    out_dir = C.RUNS / tag / 'export'; out_dir.mkdir(exist_ok=True); path = out_dir / f'physdehaze_{tag}_{size}.onnx'
    kw = dict(input_names=['hazy'], output_names=['restored', 'transmission', 'airlight'], opset_version=17,
              dynamic_axes={k: {0: 'batch'} for k in ('hazy', 'restored', 'transmission', 'airlight')})
    try: torch.onnx.export(w, x[:1], str(path), dynamo=False, **kw)
    except TypeError: torch.onnx.export(w, x[:1], str(path), **kw)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    with torch.no_grad(): ref = w(x)
    worst = 0.0
    for b in (1, 2):
        for o, r in zip(sess.run(None, {'hazy': x[:b].numpy()}), ref): worst = max(worst, float(np.abs(o - r[:b].numpy()).max()))
    print(f'ONNX vs PyTorch max abs diff: {worst:.2e}', '(OK)' if worst < 1e-3 else '(CHECK THIS)')
    torch.save(m.state_dict(), out_dir / f'physdehaze_{tag}_weights.pth')
    json.dump(dict(tag=tag, input='float32 NCHW RGB [0,1] 256x256', outputs=['restored J', 't', 'A'], onnx_max_abs_diff=worst), open(out_dir / 'export_info.json', 'w'), indent=2)
    print('files in', out_dir)
    print(f'Jetson: trtexec --onnx={path.name} --fp16 --saveEngine=physdehaze.engine --minShapes=hazy:1x3x{size}x{size} --optShapes=hazy:1x3x{size}x{size} --maxShapes=hazy:1x3x{size}x{size}')
    print('compare fp16 vs fp32 outputs before trusting fp16 (J divides by t >= 0.1)')

if __name__ == '__main__': main()
