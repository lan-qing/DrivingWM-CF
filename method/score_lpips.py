"""Framewise LPIPS (AlexNet) between predicted window frames and P.

For every case under evaluations/<name>/, compares pred_00..09.png with the
counterfactual ground truth P (absolute frames 15..24) and writes
evaluations/<name>/lpips_per_case.csv plus the benchmark mean.

DrivingWorld outputs live in its 512x256 image space; for those, P is resized
directly to 512x256 (LANCZOS) before comparison.

Usage:
  python method/score_lpips.py transport_vista_final_mf
  python method/score_lpips.py transport_dw_final_mf
"""
import argparse
import csv
import glob
import os
import os.path as osp

import lpips
import numpy as np
import torch
from PIL import Image

ROOT = os.environ.get('SCRIPTED_BENCHMARK_DATA', './data/scripted_benchmark')
N_SHARED, N_PRED = 15, 10


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name', help='evaluation name under evaluations/<name>/')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--dw', action='store_true',
                    help='force DrivingWorld 512x256 space (auto-detected from the name)')
    args = ap.parse_args()

    name = args.name
    is_dw = args.dw or ('_dw' in name) or name.startswith('drivingworld')
    loss = lpips.LPIPS(net='alex').to(args.device).eval()

    def to_t(img):
        x = torch.from_numpy(np.asarray(img).astype(np.float32) / 127.5 - 1.0)
        return x.permute(2, 0, 1)[None].to(args.device)

    rows, n_missing = [], 0
    adir = osp.join(ROOT, 'evaluations', name)
    for cdir in sorted(glob.glob(osp.join(adir, '*'))):
        cid = osp.basename(cdir)
        if not osp.isdir(cdir) or cid.startswith('_'):
            continue
        ref_dir = osp.join(ROOT, 'dataset', 'cases', cid, 'counterfactual_frames')
        if not osp.isdir(ref_dir):
            continue  # not a benchmark case
        if not osp.exists(osp.join(cdir, f'pred_{N_PRED - 1:02d}.png')):
            n_missing += 1
            continue
        vals = []
        with torch.no_grad():
            for k in range(N_PRED):
                pred = Image.open(osp.join(cdir, f'pred_{k:02d}.png')).convert('RGB')
                ref = Image.open(osp.join(ref_dir, f'{N_SHARED + k:03d}.png')).convert('RGB')
                if is_dw:
                    ref = ref.resize((512, 256), Image.LANCZOS)
                if pred.size != ref.size:
                    raise SystemExit(f'{cid}: pred size {pred.size} != reference size {ref.size}'
                                     f'{" (pass --dw for DrivingWorld outputs)" if not is_dw else ""}')
                vals.append(loss(to_t(pred), to_t(ref)).item())
        rows.append((cid, float(np.mean(vals))))

    if not rows:
        raise SystemExit(f'no scored cases found under {adir}')
    with open(osp.join(adir, 'lpips_per_case.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['case_id', 'lpips'])
        w.writerows(rows)
    m = float(np.mean([v for _, v in rows]))
    miss = f'  ({n_missing} missing)' if n_missing else ''
    print(f'{name}: LPIPS={m:.4f}  n={len(rows)}{miss}', flush=True)


if __name__ == '__main__':
    main()
