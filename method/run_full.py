"""Abduce + Transport over the full benchmark, for both world models.

Per case and prediction frame t = 15..24, the factual frame F[t] is lifted to
3D with ground-calibrated monocular depth (Abduce) and forward-splatted into
the counterfactual camera at the same world time (Transport; multi-frame
agreement fill when CF_MULTIFRAME=1). Unsupported pixels are filled with the
world model's own direct prediction B, giving the composite that the Complete
stage (vista_adapter/harmonize_transport.py, dw_adapter/harmonize_transport_dw.py)
starts from:

  evaluations/transport_vista[_mf]/<cid>/pred_00..09.png   (576x320)
  evaluations/transport_dw[_mf]/<cid>/pred_00..09.png      (512x256, DW space)

Requires the direct predictions B in evaluations/vista/ and/or evaluations/drivingworld/
(select with --wm; the default 'both' processes whichever of the two exist).
Depth is cached globally (evaluations/_depth_cache/). Resume-safe: cases whose
outputs already exist are skipped.

Usage (sharded):
  python method/run_full.py --num-shards 6 --shard-id 0
  python method/run_full.py --wm vista        # Vista only
"""
import os
import os.path as osp
import sys
import glob
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import core as C  # noqa
from dw_transform import dw_space  # noqa
from multiframe import transport_warp, mf_suffix  # noqa: single/multi-frame warp dispatcher
from protocol import N_SHARED, N_PRED  # noqa

ROOT = os.environ.get('SCRIPTED_BENCHMARK_DATA',
                      './data/scripted_benchmark')
CASES = osp.join(ROOT, 'dataset', 'cases')
EVAL = osp.join(ROOT, 'evaluations')
B_DIR = {'vista': 'vista', 'dw': 'drivingworld'}          # direct-prediction B per WM


def out_dir(wm, cid):
    return osp.join(EVAL, f'transport_{wm}' + mf_suffix(), cid)


def is_done(cid, wms):
    return all(osp.exists(osp.join(out_dir(wm, cid), f'pred_{N_PRED - 1:02d}.png')) for wm in wms)


def run_case(cid, wms):
    meta = C.load_meta(osp.join(CASES, cid))
    for wm in wms:
        os.makedirs(out_dir(wm, cid), exist_ok=True)

    for k in range(N_PRED):
        t = N_SHARED + k
        warp, mask = transport_warp(cid, meta, t)    # single- or multi-frame (CF_MULTIFRAME)
        for wm in wms:
            B = np.asarray(Image.open(osp.join(EVAL, B_DIR[wm], cid, f'pred_{k:02d}.png')).convert('RGB'))
            if wm == 'vista':
                comp = np.where(mask[..., None], warp, B).astype(np.uint8)
            else:
                md = dw_space((mask * 255).astype(np.uint8), nearest=True) > 127
                comp = np.where(md[..., None], dw_space(warp), B).astype(np.uint8)
            Image.fromarray(comp).save(osp.join(out_dir(wm, cid), f'pred_{k:02d}.png'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', default='both', choices=['vista', 'dw', 'both'])
    ap.add_argument('--cases', nargs='*', default=None, help='specific case ids (default: all)')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    args = ap.parse_args()

    wms = ['vista', 'dw'] if args.wm == 'both' else [args.wm]
    missing = [wm for wm in wms if not osp.isdir(osp.join(EVAL, B_DIR[wm]))]
    if missing and args.wm != 'both':
        raise SystemExit(f'direct predictions not found: {osp.join(EVAL, B_DIR[missing[0]])}')
    for wm in missing:
        print(f'[skip] no direct predictions at {osp.join(EVAL, B_DIR[wm])} -> skipping {wm}')
    wms = [wm for wm in wms if wm not in missing]
    if not wms:
        raise SystemExit('no direct predictions found (run Step 1 first)')

    all_cases = sorted(osp.basename(d) for d in glob.glob(osp.join(CASES, '*')) if osp.isdir(d))
    mine = args.cases or [c for i, c in enumerate(all_cases) if i % args.num_shards == args.shard_id]
    todo = [c for c in mine if not is_done(c, wms)]
    print(f'[shard {args.shard_id}/{args.num_shards}] wm={",".join(wms)}  {len(todo)}/{len(mine)} cases')
    for i, cid in enumerate(todo):
        try:
            run_case(cid, wms)
            print(f'  [{i+1}/{len(todo)}] {cid}')
        except Exception:
            import traceback; traceback.print_exc()
            print(f'[ERR] {cid}')


if __name__ == '__main__':
    main()
