"""Paste-back post-processing of the WM-harmonized outputs (both WMs).

Final output = feathered pixel-space re-composite: confidence-eroded evidence
core = RAW warped pixels (zero codec tax, theory: point mass on evidence);
WM-harmonized content for holes/seams, with clamped affine color correction of
the WM side (temporally smoothed). Pure post-processing — no WM re-run.

  vista: feather 12 px @576x320
  dw   : feather 24 px @512x256 (wider, to hide the 16x16 VQ block boundary)

Writes evaluations/transport_{vista,dw}_final/<cid>/pred_00..09.png

Usage: python method/run_pasteback.py [--wm vista|dw|both] [case_id ...]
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
from protocol import N_SHARED, N_PRED, FEATHER_VISTA_PX, FEATHER_DW_PX, PASTE_ERODE_PX  # noqa

ROOT = os.environ.get('SCRIPTED_BENCHMARK_DATA',
                      './data/scripted_benchmark')
CASES = osp.join(ROOT, 'dataset', 'cases')
EVAL = osp.join(ROOT, 'evaluations')


def run_case(cid, wm):
    case_dir = osp.join(CASES, cid)
    meta = C.load_meta(case_dir)
    sfx = mf_suffix()
    src = osp.join(EVAL, f'transport_{wm}_wm{sfx}{EXTRA}', cid)
    out_dir = osp.join(EVAL, f'transport_{wm}_final{sfx}{EXTRA}', cid)
    if not osp.exists(osp.join(src, f'pred_{N_PRED-1:02d}.png')):
        return 'missing'
    os.makedirs(out_dir, exist_ok=True)

    ab = None
    for k in range(N_PRED):
        t = N_SHARED + k
        warp, mask = transport_warp(cid, meta, t)   # single- or multi-frame (CF_MULTIFRAME)
        warp, mask = C.fill_small_holes(warp, mask)
        wm_frame = np.asarray(Image.open(osp.join(src, f'pred_{k:02d}.png')).convert('RGB'))
        if wm == 'dw':
            warp = dw_space(warp)
            mask = dw_space((mask * 255).astype(np.uint8), nearest=True) > 127
            out, ab = C.paste_back(wm_frame, warp, mask, feather_px=FEATHER_DW_PX,
                                   erode_px=PASTE_ERODE_PX, prev_ab=ab)
        else:
            out, ab = C.paste_back(wm_frame, warp, mask, feather_px=FEATHER_VISTA_PX,
                                   erode_px=PASTE_ERODE_PX, prev_ab=ab)
        Image.fromarray(out).save(osp.join(out_dir, f'pred_{k:02d}.png'))
    return 'done'


EXTRA = ''


def main():
    global EXTRA
    ap = argparse.ArgumentParser()
    ap.add_argument('--suffix', default='')
    ap.add_argument('--wm', default='both', choices=['vista', 'dw', 'both'])
    ap.add_argument('cases', nargs='*', default=None)
    args = ap.parse_args()
    EXTRA = args.suffix
    wms = ['vista', 'dw'] if args.wm == 'both' else [args.wm]
    for wm in wms:
        cids = args.cases or sorted(
            osp.basename(d) for d in glob.glob(osp.join(EVAL, f'transport_{wm}_wm{mf_suffix()}{EXTRA}', '*')) if osp.isdir(d))
        n = 0
        for cid in cids:
            try:
                if run_case(cid, wm) == 'done':
                    n += 1
            except Exception:
                import traceback; traceback.print_exc()
        print(f'[{wm}] pasted-back {n} cases -> transport_{wm}_final{mf_suffix()}{EXTRA}/')


if __name__ == '__main__':
    main()
