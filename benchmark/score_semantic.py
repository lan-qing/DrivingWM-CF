"""Batch semantic scoring (Δ and recovered fraction Rec) over the benchmark.

Runs per-case semantic scoring (score_case_semantic.py) across all benchmark
cases for one world model or method variant, writing per-case Δ_dino / Δ_clip and
printing per-scenario-type and overall recovered fractions (Rec_D, Rec_C):

  Δ_i = mean_t [ cos(φ(Ŷ_t), φ(P_t)) − cos(φ(Ŷ_t), φ(U_t)) ]
  d_i = mean_t [ 1 − cos(φ(P_t), φ(U_t)) ]
  Rec = (mean_i Δ_i + mean_i d_i) / (2 · mean_i d_i)       (φ ∈ DINOv2, CLIP)

P/U embeddings (dataset-intrinsic) are cached under evaluations/_emb_cache/ so
evaluating additional predictions only encodes the predicted frames. Predicted
frames are always re-encoded, so re-running after regenerating a prediction
directory never reuses stale features.

Usage:
  python benchmark/score_semantic.py --wm vista
  python benchmark/score_semantic.py --wm transport_vista_final_mf
"""
import argparse
import collections
import csv
import os
import os.path as osp
import re
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import benchmark as B
from score_case_semantic import (
    N_PRED,
    _frame_paths_from_dir,
    _ref_paths,
    build_encoders,
    delta,
    embed_sequence,
)

CACHE_DIR = osp.join(B.EVAL_DIR, '_emb_cache')
VEHICLE_TYPES = ('side_street_emerge', 'lead_cut_in', 'lead_brake')


def _edit_of(case_id):
    m = re.search(r'_(?:spawn|place)\d+_(.+)$', case_id)
    return m.group(1) if m else 'NA'


def _cache_emb(key, compute):
    """Return (dino[N,768], clip[N,768]); cache to CACHE_DIR/<key>.npz."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    p = osp.join(CACHE_DIR, key + '.npz')
    if osp.exists(p):
        z = np.load(p)
        return z['d'], z['c']
    d, c = compute()
    np.savez_compressed(p, d=d, c=c)
    return d, c


def _rec(rs, delta_key, d_key):
    if not rs:
        return float('nan')
    m_delta = float(np.mean([r[delta_key] for r in rs]))
    m_d = float(np.mean([r[d_key] for r in rs]))
    return (m_delta + m_d) / (2.0 * m_d) if m_d > 0 else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', required=True, help='evaluation name under evaluations/<wm>/')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--out', default=None,
                    help='per-case CSV path; default evaluations/<wm>/semantic_per_case.csv ; "-" = none')
    args = ap.parse_args()
    if args.size != 224:
        ap.error('--size must be 224 (CLIP ViT-L/14 has no pos-embed interpolation).')

    cases = B.list_cases()
    dino, clip = build_encoders(args.device, args.size)

    rows = []
    n_missing = 0
    for cid in cases:
        case_dir = osp.join(B.CASES_DIR, cid)
        meta = B.load_meta(cid)
        n_shared = meta.get('n_shared', B.N_SHARED_DEFAULT)
        pred_dir = osp.join(B.EVAL_DIR, args.wm, cid)
        if not osp.exists(osp.join(pred_dir, f'pred_{N_PRED - 1:02d}.png')):
            n_missing += 1
            continue

        Pd, Pc = _cache_emb(f'{cid}__P', lambda: embed_sequence(
            _ref_paths(case_dir, 'counterfactual_frames', n_shared, N_PRED), dino, clip, args.size, args.device))
        Ud, Uc = _cache_emb(f'{cid}__U', lambda: embed_sequence(
            _ref_paths(case_dir, 'unpaired_frames', n_shared, N_PRED), dino, clip, args.size, args.device))
        Bd, Bc = embed_sequence(
            _frame_paths_from_dir(pred_dir, n_shared, N_PRED), dino, clip, args.size, args.device)

        _, dd, _, _ = delta(Bd, Pd, Ud)
        _, dc, _, _ = delta(Bc, Pc, Uc)
        d_ref_d = float(np.mean(1.0 - (Pd * Ud).sum(1)))
        d_ref_c = float(np.mean(1.0 - (Pc * Uc).sum(1)))
        rows.append(dict(
            case_id=cid,
            type=B.case_type(cid),
            edit=_edit_of(cid),
            delta_dino=round(dd, 5),
            delta_clip=round(dc, 5),
            d_dino=round(d_ref_d, 6),
            d_clip=round(d_ref_c, 6),
        ))

    if args.out != '-':
        out = args.out or osp.join(B.EVAL_DIR, args.wm, 'semantic_per_case.csv')
        os.makedirs(osp.dirname(out), exist_ok=True)
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(
                f,
                fieldnames=['case_id', 'type', 'edit', 'delta_dino', 'delta_clip'],
                extrasaction='ignore',
            )
            w.writeheader()
            w.writerows(rows)

    veh_rows = [r for r in rows if r['type'] in VEHICLE_TYPES]
    by_type = collections.defaultdict(list)
    for r in veh_rows:
        by_type[r['type']].append(r)

    print(f"\nWM='{args.wm}'  scored {len(veh_rows)} vehicle cases"
          f"{f'  ({n_missing} missing)' if n_missing else ''}\n")
    print(f"{'scenario type':22s} {'n':>4s} {'Rec_D':>8s} {'Rec_C':>8s} {'meanΔ_D':>10s} {'meanΔ_C':>10s}")
    print('-' * 66)
    for typ in VEHICLE_TYPES:
        rs = by_type.get(typ, [])
        if not rs:
            continue
        rd = _rec(rs, 'delta_dino', 'd_dino')
        rc = _rec(rs, 'delta_clip', 'd_clip')
        md = float(np.mean([r['delta_dino'] for r in rs]))
        mc = float(np.mean([r['delta_clip'] for r in rs]))
        print(f"{typ:22s} {len(rs):4d} {rd:8.3f} {rc:8.3f} {md:+10.4f} {mc:+10.4f}")
    print('-' * 66)
    rd = _rec(veh_rows, 'delta_dino', 'd_dino')
    rc = _rec(veh_rows, 'delta_clip', 'd_clip')
    md = float(np.mean([r['delta_dino'] for r in veh_rows])) if veh_rows else float('nan')
    mc = float(np.mean([r['delta_clip'] for r in veh_rows])) if veh_rows else float('nan')
    print(f"{'Overall':22s} {len(veh_rows):4d} {rd:8.3f} {rc:8.3f} {md:+10.4f} {mc:+10.4f}")
    if args.out != '-':
        print(f"\nper-case CSV -> {out}")


if __name__ == '__main__':
    main()
