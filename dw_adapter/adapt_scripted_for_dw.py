"""Adapt the benchmark dataset/cases layout → DW B-inference input layout.

DW test_carla_b0.py expects:
  <carla-root>/vista_twin_<case_id>/
    factual_frames/000..024.png
    counterfactual_frames/000..024.png
    meta.json (with ego_xy_factual, ego_xy_counterfactual, yaws_factual, yaws_counterfactual)

We also create a parallel <unpaired-root>/vista_twin_<case_id>/counterfactual_frames/
so the unpaired comparison can be loaded the same way later.
"""
import os, os.path as osp, json, glob, shutil, argparse


def adapt(src_root, dw_root, unp_root):
    os.makedirs(dw_root, exist_ok=True)
    os.makedirs(unp_root, exist_ok=True)
    cases = [osp.basename(d) for d in sorted(glob.glob(osp.join(src_root, '*'))) if osp.isdir(d)]
    n_ok = 0
    for cid in cases:
        meta_p = osp.join(src_root, cid, 'meta.json')
        if not osp.exists(meta_p):
            print(f'  skip (no meta): {cid}'); continue
        with open(meta_p) as f: meta = json.load(f)
        # DW path: vista_twin_<cid>/
        dst_dir = osp.join(dw_root, f'vista_twin_{cid}')
        os.makedirs(osp.join(dst_dir, 'factual_frames'), exist_ok=True)
        os.makedirs(osp.join(dst_dir, 'counterfactual_frames'), exist_ok=True)
        for t in range(25):
            sf = osp.join(src_root, cid, 'factual_frames', f'{t:03d}.png')
            sp = osp.join(src_root, cid, 'counterfactual_frames', f'{t:03d}.png')
            if osp.exists(sf): shutil.copy2(sf, osp.join(dst_dir, 'factual_frames', f'{t:03d}.png'))
            if osp.exists(sp): shutil.copy2(sp, osp.join(dst_dir, 'counterfactual_frames', f'{t:03d}.png'))
        # Add required meta fields if not present (older runs didn't have them)
        dw_meta = dict(meta)
        for k in ['ego_xy_factual', 'ego_xy_counterfactual', 'yaws_factual', 'yaws_counterfactual']:
            if k not in dw_meta:
                print(f'  WARN: {cid} missing {k} in meta — skip'); break
        else:
            with open(osp.join(dst_dir, 'meta.json'), 'w') as f:
                json.dump(dw_meta, f, indent=2)
            # Unpaired layout
            dst_unp = osp.join(unp_root, f'vista_twin_{cid}')
            os.makedirs(osp.join(dst_unp, 'counterfactual_frames'), exist_ok=True)
            for t in range(25):
                su = osp.join(src_root, cid, 'unpaired_frames', f'{t:03d}.png')
                if osp.exists(su):
                    shutil.copy2(su, osp.join(dst_unp, 'counterfactual_frames', f'{t:03d}.png'))
            n_ok += 1
            print(f'  adapted: {cid}')
    print(f'\n{n_ok} / {len(cases)} cases adapted')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src',
                    default=osp.join(os.environ.get('SCRIPTED_BENCHMARK_DATA',
                                                    'data/scripted_benchmark'),
                                     'dataset', 'cases'),
                    help='benchmark dataset cases dir (model-agnostic)')
    ap.add_argument('--dw-root', default='/tmp/scripted_dw_in',
                    help='scratch: DrivingWorld input layout (factual+cf frames)')
    ap.add_argument('--unp-root', default='/tmp/scripted_dw_unp',
                    help='scratch: parallel unpaired layout')
    args = ap.parse_args()
    adapt(args.src, args.dw_root, args.unp_root)
