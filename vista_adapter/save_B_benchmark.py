"""Vista anchor-only B inference on the scripted counterfactual benchmark.

This is the STANDARD-PRACTICE (rung-1) forecast: condition on the shared base
frame (frame 0) + the counterfactual ego trajectory, roll the diffusion forward,
and write the prediction window as pred_00..09.png. It NEVER sees the event
(which starts at frame n_shared) — that is the whole point of the benchmark.

  z_T ~ N(0,I) (deterministic per-case seed)
  B   = decode( edm_forward(z_T, c_cf, cond=frame0_latent) )           # 25 frames
  pred_t = B[n_shared + t]   for t = 0..9   (= absolute frames 15..24)

Reads the model-agnostic dataset and writes the standard prediction layout:
  <out>/<case_id>/pred_00..09.png

Run from the vista/ dir (needs init_proj_path / sample_utils):
  python save_B_benchmark.py --max-cases 2     # smoke
  python save_B_benchmark.py                   # all cases
"""
import argparse, os, os.path as osp, json, glob, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import init_proj_path  # noqa - sets up vwm import path
from sample_utils import init_model, init_embedder_options, init_sampling, get_condition
from vista_sampling import edm_forward
from pytorch_lightning import seed_everything  # noqa

VERSION = {"config": "configs/inference/vista.yaml", "ckpt": "ckpts/vista.safetensors"}
N_SHARED = 15
N_PRED = 10
_BENCH = os.environ.get('SCRIPTED_BENCHMARK_DATA',
                        './data/scripted_benchmark')
SRC_DEFAULT = osp.join(_BENCH, 'dataset', 'cases')
OUT_DEFAULT = osp.join(_BENCH, 'evaluations', 'vista')


def _ego_to_vista_traj(ego_xy, ego_yaw_deg):
    """8-dim Vista trajectory feature from a 25-frame ego path.
    Same computation as benchmark/vista_twin_run.py:_ego_to_vista_traj (pure numpy),
    but anchored at the benchmark history length (N_SHARED=15) and inlined so
    this script needs no cross-dir import. Anchor = frame N_SHARED-1; 4 future
    samples expressed in the anchor's local frame, in Vista's [lat(+left), fwd] convention.
    """
    ego_xy = np.asarray(ego_xy, dtype=np.float64)
    ego_yaw_deg = np.asarray(ego_yaw_deg, dtype=np.float64)
    anchor = N_SHARED - 1
    anchor_yaw = np.deg2rad(ego_yaw_deg[anchor])
    anchor_xy = ego_xy[anchor]
    fut_idx = np.linspace(anchor + 1, len(ego_xy) - 1, 4).round().astype(int)
    feats = []
    for j in fut_idx:
        dxw = ego_xy[j, 0] - anchor_xy[0]
        dyw = ego_xy[j, 1] - anchor_xy[1]
        cos_a, sin_a = np.cos(anchor_yaw), np.sin(anchor_yaw)
        dx_local = dxw * cos_a + dyw * sin_a    # forward (CARLA +x)
        dy_local = -dxw * sin_a + dyw * cos_a   # right   (CARLA +y)
        feats += [float(-dy_local), float(dx_local)]   # [lat(+left), fwd]
    return feats


def load_img(path, h, w):
    img = Image.open(path).convert('RGB')
    if img.size != (w, h):
        img = img.resize((w, h), Image.LANCZOS)
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2.0 - 1.0),
    ])(img).cuda()


def save_img(t_chw, path):
    arr = ((t_chw + 1) * 127.5).clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    Image.fromarray(arr).save(path)


def derive_seed(case_id):
    import zlib
    return (zlib.crc32(case_id.encode('utf-8')) & 0x7fffffff) | 0x70000000


def process_case(case_dir, out_dir, args, model, sampler, sigmas, cond_mask,
                 unique_keys, uc_keys, cfg_denoiser):
    cid = osp.basename(case_dir.rstrip('/'))
    with open(osp.join(case_dir, 'meta.json')) as f:
        meta = json.load(f)
    n_frames = meta['n_frames']
    n_shared = meta.get('n_shared', N_SHARED)
    assert n_shared == N_SHARED, f"{cid}: n_shared={n_shared} != {N_SHARED}"

    os.makedirs(out_dir, exist_ok=True)
    if osp.exists(osp.join(out_dir, f'pred_{N_PRED - 1:02d}.png')):
        return 'skip'

    # cond = the shared base frame (frame 0 of factual = same as P/U at t=0)
    cond_img = load_img(osp.join(case_dir, 'factual_frames', '000.png'), args.height, args.width)[None]
    cf_traj = _ego_to_vista_traj(meta['ego_xy_counterfactual'], meta['yaws_counterfactual'])

    base_value = init_embedder_options(unique_keys)
    base_value["cond_frames_without_noise"] = cond_img
    base_value["cond_aug"] = 0.0
    base_value["cond_frames"] = cond_img

    seed = derive_seed(cid) + args.seed_offset
    with torch.no_grad():
        z0 = model.encode_first_stage(cond_img)                 # [1,C,h,w]
        latent_shape = (n_frames,) + tuple(z0.shape[1:])
        cond_frame = z0.expand(latent_shape).contiguous()

        v_cf = dict(base_value)
        v_cf["trajectory"] = torch.tensor(cf_traj, dtype=torch.float32)
        c_cf, uc_cf = get_condition(model, v_cf, n_frames, uc_keys, 'cuda')

        gen = torch.Generator(device='cuda').manual_seed(seed)
        z_T = torch.randn(latent_shape, device='cuda', generator=gen)
        t0 = time.time()
        z_B = edm_forward(cfg_denoiser, z_T, sigmas, c_cf, uc_cf,
                          cond_frame=cond_frame, cond_mask=cond_mask, precondition=True)
        rgb_B = model.decode_first_stage(z_B)                   # [n_frames,3,H,W] in [-1,1]
        dt = time.time() - t0

    for t in range(N_PRED):
        save_img(rgb_B[n_shared + t], osp.join(out_dir, f'pred_{t:02d}.png'))
    print(f'[{cid}] forward={dt:.1f}s -> {out_dir}')
    return 'done'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC_DEFAULT)
    ap.add_argument('--out', default=OUT_DEFAULT)
    ap.add_argument('--max-cases', type=int, default=-1, help='smoke cap; -1 = all')
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--cfg', type=float, default=2.5)
    ap.add_argument('--height', type=int, default=320)
    ap.add_argument('--width', type=int, default=576)
    args = ap.parse_args()

    cases = sorted(d for d in glob.glob(osp.join(args.src, '*')) if osp.isdir(d))
    if args.num_shards > 1:
        cases = [c for i, c in enumerate(cases) if i % args.num_shards == args.shard_id]
    if args.max_cases > 0:
        cases = cases[:args.max_cases]
    todo = [c for c in cases if not osp.exists(
        osp.join(args.out, osp.basename(c), f'pred_{N_PRED - 1:02d}.png'))]
    print(f'[shard {args.shard_id}/{args.num_shards}] {len(todo)}/{len(cases)} cases to run')
    if not todo:
        print('Nothing to do.'); return

    print('[load] Vista...')
    model = init_model(VERSION)
    unique_keys = set(x.input_key for x in model.conditioner.embedders)
    sampler = init_sampling(guider="VanillaCFG", steps=args.steps, cfg_scale=args.cfg, num_frames=25)
    uc_keys = ["cond_frames", "cond_frames_without_noise", "command",
               "trajectory", "speed", "angle", "goal"]
    sigmas = sampler.discretization(args.steps, device='cuda')
    cond_mask = torch.zeros(25, device='cuda'); cond_mask[0] = 1.0

    def cfg_denoiser(x_, sigma_, cond_, uc_, cond_mask_):
        inputs = sampler.guider.prepare_inputs(x_, sigma_, cond_, cond_mask_, uc_)
        raw = model.denoiser(model.model, *inputs)
        return sampler.guider(raw, sigma_)

    n_done = 0
    for i, case_dir in enumerate(cases):
        out_dir = osp.join(args.out, osp.basename(case_dir))
        try:
            r = process_case(case_dir, out_dir, args, model, sampler, sigmas, cond_mask,
                             unique_keys, uc_keys, cfg_denoiser)
            if r == 'done':
                n_done += 1
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f'[ERROR] {osp.basename(case_dir)}: {e}')
    print(f'done: wrote {n_done} new case(s) to {args.out}')


if __name__ == '__main__':
    main()
