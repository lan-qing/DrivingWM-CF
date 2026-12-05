"""WM harmonization of the transport composite (Vista arm).

RePaint-style masked denoising with per-step data consistency:
  - build the 25-frame video: frames 0..14 = true shared history (factual),
    frames 15..24 = the transport composite (warped evidence + B-filled holes)
  - encode -> z_comp; start the EDM sampler MID-SCHEDULE from a noised z_comp
    (SDEdit init keeps the hole content near B's layout), conditioned exactly
    like the B run (frame-0 cond + cf trajectory)
  - after EVERY Euler step, re-pin the EVIDENCE region (warp validity mask,
    eroded 1 latent cell so the seam band stays free) to the appropriately
    noised z_comp; holes + seam band are denoised freely by the frozen WM
  - decode, save pred_00..09 -> evaluations/transport_vista_wm/<cid>/

The firewall is unchanged: inputs are F (history + evidence), the cf
trajectory, and the WM itself. P and U are never read.

Masks are recomputed deterministically from the global depth cache (cheap).

Run from vista/ in the vista env:
  python harmonize_transport.py --cases <id> ...
  python harmonize_transport.py --num-shards 6 --shard-id 0
"""
import argparse, os, os.path as osp, sys, json, glob, time
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import init_proj_path  # noqa
from sample_utils import init_model, init_embedder_options, init_sampling, get_condition

_HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, _HERE)
# this script is copied into the Vista repo root, so locate the release via CF_ROOT
_CF_ROOT = os.environ.get('CF_ROOT') or osp.join(_HERE, '..')
sys.path.insert(0, osp.join(_CF_ROOT, 'method'))
sys.path.insert(0, osp.join(_CF_ROOT, 'benchmark'))
import core as TC                    # transport core (poses, warp, depth cache)  # noqa
from protocol import VISTA_K_START   # noqa
from multiframe import transport_warp, mf_suffix   # noqa: single/multi-frame warp dispatcher
from save_B_benchmark import _ego_to_vista_traj    # noqa: same trajectory feature as the B run

VERSION = {"config": "configs/inference/vista.yaml", "ckpt": "ckpts/vista.safetensors"}
ROOT = os.environ.get('SCRIPTED_BENCHMARK_DATA',
                      './data/scripted_benchmark')
CASES = osp.join(ROOT, 'dataset', 'cases')
EVAL = osp.join(ROOT, 'evaluations')
OUT = osp.join(EVAL, 'transport_vista_wm' + mf_suffix())
SEED_OFFSET = 0
N_SHARED, N_PRED, N_FRAMES = 15, 10, 25
H_IMG, W_IMG = 320, 576
LH, LW = 40, 72            # latent (H/8, W/8)


def load_img(path):
    img = Image.open(path).convert('RGB')
    return transforms.Compose([transforms.ToTensor(),
                               transforms.Lambda(lambda x: x * 2.0 - 1.0)])(img).cuda()


def save_img(t_chw, path):
    arr = ((t_chw + 1) * 127.5).clamp(0, 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    Image.fromarray(arr).save(path)


def derive_seed(cid):
    import zlib
    return (zlib.crc32(cid.encode()) & 0x7fffffff) | 0x60000000


fill_small_holes = TC.fill_small_holes   # shared impl (method/core.py)


def latent_mask_from_pixel(mask_px):
    """HxW bool -> latent 40x72 SOFT mask: pin strength = evidence fraction per
    8x8 cell (1=hard pin, boundary cells partially pinned, holes free)."""
    m = torch.from_numpy(mask_px.astype(np.float32))[None, None]
    m = torch.nn.functional.avg_pool2d(m, 8)             # fraction of evidence per cell
    return m[0, 0]                                       # (40,72) in [0,1]


def masked_edm(cfg_denoiser, x, sigmas, cond, uc, cond_frame, cond_mask, z_known, M):
    """Euler EDM loop with per-step data consistency.
    M: (25,1,40,72) 1=pinned(evidence/history), 0=free(holes+seam).
    z_known: clean latents of the known content (history + composite evidence)."""
    for i in range(len(sigmas) - 1):
        sigma, s_next = sigmas[i], sigmas[i + 1]
        x = x * (1.0 - cond_mask[:, None, None, None]) + cond_frame * cond_mask[:, None, None, None]
        d = (x - cfg_denoiser(x, sigma.expand(x.shape[0]), cond, uc, cond_mask)) / sigma
        x = x + d * (s_next - sigma)
        noise = torch.randn_like(x)
        x = M * (z_known + s_next * noise) + (1.0 - M) * x   # re-pin evidence at next noise level
    return x


def process_case(cid, model, sampler, sigmas_full, cond_mask, unique_keys, uc_keys,
                 cfg_denoiser, k_start, force=False):
    case_dir = osp.join(CASES, cid)
    meta = json.load(open(osp.join(case_dir, 'meta.json')))
    out_dir = osp.join(OUT, cid)
    os.makedirs(out_dir, exist_ok=True)
    if not force and osp.exists(osp.join(out_dir, f'pred_{N_PRED-1:02d}.png')):
        return 'skip'

    # 1) build 25-frame composite video + evidence masks (recomputed from cache)
    frames, masks = [], []
    for t in range(N_FRAMES):
        F = TC.load_frame(case_dir, 'factual_frames', t)
        if t < N_SHARED:
            frames.append(F); masks.append(np.ones((H_IMG, W_IMG), bool))
        else:
            warp, mask = transport_warp(cid, meta, t)   # single- or multi-frame (CF_MULTIFRAME)
            warp, mask = fill_small_holes(warp, mask)   # close thin depth-edge dropouts
            k = t - N_SHARED
            B = np.asarray(Image.open(osp.join(EVAL, 'vista', cid, f'pred_{k:02d}.png')).convert('RGB'))
            comp = np.where(mask[..., None], warp, B).astype(np.uint8)
            frames.append(comp); masks.append(mask)

    stack = torch.stack([transforms.functional.to_tensor(Image.fromarray(f)).cuda() * 2 - 1
                         for f in frames])
    with torch.no_grad():
        z_known = model.encode_first_stage(stack)                       # (25,4,40,72)
    M = torch.stack([latent_mask_from_pixel(m) for m in masks]).cuda()[:, None]  # (25,1,40,72)
    M[:N_SHARED] = 1.0                                                  # history fully pinned

    # 2) conditioning identical to the B run
    cond_img = stack[0:1]
    base = init_embedder_options(unique_keys)
    base["cond_frames_without_noise"] = cond_img
    base["cond_aug"] = 0.0
    base["cond_frames"] = cond_img
    traj = _ego_to_vista_traj(meta['ego_xy_counterfactual'], meta['yaws_counterfactual'])
    v = dict(base); v["trajectory"] = torch.tensor(traj, dtype=torch.float32)
    with torch.no_grad():
        c_cf, uc_cf = get_condition(model, v, N_FRAMES, uc_keys, 'cuda')
        z0 = z_known[0:1]
        cond_frame = z0.expand(N_FRAMES, *z0.shape[1:]).contiguous()

        # 3) SDEdit init at sigma_k + masked denoise over sigmas[k:]
        torch.manual_seed(derive_seed(cid) + SEED_OFFSET)
        sig = sigmas_full[k_start:]
        x = z_known + sig[0] * torch.randn_like(z_known)
        t0 = time.time()
        zh = masked_edm(cfg_denoiser, x, sig, c_cf, uc_cf, cond_frame, cond_mask, z_known, M)
        rgb = model.decode_first_stage(zh)
        dt = time.time() - t0

    for k in range(N_PRED):
        save_img(rgb[N_SHARED + k], osp.join(out_dir, f'pred_{k:02d}.png'))
    print(f'[{cid}] harmonized in {dt:.1f}s (k_start={k_start}, sigma0={float(sig[0]):.1f})')
    return 'done'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', nargs='*', default=None)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--shard-id', type=int, default=0)
    ap.add_argument('--k-start', type=int, default=VISTA_K_START,
                    help='schedule index to start from (25 steps: 12->sigma~15.6, 14->~6.4, 16->~2.3); locked in protocol.py')
    ap.add_argument('--force', action='store_true', help='overwrite existing outputs')
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--out-suffix', default='')
    ap.add_argument('--steps', type=int, default=25)
    ap.add_argument('--cfg', type=float, default=2.5)
    args = ap.parse_args()
    global OUT, SEED_OFFSET
    OUT = OUT + args.out_suffix
    SEED_OFFSET = args.seed_offset

    cids = args.cases or sorted(osp.basename(d) for d in glob.glob(osp.join(CASES, '*')) if osp.isdir(d))
    if args.num_shards > 1:
        cids = [c for i, c in enumerate(cids) if i % args.num_shards == args.shard_id]
    todo = cids if args.force else \
        [c for c in cids if not osp.exists(osp.join(OUT, c, f'pred_{N_PRED-1:02d}.png'))]
    print(f'{len(todo)}/{len(cids)} to do')
    if not todo:
        return

    model = init_model(VERSION)
    unique_keys = set(x.input_key for x in model.conditioner.embedders)
    sampler = init_sampling(guider="VanillaCFG", steps=args.steps, cfg_scale=args.cfg, num_frames=25)
    uc_keys = ["cond_frames", "cond_frames_without_noise", "command", "trajectory", "speed", "angle", "goal"]
    sigmas = sampler.discretization(args.steps, device='cuda')
    cond_mask = torch.zeros(25, device='cuda'); cond_mask[0] = 1.0

    def cfg_denoiser(x_, sigma_, cond_, uc_, cond_mask_):
        inputs = sampler.guider.prepare_inputs(x_, sigma_, cond_, cond_mask_, uc_)
        raw = model.denoiser(model.model, *inputs)
        return sampler.guider(raw, sigma_)

    for cid in todo:
        try:
            process_case(cid, model, sampler, sigmas, cond_mask, unique_keys, uc_keys,
                         cfg_denoiser, args.k_start, force=args.force)
        except Exception:
            import traceback; traceback.print_exc()
            print(f'[ERR] {cid}')


if __name__ == '__main__':
    main()
