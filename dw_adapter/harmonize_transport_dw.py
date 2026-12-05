"""DrivingWorld harmonization of the transport composite — token-clamped AR.

The DW analogue of Vista's masked denoising: per predicted frame, token
positions covered by transported evidence are CLAMPED to the tokenized
composite (the evidence), and the frozen AR model generates the remaining
tokens (holes + seams) conditioned on the factual history + cf pose/yaw.
Every output token then passes through DW's own decode — the WM renders the
counterfactual under evidence constraints.

Inputs per case (firewall: never P/U):
  factual frames 0..14 (history), transport composite 15..24
  (evaluations/transport_dw/<cid>/pred_*.png), warp evidence masks (recomputed
  from the global depth cache), cf pose/yaw from meta.

Output: evaluations/transport_dw_wm/<cid>/pred_00..09.png

Run from drivingworld/ in the dworld env:
  python tools/harmonize_transport_dw.py \
      --config configs/drivingworld_v1/gen_videovq_conf_carla.py --cases <id> ...
"""
import os, os.path as osp, sys, glob, json, time, argparse, random
import numpy as np
import torch
import cv2
from einops import rearrange
from PIL import Image

root_path = '/'.join(osp.abspath(__file__).split('/')[:-2])
sys.path.append(root_path)
from utils.config_utils import Config
from utils.running import load_parameters
from models.model import TrainTransformers
from modules.tokenizers.model_tokenizer import Tokenizer
from data_carla.dataset_carla import _make_relative

_HERE = osp.dirname(osp.abspath(__file__))
# this script is copied into DrivingWorld's tools/, so locate the release via CF_ROOT
_CF_ROOT = os.environ.get('CF_ROOT') or osp.join(_HERE, '..')
sys.path.insert(0, osp.join(_CF_ROOT, 'method'))
sys.path.insert(0, osp.join(_CF_ROOT, 'benchmark'))
import core as TC                       # noqa: transport core
from dw_transform import dw_space       # noqa: 576x320 -> 512x256 transform
from protocol import DW_CLAMP_FRAC      # noqa
from multiframe import transport_warp, mf_suffix   # noqa: single/multi-frame warp dispatcher

ROOT = os.environ.get('SCRIPTED_BENCHMARK_DATA',
                      './data/scripted_benchmark')
CASES = osp.join(ROOT, 'dataset', 'cases')
EVAL = osp.join(ROOT, 'evaluations')
OUT = osp.join(EVAL, 'transport_dw_wm' + mf_suffix())
N_COND, N_PRED = 15, 10
CLAMP_FRAC = DW_CLAMP_FRAC   # token pinned if >= this fraction of its 16x16 patch is evidence


def to_tensor(img_u8):
    return torch.from_numpy(img_u8.astype(np.float32) / 255.0 * 2 - 1).permute(2, 0, 1)


def _save_img(t, path):
    arr = ((t.permute(1, 2, 0) + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    cv2.imwrite(path, arr[:, :, ::-1])


def token_grid_mask(mask_dw):
    """(256,512) bool -> (512,) bool over the 16x32 token grid (row-major)."""
    m = torch.from_numpy(mask_dw.astype(np.float32))[None, None]
    frac = torch.nn.functional.avg_pool2d(m, 16)[0, 0]          # (16,32)
    return (frac >= CLAMP_FRAC).reshape(-1)


def run_case(cid, model, tokenizer, cfg):
    case_dir = osp.join(CASES, cid)
    meta = json.load(open(osp.join(case_dir, 'meta.json')))
    out_dir = osp.join(OUT, cid)
    os.makedirs(out_dir, exist_ok=True)
    if osp.exists(osp.join(out_dir, f'pred_{N_PRED-1:02d}.png')):
        return 'skip'

    # frames in DW space
    fact = [dw_space(TC.load_frame(case_dir, 'factual_frames', t)) for t in range(15)]
    comp = [np.asarray(Image.open(osp.join(EVAL, 'transport_dw' + mf_suffix(), cid, f'pred_{k:02d}.png'))
                       .convert('RGB')) for k in range(N_PRED)]
    # evidence masks (recompute, deterministic)
    masks = []
    for k in range(N_PRED):
        t = 15 + k
        warp, m = transport_warp(cid, meta, t)   # single- or multi-frame (CF_MULTIFRAME)
        m_dw = dw_space((m * 255).astype(np.uint8), nearest=True) > 127
        masks.append(token_grid_mask(m_dw).cuda())

    # target (clamp) tokens: tokenize the 16-window [9..24] of factual+composite
    win = [dw_space(TC.load_frame(case_dir, 'factual_frames', t)) for t in range(9, 15)] + comp
    win_t = torch.stack([to_tensor(f) for f in win]).unsqueeze(0).cuda()       # (1,16,3,256,512)
    with torch.no_grad():
        tgt_tokens, _ = tokenizer.encode_to_z(win_t)                            # (1,16,512)

    # poses
    fact_pose, fact_yaw = _make_relative(np.array(meta['ego_xy_factual']), np.array(meta['yaws_factual']))
    cf_pose, cf_yaw = _make_relative(np.array(meta['ego_xy_counterfactual']), np.array(meta['yaws_counterfactual']))
    fact_pose = torch.from_numpy(fact_pose).unsqueeze(0).cuda(); fact_yaw = torch.from_numpy(fact_yaw).unsqueeze(0).cuda()
    cf_pose = torch.from_numpy(cf_pose).unsqueeze(0).cuda(); cf_yaw = torch.from_numpy(cf_yaw).unsqueeze(0).cuda()

    # conditioning tokens from the 15 factual history frames (B0 protocol)
    img = torch.stack([to_tensor(f) for f in fact]).unsqueeze(0).cuda()         # (1,15,3,256,512)
    with torch.no_grad():
        cond_wpad = torch.cat([img, torch.zeros_like(img[:, :1])], dim=1)
        start_token_wpad, _ = tokenizer.encode_to_z(cond_wpad)
        start_token = start_token_wpad[:, :N_COND, ...]
        start_feature = tokenizer.vq_model.quantize.embedding(start_token)

        pose = fact_pose[:, :N_COND, :].clone(); yaw = fact_yaw[:, :N_COND, :].clone()
        t0 = time.time()
        for t1 in range(N_PRED):
            pose = torch.cat([pose, cf_pose[:, N_COND + t1:N_COND + t1 + 1, :]], dim=1)
            yaw = torch.cat([yaw, cf_yaw[:, N_COND + t1:N_COND + t1 + 1, :]], dim=1)
            pose[:, t1:t1 + 1, ...] = 0; yaw[:, t1:t1 + 1, ...] = 0

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                pred_idx = model.generate_gt_pose_gt_yaw(
                    start_token, start_feature,
                    pose[:, t1:t1 + N_COND, ...], yaw[:, t1:t1 + N_COND, ...],
                    pose[:, t1 + N_COND:t1 + N_COND + 1, ...], yaw[:, t1 + N_COND:t1 + N_COND + 1, ...],
                    tokenizer.vq_model.quantize.embedding,
                    sampling_mtd=cfg.sampling_mtd, temperature_k=cfg.temperature_k, top_k=cfg.top_k,
                    temperature_p=cfg.temperature_p, top_p=cfg.top_p,
                    clamp_mask=masks[t1], clamp_indices=tgt_tokens[:, 6 + t1, :])

            pred_idx = rearrange(pred_idx, '(b F) h w -> b F h w', F=1)[:, -1:, ...]
            cond_tok = rearrange(start_token, 'b F (h w) -> b F h w', h=pred_idx.shape[-2])
            window = rearrange(torch.cat([cond_tok, pred_idx], dim=1), 'b F h w -> (b F) h w', F=N_COND + 1)
            imgs_pred = tokenizer.z_to_clips(window).cpu()
            frame = imgs_pred[-1]                                            # (3,H,W) in [0,1]
            _save_img(frame * 2 - 1, osp.join(out_dir, f'pred_{t1:02d}.png'))

            pred_flat = rearrange(pred_idx, 'b 1 h w -> b 1 (h w)')
            start_token = torch.cat([start_token[:, 1:N_COND, ...], pred_flat], dim=1)
            start_feature = tokenizer.vq_model.quantize.embedding(start_token)
    print(f'[{cid}] DW-harmonized in {time.time()-t0:.1f}s '
          f'(clamped {float(torch.stack([m.float().mean() for m in masks]).mean()):.2f} of tokens)')
    return 'done'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/drivingworld_v1/gen_videovq_conf_carla.py')
    p.add_argument('--load_path', default='./pretrained_models/world_model.pth')
    p.add_argument('--cases', nargs='*', default=None)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--out-suffix', default='')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    args = p.parse_args()
    cfg = Config.fromfile(args.config)
    cfg.merge_from_dict({k: v for k, v in args.__dict__.items() if k != 'cases'})

    global OUT
    OUT = OUT + cfg.out_suffix
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    cids = args.cases or sorted(osp.basename(d) for d in glob.glob(osp.join(CASES, '*')) if osp.isdir(d))
    if args.num_shards > 1:
        cids = [c for i, c in enumerate(cids) if i % args.num_shards == args.shard_id]
    todo = [c for c in cids if not osp.exists(osp.join(OUT, c, f'pred_{N_PRED-1:02d}.png'))]
    print(f'{len(todo)}/{len(cids)} to do')
    if not todo:
        return

    model = TrainTransformers(cfg, local_rank=0, condition_frames=cfg.condition_frames)
    ckpt = torch.load(cfg.load_path, map_location='cpu')
    model.model = load_parameters(model.model, ckpt)
    model.eval().cuda()
    tokenizer = Tokenizer(cfg, 0)

    for cid in todo:
        try:
            run_case(cid, model, tokenizer, cfg)
        except Exception:
            import traceback; traceback.print_exc()
            print(f'[ERR] {cid}')


if __name__ == '__main__':
    main()
