"""DrivingWorld B0 evaluation on CARLA twin-runs.

For each CARLA case:
  - cond = factual frames 0..14 (15 frames) + factual pose/yaw 0..14
  - predict frames 15..24 (10 frames) under COUNTERFACTUAL pose/yaw 15..24
  - save predicted images + factual reference + cf ground truth

Output per case:
  outputs/carla_b0/<case_id>/
    cond_*.png     (15 cond input frames, resized)
    pred_*.png     (10 predicted future frames under cf trajectory)
    fact_*.png     (10 factual future frames, the trivial baseline)
    cf_*.png       (10 CARLA counterfactual future frames, the GT)

Usage:
  python tools/test_carla_b0.py \
      --config configs/drivingworld_v1/gen_videovq_conf_carla.py \
      --carla-root /tmp/scripted_dw_in \
      --load_path ./pretrained_models/world_model.pth \
      --save-root ./outputs/carla_b0 \
      --num-shards 1 --shard-id 0
"""
import os, os.path as osp, sys, time, argparse, random
import numpy as np
import torch
import cv2
from einops import rearrange

root_path = osp.abspath(__file__); root_path = '/'.join(root_path.split('/')[:-2])
sys.path.append(root_path)

from utils.config_utils import Config
from utils.running import load_parameters
from models.model import TrainTransformers
from modules.tokenizers.model_tokenizer import Tokenizer
from data_carla.dataset_carla import CarlaTwinRunDataset


N_COND = 15        # DrivingWorld trained on 15 cond frames
N_PRED = 10        # we predict frames 15..24


def _save_img(t: torch.Tensor, path: str):
    """t in [-1, 1] (3, H, W) or [0, 1] (H, W, 3) → PNG."""
    if t.dim() == 3 and t.shape[0] == 3:
        arr = ((t.permute(1, 2, 0) + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    else:
        arr = (t * 255).clip(0, 255).cpu().numpy().astype(np.uint8)
    cv2.imwrite(path, arr[:, :, ::-1])


def add_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--carla-root', required=True)
    p.add_argument('--load_path', required=True)
    p.add_argument('--save-root', required=True)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-id', type=int, default=0)
    p.add_argument('--max-cases', type=int, default=-1, help='for smoke; -1 = all')
    p.add_argument('--seed', type=int, default=1234)
    args = p.parse_args()
    cfg = Config.fromfile(args.config)
    cfg.merge_from_dict(args.__dict__)
    return cfg


def main(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 1) data
    ds = CarlaTwinRunDataset(args.carla_root, h=args.image_size[0], w=args.image_size[1])
    cases = list(range(len(ds)))
    if args.num_shards > 1:
        cases = [i for i in cases if i % args.num_shards == args.shard_id]
    if args.max_cases > 0:
        cases = cases[:args.max_cases]
    print(f'[shard {args.shard_id}/{args.num_shards}] {len(cases)} cases')

    # 2) model
    model = TrainTransformers(args, local_rank=0, condition_frames=args.condition_frames)
    ckpt = torch.load(args.load_path, map_location='cpu')
    model.model = load_parameters(model.model, ckpt)
    model.eval().cuda()
    tokenizer = Tokenizer(args, 0)

    os.makedirs(args.save_root, exist_ok=True)

    # 3) per-case loop
    for ci, case_idx in enumerate(cases):
        sample = ds[case_idx]
        case_id = sample['case_id']
        out_dir = osp.join(args.save_root, case_id)
        # skip if already complete
        if osp.exists(osp.join(out_dir, f'pred_{N_PRED - 1:02d}.png')):
            print(f'  [{ci+1}/{len(cases)}] [skip] {case_id}')
            continue
        os.makedirs(out_dir, exist_ok=True)

        t0 = time.time()
        with torch.no_grad():
            img       = sample['fact_imgs'].cuda().unsqueeze(0)   # (1, 25, 3, 256, 512)
            fact_pose = sample['fact_pose'].cuda()                # (1, 25, 2)
            fact_yaw  = sample['fact_yaw'].cuda()                 # (1, 25, 1)
            cf_pose   = sample['cf_pose'].cuda()
            cf_yaw    = sample['cf_yaw'].cuda()
            cf_imgs   = sample['cf_imgs']                         # CPU

            # encode 15 cond + 1 pad → 16 tokens (model's __init__ does this)
            cond_imgs_wpad = torch.cat([img[:, :N_COND, ...], torch.zeros_like(img[:, :1, ...])], dim=1)
            start_token_wpad, _ = tokenizer.encode_to_z(cond_imgs_wpad)
            start_token = start_token_wpad[:, :N_COND, ...]
            start_feature = tokenizer.vq_model.quantize.embedding(start_token)

            # save cond frames + GT cf + factual baseline
            for j in range(N_COND):
                _save_img(img[0, j], osp.join(out_dir, f'cond_{j:02d}.png'))
            for j in range(N_PRED):
                k = N_COND + j
                _save_img(img[0, k],         osp.join(out_dir, f'fact_{j:02d}.png'))
                _save_img(cf_imgs[k],        osp.join(out_dir, f'cf_{j:02d}.png'))

            # Sliding window: build pose/yaw buffer = cond's 15 + future 10
            pose = fact_pose[:, :N_COND, :].clone()      # (1, 15, 2)
            yaw  = fact_yaw [:, :N_COND, :].clone()      # (1, 15, 1)
            # The pose/yaw buffer grows by 1 per step, last entry = cf
            for t1 in range(N_PRED):
                future_pose = cf_pose[:, N_COND + t1:N_COND + t1 + 1, :]
                future_yaw  = cf_yaw [:, N_COND + t1:N_COND + t1 + 1, :]
                pose = torch.cat([pose, future_pose], dim=1)
                yaw  = torch.cat([yaw,  future_yaw],  dim=1)
                # Match demo's first-pose-reset-to-zero pattern: at position t1 in
                # the sliding window, set pose/yaw to zero (since cumulative ref).
                pose_zero = torch.zeros_like(future_pose)
                yaw_zero  = torch.zeros_like(future_yaw)
                pose[:, t1:t1 + 1, ...] = pose_zero
                yaw [:, t1:t1 + 1, ...] = yaw_zero

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    predict_indices = model.generate_gt_pose_gt_yaw(
                        start_token, start_feature,
                        pose[:, t1:t1 + N_COND, ...],
                        yaw [:, t1:t1 + N_COND, ...],
                        pose[:, t1 + N_COND:t1 + N_COND + 1, ...],
                        yaw [:, t1 + N_COND:t1 + N_COND + 1, ...],
                        tokenizer.vq_model.quantize.embedding,
                        sampling_mtd=args.sampling_mtd,
                        temperature_k=args.temperature_k,
                        top_k=args.top_k,
                        temperature_p=args.temperature_p,
                        top_p=args.top_p)

                predict_indices = rearrange(predict_indices, '(b F) h w -> b F h w', F=1)[:, -1:, ...]
                cond_tokens = rearrange(start_token, 'b F (h w) -> b F h w', h=predict_indices.shape[-2])
                window_tokens = rearrange(
                    torch.cat([cond_tokens, predict_indices], dim=1),
                    'b F h w -> (b F) h w', F=N_COND + 1)
                imgs_pred = tokenizer.z_to_clips(window_tokens).cpu()    # values in [0, 1]
                pred_frame = imgs_pred[-1].permute(1, 2, 0).numpy()      # (H, W, 3) in [0, 1]
                _save_img(torch.from_numpy(pred_frame).permute(2, 0, 1) * 2 - 1,
                          osp.join(out_dir, f'pred_{t1:02d}.png'))

                # slide window
                predict_indices = rearrange(predict_indices, 'b 1 h w -> b 1 (h w)')
                start_token = torch.cat([start_token[:, 1:N_COND, ...], predict_indices], dim=1)
                start_feature = tokenizer.vq_model.quantize.embedding(start_token)

        dt = time.time() - t0
        print(f'  [{ci+1}/{len(cases)}] {case_id}  {dt:.1f}s')


if __name__ == '__main__':
    args = add_arguments()
    main(args)
