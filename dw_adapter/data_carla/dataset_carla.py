"""CARLA twin-run dataset for DrivingWorld B0 evaluation.

For each CARLA case, returns:
  - factual_imgs:    (25, 3, 256, 512) normalized to [-1, 1]
  - factual_pose:    (25, 2) relative dx, dy in previous-ego-local frame
  - factual_yaw:     (25, 1) relative yaw degrees
  - cf_pose:         (25, 2) same but for counterfactual rollout
  - cf_yaw:          (25, 1) same
  - case_id:         e.g. "Town01_s42_brake"
"""
import os.path as osp, glob, json
import numpy as np
import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset


def _make_relative(ego_xy: np.ndarray, ego_yaw_deg: np.ndarray):
    N = len(ego_xy)
    rel_xy = np.zeros((N, 2), dtype=np.float32)
    rel_yaw = np.zeros((N, 1), dtype=np.float32)
    for t in range(1, N):
        prev_yaw = np.deg2rad(ego_yaw_deg[t - 1])
        c, s = np.cos(prev_yaw), np.sin(prev_yaw)
        dwx = ego_xy[t, 0] - ego_xy[t - 1, 0]
        dwy = ego_xy[t, 1] - ego_xy[t - 1, 1]
        dx_local =  dwx * c + dwy * s
        dy_local = -dwx * s + dwy * c
        rel_xy[t, 0] = dx_local
        rel_xy[t, 1] = dy_local
        dyaw = ego_yaw_deg[t] - ego_yaw_deg[t - 1]
        rel_yaw[t, 0] = (dyaw + 180.0) % 360.0 - 180.0
    return rel_xy, rel_yaw


class CarlaTwinRunDataset(Dataset):
    def __init__(self, carla_root, h=256, w=512, pattern='vista_twin_*'):
        self.carla_root = carla_root
        self.h, self.w = h, w
        self.cases = sorted(
            d for d in glob.glob(osp.join(carla_root, pattern))
            if osp.isfile(osp.join(d, 'meta.json'))
            and len(glob.glob(osp.join(d, 'factual_frames', '*.png'))) >= 25
            and len(glob.glob(osp.join(d, 'counterfactual_frames', '*.png'))) >= 25)

    def __len__(self):
        return len(self.cases)

    def _load_frames(self, frame_dir):
        paths = sorted(glob.glob(osp.join(frame_dir, '*.png')))[:25]
        imgs = []
        for p in paths:
            im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            ih, iw, _ = im.shape
            # match dataset_demo aug: resize so smaller side == self.h or self.w
            if 2 * ih < iw:
                w_1 = round(iw / ih * self.h)
                im = np.array(Image.fromarray(im).resize((w_1, self.h), Image.BICUBIC))
            else:
                h_1 = round(ih / iw * self.w)
                im = np.array(Image.fromarray(im).resize((self.w, h_1), Image.BICUBIC))
            # center crop
            ih2, iw2, _ = im.shape
            if iw2 == self.w:
                x = int(ih2 / 2 - self.h / 2)
                y = 0
            else:
                x = 0
                y = int(iw2 / 2 - self.w / 2)
            im = im[x:x + self.h, y:y + self.w, :]
            imgs.append(im)
        imgs = np.stack(imgs, axis=0).astype(np.float32)
        imgs = imgs / 255.0 * 2.0 - 1.0    # [-1, 1]
        imgs = torch.from_numpy(imgs).permute(0, 3, 1, 2)   # (25, 3, H, W)
        return imgs

    def __getitem__(self, idx):
        cdir = self.cases[idx]
        case_id = osp.basename(cdir).replace('vista_twin_', '')
        with open(osp.join(cdir, 'meta.json')) as f:
            meta = json.load(f)
        fact_imgs = self._load_frames(osp.join(cdir, 'factual_frames'))
        cf_imgs   = self._load_frames(osp.join(cdir, 'counterfactual_frames'))
        fact_pose, fact_yaw = _make_relative(
            np.array(meta['ego_xy_factual']),
            np.array(meta['yaws_factual']))
        cf_pose, cf_yaw = _make_relative(
            np.array(meta['ego_xy_counterfactual']),
            np.array(meta['yaws_counterfactual']))
        return dict(
            case_id=case_id,
            fact_imgs=fact_imgs,            # (25, 3, 256, 512)
            cf_imgs=cf_imgs,                # (25, 3, 256, 512)
            fact_pose=torch.from_numpy(fact_pose).unsqueeze(0),  # (1, 25, 2)
            fact_yaw =torch.from_numpy(fact_yaw ).unsqueeze(0),  # (1, 25, 1)
            cf_pose  =torch.from_numpy(cf_pose  ).unsqueeze(0),
            cf_yaw   =torch.from_numpy(cf_yaw   ).unsqueeze(0),
        )
