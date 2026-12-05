"""Dense counterfactual evidence transport — core geometry + depth.

Theory (see Sec. 4 and App. B of the paper): under the
ego-to-environment exclusion restriction (A1: ego interventions do not affect
the world over the horizon — exact in this benchmark), the rung-3 counterfactual
factorizes as  Y_t(a_cf) = R(cam_cf(t), W_t)  with W_t invariant across rollouts.
The factual video F identifies W_t on the observed surface; transporting it is
a pure camera re-projection. Pixels the cf camera sees that were observed in F
are (an inner bound of) the *certified region*; the rest must come from a prior
(the frozen WM).

This module implements the estimator of the certified part:
  F_t  --(monocular depth, metric-scaled via ground plane)-->  3D points
       --(known relative pose factual->cf camera at the SAME world time)-->
       z-buffer forward splat  -->  warped_F_t + validity mask.

Camera (verified from capture code): 576x320, FOV 70 deg horizontal
=> fx=fy=411.31, cx=288, cy=160; mounted +1.5 m forward, +1.5 m up on the ego;
camera height above ground ~1.8 m (ego z held constant over the rollout).
Camera frame is CARLA/UE: +X fwd, +Y right, +Z up;
u = cx + fx*Y/X,  v = cy - fy*Z/X.
"""
import os
import os.path as osp
import json
import numpy as np
from PIL import Image

from protocol import (DEPTH_EDGE_REL, WARP_UPSAMPLE, FILL_HOLE_ITERS,
                      FEATHER_VISTA_PX, PASTE_ERODE_PX,
                      COLOR_GAIN_CLIP, COLOR_BIAS_CLIP, AB_SMOOTH)

W, H = 576, 320
FX = FY = W / (2 * np.tan(np.deg2rad(35.0)))   # 411.31
CX, CY = W / 2.0, H / 2.0                      # 288, 160
CAM_FWD = 1.5        # camera mount ahead of ego origin (m)
CAM_H = 1.8          # camera height above local ground (m), typical
SKY_DEPTH = 200.0    # forward depth assigned to sky / unfittable pixels

_BENCH = os.environ.get('SCRIPTED_BENCHMARK_DATA',
                        './data/scripted_benchmark')
DEPTH_CACHE = osp.join(_BENCH, 'evaluations', '_depth_cache')
_CASES_DIR = osp.join(_BENCH, 'dataset', 'cases')


# ---------------------------------------------------------------- poses
def cam_pose(meta, arm, t):
    """Camera planar pose at frame t for arm in {'factual','counterfactual'}.
    Returns (px, py, yaw_rad). Height is common to both arms (cancels)."""
    xy = np.asarray(meta[f'ego_xy_{arm}'], dtype=np.float64)[t]
    yaw = np.deg2rad(np.asarray(meta[f'yaws_{arm}'], dtype=np.float64)[t])
    px = xy[0] + CAM_FWD * np.cos(yaw)
    py = xy[1] + CAM_FWD * np.sin(yaw)
    return px, py, yaw


def world_from_cam(px, py, yaw, fwd, right, up):
    """CARLA left-handed planar: forward=(cos,sin), right=(-sin,cos)."""
    wx = px + fwd * np.cos(yaw) - right * np.sin(yaw)
    wy = py + fwd * np.sin(yaw) + right * np.cos(yaw)
    wz = up                       # relative height (camera height = 0 plane)
    return wx, wy, wz


def cam_from_world(px, py, yaw, wx, wy, wz):
    dx, dy = wx - px, wy - py
    fwd = dx * np.cos(yaw) + dy * np.sin(yaw)
    right = -dx * np.sin(yaw) + dy * np.cos(yaw)
    return fwd, right, wz


# ---------------------------------------------------------------- depth
_DEPTH_PIPE = None


def _default_device(device=None):
    if device is not None:
        return device
    import torch
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def _depth_pipe(device=None):
    global _DEPTH_PIPE
    if _DEPTH_PIPE is None:
        from transformers import pipeline
        _DEPTH_PIPE = pipeline('depth-estimation',
                               model='depth-anything/Depth-Anything-V2-Small-hf',
                               device=_default_device(device))
    return _DEPTH_PIPE


def predict_rel_depth(pil_img, device=None):
    """Relative (disparity-like, larger=closer) depth map at full resolution."""
    import torch
    out = _depth_pipe(device)(pil_img)
    d = out['predicted_depth']
    if d.dim() == 3:
        d = d[0]
    d = torch.nn.functional.interpolate(d[None, None].float(), size=(H, W),
                                        mode='bicubic', align_corners=False)[0, 0]
    return d.cpu().numpy()


def depth_for(cid, t, cases_dir=_CASES_DIR, device=None):
    """Metric depth for factual frame t of case cid, with a global atomic cache."""
    p = osp.join(DEPTH_CACHE, f'{cid}_{t:03d}.npz')
    if osp.exists(p):
        z = np.load(p)
        return z['Z'].astype(np.float64), json.loads(str(z['info']))
    img = load_frame(osp.join(cases_dir, cid), 'factual_frames', t)
    rel = predict_rel_depth(Image.fromarray(img), device)
    Z, info = metric_depth_from_rel(rel)
    os.makedirs(DEPTH_CACHE, exist_ok=True)
    tmp = p + f'.tmp{os.getpid()}'
    np.savez_compressed(tmp, Z=Z.astype(np.float16), info=json.dumps(info))
    os.replace(tmp + '.npz' if osp.exists(tmp + '.npz') else tmp, p)
    return Z, info


def metric_depth_from_rel(rel, cam_h=CAM_H):
    """Scale-calibrate relative depth to metric FORWARD depth via the ground plane.

    For a flat road, a pixel at row v below the horizon has forward depth
    Z(v) = cam_h * FY / (v - CY).  Fit Z = 1/(a*rel + b) (disparity model) on a
    road patch (bottom-center), fall back to affine if it fits better.
    """
    rows = np.arange(int(CY + 25), H - 4)
    cols = slice(int(CX - 130), int(CX + 130))
    zg = cam_h * FY / (rows - CY)                       # analytic ground depth
    rmed = np.median(rel[rows][:, cols], axis=1)        # per-row depth-net value

    # disparity model: 1/Z = a*rel + b   (residuals compared in LOG-depth space so
    # neither model is unfairly penalized by far-depth blowups)
    A = np.stack([rmed, np.ones_like(rmed)], 1)
    coef_d, *_ = np.linalg.lstsq(A, 1.0 / zg, rcond=None)
    zd = 1.0 / np.clip(A @ coef_d, 1.0 / SKY_DEPTH, None)
    res_d = np.mean((np.log(zd) - np.log(zg)) ** 2)

    # affine depth model: Z = a*rel + b
    coef_a, *_ = np.linalg.lstsq(A, zg, rcond=None)
    za = np.clip(A @ coef_a, 0.5, SKY_DEPTH)
    res_a = np.mean((np.log(za) - np.log(zg)) ** 2)

    if res_d <= res_a:
        inv = coef_d[0] * rel + coef_d[1]
        Z = np.where(inv > 1.0 / SKY_DEPTH, 1.0 / np.clip(inv, 1.0 / SKY_DEPTH, None), SKY_DEPTH)
        mode = 'disparity'
    else:
        Z = coef_a[0] * rel + coef_a[1]
        mode = 'affine'
    Z = np.clip(Z, 0.5, SKY_DEPTH)
    info = dict(mode=mode, res_log=round(float(min(res_d, res_a)), 4))   # fit diagnostic
    return Z.astype(np.float64), info


# ---------------------------------------------------------------- warp
def warp_pose(img_f, Z, pose_src, pose_dst, upsample=WARP_UPSAMPLE):
    """Forward-splat an image (with metric forward depth Z) from camera pose_src
    into camera pose_dst (poses = (px, py, yaw_rad), common height).

    Returns (warped uint8 HxWx3, valid mask HxW bool, mean_shift_px)."""
    pf, pc = pose_src, pose_dst

    s = upsample
    if s > 1:
        im = np.asarray(Image.fromarray(img_f).resize((W * s, H * s), Image.BILINEAR), dtype=np.uint8)
        # depth MUST be nearest-neighbor: bilinear creates nonexistent intermediate
        # depths at object boundaries -> flying pixels / halos
        Zs = np.asarray(Image.fromarray(Z.astype(np.float32)).resize((W * s, H * s), Image.NEAREST))
    else:
        im, Zs = img_f, Z.astype(np.float32)

    vs, us = np.mgrid[0:H * s, 0:W * s]
    u = (us + 0.5) / s - 0.5
    v = (vs + 0.5) / s - 0.5
    X = Zs.astype(np.float64)
    Yc = (u - CX) / FX * X            # right
    Zc = (CY - v) / FY * X            # up (relative to camera height plane)

    wx, wy, wz = world_from_cam(*pf, X, Yc, Zc)
    fwd, right, up = cam_from_world(*pc, wx, wy, wz)

    ok = fwd > 0.3
    # source-side depth-discontinuity filter: pixels straddling a depth edge have
    # unreliable geometry (mixed fg/bg) -> drop them (they become holes, honest)
    gz = np.maximum(np.abs(np.diff(Zs, axis=0, prepend=Zs[:1])),
                    np.abs(np.diff(Zs, axis=1, prepend=Zs[:, :1])))
    ok &= (gz / np.maximum(Zs, 1e-3)) < DEPTH_EDGE_REL

    u2 = CX + FX * right / np.maximum(fwd, 1e-6)
    v2 = CY - FY * up / np.maximum(fwd, 1e-6)
    iu = np.round(u2).astype(np.int64)
    iv = np.round(v2).astype(np.int64)
    ok &= (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)

    src = im.reshape(-1, 3)[ok.ravel()]
    dep = fwd.ravel()[ok.ravel()]
    tgt = (iv.ravel()[ok.ravel()] * W + iu.ravel()[ok.ravel()])

    # true z-buffer via painter's algorithm: write far-to-near so the LAST
    # (= nearest) write per target wins deterministically
    order = np.argsort(-dep, kind='stable')
    out = np.zeros((H * W, 3), dtype=np.uint8)
    valid = np.zeros(H * W, dtype=bool)
    out[tgt[order]] = src[order]
    valid[tgt[order]] = True

    shift = float(np.mean(np.hypot(u2 - u, v2 - v)[ok])) if ok.any() else 0.0
    return out.reshape(H, W, 3), valid.reshape(H, W), shift


def warp_to_cf(img_f, Z, meta, t, upsample=WARP_UPSAMPLE):
    """Factual frame t -> counterfactual camera at the same world time t."""
    return warp_pose(img_f, Z, cam_pose(meta, 'factual', t),
                     cam_pose(meta, 'counterfactual', t), upsample)


# ---------------------------------------------------------------- io
def load_frame(case_dir, sub, t):
    return np.asarray(Image.open(osp.join(case_dir, sub, f'{t:03d}.png')).convert('RGB'))


def load_meta(case_dir):
    return json.load(open(osp.join(case_dir, 'meta.json')))


def fill_small_holes(warp, mask, iters=FILL_HOLE_ITERS):
    """Close thin evidence holes (depth-edge dropouts, 1-3 px) by iterative
    neighbor-mean fill. Larger holes stay holes."""
    from scipy.ndimage import binary_closing, uniform_filter
    closed = binary_closing(mask, structure=np.ones((5, 5), bool))
    w = warp.astype(np.float64)
    m = mask.astype(np.float64)
    for _ in range(iters):
        wsum = np.stack([uniform_filter(w[..., c] * m, 3) for c in range(3)], -1)
        msum = uniform_filter(m, 3)
        fill = closed & (m < 0.5) & (msum > 1e-6)
        w[fill] = (wsum / np.maximum(msum, 1e-6)[..., None])[fill]
        m[fill] = 1.0
    return w.astype(np.uint8), m > 0.5


def paste_back(wm_frame, warp, mask, feather_px=FEATHER_VISTA_PX, erode_px=PASTE_ERODE_PX,
               prev_ab=None, ab_smooth=AB_SMOOTH):
    """Pixel-space evidence re-composite (theory-faithful point mass).

    evidence core (eroded mask) = RAW warped pixels; WM frame elsewhere;
    distance-transform feather; clamped affine color correction of the WM side
    estimated in the boundary band; (a,b) optionally smoothed over time.
    Returns (out_uint8, (a,b) per channel for temporal smoothing)."""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    core = binary_erosion(mask, iterations=erode_px) if erode_px else mask
    dist = distance_transform_edt(core)
    alpha = np.clip(dist / max(feather_px, 1), 0, 1)[..., None]      # 1=evidence

    band = (alpha[..., 0] > 0) & (alpha[..., 0] < 1)
    a = np.ones(3); b = np.zeros(3)
    if band.sum() > 200:
        for c in range(3):
            wv = warp[..., c][band].astype(np.float64)
            mv = wm_frame[..., c][band].astype(np.float64)
            sa = np.clip(wv.std() / max(mv.std(), 1e-3), *COLOR_GAIN_CLIP)
            sb = np.clip(wv.mean() - sa * mv.mean(), -COLOR_BIAS_CLIP, COLOR_BIAS_CLIP)
            a[c], b[c] = sa, sb
    if prev_ab is not None:
        a = ab_smooth * prev_ab[0] + (1 - ab_smooth) * a
        b = ab_smooth * prev_ab[1] + (1 - ab_smooth) * b
    wm_corr = np.clip(wm_frame.astype(np.float64) * a + b, 0, 255)
    out = alpha * warp.astype(np.float64) + (1 - alpha) * wm_corr
    return out.astype(np.uint8), (a, b)
