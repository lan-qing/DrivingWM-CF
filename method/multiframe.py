"""Multi-frame static transport (cf_transport-v2).

Single-frame transport (core.warp_pose on F[t]) leaves the near-field
disocclusion as a hole the WM fills with bland gray, breaking road markings.
But that region is mostly STATIC scene the ego observed at OTHER factual times.
This module transports the full factual rollout F[t'] (t' in the window) into the
counterfactual camera at time t, using ONLY F + ego poses + mono-depth (no P/U,
no scripted NPC labels — firewall-clean).

Design (locked):
  - same-time F[t] donates ALL pixels (dynamic-correct: the event lives here);
  - cross-time F[t'] donate only where holes remain, by TEMPORAL CONSENSUS:
    a cf pixel filled by >=2 cross-time donors that AGREE is static -> robust
    median (this rejects the transient moving NPC, which is a minority across
    time -> no ghosting); donors that disagree are left as holes for the WM;
  - nearest-time order; per-donor boundary color-match to suppress seams.

Information set: H + full factual video F[0..24] + ego odometry + cf trajectory
+ intrinsics. (Anchor-only WM B still sees only H. P/U never read.)
"""
import os
import os.path as osp
import numpy as np

import core as C
from core import cam_pose, load_frame, depth_for

CONSENSUS_SPREAD = 28.0     # max per-channel-mean abs spread among cross-time donors to accept as static
COLOR_BAND_PX = 6           # boundary band width for donor color-match


def mf_on():
    return os.environ.get('CF_MULTIFRAME') == '1'


def mf_suffix():
    """'_mf' when multi-frame is active, '' otherwise — for A/B output dirs."""
    return '_mf' if mf_on() else ''


def transport_warp(case, meta, t, lo=15, hi=24, device=None):
    """Single source of the cf-camera warp for ALL pipeline stages (run_full,
    harmonize, paste-back), gated by env CF_MULTIFRAME=1. Returns (warp, mask).
    Single-frame and multi-frame share the H+F info set (multi just uses F more
    fully); no new leakage."""
    if mf_on():
        return warp_multiframe(case, meta, t, lo, hi, device=device)
    cd = osp.join(C._CASES_DIR, case)
    F = load_frame(cd, 'factual_frames', t)
    Z, _ = depth_for(case, t, device=device)
    w, m, _ = C.warp_pose(F, Z, cam_pose(meta, 'factual', t), cam_pose(meta, 'counterfactual', t))
    return w, m


def _nearest_order(t, lo=15, hi=24):
    return [t] + [t + d * s for d in range(1, hi - lo + 1) for s in (-1, 1)
                  if lo <= t + d * s <= hi]


def _color_match(donor, donor_m, base, base_m):
    """Affine match donor to the already-accepted region across the shared
    boundary band, to suppress exposure/scale seams. Clamped, per channel."""
    from scipy.ndimage import binary_dilation
    band = binary_dilation(base_m, iterations=COLOR_BAND_PX) & donor_m & ~base_m
    if band.sum() < 80:
        return donor
    nb = binary_dilation(donor_m, iterations=COLOR_BAND_PX) & base_m
    if nb.sum() < 80:
        return donor
    out = donor.astype(np.float64).copy()
    for c in range(3):
        dv = donor[..., c][band].astype(np.float64)
        bv = base[..., c][nb].astype(np.float64)
        a = np.clip(bv.std() / max(dv.std(), 1e-3), 0.8, 1.25)
        b = np.clip(bv.mean() - a * dv.mean(), -25, 25)
        out[..., c] = a * out[..., c] + b
    return np.clip(out, 0, 255)


def warp_multiframe(case, meta, t, lo=15, hi=24, device=None):
    """Return (warp uint8 HxWx3, valid mask HxW bool) for the cf camera at time t,
    aggregating the factual window by same-time-first + cross-time consensus fill."""
    cd = osp.join(C._CASES_DIR, case)
    pc = cam_pose(meta, 'counterfactual', t)

    def warp_from(tp):
        F = load_frame(cd, 'factual_frames', tp)
        Z, _ = depth_for(case, tp, device=device)
        w, m, _ = C.warp_pose(F, Z, cam_pose(meta, 'factual', tp), pc)
        return w, m

    order = _nearest_order(t, lo, hi)
    # same-time base (all pixels; dynamic-correct)
    out, cov = warp_from(t)
    out = out.astype(np.float64)

    # cross-time candidates
    others = [tp for tp in order if tp != t]
    cand_w, cand_m = [], []
    for tp in others:
        w, m = warp_from(tp)
        cand_w.append(w.astype(np.float64)); cand_m.append(m)
    if cand_w:
        stack = np.stack(cand_w)            # K,H,W,3
        mstack = np.stack(cand_m)           # K,H,W
        cnt = mstack.sum(0)                  # H,W
        holes = (~cov) & (cnt >= 1)
        # robust median over available donors (NaN where absent)
        masked = np.where(mstack[..., None], stack, np.nan)
        with np.errstate(all='ignore'):
            med = np.nanmedian(masked, axis=0)            # H,W,3
            # spread = how much donors disagree (per-pixel, mean over channels)
            spread = np.nanmax(masked, axis=0) - np.nanmin(masked, axis=0)
        spread = np.nan_to_num(spread, nan=1e9).mean(-1)  # H,W
        # accept: hole pixel, donors agree (static) OR only one donor (lone static reveal)
        accept = holes & ((spread < CONSENSUS_SPREAD) | (cnt == 1))
        # boundary color-match the donated patch to the same-time base, then fill
        donor_img = _color_match(med, accept, out, cov)
        out[accept] = donor_img[accept]
        cov = cov | accept

    return out.astype(np.uint8), cov
