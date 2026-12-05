"""EDM Euler sampler used by the Vista direct-prediction run (save_B_benchmark.py).

`edm_forward` integrates the EDM ODE from high to low sigma exactly like Vista's
`EulerEDMSampler` (s_churn=0, no noise injection), with the cond-frame latent
re-pinned before every step and once more after the loop.

Run from the Vista repository root (needs init_proj_path / vwm on the path).
"""
import torch

import init_proj_path  # noqa - sets up vwm import path
from vwm.modules.diffusionmodules.sampling_utils import to_d
from vwm.util import append_dims


@torch.no_grad()
def edm_forward(denoiser, x_T, sigmas_desc, cond, uc,
                cond_frame, cond_mask, precondition: bool = True):
    """Forward Euler in sigma direction, high -> low (= the standard sampler).

    If `precondition`, applies the same `x *= sqrt(1 + sigmas[0]^2)` that
    `prepare_sampling_loop` does for randn-style starting noise.
    """
    x = x_T.clone()
    if precondition:
        x = x * torch.sqrt(1.0 + sigmas_desc[0] ** 2)
    s_in = x.new_ones([x.shape[0]])
    replace_cond = cond_mask is not None and cond_mask.any()
    for i in range(len(sigmas_desc) - 1):
        sigma = s_in * sigmas_desc[i]
        next_sigma = s_in * sigmas_desc[i + 1]
        if replace_cond:
            x = (x * append_dims(1 - cond_mask, x.ndim)
                 + cond_frame * append_dims(cond_mask, cond_frame.ndim))
        denoised = denoiser(x, sigma, cond, uc, cond_mask)
        d = to_d(x, sigma, denoised)
        dt = append_dims(next_sigma - sigma, x.ndim)   # negative
        x = x + dt * d
    # Match EulerEDMSampler.__call__: one final pin after the loop
    if replace_cond:
        x = (x * append_dims(1 - cond_mask, x.ndim)
             + cond_frame * append_dims(cond_mask, cond_frame.ndim))
    return x
