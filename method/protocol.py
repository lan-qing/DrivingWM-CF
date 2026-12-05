"""Locked protocol constants for the CF evidence-transport method.

Single source of truth. Values were frozen after an internal design review
and the dev-split iterations; do NOT tune them against the full benchmark
results. Change requires a new pre-registered protocol revision.
"""

# ---- benchmark frame layout -------------------------------------------------
N_SHARED = 15          # frames 0..14 = shared history; 15..24 = prediction
N_PRED = 10
N_FRAMES = 25

# ---- transport (core.py) ----------------------------------------------------
DEPTH_EDGE_REL = 0.15  # drop source pixels with |dZ|/Z above this (flying-pixel guard)
WARP_UPSAMPLE = 2      # source supersampling for the forward splat
FILL_HOLE_ITERS = 3    # neighbor-mean closing of thin (1-3 px) evidence holes

# ---- WM harmonization ---------------------------------------------------------
VISTA_K_START = 14     # EDM schedule index to enter at (25 steps; sigma ~6.4)
DW_CLAMP_FRAC = 0.6    # DW token pinned if >= this fraction of its 16x16 patch is evidence

# ---- paste-back (core.paste_back / run_pasteback.py) -------------------------
FEATHER_VISTA_PX = 12  # @576x320
FEATHER_DW_PX = 24     # @512x256 (wider: hides the 16x16 VQ block boundary)
PASTE_ERODE_PX = 2     # confidence erosion of the evidence core
COLOR_GAIN_CLIP = (0.8, 1.25)   # clamped affine color correction of the WM side
COLOR_BIAS_CLIP = 25.0
AB_SMOOTH = 0.5        # temporal EMA of the color-correction params
