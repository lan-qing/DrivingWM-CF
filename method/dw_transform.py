"""DrivingWorld image-space transform (576x320 benchmark frames -> 512x256).

Mirrors DrivingWorld's dataset transform: bicubic resize to 512x284, then a
14-row center crop to 512x256. Used to bring transported evidence and its
validity mask into DrivingWorld's space.
"""
import numpy as np
from PIL import Image

# DrivingWorld image space: 576x320 -> bicubic 512x284 -> center-crop 14 rows -> 512x256
DW_W, DW_H = 512, 256
RS_W, RS_H = 512, 284
CROP_TOP = 14


def dw_space(img, nearest=False):
    """576x320 -> DW 512x256 via the DW dataset transform (resize + center crop)."""
    mode = Image.NEAREST if nearest else Image.BICUBIC
    im = Image.fromarray(img).resize((RS_W, RS_H), mode)
    return np.asarray(im)[CROP_TOP:CROP_TOP + DW_H]
