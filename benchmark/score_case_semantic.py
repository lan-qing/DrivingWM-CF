"""Per-case semantic counterfactual-preference score (DINO + CLIP).

The smallest primitive: given ONE benchmark case and ONE model prediction for it,
compute that case's signed semantic preference

    Δ_i = mean_t [ cos(φ(B_t), φ(P_t)) − cos(φ(B_t), φ(U_t)) ]      φ ∈ {DINO, CLIP}

  Δ > 0 : B is semantically closer to P (the ground-truth counterfactual)  → used N_obs
  Δ < 0 : B is semantically closer to U (the event-free null control)       → ignored N_obs
  Δ ≈ 0 : indistinguishable

Identity:  Δ = ⟨φ̂(B), φ̂(P) − φ̂(U)⟩  — the projection of B onto the "event axis"
(P̂−Û).  Everything P and U share (ego viewpoint, road, weather, render domain)
cancels in the difference, so a whole-image feature still isolates the event.

NO aggregation / null / ceiling here — that all sits on top of this primitive.

Frames scored: prediction window t=0..9 = absolute frames n_shared..n_shared+9.
  P_t = <case>/counterfactual_frames/<n_shared+t>.png
  U_t = <case>/unpaired_frames/<n_shared+t>.png
  B_t = <pred>/pred_0<t>.png   (or, for a sanity check, any 25-frame dir → its 15..24)

Sanity test (no model needed): pass the case's own counterfactual_frames as --pred
(Δ should be strongly POSITIVE, the ceiling) and unpaired_frames (strongly NEGATIVE).

Usage:
  python benchmark/score_case_semantic.py \
      data/scripted_benchmark/dataset/cases/Town01_lead_brake_spawn000_accel \
      --pred evaluations/vista/Town01_lead_brake_spawn000_accel
"""
import os.path as osp
import re
import glob
import json
import argparse

import numpy as np
import torch
from PIL import Image

N_SHARED_DEFAULT = 15
N_PRED = 10

# per-encoder normalization (applied to the same resize-squashed RGB frame)
DINO_MEAN, DINO_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def _frame_paths_from_dir(d, n_shared, n_pred):
    """Return the n_pred prediction-window frame paths from dir `d`.

    Two layouts are accepted so the SAME script can score real predictions and
    run the P/U self-sanity check:
      - prediction dir with pred_00.png..pred_09.png  -> those 10 frames (t=0..9),
        numerically (not lexicographically) ordered.
      - full 25-frame dir (000.png..024.png)          -> the frames whose absolute
        index is n_shared..n_shared+n_pred-1, selected by EXACT index (a missing
        frame errors instead of silently shifting the mapping).
    """
    def pred_idx(p):
        m = re.fullmatch(r'pred_(\d+)\.png', osp.basename(p))
        if not m:
            raise SystemExit(f"unexpected prediction filename: {p}")
        return int(m.group(1))

    preds = sorted(glob.glob(osp.join(d, 'pred_*.png')), key=pred_idx)
    if preds:
        if len(preds) < n_pred:
            raise SystemExit(f"{d}: found {len(preds)} pred_*.png, need {n_pred}")
        return preds[:n_pred]

    by_idx = {}
    for p in glob.glob(osp.join(d, '*.png')):
        m = re.fullmatch(r'(\d+)\.png', osp.basename(p))
        if m:
            by_idx[int(m.group(1))] = p
    wanted = list(range(n_shared, n_shared + n_pred))
    missing = [i for i in wanted if i not in by_idx]
    if missing:
        raise SystemExit(f"{d}: no pred_*.png and missing 3-digit frames {missing[:3]} "
                         f"(need absolute {wanted[0]}..{wanted[-1]})")
    return [by_idx[i] for i in wanted]


def _ref_paths(case_dir, sub, n_shared, n_pred):
    paths = [osp.join(case_dir, sub, f'{n_shared + t:03d}.png') for t in range(n_pred)]
    missing = [p for p in paths if not osp.exists(p)]
    if missing:
        raise SystemExit(f"missing reference frames in {sub}: {missing[:3]} ...")
    return paths


def build_encoders(device, size):
    try:
        import timm
        import open_clip
    except ImportError as e:
        raise SystemExit(f"need timm + open_clip in this env ({e}). "
                         f"Install timm and open_clip_torch (see README Setup).")
    # DINOv2 is natively 518px; override img_size so it runs at `size` (pos-embed
    # is interpolated). size must be a multiple of the patch size (14): 224 = 14*16.
    dino = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True,
                             num_classes=0, img_size=size, global_pool='token')  # CLS, not all tokens
    dino = dino.eval().to(device)
    # OpenAI CLIP weights were trained with QuickGELU; force it to match.
    clip, _, _ = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai',
                                                        force_quick_gelu=True)
    clip = clip.eval().to(device)
    return dino, clip


def _to_tensor(pil, size, mean, std, device):
    im = pil.convert('RGB').resize((size, size), Image.BICUBIC)   # squash: keep full FOV, no crop
    x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return ((x - m) / s).unsqueeze(0).to(device)


@torch.no_grad()
def embed_sequence(paths, dino, clip, size, device):
    """Return (D, C): L2-normalized DINO [n,768] and CLIP [n,768] feature stacks."""
    D, C = [], []
    for p in paths:
        pil = Image.open(p)
        fd = dino(_to_tensor(pil, size, DINO_MEAN, DINO_STD, device))
        fc = clip.encode_image(_to_tensor(pil, size, CLIP_MEAN, CLIP_STD, device))
        D.append(torch.nn.functional.normalize(fd, dim=-1).squeeze(0).cpu())
        C.append(torch.nn.functional.normalize(fc.float(), dim=-1).squeeze(0).cpu())
    return torch.stack(D).numpy(), torch.stack(C).numpy()


def delta(B, P, U):
    """Per-frame Δ_t = cos(B,P) − cos(B,U) for L2-normalized feature stacks [n,dim]."""
    cosBP = (B * P).sum(1)
    cosBU = (B * U).sum(1)
    per_t = cosBP - cosBU
    return per_t, float(per_t.mean()), float(cosBP.mean()), float(cosBU.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('case', help='path to a benchmark case dir (has counterfactual_frames/, unpaired_frames/, meta.json)')
    ap.add_argument('--pred', required=True, help='path to the prediction dir (pred_00..09.png), or any 25-frame dir for a sanity check')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--size', type=int, default=224,
                    help='square input size; must stay 224 (CLIP ViT-L/14 has no pos-embed interpolation)')
    ap.add_argument('--json', action='store_true', help='emit a JSON line instead of the human report')
    args = ap.parse_args()
    if args.size != 224:
        ap.error('--size must be 224: CLIP ViT-L/14 (OpenAI) cannot interpolate positional embeddings.')

    case = args.case.rstrip('/')
    n_shared = N_SHARED_DEFAULT
    meta_p = osp.join(case, 'meta.json')
    if osp.exists(meta_p):
        n_shared = json.load(open(meta_p)).get('n_shared', N_SHARED_DEFAULT)

    P_paths = _ref_paths(case, 'counterfactual_frames', n_shared, N_PRED)
    U_paths = _ref_paths(case, 'unpaired_frames', n_shared, N_PRED)
    B_paths = _frame_paths_from_dir(args.pred, n_shared, N_PRED)

    dino, clip = build_encoders(args.device, args.size)
    Pd, Pc = embed_sequence(P_paths, dino, clip, args.size, args.device)
    Ud, Uc = embed_sequence(U_paths, dino, clip, args.size, args.device)
    Bd, Bc = embed_sequence(B_paths, dino, clip, args.size, args.device)

    out = {}
    for name, (B, P, U) in (('dino', (Bd, Pd, Ud)), ('clip', (Bc, Pc, Uc))):
        per_t, dmean, cosBP, cosBU = delta(B, P, U)
        evt = float(np.linalg.norm(P - U, axis=1).mean())   # |P̂−Û|: event separability in this space
        out[name] = dict(delta=dmean, per_t=[round(float(x), 4) for x in per_t],
                         cos_BP=cosBP, cos_BU=cosBU, event_mag=evt)

    if args.json:
        print(json.dumps(dict(case=osp.basename(case), pred=args.pred, n_shared=n_shared, **out)))
        return

    print(f"case : {osp.basename(case)}")
    print(f"pred : {args.pred}")
    print(f"frames: t=0..{N_PRED-1}  (absolute {n_shared}..{n_shared+N_PRED-1})")
    print(f"{'':5s} {'Δ (B→P vs B→U)':>16s}  {'cos(B,P)':>9s} {'cos(B,U)':>9s} {'|P-U|':>7s}")
    for name in ('dino', 'clip'):
        o = out[name]
        sign = 'toward P (used N_obs)' if o['delta'] > 0 else 'toward U (ignored N_obs)'
        print(f"{name.upper():5s} {o['delta']:+16.4f}  {o['cos_BP']:9.4f} {o['cos_BU']:9.4f} {o['event_mag']:7.4f}   {sign}")
    print(f"  per-frame Δ(t):")
    print(f"    DINO: {out['dino']['per_t']}")
    print(f"    CLIP: {out['clip']['per_t']}")


if __name__ == '__main__':
    main()
