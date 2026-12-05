"""Model-agnostic API for the scripted counterfactual benchmark.

This is the single source of truth for the benchmark's layout and contract.
The benchmark is MODEL-AGNOSTIC: it provides, per case, the inputs a world
model needs (shared history H + a counterfactual action) and the references a
scorer needs (P = ground-truth counterfactual, U = null-behavior control).
A world model under test only has to write its forecast frames into an
evaluation directory; nothing about the dataset depends on the model.

Layout
------
data/scripted_benchmark/
  dataset/                          <- model-agnostic (the benchmark itself)
    cases/<case_id>/
      factual_frames/000..024.png        F: original ego action,  scripted N_obs
      counterfactual_frames/000..024.png P: counterfactual action, SAME N_obs  (ground truth CF)
      unpaired_frames/000..024.png       U: counterfactual action, event suppressed (null control)
      meta.json
    INDEX.csv    <- flat table of all cases and descriptions
    MANIFEST.json <- per-case frame counts for integrity checks
  evaluations/<wm_name>/<case_id>/   <- per-WM forecast (NOT part of the dataset)
      pred_00..09.png                    B: the WM's predicted counterfactual future

Frame convention
----------------
Absolute frames 000..024 (n_frames=25). Frames 000..(n_shared-1) are the shared
history H (identical across F/P/U up to render noise). Frames n_shared..24 are
the prediction window; prediction step t in 0..9 maps to absolute frame
n_shared + t. A WM's pred_<t> corresponds to absolute frame n_shared + t.
"""
import os
import os.path as osp
import glob
import json
import re

import numpy as np
from PIL import Image

# ---- roots -----------------------------------------------------------------
# Robust to where this package lives: honor env overrides, else walk up from
# this file looking for data/scripted_benchmark, else fall back to repo layout.
# Lets a release user relocate the code and/or point at externally-hosted data.
_HERE = osp.dirname(osp.abspath(__file__))


def _find_bench():
    env = os.environ.get('SCRIPTED_BENCHMARK_DATA')
    if env:
        return osp.abspath(env)
    p = _HERE
    for _ in range(6):
        cand = osp.join(p, 'data', 'scripted_benchmark')
        if osp.isdir(cand):
            return cand
        p = osp.dirname(p)
    return osp.normpath(osp.join(_HERE, '..', 'data', 'scripted_benchmark'))


BENCH = _find_bench()
ROOT = osp.normpath(osp.join(BENCH, '..', '..'))                 # repo root (for figs/docs)
DATASET = osp.join(BENCH, 'dataset')
CASES_DIR = osp.join(DATASET, 'cases')
EVAL_DIR = osp.join(BENCH, 'evaluations')

N_FRAMES = 25
N_SHARED_DEFAULT = 15      # frames 0..14 history, 15..24 prediction (DrivingWorld protocol)
N_PRED = 10

SUBDIR = {
    'F': 'factual_frames',
    'P': 'counterfactual_frames',
    'U': 'unpaired_frames',
}


# ---- case enumeration ------------------------------------------------------
def list_cases(dataset_dir=CASES_DIR):
    """Return sorted list of case_ids present in the dataset."""
    return sorted(osp.basename(d) for d in glob.glob(osp.join(dataset_dir, '*'))
                  if osp.isdir(d) and osp.exists(osp.join(d, 'meta.json')))


def case_type(case_id):
    m = re.match(r'Town[0-9A-Za-z]+_(.+)_(?:spawn|place)\d+(?:_\w+)?$', case_id)
    return m.group(1) if m else 'unknown'


def case_town(case_id):
    m = re.match(r'(Town[0-9A-Za-z]+)_', case_id)
    return m.group(1) if m else 'unknown'


def load_meta(case_id, dataset_dir=CASES_DIR):
    with open(osp.join(dataset_dir, case_id, 'meta.json')) as f:
        return json.load(f)


# ---- frame loading ---------------------------------------------------------
def _read(path, size=None):
    if not osp.exists(path):
        return None
    im = Image.open(path).convert('RGB')
    if size is not None:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, dtype=np.float32)


def load_seq(case_id, which, abs_frame, size=None, dataset_dir=CASES_DIR):
    """Load one frame of F/P/U at an ABSOLUTE frame index (0..24)."""
    sub = SUBDIR[which]
    return _read(osp.join(dataset_dir, case_id, sub, f'{abs_frame:03d}.png'), size)


def load_ref(case_id, which, t, n_shared=N_SHARED_DEFAULT, size=None, dataset_dir=CASES_DIR):
    """Load reference frame (F/P/U) at PREDICTION step t (0..9)."""
    return load_seq(case_id, which, n_shared + t, size=size, dataset_dir=dataset_dir)


def load_pred(case_id, wm_name, t, size=None, eval_dir=EVAL_DIR):
    """Load a world model's forecast frame B at prediction step t (0..9)."""
    p = osp.join(eval_dir, wm_name, case_id, f'pred_{t:02d}.png')
    return _read(p, size)


def history_path(case_id, t, dataset_dir=CASES_DIR):
    """Absolute path to history frame t (0..n_shared-1) — the WM conditioning input.
    History is taken from the factual rollout (shared base state)."""
    return osp.join(dataset_dir, case_id, 'factual_frames', f'{t:03d}.png')


def list_evaluations():
    """Return list of WM names that have an evaluation directory."""
    if not osp.isdir(EVAL_DIR):
        return []
    return sorted(d for d in os.listdir(EVAL_DIR)
                  if osp.isdir(osp.join(EVAL_DIR, d)))


def summary():
    cases = list_cases()
    by_type, by_town = {}, {}
    for c in cases:
        by_type[case_type(c)] = by_type.get(case_type(c), 0) + 1
        by_town[case_town(c)] = by_town.get(case_town(c), 0) + 1
    return dict(n_cases=len(cases), by_type=by_type, by_town=by_town,
                evaluations=list_evaluations())


if __name__ == '__main__':
    import pprint
    pprint.pprint(summary())
