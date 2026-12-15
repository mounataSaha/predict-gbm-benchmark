# step5_run_fresh_v2.py
# One-shot runner for a FRESH Colab session: data download + extraction + spot check, minimal helpers,
# locked split (read only), the 64 tracts, then the script named in RUN_SCRIPT
# (default: step5_learned_fusion_v1.py). Development set only; the test set is never read.
# v2 vs v1: also loads the tracts (needed for the tract-prior feature) and runs a configurable script.
# Usage in a single cell:
#   from google.colab import drive; drive.mount('/content/drive')
#   exec(open('/content/drive/MyDrive/Brain Tumor/Code/Step4_Pilot/step5_run_fresh_v2.py').read(), globals())
import sys, subprocess, shutil, time, re, tarfile, json, hashlib
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd

ROOT = Path('/content/drive/MyDrive/Brain Tumor')
CODE = ROOT / 'Code' / 'Step4_Pilot'
COVERAGE_CSV = ROOT / 'Results' / 'csv' / 'coverage_v2.csv'
SPLIT_CSV = ROOT / 'Results' / 'splits' / 'dev_test_split_v1.csv'
SPLIT_SHA = '5478ef481dfb9bce9214eec21349375e570612696ca8df2d3aaaf89dc095f56b'
assert COVERAGE_CSV.is_file() and SPLIT_CSV.is_file(), 'coverage_v2.csv or the locked split is missing on Drive.'
assert hashlib.sha256(SPLIT_CSV.read_bytes()).hexdigest() == SPLIT_SHA, 'Locked split file changed — stop and report.'

HF_DIR = Path('/content/hf_download'); HF_DIR.mkdir(exist_ok=True)
DATA = Path('/content/pgbm'); DATA.mkdir(exist_ok=True)
LOG = []
def log(msg):
    print(msg); LOG.append(str(msg))
log(f'Colab free disk: {shutil.disk_usage("/content").free/1024**3:.1f} GB')
assert shutil.disk_usage('/content').free / 1024**3 > 40, 'Need more than 40 GB free.'

# ---- 1. download the pinned archive (size and sha256 checked against the earlier verified record) ----
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'huggingface_hub'], check=True)
from huggingface_hub import HfApi, hf_hub_download
REPO_ID, REPO_TYPE = 'LZimmer/PREDICT-GBM', 'dataset'
REV = 'a590fa11daed9b2b32a196db38ed8f982b3263e1'
EXP_SIZE, EXP_SHA = 19_548_290_251, 'e254d52bf1a4bed35de1ff3e971d1eebd50c1cff10ce4ebe0b06f2fcf0813bd4'
info = HfApi().get_paths_info(REPO_ID, ['predict_gbm.tar.gz'], repo_type=REPO_TYPE, revision=REV)[0]
assert info.size == EXP_SIZE and info.lfs.sha256 == EXP_SHA, 'Hugging Face record changed — stop and report.'
t0 = time.time()
tar_path = Path(hf_hub_download(REPO_ID, 'predict_gbm.tar.gz', repo_type=REPO_TYPE, revision=REV, local_dir=str(HF_DIR)))
assert tar_path.stat().st_size == EXP_SIZE
log(f'Archive ready in {(time.time()-t0)/60:.1f} min (size verified; full sha256 was verified in an earlier run)')

# ---- 2. extract masks, plans and ALL model predictions in one pass ----
PLANS = ['standard_plan', 'unet_plan', 'sbtc_plan', 'lmi_plan', 'gliodil_plan', 'pinngbm_plan', 'gliomap_plan']
PREDS = ['unet_pred', 'sbtc_pred', 'gliodil_pred', 'pinngbm_pred', 'lmi_pred', 'gliomap_pred']
KEEP = {f + '.nii.gz' for f in PLANS + PREDS} | {'recurrence_preop.nii.gz', 't1c_bet_mask.nii.gz', 'tumor_seg.nii.gz'}
EXPECTED_FILES = 3270 + 243 * 3 + 242 + 112          # notebook-01 set + sbtc/gliodil/pinngbm/lmi/gliomap preds
SAFE = re.compile(r'^[A-Za-z0-9_\-\.]+$')
n_now = lambda: sum(1 for _ in DATA.rglob('*.nii.gz'))
if n_now() != EXPECTED_FILES:
    t0, n = time.time(), 0
    with tarfile.open(tar_path, mode='r|gz') as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            base, subj = parts[-1], (parts[-2] if len(parts) >= 2 else '')
            keep = base in KEEP or base.endswith('_pbmap.nii.gz')
            if keep and SAFE.match(subj) and SAFE.match(base) and subj not in ('.', '..'):
                dest = DATA / subj / base          # path built by us, never taken raw from the archive
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, open(dest, 'wb') as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    log(f'Extracted {n} files in {(time.time()-t0)/60:.1f} min')
subj_dirs = sorted(d for d in DATA.iterdir() if d.is_dir())
log(f'Subjects: {len(subj_dirs)} | files: {n_now()} (expected 243 and {EXPECTED_FILES})')
assert len(subj_dirs) == 243 and n_now() == EXPECTED_FILES, 'Extraction incomplete — stop and report.'

# ---- 3. spot check: 10 random subjects must reproduce coverage_v2.csv exactly ----
import nibabel as nib
load = lambda p: np.asanyarray(nib.load(str(p)).dataobj)
cov = pd.read_csv(COVERAGE_CSV)
bad = 0
for s in np.random.default_rng(11).choice(sorted(cov['subject'].unique()), size=10, replace=False):
    d = DATA / s
    brain = load(d / 't1c_bet_mask.nii.gz') > 0
    enh = (load(d / 'recurrence_preop.nii.gz') == 3) & brain
    for _, r in cov[cov['subject'] == s].iterrows():
        plan = (load(d / f"{r['plan']}.nii.gz") > 0) & brain
        bad += int(not (int(plan.sum()) == int(r['plan_vox']) and int(enh.sum()) == int(r['n_enh'])
                        and np.isclose((enh & plan).sum() / enh.sum(), r['cov_enh'], rtol=0, atol=1e-9)))
log(f'Spot check differences: {bad}')
assert bad == 0, 'Data does not reproduce coverage_v2.csv — stop and report.'

# ---- 4. helpers and the locked split (identical definitions to step4_pilot_partB_v3.py) ----
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.astype(np.float64)))

def topv(score, V):
    idx = np.argpartition(-score, V - 1)[:V]
    thr = score[idx].min()
    tie = int((score == thr).sum()) > int((score[idx] == thr).sum())
    return idx, tie

def tumour_index(d):
    return np.flatnonzero(np.isin(np.rint(load(d / 'tumor_seg.nii.gz')), [1, 2, 3]).ravel())

split = pd.read_csv(SPLIT_CSV)
DEV = sorted(split.loc[split['split'] == 'dev', 'subject'])
cohort_of = dict(zip(split['subject'], split['cohort']))
fail_of = dict(zip(split['subject'], split['failure']))
log(f'Locked split verified (sha256 ok): dev {len(DEV)}, test {int((split.split == "test").sum())} (test untouched)')

# ---- 5. the 64 verified tracts (same loading and checks as notebook 03, Cell 6) ----
cands = [p for p in ROOT.rglob('tracts_sri24') if p.is_dir()
         and not any(x in p.parts for x in ('Archive', '99_Archive', '_superseded'))]
log(f'tracts_sri24 folders found (excluding archives): {[str(p.relative_to(ROOT)) for p in cands]}')
assert len(cands) == 1, 'Expected exactly one current tracts_sri24 folder — stop and report.'
TRACT_DIR = cands[0]
tract_files = sorted(TRACT_DIR.glob('*.nii.gz'))
assert len(tract_files) == 64, f'Expected 64 tracts, found {len(tract_files)}.'
ref_shape = load(subj_dirs[0] / 't1c_bet_mask.nii.gz').shape
vols = []
for f in tract_files:
    a = np.squeeze(load(f)).astype(np.float32)
    assert a.shape == ref_shape, f'{f.name}: shape {a.shape} != patient grid {ref_shape}'
    vols.append(a)
vols = np.stack(vols)                      # (64, X, Y, Z)

def to_sparse(v):
    # Keep only voxels where any tract is non-zero; store as (64, N) float16.
    support = np.flatnonzero((v > 0).any(axis=0))
    return support, v.reshape(64, -1)[:, support].astype(np.float16)

SUP_T, P_T = to_sparse(vols)
TRACT_NAMES = [f.name.replace('.nii.gz', '') for f in tract_files]
del vols
log(f'Tracts loaded: {len(TRACT_NAMES)} | support voxels: {SUP_T.size:,}')

# ---- 6. run the analysis script ----
RUN_SCRIPT = globals().get('RUN_SCRIPT', 'step5_learned_fusion_v1.py')
log(f'Running {RUN_SCRIPT}')
exec(open(CODE / RUN_SCRIPT).read(), globals())
