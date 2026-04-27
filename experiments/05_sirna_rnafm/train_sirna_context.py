"""
Stage 5.5 - siRNA + target mRNA context (19nt + 57nt = 76 positions).
목적: Stage 5 의 rnafm negative result 가 "context 부족" 때문인지 "짧은 분포 외"인지 판정.

Modes:
  --encoder catseq_onehot : 1-hot (76, 4) -> 1D CNN
  --encoder catseq_rnafm  : RNA-FM per-position (76, 640) -> 1D CNN
  --encoder both          : 둘 다

비교 기준: Stage 5 onehot_cnn = 0.609 ± 0.050 (siRNA only, position 보존).
가설:
  H1 catseq_onehot >= onehot_cnn (mRNA context 추가가 baseline 에도 이득?)
  H2 catseq_rnafm > catseq_onehot + 0.03 (RNA-FM이 context 덕분에 pretraining 이득 회복)
  H3 catseq_rnafm > Stage5 rnafm_seq 0.586 (문맥 추가 효과)
"""

import argparse
import hashlib
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as tnn
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_sirna import CNN1DRegressor  # reuse Stage 5 model

REPO_ROOT = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HUESKEN_CSV = Path('D:/Code/Drug_effect_analysis/data/sirna/Hu.csv')
SEEDS = [1, 2, 3, 4, 5]

BATCH_SIZE = 128
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 1e-4
LR = 1e-3

NUC_TO_IDX = {c: i for i, c in enumerate('ACGU')}
CONCAT_LEN = 19 + 57  # 76


def build_concat_seqs(df):
    """siRNA + mRNA을 '|' 없이 76nt 로 이어붙임. X는 mRNA padding이므로 유지."""
    return [s + m for s, m in zip(df['siRNA'], df['mRNA'])]


def encode_onehot_concat(seqs):
    """(N, 76, 4). X/미지문자는 zero vector."""
    n = len(seqs)
    X = np.zeros((n, CONCAT_LEN, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            idx = NUC_TO_IDX.get(c)
            if idx is not None:
                X[i, j, idx] = 1.0
    return X


def encode_rnafm_concat(seqs, device='cuda', batch_size=32):
    """(N, 76, 640). X -> 'N' (RNA-FM alphabet 의 generic nucleotide)."""
    import fm
    key = hashlib.md5('|'.join(seqs).encode()).hexdigest()[:16]
    cache = CACHE_DIR / f'rnafmCat_{key}.npy'
    if cache.exists():
        return np.load(cache)

    model, alphabet = fm.pretrained.rna_fm_t12()
    model = model.to(device).eval()
    bc = alphabet.get_batch_converter()

    # X -> N
    clean_seqs = [s.replace('X', 'N') for s in seqs]

    out_arrays = []
    with torch.no_grad():
        for i in range(0, len(clean_seqs), batch_size):
            batch = [(f's{j}', s) for j, s in enumerate(clean_seqs[i:i + batch_size])]
            _, _, tokens = bc(batch)
            tokens = tokens.to(device)
            out = model(tokens, repr_layers=[12])
            rep = out['representations'][12]  # (B, L+2, 640)
            residue_rep = rep[:, 1:1 + CONCAT_LEN, :]  # (B, 76, 640)
            out_arrays.append(residue_rep.float().cpu().numpy().astype(np.float32))
    arr = np.concatenate(out_arrays, axis=0)
    np.save(cache, arr)
    del model
    torch.cuda.empty_cache()
    return arr


def run_one(X, y, seed, val_frac=0.1, test_frac=0.1):
    pl.seed_everything(seed, workers=True)
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    te_idx = perm[:n_test]
    va_idx = perm[n_test:n_test + n_val]
    tr_idx = perm[n_test + n_val:]

    def to_ds(idx):
        return TensorDataset(torch.from_numpy(X[idx]),
                             torch.from_numpy(y[idx].astype(np.float32)))
    tl = DataLoader(to_ds(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(to_ds(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(to_ds(te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = CNN1DRegressor(in_channels=X.shape[2], seq_len=X.shape[1])
    with tempfile.TemporaryDirectory() as ckpt_dir:
        es = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE,
                           mode='min', min_delta=EARLY_STOP_MIN_DELTA)
        ck = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min',
                             save_top_k=1, filename='best')
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=MAX_EPOCHS,
                             enable_progress_bar=False, enable_model_summary=False,
                             logger=False, deterministic=True, callbacks=[es, ck])
        t0 = time.time()
        trainer.fit(model, tl, vl)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = CNN1DRegressor.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, ttl)
        y_pred = torch.cat(preds).float().cpu().numpy()

    y_true = y[te_idx]
    r, _ = pearsonr(y_true, y_pred)
    sp, _ = spearmanr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return dict(seed=seed, pearson_r=r, spearman_r=sp, mae=mae, rmse=rmse,
                epochs_run=epochs_run, train_time=train_time,
                n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--encoder', choices=['catseq_onehot', 'catseq_rnafm', 'both'],
                    default='both')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'encoder={args.encoder}  seeds={SEEDS}  concat_len={CONCAT_LEN}')

    df = pd.read_csv(HUESKEN_CSV)
    cat_seqs = build_concat_seqs(df)
    y = df['label'].values.astype(np.float32)
    print(f'Huesken: {len(cat_seqs)} samples, concat_len={CONCAT_LEN}')

    modes = ['catseq_onehot', 'catseq_rnafm'] if args.encoder == 'both' else [args.encoder]

    rows = []
    for mode in modes:
        print(f'\n[{mode}] encoding...')
        t0 = time.time()
        if mode == 'catseq_onehot':
            X = encode_onehot_concat(cat_seqs)
        else:
            X = encode_rnafm_concat(cat_seqs)
        print(f'  X shape: {X.shape}  encode time: {time.time() - t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X, y, seed)
            r['encoder'] = mode
            rows.append(r)
            print(f"  {mode:15s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_5_sirna_mrna_context'
    out = REPO_ROOT / f'metrics_context_{args.encoder}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if set(df_out['encoder']) >= {'catseq_onehot', 'catseq_rnafm'}:
        from scipy.stats import ttest_rel
        oh = df_out[df_out.encoder == 'catseq_onehot'].sort_values('seed')['pearson_r'].values
        rf = df_out[df_out.encoder == 'catseq_rnafm'].sort_values('seed')['pearson_r'].values
        _, p = ttest_rel(rf, oh)
        print(f'\nPaired t-test (catseq_rnafm - catseq_onehot): delta={(rf-oh).mean():+.4f}  p={p:.4f}')

    # Stage 5 best reference
    s5 = REPO_ROOT / 'metrics_all.csv'
    if s5.exists():
        s5df = pd.read_csv(s5)
        oh_cnn = s5df[s5df.encoder == 'onehot_cnn']['pearson_r'].mean()
        rf_seq = s5df[s5df.encoder == 'rnafm_seq']['pearson_r'].mean()
        print(f'\nStage 5 reference:  onehot_cnn={oh_cnn:.4f}  rnafm_seq={rf_seq:.4f}')


if __name__ == '__main__':
    main()
