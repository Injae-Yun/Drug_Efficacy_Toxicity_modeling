"""
Stage 5 - siRNA knockdown efficacy regression (Huesken/OligoFormer `Hu.csv`).
ASO 직무의 가장 가까운 공개 proxy: "서열 -> 활성(knockdown %)" 예측.

Modes:
  --encoder onehot      : 1-hot (19x4) flat + MLP
  --encoder onehot_cnn  : 1-hot (19x4) + 1D CNN (position 보존)
  --encoder rnafm       : RNA-FM 640-d mean-pool + MLP (mean over positions; 위치 정보 손실)
  --encoder rnafm_seq   : RNA-FM per-position (19, 640) + 1D CNN (위치 정보 보존)

가설 (개정):
  H1 rnafm mean-pool < onehot flat (mean pool 이 위치 정보 파괴)
  H2 rnafm_seq > onehot_cnn (사전학습 + 위치 정보 결합)
  H3 onehot_cnn > onehot flat (위치 정보 반영 시 개선)
"""

import argparse
import os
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

HEAD_HIDDEN = 256
HEAD_N_LAYERS = 3
HEAD_DROPOUT = 0.2

RNA_FM_POOL_DIM = 640

NUC_TO_IDX = {c: i for i, c in enumerate('ACGU')}


# ------------------ encoders ------------------

def encode_onehot(seqs, keep_seq_dim=False):
    """List[str] (len 19) -> (N, 76) or (N, 19, 4) float32."""
    n = len(seqs)
    L = len(seqs[0])
    X = np.zeros((n, L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            idx = NUC_TO_IDX.get(c)
            if idx is not None:
                X[i, j, idx] = 1.0
    return X if keep_seq_dim else X.reshape(n, -1)


def encode_rnafm(seqs, device='cuda', batch_size=64, seq_level=False):
    """RNA-FM 임베딩. seq_level=False -> (N, 640) mean-pool; True -> (N, 19, 640) 위치별.

    캐시 파일을 각각 별도로 저장.
    """
    import fm
    import hashlib
    key = hashlib.md5('|'.join(seqs).encode()).hexdigest()[:16]
    tag = 'rnafmSeq' if seq_level else 'rnafm'
    cache = CACHE_DIR / f'{tag}_{key}.npy'
    if cache.exists():
        return np.load(cache)

    model, alphabet = fm.pretrained.rna_fm_t12()
    model = model.to(device).eval()
    bc = alphabet.get_batch_converter()
    L_seq = len(seqs[0])
    out_arrays = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = [(f's{j}', s) for j, s in enumerate(seqs[i:i + batch_size])]
            _, _, tokens = bc(batch)
            tokens = tokens.to(device)
            out = model(tokens, repr_layers=[12])
            rep = out['representations'][12]  # (B, L+2, 640) -- BOS/EOS surround actual residues
            residue_rep = rep[:, 1:1 + L_seq, :]  # (B, L, 640)
            if seq_level:
                out_arrays.append(residue_rep.float().cpu().numpy().astype(np.float32))
            else:
                mask = torch.ones(residue_rep.shape[:2], device=device).unsqueeze(-1)
                pooled = (residue_rep * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                out_arrays.append(pooled.float().cpu().numpy().astype(np.float32))
    arr = np.concatenate(out_arrays, axis=0)
    np.save(cache, arr)
    del model
    torch.cuda.empty_cache()
    return arr


# ------------------ model ------------------

class MLPRegressor(pl.LightningModule):
    def __init__(self, input_dim, hidden=HEAD_HIDDEN, n_layers=HEAD_N_LAYERS,
                 dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        self.save_hyperparameters()
        layers = []
        dims = [input_dim] + [hidden] * n_layers + [1]
        for i in range(len(dims) - 1):
            layers.append(tnn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(tnn.ReLU())
                layers.append(tnn.Dropout(dropout))
        self.net = tnn.Sequential(*layers)
        self.loss_fn = tnn.MSELoss()

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def _step(self, batch, stage):
        x, y = batch
        pred = self(x)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self(batch[0])

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


class CNN1DRegressor(pl.LightningModule):
    """Input: (N, L, C) -> Conv1D stack -> global pool -> linear.
    C = 4 (one-hot) or 640 (RNA-FM)."""
    def __init__(self, in_channels, seq_len, hidden=(128, 64), kernel_size=3,
                 dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        self.save_hyperparameters()
        layers = []
        c_in = in_channels
        for c_out in hidden:
            layers += [tnn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       tnn.ReLU(),
                       tnn.Dropout(dropout)]
            c_in = c_out
        layers.append(tnn.AdaptiveAvgPool1d(1))
        layers.append(tnn.Flatten())
        layers.append(tnn.Linear(c_in, 1))
        self.net = tnn.Sequential(*layers)
        self.loss_fn = tnn.MSELoss()

    def forward(self, x):
        # x: (B, L, C) -> (B, C, L) for Conv1d
        return self.net(x.transpose(1, 2)).squeeze(-1)

    def _step(self, batch, stage):
        x, y = batch
        pred = self(x)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        return self(batch[0])

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# (CNN1DRegressor has its own copy of _step etc.)


# ------------------ run ------------------

def run_one(X, y, seed, val_frac=0.1, test_frac=0.1, use_cnn=False):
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
    train_loader = DataLoader(to_ds(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(to_ds(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(to_ds(te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    if use_cnn:
        model = CNN1DRegressor(in_channels=X.shape[2], seq_len=X.shape[1])
        model_cls = CNN1DRegressor
    else:
        model = MLPRegressor(input_dim=X.shape[1])
        model_cls = MLPRegressor
    with tempfile.TemporaryDirectory() as ckpt_dir:
        es = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE,
                           mode='min', min_delta=EARLY_STOP_MIN_DELTA)
        ck = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min',
                             save_top_k=1, filename='best')
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=MAX_EPOCHS,
                             enable_progress_bar=False, enable_model_summary=False,
                             logger=False, deterministic=True, callbacks=[es, ck])
        t0 = time.time()
        trainer.fit(model, train_loader, val_loader)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = model_cls.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, test_loader)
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
    ap.add_argument('--encoder', choices=['onehot', 'onehot_cnn', 'rnafm', 'rnafm_seq', 'all'],
                    default='all')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'encoder={args.encoder}  seeds={SEEDS}  data={HUESKEN_CSV.name}')

    df = pd.read_csv(HUESKEN_CSV)
    seqs = df['siRNA'].tolist()
    y = df['label'].values.astype(np.float32)
    print(f'Huesken: {len(seqs)} siRNAs, y stats: mean={y.mean():.3f} std={y.std():.3f} '
          f'range=[{y.min():.3f}, {y.max():.3f}]')

    modes = ['onehot', 'onehot_cnn', 'rnafm', 'rnafm_seq'] if args.encoder == 'all' else [args.encoder]

    configs = {
        'onehot':     dict(get_X=lambda: encode_onehot(seqs, keep_seq_dim=False), use_cnn=False),
        'onehot_cnn': dict(get_X=lambda: encode_onehot(seqs, keep_seq_dim=True), use_cnn=True),
        'rnafm':      dict(get_X=lambda: encode_rnafm(seqs, seq_level=False), use_cnn=False),
        'rnafm_seq':  dict(get_X=lambda: encode_rnafm(seqs, seq_level=True), use_cnn=True),
    }

    rows = []
    for mode in modes:
        print(f'\n[{mode}] encoding...')
        cfg = configs[mode]
        t0 = time.time()
        X = cfg['get_X']()
        print(f'  X shape: {X.shape}  encode time: {time.time() - t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X, y, seed, use_cnn=cfg['use_cnn'])
            r['encoder'] = mode
            rows.append(r)
            print(f"  {mode:12s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_sirna_rnafm'
    out = REPO_ROOT / f'metrics_{args.encoder}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (mean ± std per encoder) ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if len(set(df_out['encoder'])) >= 2:
        from itertools import combinations
        from scipy.stats import ttest_rel
        print('\n=== Paired t-tests (Pearson r) ===')
        encs = sorted(set(df_out['encoder']))
        for a, b in combinations(encs, 2):
            av = df_out[df_out.encoder == a].sort_values('seed')['pearson_r'].values
            bv = df_out[df_out.encoder == b].sort_values('seed')['pearson_r'].values
            if len(av) == len(bv) == len(SEEDS):
                _, p = ttest_rel(bv, av)
                print(f'  {b:12s} vs {a:12s}  delta={(bv-av).mean():+.4f}  p={p:.4f}')


if __name__ == '__main__':
    main()
