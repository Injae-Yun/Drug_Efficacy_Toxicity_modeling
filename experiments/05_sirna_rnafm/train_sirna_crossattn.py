"""
Stage 5.6 - siRNA ↔ mRNA target cross-attention.

Stage 5.5 의 결론(concat + CNN 역효과)에 대한 바른 구조:
  siRNA 와 mRNA 는 역상보 base-pairing 관계 → linear adjacency 가 아닌
  pair-wise association 으로 표현해야 함.

Design:
  siRNA (19, d) = query   <- from onehot or RNA-FM
  mRNA  (57, d) = key, value
  MultiheadAttention(d_model=128, nhead=4) x 1 layer
  -> (19, 128) contextualized siRNA
  -> mean pool
  -> small MLP
  -> scalar efficacy

리소스/평균회귀 관리:
  - d_model 128 (기존 640 대비 1/5)
  - 1 layer only
  - dropout 0.3
  - EarlyStopping patience 15

Modes:
  --encoder crossattn_onehot : onehot -> Linear(4->128) -> cross-attn
  --encoder crossattn_rnafm  : rnafm  -> Linear(640->128) -> cross-attn
  --encoder both

비교: Stage 5 best onehot_cnn = 0.609 ± 0.050.
가설:
  H1 crossattn 구조가 concat + CNN 보다 낫다 (Stage 5.5 역효과 극복)
  H2 crossattn_rnafm >= crossattn_onehot + 0.02 (사전학습 이득 회복)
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

REPO_ROOT = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HUESKEN_CSV = Path('D:/Code/Drug_effect_analysis/data/sirna/Hu.csv')
SEEDS = [1, 2, 3, 4, 5]

BATCH_SIZE = 128
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 15
EARLY_STOP_MIN_DELTA = 1e-4
LR = 1e-3

D_MODEL = 128
N_HEAD = 4
ATTN_DROPOUT = 0.1
HEAD_DROPOUT = 0.3
HEAD_HIDDEN = 128

NUC_TO_IDX = {c: i for i, c in enumerate('ACGU')}
SIRNA_LEN = 19
MRNA_LEN = 57


# ------------------ encoders (per-position features) ------------------

def encode_onehot_pos(seqs, L):
    """(N, L, 4). X는 zero."""
    n = len(seqs)
    X = np.zeros((n, L, 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, c in enumerate(s):
            idx = NUC_TO_IDX.get(c)
            if idx is not None:
                X[i, j, idx] = 1.0
    return X


def encode_rnafm_pos(seqs, L, device='cuda', batch_size=64):
    """(N, L, 640). X -> N."""
    import fm
    key = hashlib.md5(('|'.join(seqs) + f'_L{L}').encode()).hexdigest()[:16]
    cache = CACHE_DIR / f'rnafm56_{key}.npy'
    if cache.exists():
        return np.load(cache)
    model, alphabet = fm.pretrained.rna_fm_t12()
    model = model.to(device).eval()
    bc = alphabet.get_batch_converter()
    cleaned = [s.replace('X', 'N') for s in seqs]
    out = []
    with torch.no_grad():
        for i in range(0, len(cleaned), batch_size):
            batch = [(f's{j}', s) for j, s in enumerate(cleaned[i:i + batch_size])]
            _, _, tokens = bc(batch)
            tokens = tokens.to(device)
            rep = model(tokens, repr_layers=[12])['representations'][12]  # (B, L+2, 640)
            residue = rep[:, 1:1 + L, :]
            out.append(residue.float().cpu().numpy().astype(np.float32))
    arr = np.concatenate(out, axis=0)
    np.save(cache, arr)
    del model
    torch.cuda.empty_cache()
    return arr


# ------------------ model ------------------

class CrossAttnRegressor(pl.LightningModule):
    """siRNA(19, d_in) query, mRNA(57, d_in) key/value -> MHA -> pool -> head -> scalar."""
    def __init__(self, d_in, d_model=D_MODEL, n_head=N_HEAD,
                 attn_dropout=ATTN_DROPOUT,
                 head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT,
                 mrna_mask_value='X', lr=LR):
        super().__init__()
        self.save_hyperparameters()
        self.q_proj = tnn.Linear(d_in, d_model)
        self.kv_proj = tnn.Linear(d_in, d_model)
        self.attn = tnn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_head,
            dropout=attn_dropout, batch_first=True,
        )
        self.norm = tnn.LayerNorm(d_model)
        self.head = tnn.Sequential(
            tnn.Linear(d_model, head_hidden),
            tnn.ReLU(),
            tnn.Dropout(head_dropout),
            tnn.Linear(head_hidden, 1),
        )
        self.loss_fn = tnn.MSELoss()

    def forward(self, x_sirna, x_mrna, mrna_pad_mask=None):
        q = self.q_proj(x_sirna)           # (B, 19, d)
        kv = self.kv_proj(x_mrna)          # (B, 57, d)
        # key_padding_mask: True = ignore
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=mrna_pad_mask)
        h = self.norm(attn_out + q)        # residual + layer norm
        h = h.mean(dim=1)                  # mean pool over siRNA positions
        return self.head(h).squeeze(-1)

    def _step(self, batch, stage):
        xs, xm, mask, y = batch
        pred = self(xs, xm, mrna_pad_mask=mask)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        xs, xm, mask, _ = batch
        return self(xs, xm, mrna_pad_mask=mask)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ------------------ run ------------------

def build_mrna_pad_mask(mrna_seqs):
    """(N, 57) bool. True = padding X (attention에서 무시)."""
    n = len(mrna_seqs)
    mask = np.zeros((n, MRNA_LEN), dtype=bool)
    for i, s in enumerate(mrna_seqs):
        for j, c in enumerate(s):
            if c == 'X':
                mask[i, j] = True
    return mask


def run_one(X_sirna, X_mrna, pad_mask, y, seed, val_frac=0.1, test_frac=0.1):
    pl.seed_everything(seed, workers=True)
    n = len(X_sirna)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    te_idx = perm[:n_test]
    va_idx = perm[n_test:n_test + n_val]
    tr_idx = perm[n_test + n_val:]

    def to_ds(idx):
        return TensorDataset(
            torch.from_numpy(X_sirna[idx]),
            torch.from_numpy(X_mrna[idx]),
            torch.from_numpy(pad_mask[idx]),
            torch.from_numpy(y[idx].astype(np.float32)),
        )
    tl = DataLoader(to_ds(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(to_ds(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(to_ds(te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = CrossAttnRegressor(d_in=X_sirna.shape[2])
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
        best = CrossAttnRegressor.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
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
    ap.add_argument('--encoder', choices=['crossattn_onehot', 'crossattn_rnafm', 'both'],
                    default='both')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'encoder={args.encoder}  seeds={SEEDS}  d_model={D_MODEL}  heads={N_HEAD}')

    df = pd.read_csv(HUESKEN_CSV)
    sirna_seqs = df['siRNA'].tolist()
    mrna_seqs = df['mRNA'].tolist()
    y = df['label'].values.astype(np.float32)
    print(f'Huesken: {len(sirna_seqs)} samples')

    pad_mask = build_mrna_pad_mask(mrna_seqs)  # (N, 57)
    print(f'mRNA padding mask: avg X per row = {pad_mask.sum(axis=1).mean():.2f}')

    modes = ['crossattn_onehot', 'crossattn_rnafm'] if args.encoder == 'both' else [args.encoder]

    rows = []
    for mode in modes:
        print(f'\n[{mode}] encoding...')
        t0 = time.time()
        if mode == 'crossattn_onehot':
            X_sirna = encode_onehot_pos(sirna_seqs, SIRNA_LEN)
            X_mrna = encode_onehot_pos(mrna_seqs, MRNA_LEN)
        else:
            X_sirna = encode_rnafm_pos(sirna_seqs, SIRNA_LEN)
            X_mrna = encode_rnafm_pos(mrna_seqs, MRNA_LEN)
        print(f'  X_sirna {X_sirna.shape}  X_mrna {X_mrna.shape}  '
              f'encode time: {time.time() - t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X_sirna, X_mrna, pad_mask, y, seed)
            r['encoder'] = mode
            rows.append(r)
            print(f"  {mode:18s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_6_crossattn'
    out = REPO_ROOT / f'metrics_crossattn_{args.encoder}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (Stage 5.6) ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if set(df_out['encoder']) >= {'crossattn_onehot', 'crossattn_rnafm'}:
        from scipy.stats import ttest_rel
        oh = df_out[df_out.encoder == 'crossattn_onehot'].sort_values('seed')['pearson_r'].values
        rf = df_out[df_out.encoder == 'crossattn_rnafm'].sort_values('seed')['pearson_r'].values
        _, p = ttest_rel(rf, oh)
        print(f'\nPaired t-test (crossattn_rnafm - crossattn_onehot): '
              f'delta={(rf-oh).mean():+.4f}  p={p:.4f}')

    # cross-reference
    s5 = REPO_ROOT / 'metrics_all.csv'
    s55 = REPO_ROOT / 'metrics_context_both.csv'
    refs = {}
    if s5.exists():
        d = pd.read_csv(s5)
        for e in ['onehot', 'onehot_cnn', 'rnafm', 'rnafm_seq']:
            refs[f'Stage 5 {e}'] = d[d.encoder == e]['pearson_r'].mean()
    if s55.exists():
        d = pd.read_csv(s55)
        for e in ['catseq_onehot', 'catseq_rnafm']:
            refs[f'Stage 5.5 {e}'] = d[d.encoder == e]['pearson_r'].mean()
    if refs:
        print('\nCross-reference (Pearson r mean):')
        for k, v in refs.items():
            print(f'  {k:30s}  {v:.4f}')


if __name__ == '__main__':
    main()
