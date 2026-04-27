"""
Stage 5.6e - Native 1280-d transformer (no pre-compression).

User: "왜 transformer 를 1280 단계에 적용하지 않고 linear 한 후에 적용하는거야?"

Stage 5.6d 는 Linear(1280, 128) 으로 차원 축소 후 d=128 transformer.
이 버전은 d_model=1280 그대로 transformer 에 넣어, attention 이 raw fusion 위에서 작동.

Design:
  mRNA emb (57, 640) + siRNA_aligned (57, 640)  -> concat (57, 1280)
  + PosEnc (1280-d)
  -> TransformerEncoderLayer (d_model=1280, nhead=8 (head_dim=160), ffn_dim=1280)
  -> mean pool over non-pad
  -> Linear(1280, 256) -> Linear(256, 1)

리스크:
  - 1 layer transformer with d=1280 ≈ 18M params, 2361 샘플 vs 18M = 심각한 overfit 우려
  - dropout 강화 (0.3), heavy regularization 필요

Modes:
  scratch : Embedding(VOCAB, 640) 두 개 (siRNA, mRNA) 로 concat → 1280
  rnafm   : RNA-FM 임베딩 두 개 (640+640) concat → 1280
"""

import argparse
import hashlib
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

BATCH_SIZE = 64
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 12
EARLY_STOP_MIN_DELTA = 1e-4
LR = 5e-4

D_MODEL = 1280  # 640 + 640 (siRNA part + mRNA part)
N_HEAD = 8       # 1280 / 8 = 160 head_dim
FFN_DIM = 1280   # smaller than typical 4*d to control overfit
N_LAYERS = 1
ATTN_DROPOUT = 0.2
HEAD_DROPOUT = 0.4
HEAD_HIDDEN = 256

TOKEN_VOCAB = {'<pad>': 0, 'A': 1, 'C': 2, 'G': 3, 'U': 4, 'N': 5, 'X': 0}
VOCAB_SIZE = 6
HALF_DIM = D_MODEL // 2  # 640
SIRNA_LEN = 19
MRNA_LEN = 57
TARGET_START = 19
TARGET_END = 38


def tokenize(seq_list, max_len):
    n = len(seq_list)
    out = np.zeros((n, max_len), dtype=np.int64)
    for i, s in enumerate(seq_list):
        for j, c in enumerate(s[:max_len]):
            out[i, j] = TOKEN_VOCAB.get(c, 0)
    return out


def encode_rnafm_pos(seqs, L, device='cuda', batch_size=64):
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
            rep = model(tokens, repr_layers=[12])['representations'][12]
            residue = rep[:, 1:1 + L, :]
            out.append(residue.float().cpu().numpy().astype(np.float32))
    arr = np.concatenate(out, axis=0)
    np.save(cache, arr)
    del model
    torch.cuda.empty_cache()
    return arr


def align_sirna_to_mrna(sirna_arr, mrna_shape):
    aligned = np.zeros(mrna_shape, dtype=sirna_arr.dtype)
    aligned[:, TARGET_START:TARGET_END] = sirna_arr[:, ::-1]
    return aligned


# ------------------ model ------------------

class Native1280Transformer(pl.LightningModule):
    def __init__(self, mode, d_model=D_MODEL, n_head=N_HEAD, ffn_dim=FFN_DIM,
                 n_layers=N_LAYERS, attn_dropout=ATTN_DROPOUT,
                 head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        assert mode in ('scratch', 'rnafm')
        self.save_hyperparameters()

        if mode == 'scratch':
            # 두 개의 640-d Embedding (siRNA 와 mRNA) 후 concat → 1280
            self.tok_mrna = tnn.Embedding(VOCAB_SIZE, HALF_DIM, padding_idx=0)
            self.tok_sirna = tnn.Embedding(VOCAB_SIZE, HALF_DIM, padding_idx=0)
        # rnafm 모드는 입력이 이미 (B, 57, 640) 두 개 → concat 으로 1280

        self.pos = tnn.Embedding(MRNA_LEN, d_model)
        self.register_buffer('pos_idx', torch.arange(MRNA_LEN))

        enc_layer = tnn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=ffn_dim,
            dropout=attn_dropout, batch_first=True, activation='gelu',
        )
        self.encoder = tnn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = tnn.LayerNorm(d_model)

        self.head = tnn.Sequential(
            tnn.Linear(d_model, head_hidden),
            tnn.ReLU(),
            tnn.Dropout(head_dropout),
            tnn.Linear(head_hidden, 1),
        )
        self.loss_fn = tnn.MSELoss()

    def _to_1280(self, x_mrna, x_sirna_aligned):
        if self.hparams.mode == 'scratch':
            h_m = self.tok_mrna(x_mrna)              # (B, 57, 640)
            h_s = self.tok_sirna(x_sirna_aligned)    # (B, 57, 640)
        else:
            h_m = x_mrna                             # (B, 57, 640) RNA-FM
            h_s = x_sirna_aligned                    # (B, 57, 640) RNA-FM siRNA aligned (zeros at flanks)
        return torch.cat([h_m, h_s], dim=-1)         # (B, 57, 1280)

    def forward(self, x_mrna, x_sirna_aligned, mrna_pad_mask=None):
        h = self._to_1280(x_mrna, x_sirna_aligned)
        h = h + self.pos(self.pos_idx)
        h = self.encoder(h, src_key_padding_mask=mrna_pad_mask)
        h = self.norm(h)
        if mrna_pad_mask is not None:
            valid = (~mrna_pad_mask).unsqueeze(-1).float()
            h = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        else:
            h = h.mean(dim=1)
        return self.head(h).squeeze(-1)

    def _step(self, batch, stage):
        x_m, x_s, mask, y = batch
        pred = self(x_m, x_s, mrna_pad_mask=mask)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        x_m, x_s, mask, _ = batch
        return self(x_m, x_s, mrna_pad_mask=mask)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ------------------ run ------------------

def run_one(X_mrna, X_sirna_aligned, pad_mask, y, seed, mode,
            val_frac=0.1, test_frac=0.1):
    pl.seed_everything(seed, workers=True)
    n = len(X_mrna)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    te_idx = perm[:n_test]
    va_idx = perm[n_test:n_test + n_val]
    tr_idx = perm[n_test + n_val:]

    Xm = torch.from_numpy(X_mrna)
    Xs = torch.from_numpy(X_sirna_aligned)
    pmask = torch.from_numpy(pad_mask)
    y_t = torch.from_numpy(y.astype(np.float32))

    def to_ds(idx):
        return TensorDataset(Xm[idx], Xs[idx], pmask[idx], y_t[idx])
    tl = DataLoader(to_ds(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(to_ds(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(to_ds(te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = Native1280Transformer(mode=mode)
    n_params = sum(p.numel() for p in model.parameters())

    with tempfile.TemporaryDirectory() as ckpt_dir:
        es = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE,
                           mode='min', min_delta=EARLY_STOP_MIN_DELTA)
        ck = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min',
                             save_top_k=1, filename='best')
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=MAX_EPOCHS,
                             enable_progress_bar=False, enable_model_summary=False,
                             logger=False, deterministic=True, callbacks=[es, ck],
                             precision='bf16-mixed')
        t0 = time.time()
        trainer.fit(model, tl, vl)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = Native1280Transformer.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, ttl)
        y_pred = torch.cat(preds).float().cpu().numpy()

    y_true = y[te_idx]
    r, _ = pearsonr(y_true, y_pred)
    sp, _ = spearmanr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return dict(seed=seed, pearson_r=r, spearman_r=sp, mae=mae, rmse=rmse,
                epochs_run=epochs_run, train_time=train_time, n_params=n_params,
                n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['scratch', 'rnafm', 'both'], default='both')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'mode={args.mode}  d_model={D_MODEL}  nhead={N_HEAD}  ffn={FFN_DIM}  '
          f'layers={N_LAYERS}  bf16  batch={BATCH_SIZE}  lr={LR}')

    df = pd.read_csv(HUESKEN_CSV)
    sirna_seqs = df['siRNA'].tolist()
    mrna_seqs = df['mRNA'].tolist()
    y = df['label'].values.astype(np.float32)

    mrna_tokens = tokenize(mrna_seqs, MRNA_LEN)
    pad_mask = (mrna_tokens == 0)

    modes = ['scratch', 'rnafm'] if args.mode == 'both' else [args.mode]
    rows = []
    for mode in modes:
        print(f'\n[native1280_{mode}] preparing input...')
        t0 = time.time()
        if mode == 'scratch':
            sirna_tok = tokenize(sirna_seqs, SIRNA_LEN)
            X_mrna = mrna_tokens
            X_sirna_aligned = align_sirna_to_mrna(sirna_tok, X_mrna.shape)
        else:
            sirna_emb = encode_rnafm_pos(sirna_seqs, SIRNA_LEN)
            X_mrna = encode_rnafm_pos(mrna_seqs, MRNA_LEN)
            X_sirna_aligned = align_sirna_to_mrna(sirna_emb, X_mrna.shape)
        print(f'  X_mrna {X_mrna.shape}  X_sirna_aligned {X_sirna_aligned.shape}  '
              f'prep: {time.time()-t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X_mrna, X_sirna_aligned, pad_mask, y, seed, mode=mode)
            r['encoder'] = f'native1280_{mode}'
            rows.append(r)
            print(f"  native1280_{mode:8s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s  "
                  f"params={r['n_params']/1e6:.1f}M")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_6e_native1280'
    out = REPO_ROOT / f'metrics_native1280_{args.mode}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (Stage 5.6e) ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if set(df_out['encoder']) >= {'native1280_scratch', 'native1280_rnafm'}:
        from scipy.stats import ttest_rel
        sc = df_out[df_out.encoder == 'native1280_scratch'].sort_values('seed')['pearson_r'].values
        rf = df_out[df_out.encoder == 'native1280_rnafm'].sort_values('seed')['pearson_r'].values
        _, p = ttest_rel(rf, sc)
        print(f'\nPaired t-test (native1280_rnafm - native1280_scratch): '
              f'delta={(rf-sc).mean():+.4f}  p={p:.4f}')

    print('\nCross-reference (Pearson r mean ± std):')
    for fname, encs in [
        ('metrics_all.csv', ['onehot_cnn']),
        ('metrics_transformer_both.csv', ['transformer_scratch', 'transformer_rnafm']),
        ('metrics_fused_both.csv', ['fused_scratch', 'fused_rnafm']),
        ('metrics_fused_full_both.csv', ['fused_full_scratch', 'fused_full_rnafm']),
    ]:
        f = REPO_ROOT / fname
        if f.exists():
            d = pd.read_csv(f)
            for e in encs:
                if e in d['encoder'].values:
                    v = d[d.encoder == e]['pearson_r'].mean()
                    s = d[d.encoder == e]['pearson_r'].std()
                    print(f'  {fname:34s} {e:22s}  {v:.4f} ± {s:.4f}')


if __name__ == '__main__':
    main()
