"""
Stage 5.6d - Full-context base-pair fusion (User refined 제안).

Stage 5.6c 는 target region 19nt 만 fusion → 5'/3' flank 정보 손실.
User: "주요 결합 부위뿐 아니라 전체 RNA 구조 반영할 수 있게 target RNA 전체를 넣고,
      전체 1280(640x2) 에 대해 transformer 를 적용할 수 있을까?"

Design:
  mRNA 57nt -> RNA-FM (or token Embedding) -> (57, d) — 5'flank + target + 3'flank 전체
  siRNA 19nt -> RNA-FM (or token Embedding) -> (19, d)
  siRNA_aligned: (57, d) zero-init, 그 후 pos 19-37 자리에 siRNA_reversed[0..18] 배치
                 (siRNA[j] -> aligned[37-j])
                 5' flank (0-18) 와 3' flank (38-56) 위치는 zero (siRNA 정보 없음)
  concat per-position: (57, 2d) = 1280 if RNA-FM, 256 if scratch
  Linear(2d, d_model=128) + PosEnc -> TransformerEncoderLayer (57 positions)
  -> mean pool over non-pad -> MLP -> scalar

핵심 차이 vs Stage 5.6c:
  5.6c: target region 19 위치만 사용 (flank 정보 없음)
  5.6d: 전체 57 위치 사용 (flank 의 secondary structure / accessibility 까지 transformer 가 활용)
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

BATCH_SIZE = 128
MAX_EPOCHS = 200
EARLY_STOP_PATIENCE = 15
EARLY_STOP_MIN_DELTA = 1e-4
LR = 1e-3

D_MODEL = 128
N_HEAD = 4
FFN_DIM = 256
N_LAYERS = 1
ATTN_DROPOUT = 0.1
HEAD_DROPOUT = 0.3
HEAD_HIDDEN = 128

TOKEN_VOCAB = {'<pad>': 0, 'A': 1, 'C': 2, 'G': 3, 'U': 4, 'N': 5, 'X': 0}
VOCAB_SIZE = 6
SIRNA_LEN = 19
MRNA_LEN = 57
TARGET_START = 19
TARGET_END = 38  # exclusive
SCRATCH_TOKEN_DIM = 64  # token Embedding dim (scratch); concat -> 128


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
    """sirna_arr: (N, 19, d) or (N, 19). mrna_shape: (N, 57, d) or (N, 57).
    Returns array of same shape as mrna_shape with siRNA reversed and placed at pos 19..37
    (siRNA[j] -> aligned[37-j]). Other positions = 0 (padding token / zero vector).
    """
    if sirna_arr.ndim == 3:
        N, _, d = sirna_arr.shape
        aligned = np.zeros(mrna_shape, dtype=sirna_arr.dtype)
        # siRNA reversed: sirna_arr[:, ::-1] gives sirna positions [18, 17, ..., 0]
        # Place at mRNA pos [19, 20, ..., 37] => siRNA pos 18 goes to mRNA 19, siRNA pos 17 to 20, ...
        # i.e., aligned[19+k] = sirna[18-k] = (sirna_arr[:, ::-1])[k]
        aligned[:, TARGET_START:TARGET_END] = sirna_arr[:, ::-1]
    else:
        # token ids
        aligned = np.zeros(mrna_shape, dtype=sirna_arr.dtype)
        aligned[:, TARGET_START:TARGET_END] = sirna_arr[:, ::-1]
    return aligned


# ------------------ model ------------------

class FullFusedTransformer(pl.LightningModule):
    def __init__(self, mode, d_model=D_MODEL, n_head=N_HEAD, ffn_dim=FFN_DIM,
                 n_layers=N_LAYERS, attn_dropout=ATTN_DROPOUT,
                 head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        assert mode in ('scratch', 'rnafm')
        self.save_hyperparameters()

        if mode == 'scratch':
            # 두 token vocab Embedding 의 합 -> d_model 직접
            self.tok_mrna = tnn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
            self.tok_sirna = tnn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
            # NB: siRNA aligned 의 zero 토큰 위치들도 padding_idx=0 으로 자동 0 vector
            # 따라서 단순 덧셈만으로 fusion 충분 (mRNA 부분은 항상 더해지고, siRNA 는 target 영역에서만 더해짐)
            self.fuse_proj = None  # 덧셈으로 fusion, projection 불필요
        else:
            # RNA-FM 임베딩 concat 후 1280 -> d_model 으로 한 번에 projection
            self.fuse_proj = tnn.Linear(640 * 2, d_model)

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

    def _embed(self, x_mrna, x_sirna_aligned):
        if self.hparams.mode == 'scratch':
            # 두 token embedding 합 + pos
            h = self.tok_mrna(x_mrna) + self.tok_sirna(x_sirna_aligned) + self.pos(self.pos_idx)
        else:
            # concat 1280, projection 128
            fused = torch.cat([x_mrna, x_sirna_aligned], dim=-1)  # (B, 57, 1280)
            h = self.fuse_proj(fused) + self.pos(self.pos_idx)
        return h

    def forward(self, x_mrna, x_sirna_aligned, mrna_pad_mask=None):
        h = self._embed(x_mrna, x_sirna_aligned)            # (B, 57, d)
        h = self.encoder(h, src_key_padding_mask=mrna_pad_mask)
        h = self.norm(h)
        # mean pool over non-pad positions
        if mrna_pad_mask is not None:
            valid = (~mrna_pad_mask).unsqueeze(-1).float()  # (B, 57, 1)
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

    model = FullFusedTransformer(mode=mode)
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
        best = FullFusedTransformer.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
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
    ap.add_argument('--mode', choices=['scratch', 'rnafm', 'both'], default='both')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'mode={args.mode}  seeds={SEEDS}  d_model={D_MODEL}  layers={N_LAYERS}  full mRNA={MRNA_LEN}nt')

    df = pd.read_csv(HUESKEN_CSV)
    sirna_seqs = df['siRNA'].tolist()
    mrna_seqs = df['mRNA'].tolist()
    y = df['label'].values.astype(np.float32)

    # mRNA pad mask (X positions ignored in attention)
    mrna_tokens = tokenize(mrna_seqs, MRNA_LEN)
    pad_mask = (mrna_tokens == 0)
    print(f'mRNA pad mask: avg X positions per row = {pad_mask.sum(axis=1).mean():.2f}')

    modes = ['scratch', 'rnafm'] if args.mode == 'both' else [args.mode]
    rows = []
    for mode in modes:
        print(f'\n[fused_full_{mode}] preparing input...')
        t0 = time.time()
        if mode == 'scratch':
            sirna_tok = tokenize(sirna_seqs, SIRNA_LEN)            # (N, 19)
            X_mrna = mrna_tokens                                    # (N, 57)
            X_sirna_aligned = align_sirna_to_mrna(sirna_tok, X_mrna.shape)  # (N, 57)
        else:
            sirna_emb = encode_rnafm_pos(sirna_seqs, SIRNA_LEN)    # (N, 19, 640)
            X_mrna = encode_rnafm_pos(mrna_seqs, MRNA_LEN)         # (N, 57, 640)
            X_sirna_aligned = align_sirna_to_mrna(sirna_emb, X_mrna.shape)  # (N, 57, 640)
        print(f'  X_mrna {X_mrna.shape}  X_sirna_aligned {X_sirna_aligned.shape}  '
              f'prep: {time.time()-t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X_mrna, X_sirna_aligned, pad_mask, y, seed, mode=mode)
            r['encoder'] = f'fused_full_{mode}'
            rows.append(r)
            print(f"  fused_full_{mode:8s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_6d_full_fused'
    out = REPO_ROOT / f'metrics_fused_full_{args.mode}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (Stage 5.6d) ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if set(df_out['encoder']) >= {'fused_full_scratch', 'fused_full_rnafm'}:
        from scipy.stats import ttest_rel
        sc = df_out[df_out.encoder == 'fused_full_scratch'].sort_values('seed')['pearson_r'].values
        rf = df_out[df_out.encoder == 'fused_full_rnafm'].sort_values('seed')['pearson_r'].values
        _, p = ttest_rel(rf, sc)
        print(f'\nPaired t-test (fused_full_rnafm - fused_full_scratch): '
              f'delta={(rf-sc).mean():+.4f}  p={p:.4f}')

    print('\nCross-reference (Pearson r mean):')
    refs = []
    for fname, encs in [
        ('metrics_all.csv', ['onehot_cnn', 'rnafm_seq']),
        ('metrics_transformer_both.csv', ['transformer_scratch', 'transformer_rnafm']),
        ('metrics_fused_both.csv', ['fused_scratch', 'fused_rnafm']),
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
