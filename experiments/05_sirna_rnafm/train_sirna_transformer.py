"""
Stage 5.6b - Proper transformer comparison on siRNA ↔ mRNA duplex.

Stage 5.6 (이전) 의 실수:
  - `crossattn_onehot` 은 고정 4-dim one-hot 에 positional encoding 없이 MultiheadAttention 이었음.
    -> Transformer 본래 용도(token embedding + posenc from scratch) 와 어긋나 broken baseline.
    -> RNA-FM 이 이긴 게 아니라 onehot-crossattn 이 일방적으로 폭락한 illusion.

올바른 설계:
  Transformer 는 raw sequence(token level)에 붙어야. 두 baseline 모두 **learnable positional encoding** 포함.

  transformer_scratch : nn.Embedding(5토큰, d_model) + PE + cross-attn
                        (RNA-FM 없이 token 부터 learn)
  transformer_rnafm   : RNA-FM frozen 임베딩(640) -> Linear(128) + PE + cross-attn
                        (pretrained init + 같은 구조)

이 둘의 비교가 "pretraining 의 순수 기여" 측정.

비교 기준:
  Stage 5 onehot_cnn = 0.609 (siRNA only, 본 task 의 실질 ceiling)
  Stage 5 rnafm_seq  = 0.586 (siRNA only + CNN)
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
ATTN_DROPOUT = 0.1
HEAD_DROPOUT = 0.3
HEAD_HIDDEN = 128

# Token vocab for scratch: <pad>=0, A=1, C=2, G=3, U=4, N=5
TOKEN_VOCAB = {'<pad>': 0, 'A': 1, 'C': 2, 'G': 3, 'U': 4, 'N': 5, 'X': 0}
VOCAB_SIZE = 6

SIRNA_LEN = 19
MRNA_LEN = 57


def tokenize(seq_list, max_len):
    """str list -> (N, max_len) long tensor of token ids (X -> <pad>=0)."""
    n = len(seq_list)
    out = np.zeros((n, max_len), dtype=np.int64)
    for i, s in enumerate(seq_list):
        for j, c in enumerate(s[:max_len]):
            out[i, j] = TOKEN_VOCAB.get(c, 0)
    return out


def build_pad_mask(token_ids):
    """True = padding (X), attention 에서 제외."""
    return (token_ids == 0)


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
            rep = model(tokens, repr_layers=[12])['representations'][12]
            residue = rep[:, 1:1 + L, :]
            out.append(residue.float().cpu().numpy().astype(np.float32))
    arr = np.concatenate(out, axis=0)
    np.save(cache, arr)
    del model
    torch.cuda.empty_cache()
    return arr


# ------------------ model ------------------

class TransformerCrossAttn(pl.LightningModule):
    """Token- or RNA-FM- initialized cross-attn for siRNA↔mRNA duplex.

    Scratch mode: siRNA(19) / mRNA(57) token ids -> nn.Embedding(VOCAB, d) + PosEmbedding
    RNAFM  mode : (19, 640) / (57, 640) -> Linear(640, d) + PosEmbedding
    """
    def __init__(self, mode, d_model=D_MODEL, n_head=N_HEAD,
                 attn_dropout=ATTN_DROPOUT, head_hidden=HEAD_HIDDEN,
                 head_dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        assert mode in ('scratch', 'rnafm')
        self.save_hyperparameters()

        if mode == 'scratch':
            self.tok_sirna = tnn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
            self.tok_mrna = tnn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
        else:
            self.proj_sirna = tnn.Linear(640, d_model)
            self.proj_mrna = tnn.Linear(640, d_model)

        self.pos_sirna = tnn.Embedding(SIRNA_LEN, d_model)
        self.pos_mrna = tnn.Embedding(MRNA_LEN, d_model)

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

        # position indices (registered as buffer)
        self.register_buffer('pos_sirna_idx', torch.arange(SIRNA_LEN))
        self.register_buffer('pos_mrna_idx', torch.arange(MRNA_LEN))

    def _embed(self, x_sirna, x_mrna):
        if self.hparams.mode == 'scratch':
            # x_sirna: (B, 19) long; x_mrna: (B, 57) long
            q = self.tok_sirna(x_sirna) + self.pos_sirna(self.pos_sirna_idx)
            kv = self.tok_mrna(x_mrna) + self.pos_mrna(self.pos_mrna_idx)
        else:
            # x_sirna: (B, 19, 640); x_mrna: (B, 57, 640)
            q = self.proj_sirna(x_sirna) + self.pos_sirna(self.pos_sirna_idx)
            kv = self.proj_mrna(x_mrna) + self.pos_mrna(self.pos_mrna_idx)
        return q, kv

    def forward(self, x_sirna, x_mrna, mrna_pad_mask=None):
        q, kv = self._embed(x_sirna, x_mrna)
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=mrna_pad_mask)
        h = self.norm(attn_out + q)
        h = h.mean(dim=1)
        return self.head(h).squeeze(-1)

    def _step(self, batch, stage):
        xs, xm, mask, y = batch
        pred = self(xs, xm, mrna_pad_mask=mask)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        xs, xm, mask, _ = batch
        return self(xs, xm, mrna_pad_mask=mask)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ------------------ run ------------------

def run_one(X_sirna, X_mrna, pad_mask, y, seed, mode,
            val_frac=0.1, test_frac=0.1):
    pl.seed_everything(seed, workers=True)
    n = len(X_sirna)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    te_idx = perm[:n_test]
    va_idx = perm[n_test:n_test + n_val]
    tr_idx = perm[n_test + n_val:]

    X_sirna_t = torch.from_numpy(X_sirna)
    X_mrna_t = torch.from_numpy(X_mrna)
    pad_mask_t = torch.from_numpy(pad_mask)
    y_t = torch.from_numpy(y.astype(np.float32))

    def to_ds(idx):
        return TensorDataset(
            X_sirna_t[idx], X_mrna_t[idx], pad_mask_t[idx], y_t[idx]
        )
    tl = DataLoader(to_ds(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(to_ds(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(to_ds(te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = TransformerCrossAttn(mode=mode)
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
        best = TransformerCrossAttn.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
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
    print(f'mode={args.mode}  seeds={SEEDS}  d_model={D_MODEL}  heads={N_HEAD}')

    df = pd.read_csv(HUESKEN_CSV)
    sirna_seqs = df['siRNA'].tolist()
    mrna_seqs = df['mRNA'].tolist()
    y = df['label'].values.astype(np.float32)
    print(f'Huesken: {len(sirna_seqs)} samples')

    mrna_tokens = tokenize(mrna_seqs, MRNA_LEN)  # (N, 57) long, X->0(pad)
    pad_mask = build_pad_mask(mrna_tokens)  # True=pad

    modes = ['scratch', 'rnafm'] if args.mode == 'both' else [args.mode]

    rows = []
    for mode in modes:
        print(f'\n[transformer_{mode}] preparing input...')
        t0 = time.time()
        if mode == 'scratch':
            X_sirna = tokenize(sirna_seqs, SIRNA_LEN)
            X_mrna = mrna_tokens
        else:
            X_sirna = encode_rnafm_pos(sirna_seqs, SIRNA_LEN)
            X_mrna = encode_rnafm_pos(mrna_seqs, MRNA_LEN)
        print(f'  X_sirna {X_sirna.shape}  X_mrna {X_mrna.shape}  '
              f'prep time: {time.time() - t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X_sirna, X_mrna, pad_mask, y, seed, mode=mode)
            r['encoder'] = f'transformer_{mode}'
            rows.append(r)
            print(f"  transformer_{mode:8s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_6b_transformer'
    out = REPO_ROOT / f'metrics_transformer_{args.mode}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (Stage 5.6b) ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if set(df_out['encoder']) >= {'transformer_scratch', 'transformer_rnafm'}:
        from scipy.stats import ttest_rel
        sc = df_out[df_out.encoder == 'transformer_scratch'].sort_values('seed')['pearson_r'].values
        rf = df_out[df_out.encoder == 'transformer_rnafm'].sort_values('seed')['pearson_r'].values
        _, p = ttest_rel(rf, sc)
        print(f'\nPaired t-test (transformer_rnafm - transformer_scratch): '
              f'delta={(rf-sc).mean():+.4f}  p={p:.4f}')

    # Cross-reference to Stage 5
    print('\nCross-reference:')
    s5 = REPO_ROOT / 'metrics_all.csv'
    if s5.exists():
        d = pd.read_csv(s5)
        for e in ['onehot_cnn', 'rnafm_seq']:
            v = d[d.encoder == e]['pearson_r'].mean()
            print(f'  Stage 5 {e:15s}  {v:.4f}')


if __name__ == '__main__':
    main()
