"""
Stage 5.6c - Base-pair aligned per-position fusion (user 제안).

지금까지의 흐름:
  Stage 5.6b cross-attn: siRNA(Q) <-> mRNA(K,V) — mRNA 가 reference pool
  User 제안: 각 siRNA 위치 j 에 짝(pair)되는 mRNA 위치 37-j 임베딩도 같이 넣어
             per-position 입력을 두 sequence 정보가 동시에 담긴 것으로.

생물학 확인 (Hu.csv):
  mRNA 57nt 은 [0..18: 5' flank | 19..37: target | 38..56: 3' flank] 구조.
  siRNA 19nt 은 target 의 reverse-complement (antisense).
  Base-pairing: siRNA[j] <-> mRNA[37-j].

Design:
  X_sirna_emb: (19, 640) — RNA-FM 독립 forward
  X_mrna_pair: (19, 640) — mRNA 임베딩에서 pos 37->19 (reversed) 추출
  h = Linear_s(s) + Linear_m(m_pair) + PosEnc  -> (19, d_model)
  -> TransformerEncoderLayer (self-attn, d=128, 4 head)
  -> mean pool
  -> MLP -> scalar

두 모드:
  fused_scratch: siRNA/mRNA token Embedding 각각, 덧셈 fusion
  fused_rnafm : RNA-FM 임베딩 projection 각각, 덧셈 fusion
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
ATTN_DROPOUT = 0.1
HEAD_DROPOUT = 0.3
HEAD_HIDDEN = 128
N_LAYERS = 1  # single transformer encoder layer

TOKEN_VOCAB = {'<pad>': 0, 'A': 1, 'C': 2, 'G': 3, 'U': 4, 'N': 5, 'X': 0}
VOCAB_SIZE = 6
SIRNA_LEN = 19
MRNA_LEN = 57
TARGET_START = 19          # mRNA[19..37] is target region
TARGET_END = 38            # exclusive
PAIR_LEN = 19              # == SIRNA_LEN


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


def extract_paired_mrna(mrna_arr):
    """mrna_arr: (N, 57, *) -> paired: (N, 19, *) with positions 37, 36, ..., 19
    (reversed target region for base-pair alignment with siRNA)."""
    # target region (5'->3'): positions TARGET_START..TARGET_END-1
    # reverse for pairing: siRNA[j] <-> mRNA[TARGET_END-1-j]
    target = mrna_arr[:, TARGET_START:TARGET_END]  # (N, 19, *)
    paired = target[:, ::-1].copy()                # (N, 19, *) reversed
    return paired


# ------------------ verify base-pair alignment (sanity) ------------------

def verify_pairing(df, n_check=20):
    """Print a few rows' siRNA vs reversed target, complement check."""
    comp = {'A': 'U', 'U': 'A', 'C': 'G', 'G': 'C', 'N': 'N', 'X': 'X'}
    ok = 0
    for i in range(min(n_check, len(df))):
        sirna = df['siRNA'].iloc[i]
        mrna = df['mRNA'].iloc[i]
        target = mrna[TARGET_START:TARGET_END]  # 5'->3'
        target_rev = target[::-1]               # 3'->5', for base-pair with siRNA 5'->3'
        matches = sum(1 for a, b in zip(sirna, target_rev) if comp.get(a, 'X') == b)
        if matches >= 17:  # allow a few mismatches (wobbles etc.)
            ok += 1
    return ok, n_check


# ------------------ model ------------------

class FusedTransformer(pl.LightningModule):
    def __init__(self, mode, d_model=D_MODEL, n_head=N_HEAD, ffn_dim=FFN_DIM,
                 n_layers=N_LAYERS, attn_dropout=ATTN_DROPOUT,
                 head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        assert mode in ('scratch', 'rnafm')
        self.save_hyperparameters()

        if mode == 'scratch':
            self.tok_sirna = tnn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
            self.tok_mrna = tnn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
        else:
            self.proj_sirna = tnn.Linear(640, d_model)
            self.proj_mrna = tnn.Linear(640, d_model)

        self.pos = tnn.Embedding(SIRNA_LEN, d_model)
        self.register_buffer('pos_idx', torch.arange(SIRNA_LEN))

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

    def _embed(self, x_sirna, x_mpair):
        if self.hparams.mode == 'scratch':
            h = self.tok_sirna(x_sirna) + self.tok_mrna(x_mpair) + self.pos(self.pos_idx)
        else:
            h = self.proj_sirna(x_sirna) + self.proj_mrna(x_mpair) + self.pos(self.pos_idx)
        return h

    def forward(self, x_sirna, x_mpair):
        h = self._embed(x_sirna, x_mpair)       # (B, 19, d)
        h = self.encoder(h)                      # self-attn, 19-length
        h = self.norm(h)
        h = h.mean(dim=1)
        return self.head(h).squeeze(-1)

    def _step(self, batch, stage):
        xs, xm, y = batch
        pred = self(xs, xm)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        xs, xm, _ = batch
        return self(xs, xm)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ------------------ run ------------------

def run_one(X_sirna, X_mpair, y, seed, mode, val_frac=0.1, test_frac=0.1):
    pl.seed_everything(seed, workers=True)
    n = len(X_sirna)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    te_idx = perm[:n_test]
    va_idx = perm[n_test:n_test + n_val]
    tr_idx = perm[n_test + n_val:]

    Xs = torch.from_numpy(X_sirna)
    Xm = torch.from_numpy(X_mpair)
    y_t = torch.from_numpy(y.astype(np.float32))

    def to_ds(idx):
        return TensorDataset(Xs[idx], Xm[idx], y_t[idx])
    tl = DataLoader(to_ds(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(to_ds(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(to_ds(te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = FusedTransformer(mode=mode)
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
        best = FusedTransformer.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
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
    print(f'mode={args.mode}  seeds={SEEDS}  d_model={D_MODEL}  heads={N_HEAD}  layers={N_LAYERS}')

    df = pd.read_csv(HUESKEN_CSV)
    sirna_seqs = df['siRNA'].tolist()
    mrna_seqs = df['mRNA'].tolist()
    y = df['label'].values.astype(np.float32)
    print(f'Huesken: {len(sirna_seqs)} samples')

    # sanity: base-pair alignment
    ok, total = verify_pairing(df, n_check=30)
    print(f'Base-pair check: {ok}/{total} rows have >=17/19 complementary matches '
          f'between siRNA and reversed target region [mRNA pos {TARGET_START}..{TARGET_END - 1}]')

    modes = ['scratch', 'rnafm'] if args.mode == 'both' else [args.mode]

    rows = []
    for mode in modes:
        print(f'\n[fused_{mode}] preparing input...')
        t0 = time.time()
        if mode == 'scratch':
            X_sirna = tokenize(sirna_seqs, SIRNA_LEN)                    # (N, 19)
            mrna_tok = tokenize(mrna_seqs, MRNA_LEN)                     # (N, 57)
            X_mpair = extract_paired_mrna(mrna_tok)                      # (N, 19)
        else:
            X_sirna = encode_rnafm_pos(sirna_seqs, SIRNA_LEN)            # (N, 19, 640)
            mrna_rep = encode_rnafm_pos(mrna_seqs, MRNA_LEN)             # (N, 57, 640)
            X_mpair = extract_paired_mrna(mrna_rep)                      # (N, 19, 640)
        print(f'  X_sirna {X_sirna.shape}  X_mpair {X_mpair.shape}  prep: {time.time()-t0:.1f}s')
        for seed in SEEDS:
            r = run_one(X_sirna, X_mpair, y, seed, mode=mode)
            r['encoder'] = f'fused_{mode}'
            rows.append(r)
            print(f"  fused_{mode:8s} seed={seed}  r={r['pearson_r']:.4f}  "
                  f"Sp={r['spearman_r']:.4f}  RMSE={r['rmse']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage5_6c_fused'
    out = REPO_ROOT / f'metrics_fused_{args.mode}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (Stage 5.6c) ===')
    g = df_out.groupby('encoder')[['pearson_r', 'spearman_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if set(df_out['encoder']) >= {'fused_scratch', 'fused_rnafm'}:
        from scipy.stats import ttest_rel
        sc = df_out[df_out.encoder == 'fused_scratch'].sort_values('seed')['pearson_r'].values
        rf = df_out[df_out.encoder == 'fused_rnafm'].sort_values('seed')['pearson_r'].values
        _, p = ttest_rel(rf, sc)
        print(f'\nPaired t-test (fused_rnafm - fused_scratch): '
              f'delta={(rf-sc).mean():+.4f}  p={p:.4f}')

    # cross-reference
    print('\nCross-reference (Pearson r mean):')
    s5 = REPO_ROOT / 'metrics_all.csv'
    if s5.exists():
        d = pd.read_csv(s5)
        for e in ['onehot_cnn', 'rnafm_seq']:
            v = d[d.encoder == e]['pearson_r'].mean()
            print(f'  Stage 5    {e:20s}  {v:.4f}')
    s56b = REPO_ROOT / 'metrics_transformer_both.csv'
    if s56b.exists():
        d = pd.read_csv(s56b)
        for e in ['transformer_scratch', 'transformer_rnafm']:
            v = d[d.encoder == e]['pearson_r'].mean()
            print(f'  Stage 5.6b {e:20s}  {v:.4f}')


if __name__ == '__main__':
    main()
