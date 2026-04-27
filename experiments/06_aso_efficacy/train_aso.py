"""
Stage 6 - ASO efficacy regression with chemical modification + cell context.

데이터: ASOptimizer experiments_with_smiles.csv (36,890 rows, 22 target genes, 24 cells, 1564 Chem patterns).
Target: Inhibition(%) (clipped to [-50, 100]).

Encoders:
  - Sequence (16-20 nt, padded to 20): one-hot or RNA-FM
  - Chemical_Pattern (M/C/d/O/L tokens, length matches sequence): one-hot per position
  - Cell_line: Embedding(24, 16)
  - Target_gene: Embedding(22, 16)
  - Transfection: Embedding(8, 8)

Architecture:
  per-position concat(seq, chem_pattern) -> 1D CNN -> global pool
  + cat embeds concat
  -> MLP -> scalar

Splits:
  random / unseen_isis / unseen_target_gene / unseen_cell_line

가설:
  H1 random Pearson r >= 0.50 (single-modal seq+chem 으로 충분)
  H2 unseen_target_gene 에서 r 가 random 대비 -0.15 이상 하락 (Stage 4 generalization 패턴)
  H3 chemical_pattern 추가가 sequence-only 대비 +0.03 이상 (modification 정보 가치)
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
ASO_CSV = Path('D:/Code/Drug_effect_analysis/data/aso/experiments_with_smiles.csv')

SEEDS = [1, 2, 3]
BATCH_SIZE = 256
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10
EARLY_STOP_MIN_DELTA = 1e-3
LR = 1e-3

MAX_LEN = 20  # pad/truncate sequences and chemical patterns

NT_VOCAB = {'<pad>': 0, 'A': 1, 'C': 2, 'G': 3, 'T': 4, 'U': 4, 'N': 5}
NT_VOCAB_SIZE = 6
PATTERN_VOCAB = {'<pad>': 0, 'd': 1, 'M': 2, 'C': 3, 'L': 4, 'O': 5}
PATTERN_VOCAB_SIZE = 6

INHIB_CLIP_LOW = -50.0
INHIB_CLIP_HIGH = 100.0


# ---------------------- data prep ----------------------

def encode_seq(seq, vocab, max_len=MAX_LEN):
    arr = np.zeros(max_len, dtype=np.int64)
    for i, c in enumerate(seq[:max_len]):
        arr[i] = vocab.get(c, 0)
    return arr


def onehot_from_ids(ids, vocab_size):
    """ids: (..., L) -> (..., L, vocab_size) one-hot."""
    oh = np.zeros((*ids.shape, vocab_size), dtype=np.float32)
    np.put_along_axis(oh, ids[..., None], 1.0, axis=-1)
    # pad token (id 0) -> all zeros (avoid one-hot at idx 0 representing 'pad' as a class)
    oh[..., 0] = 0.0
    return oh


def build_categorical_index(values):
    """Return dict {value: id}, id 0 = unknown. Force str to handle mixed-type NaN."""
    uniq = sorted({str(v) for v in values})
    return {v: i + 1 for i, v in enumerate(uniq)}, len(uniq) + 1


def load_and_prepare():
    df = pd.read_csv(ASO_CSV, low_memory=False)
    df = df.dropna(subset=['Inhibition(%)', 'Sequence', 'Chemical_Pattern']).copy()
    # drop seq != pattern length cases (rare)
    df['seq_l'] = df['Sequence'].str.len()
    df['pat_l'] = df['Chemical_Pattern'].str.len()
    df = df[df['seq_l'] == df['pat_l']].copy()
    df = df[df['seq_l'] <= MAX_LEN].copy()
    # clip inhibition
    df['Inhibition(%)'] = df['Inhibition(%)'].clip(INHIB_CLIP_LOW, INHIB_CLIP_HIGH)
    df = df.reset_index(drop=True)
    return df


def encode_features(df):
    """Static encoding (split-independent). Returns dict with seq/pat one-hot + raw category strings."""
    seq_ids = np.stack([encode_seq(s, NT_VOCAB) for s in df['Sequence']])
    pat_ids = np.stack([encode_seq(p, PATTERN_VOCAB) for p in df['Chemical_Pattern']])

    seq_oh = onehot_from_ids(seq_ids, NT_VOCAB_SIZE)      # (N, 20, 6)
    pat_oh = onehot_from_ids(pat_ids, PATTERN_VOCAB_SIZE) # (N, 20, 6)
    pad_mask = (seq_ids == 0)

    y = df['Inhibition(%)'].values.astype(np.float32)

    return dict(
        seq_oh=seq_oh, pat_oh=pat_oh, pad_mask=pad_mask, y=y,
        cell_str=np.array([str(v) for v in df['Cell_line']]),
        target_str=np.array([str(v) for v in df['Target_gene']]),
        transf_str=np.array([str(v) for v in df['Transfection']]),
        meta_isis=df['ISIS'].values, meta_target=df['Target_gene'].values,
        meta_cell=df['Cell_line'].values,
    )


def encode_categoricals_train_only(features, train_idx):
    """Build categorical id maps from TRAIN ONLY. Held-out values get id=0 (unknown).
    이 fix 가 unseen_target_gene/unseen_cell_line OOD 평가의 mean collapse 와
    random-init embedding noise 를 차단."""
    train_cells = features['cell_str'][train_idx]
    train_targets = features['target_str'][train_idx]
    train_transf = features['transf_str'][train_idx]

    cell_idx, n_cells = build_categorical_index(train_cells)
    target_idx, n_targets = build_categorical_index(train_targets)
    transf_idx, n_transf = build_categorical_index(train_transf)

    cell_ids = np.array([cell_idx.get(v, 0) for v in features['cell_str']], dtype=np.int64)
    target_ids = np.array([target_idx.get(v, 0) for v in features['target_str']], dtype=np.int64)
    transf_ids = np.array([transf_idx.get(v, 0) for v in features['transf_str']], dtype=np.int64)

    return dict(
        cell_ids=cell_ids, target_ids=target_ids, transf_ids=transf_ids,
        n_cells=n_cells, n_targets=n_targets, n_transf=n_transf,
    )


# ---------------------- splits ----------------------

def split_indices(features, split_type, seed, val_frac=0.1, test_frac=0.1):
    rng = np.random.default_rng(seed)
    n = len(features['y'])

    if split_type == 'random':
        perm = rng.permutation(n)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        return perm[n_test + n_val:], perm[n_test:n_test + n_val], perm[:n_test]

    if split_type == 'unseen_isis':
        groups = features['meta_isis']
    elif split_type == 'unseen_target_gene':
        groups = features['meta_target']
    elif split_type == 'unseen_cell_line':
        groups = features['meta_cell']
    else:
        raise ValueError(split_type)

    uniq = np.array(sorted({str(v) for v in groups}))
    rng.shuffle(uniq)
    groups = np.array([str(v) for v in groups])
    n_unique = len(uniq)
    n_test_g = max(1, int(n_unique * test_frac))
    n_val_g = max(1, int(n_unique * val_frac))
    test_g = set(uniq[:n_test_g])
    val_g = set(uniq[n_test_g:n_test_g + n_val_g])
    train_g = set(uniq[n_test_g + n_val_g:])

    test_idx = np.where(np.isin(groups, list(test_g)))[0]
    val_idx = np.where(np.isin(groups, list(val_g)))[0]
    train_idx = np.where(np.isin(groups, list(train_g)))[0]
    return train_idx, val_idx, test_idx


# ---------------------- model ----------------------

class ASOEfficacyModel(pl.LightningModule):
    def __init__(self, n_cells, n_targets, n_transf,
                 cnn_channels=(128, 64), kernel_size=3,
                 cat_emb_dim=16, head_dims=(256, 128),
                 dropout=0.2, lr=LR, use_chem_pattern=True):
        super().__init__()
        self.save_hyperparameters()
        in_ch = NT_VOCAB_SIZE + (PATTERN_VOCAB_SIZE if use_chem_pattern else 0)
        layers = []
        c_in = in_ch
        for c_out in cnn_channels:
            layers += [tnn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       tnn.ReLU(), tnn.Dropout(dropout)]
            c_in = c_out
        layers += [tnn.AdaptiveAvgPool1d(1), tnn.Flatten()]
        self.seq_cnn = tnn.Sequential(*layers)
        seq_out_dim = c_in

        # padding_idx=0 -> idx 0 is "unknown" (held-out at OOD); zero vector contribution
        self.cell_emb = tnn.Embedding(n_cells, cat_emb_dim, padding_idx=0)
        self.target_emb = tnn.Embedding(n_targets, cat_emb_dim, padding_idx=0)
        self.transf_emb = tnn.Embedding(n_transf, cat_emb_dim // 2, padding_idx=0)
        with torch.no_grad():
            self.cell_emb.weight[0].zero_()
            self.target_emb.weight[0].zero_()
            self.transf_emb.weight[0].zero_()

        head_in = seq_out_dim + 2 * cat_emb_dim + cat_emb_dim // 2
        head_layers = []
        d = head_in
        for hd in head_dims:
            head_layers += [tnn.Linear(d, hd), tnn.ReLU(), tnn.Dropout(dropout)]
            d = hd
        head_layers.append(tnn.Linear(d, 1))
        self.head = tnn.Sequential(*head_layers)

        self.loss_fn = tnn.MSELoss()

    def forward(self, seq_oh, pat_oh, cell_ids, target_ids, transf_ids):
        if self.hparams.use_chem_pattern:
            x = torch.cat([seq_oh, pat_oh], dim=-1)  # (B, L, vocab+vocab)
        else:
            x = seq_oh
        x = x.transpose(1, 2)                         # (B, C, L)
        h_seq = self.seq_cnn(x)                       # (B, c_out)
        h_cell = self.cell_emb(cell_ids)
        h_target = self.target_emb(target_ids)
        h_transf = self.transf_emb(transf_ids)
        h = torch.cat([h_seq, h_cell, h_target, h_transf], dim=-1)
        return self.head(h).squeeze(-1)

    def _step(self, batch, stage):
        seq_oh, pat_oh, cell, target, transf, y = batch
        pred = self(seq_oh, pat_oh, cell, target, transf)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        seq_oh, pat_oh, cell, target, transf, _ = batch
        return self(seq_oh, pat_oh, cell, target, transf)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ---------------------- run ----------------------

def make_dataset(features, cat, idx):
    return TensorDataset(
        torch.from_numpy(features['seq_oh'][idx]),
        torch.from_numpy(features['pat_oh'][idx]),
        torch.from_numpy(cat['cell_ids'][idx]),
        torch.from_numpy(cat['target_ids'][idx]),
        torch.from_numpy(cat['transf_ids'][idx]),
        torch.from_numpy(features['y'][idx]),
    )


def run_one(features, split_type, seed, use_chem_pattern):
    pl.seed_everything(seed, workers=True)
    tr_idx, va_idx, te_idx = split_indices(features, split_type, seed)
    if len(tr_idx) == 0 or len(va_idx) == 0 or len(te_idx) == 0:
        return None
    cat = encode_categoricals_train_only(features, tr_idx)
    n_test_cell_unk = int((cat['cell_ids'][te_idx] == 0).sum())
    n_test_target_unk = int((cat['target_ids'][te_idx] == 0).sum())
    tl = DataLoader(make_dataset(features, cat, tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(make_dataset(features, cat, va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(make_dataset(features, cat, te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = ASOEfficacyModel(
        n_cells=cat['n_cells'], n_targets=cat['n_targets'],
        n_transf=cat['n_transf'], use_chem_pattern=use_chem_pattern,
    )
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
        best = ASOEfficacyModel.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, ttl)
        y_pred = torch.cat(preds).float().cpu().numpy()

    y_true = features['y'][te_idx]
    r, _ = pearsonr(y_true, y_pred)
    sp, _ = spearmanr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    pred_std = float(np.std(y_pred))
    true_std = float(np.std(y_true))
    collapse_ratio = pred_std / max(true_std, 1e-6)

    return dict(
        split=split_type, seed=seed, use_chem_pattern=use_chem_pattern,
        pearson_r=r, spearman_r=sp, mae=mae, rmse=rmse,
        pred_std=pred_std, true_std=true_std, collapse_ratio=collapse_ratio,
        n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
        n_test_cell_unk=n_test_cell_unk, n_test_target_unk=n_test_target_unk,
        epochs_run=epochs_run, train_time=train_time,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['random', 'unseen_isis', 'unseen_target_gene', 'unseen_cell_line', 'all'],
                    default='all')
    ap.add_argument('--no_chem', action='store_true', help='also run without chemical pattern (ablation)')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'split={args.split}  seeds={SEEDS}')

    df = load_and_prepare()
    print(f'data: {len(df)} rows, {df["Target_gene"].nunique()} genes, '
          f'{df["Cell_line"].nunique()} cells, {df["ISIS"].nunique()} ISIS, '
          f'Inhibition mean={df["Inhibition(%)"].mean():.1f} std={df["Inhibition(%)"].std():.1f}')
    feats = encode_features(df)

    splits = (['random', 'unseen_isis', 'unseen_target_gene', 'unseen_cell_line']
              if args.split == 'all' else [args.split])
    use_chem_options = [True, False] if args.no_chem else [True]

    rows = []
    for split in splits:
        for use_chem in use_chem_options:
            print(f'\n=== split={split}  use_chem_pattern={use_chem} ===')
            for seed in SEEDS:
                r = run_one(feats, split, seed, use_chem)
                if r is None:
                    print(f'  seed={seed}  SKIP (empty split)')
                    continue
                rows.append(r)
                print(f"  seed={seed}  n_tr={r['n_train']}  n_te={r['n_test']}  "
                      f"r={r['pearson_r']:.4f}  Sp={r['spearman_r']:.4f}  "
                      f"RMSE={r['rmse']:.2f}  collapse={r['collapse_ratio']:.2f}  "
                      f"unk_cell={r['n_test_cell_unk']} unk_tgt={r['n_test_target_unk']}  "
                      f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage6_aso_efficacy'
    out = REPO_ROOT / f'metrics_{args.split}{"_ablation" if args.no_chem else ""}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary ===')
    g = df_out.groupby(['split', 'use_chem_pattern'])[['pearson_r', 'rmse']].agg(['mean', 'std']).round(4)
    print(g)

    if args.split == 'all':
        print('\n=== Generalization gap (vs random) ===')
        rmean = df_out[(df_out.split == 'random') & (df_out.use_chem_pattern == True)]['pearson_r'].mean()
        for sp in ['unseen_isis', 'unseen_target_gene', 'unseen_cell_line']:
            sub = df_out[(df_out.split == sp) & (df_out.use_chem_pattern == True)]
            if len(sub):
                m = sub['pearson_r'].mean()
                print(f'  {sp:24s}  r={m:.4f}  Δ={m-rmean:+.4f}')


if __name__ == '__main__':
    main()
