"""
Stage 6.5 - ASO efficacy with RNA-FM sequence encoder (Stage 6 v2 fix 유지).

비교 design:
  - seq_encoder=onehot: Stage 6 v2 baseline (1-hot 4 + chem 5 per-pos -> CNN)
  - seq_encoder=rnafm : RNA-FM 640 per-pos + chem 5 per-pos -> CNN

ASO 는 DNA (ACGT) 서열, RNA-FM 은 RNA (ACGU) 입력 → T→U 변환.
RNA-FM 임베딩은 36k 한 번 forward 후 cache.

핵심 question: Stage 5 에서 막힌 RNA-FM 의 capacity gate 가 36k 데이터에서 풀리는가?
  - In-dist (random/unseen_isis) 에서 RNA-FM 이 onehot 대비 향상?
  - OOD (unseen_target/cell, gap -0.48/-0.31) 에서 RNA-FM 이 일반화 도와줌?

Stage 6 v2 fix 그대로 유지 (train-only categorical encoding, padding_idx=0).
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

# reuse Stage 6 v2 module
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_aso as ta

REPO_ROOT = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [1, 2, 3]
MAX_LEN = 20
BATCH_SIZE = 256
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10
LR = 1e-3


def encode_rnafm_aso(sequences, device='cuda', batch_size=256):
    """ASO DNA 서열을 RNA-FM per-position 임베딩으로. (N, 20, 640).
    T→U 변환, 짧은 서열은 padding (zero vector).
    """
    import fm
    cache_key = hashlib.md5('|'.join(sequences).encode()).hexdigest()[:16]
    cache_file = CACHE_DIR / f'rnafm_aso_{cache_key}.npy'
    if cache_file.exists():
        return np.load(cache_file)

    print(f'[RNA-FM] encoding {len(sequences)} ASO sequences (one-time, cached)...')
    model, alphabet = fm.pretrained.rna_fm_t12()
    model = model.to(device).eval()
    bc = alphabet.get_batch_converter()

    n = len(sequences)
    out = np.zeros((n, MAX_LEN, 640), dtype=np.float32)

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch_seqs = sequences[i:i + batch_size]
            # DNA -> RNA, pad shorter ones (RNA-FM tokenizer handles variable length)
            cleaned = [s.replace('T', 'U') for s in batch_seqs]
            batch = [(f's{j}', s) for j, s in enumerate(cleaned)]
            _, _, tokens = bc(batch)
            tokens = tokens.to(device)
            rep = model(tokens, repr_layers=[12])['representations'][12]  # (B, L+2, 640)
            # 각 row 에 대해 실제 길이만큼 추출, MAX_LEN 까지 zero padding
            for j, s in enumerate(cleaned):
                L = len(s)
                # tokens layout: <cls>, residues (L), <eos>, <pad>...
                end = min(L, MAX_LEN)
                out[i + j, :end] = rep[j, 1:1 + end].float().cpu().numpy().astype(np.float32)
    np.save(cache_file, out)
    del model
    torch.cuda.empty_cache()
    print(f'[RNA-FM] cached -> {cache_file.name}  shape={out.shape}')
    return out


# ------------------ model ------------------

class ASOEfficacyRNAFM(pl.LightningModule):
    """RNA-FM (640) per-pos + (옵션) chem pattern (5) per-pos -> 1D CNN -> + cat embeds -> head."""
    def __init__(self, n_cells, n_targets, n_transf,
                 use_chem_pattern=True,
                 cnn_channels=(256, 128), kernel_size=3,
                 cat_emb_dim=16, head_dims=(256, 128),
                 dropout=0.2, lr=LR):
        super().__init__()
        self.save_hyperparameters()
        # input channels: RNA-FM 640 + (chem 5 if used)
        in_ch = 640 + (ta.PATTERN_VOCAB_SIZE if use_chem_pattern else 0)
        layers = []
        c_in = in_ch
        for c_out in cnn_channels:
            layers += [tnn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       tnn.ReLU(), tnn.Dropout(dropout)]
            c_in = c_out
        layers += [tnn.AdaptiveAvgPool1d(1), tnn.Flatten()]
        self.seq_cnn = tnn.Sequential(*layers)
        seq_out_dim = c_in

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

    def forward(self, seq_emb, pat_oh, cell_ids, target_ids, transf_ids):
        if self.hparams.use_chem_pattern:
            x = torch.cat([seq_emb, pat_oh], dim=-1)  # (B, L, 640+5)
        else:
            x = seq_emb
        x = x.transpose(1, 2)
        h_seq = self.seq_cnn(x)
        h_cell = self.cell_emb(cell_ids)
        h_target = self.target_emb(target_ids)
        h_transf = self.transf_emb(transf_ids)
        h = torch.cat([h_seq, h_cell, h_target, h_transf], dim=-1)
        return self.head(h).squeeze(-1)

    def _step(self, batch, stage):
        seq_emb, pat_oh, cell, target, transf, y = batch
        pred = self(seq_emb, pat_oh, cell, target, transf)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        seq_emb, pat_oh, cell, target, transf, _ = batch
        return self(seq_emb, pat_oh, cell, target, transf)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ------------------ run ------------------

def make_dataset(features, cat, seq_emb, idx):
    return TensorDataset(
        torch.from_numpy(seq_emb[idx]),
        torch.from_numpy(features['pat_oh'][idx]),
        torch.from_numpy(cat['cell_ids'][idx]),
        torch.from_numpy(cat['target_ids'][idx]),
        torch.from_numpy(cat['transf_ids'][idx]),
        torch.from_numpy(features['y'][idx]),
    )


def run_one(features, seq_emb, split_type, seed, use_chem_pattern):
    pl.seed_everything(seed, workers=True)
    tr_idx, va_idx, te_idx = ta.split_indices(features, split_type, seed)
    if len(tr_idx) == 0 or len(va_idx) == 0 or len(te_idx) == 0:
        return None
    cat = ta.encode_categoricals_train_only(features, tr_idx)
    n_test_cell_unk = int((cat['cell_ids'][te_idx] == 0).sum())
    n_test_target_unk = int((cat['target_ids'][te_idx] == 0).sum())

    tl = DataLoader(make_dataset(features, cat, seq_emb, tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(make_dataset(features, cat, seq_emb, va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(make_dataset(features, cat, seq_emb, te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = ASOEfficacyRNAFM(
        n_cells=cat['n_cells'], n_targets=cat['n_targets'],
        n_transf=cat['n_transf'], use_chem_pattern=use_chem_pattern,
    )
    with tempfile.TemporaryDirectory() as ckpt_dir:
        es = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE, mode='min', min_delta=1e-3)
        ck = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min', save_top_k=1, filename='best')
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=MAX_EPOCHS,
                             enable_progress_bar=False, enable_model_summary=False,
                             logger=False, deterministic=True, callbacks=[es, ck])
        t0 = time.time()
        trainer.fit(model, tl, vl)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = ASOEfficacyRNAFM.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, ttl)
        y_pred = torch.cat(preds).float().cpu().numpy()

    y_true = features['y'][te_idx]
    r, _ = pearsonr(y_true, y_pred)
    sp, _ = spearmanr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    pred_std = float(np.std(y_pred))
    true_std = float(np.std(y_true))
    return dict(
        split=split_type, seed=seed, use_chem_pattern=use_chem_pattern,
        pearson_r=r, spearman_r=sp, mae=mae, rmse=rmse,
        pred_std=pred_std, true_std=true_std,
        collapse_ratio=pred_std / max(true_std, 1e-6),
        n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
        n_test_cell_unk=n_test_cell_unk, n_test_target_unk=n_test_target_unk,
        epochs_run=epochs_run, train_time=train_time,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['random', 'unseen_isis', 'unseen_target_gene', 'unseen_cell_line', 'all'],
                    default='all')
    ap.add_argument('--no_chem', action='store_true')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'split={args.split}  seeds={SEEDS}  encoder=RNA-FM (640d per-pos)')

    df = ta.load_and_prepare()
    print(f'data: {len(df)} rows, {df["Target_gene"].nunique()} genes, '
          f'{df["Cell_line"].nunique()} cells, {df["ISIS"].nunique()} ISIS')

    features = ta.encode_features(df)

    # RNA-FM 임베딩 — 한 번만, 캐시
    seq_emb = encode_rnafm_aso(df['Sequence'].tolist())
    print(f'seq_emb shape: {seq_emb.shape}')

    splits = (['random', 'unseen_isis', 'unseen_target_gene', 'unseen_cell_line']
              if args.split == 'all' else [args.split])
    use_chem_options = [True, False] if args.no_chem else [True]

    rows = []
    for split in splits:
        for use_chem in use_chem_options:
            print(f'\n=== split={split}  use_chem_pattern={use_chem} ===')
            for seed in SEEDS:
                r = run_one(features, seq_emb, split, seed, use_chem)
                if r is None:
                    print(f'  seed={seed}  SKIP (empty split)')
                    continue
                rows.append(r)
                print(f"  seed={seed}  n_tr={r['n_train']}  n_te={r['n_test']}  "
                      f"r={r['pearson_r']:.4f}  RMSE={r['rmse']:.2f}  "
                      f"collapse={r['collapse_ratio']:.2f}  "
                      f"unk_cell={r['n_test_cell_unk']} unk_tgt={r['n_test_target_unk']}  "
                      f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage6_5_rnafm'
    out = REPO_ROOT / f'metrics_rnafm_{args.split}{"_ablation" if args.no_chem else ""}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary ===')
    g = df_out.groupby(['split', 'use_chem_pattern'])[['pearson_r', 'collapse_ratio']].agg(['mean', 'std']).round(4)
    print(g)

    # Cross-reference v2 onehot
    print('\n=== Cross-reference Stage 6 v2 onehot (use_chem=True) ===')
    s6_path = REPO_ROOT / 'metrics_all_ablation.csv'
    if s6_path.exists():
        d6 = pd.read_csv(s6_path)
        d6_t = d6[d6.use_chem_pattern == True]
        for sp in df_out['split'].unique():
            v2 = d6_t[d6_t.split == sp]['pearson_r'].mean() if (d6_t.split == sp).any() else None
            v65_t = df_out[(df_out.split == sp) & (df_out.use_chem_pattern == True)]
            if v65_t.empty or v2 is None:
                continue
            v65 = v65_t['pearson_r'].mean()
            print(f'  {sp:24s}  v2 onehot={v2:.4f}  v6.5 RNA-FM={v65:.4f}  Δ={v65-v2:+.4f}')


if __name__ == '__main__':
    main()
