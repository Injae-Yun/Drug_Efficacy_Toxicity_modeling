"""Stage 7 — Cross-domain RNA inhibition multi-task.

Two RNA-targeting therapeutic datasets share an encoder:
  - Huesken siRNA   2,361 × 19 nt RNA      , knockdown %
  - ASOptimizer     34,744 × 16-20 nt + chem mod, Inhibition %

Both labels mean the same thing: "RNA target inhibition %", so no
surrogate / proxy definition is needed.

Architecture:
  Shared encoder  : RNA-FM (640) + chem pattern one-hot (6) per-position
                    -> 1D CNN (k=3, 256 -> 128) -> AdaptiveAvgPool -> 128-d
  head_siRNA      : 128         -> MLP -> 1 (MSE)
  head_ASO        : 128 + cat   -> MLP -> 1 (MSE)
                    cat = cell + target + transfection embeddings
  Joint loss      : λ_siRNA · MSE_siRNA + λ_ASO · MSE_ASO  (per-sample masking
                    by task_id; siRNA samples carry zero chem pattern + cat=0)

Per run:
  ASO split (random / unseen_isis / unseen_target_gene / unseen_cell_line)
  siRNA split (random; seed-controlled)
  Same model trained on the union of both train sets, evaluated separately.

Eval = 5 seeds × 4 ASO splits = 20 runs.

Baselines (read from existing CSVs):
  - siRNA single-task RNA-FM seq    : Stage 5 metrics_all.csv encoder='rnafm_seq' (5 seeds)
  - ASO   single-task RNA-FM + chem : Stage 6.5 metrics_rnafm_all.csv use_chem=True (3 seeds)
"""

import argparse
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
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Reuse Stage 6 ASO modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '06_aso_efficacy'))
import train_aso as ta
from train_aso_rnafm import encode_rnafm_aso, MAX_LEN

# Reuse Stage 5 siRNA module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '05_sirna_rnafm'))
import train_sirna as ts

REPO_ROOT = Path(__file__).resolve().parent
import os
SEEDS = [int(s) for s in os.environ.get('CROSSDOMAIN_SEEDS', '1,2,3,4,5').split(',')]
BATCH_SIZE = 256
MAX_EPOCHS = 80
EARLY_STOP_PATIENCE = 10
EARLY_STOP_MIN_DELTA = 1e-3
LR = 1e-3
LAMBDA_SIRNA = float(os.environ.get('LAMBDA_SIRNA', '20.0'))  # 14× data ratio + buffer
LAMBDA_ASO = float(os.environ.get('LAMBDA_ASO', '1.0'))
CHEM_VOCAB_SIZE = ta.PATTERN_VOCAB_SIZE  # 6


# ====================== siRNA preparation ======================

def load_sirna():
    """Huesken Hu.csv -> dict with seq_emb (N, 20, 640), pat_oh (N, 20, 6), y (N,).

    siRNA has no chemical modification → pat_oh is all-zero.
    siRNA is 19 nt, padded to MAX_LEN=20.
    """
    df = pd.read_csv(ts.HUESKEN_CSV)
    seqs = df['siRNA'].astype(str).str.upper().tolist()
    seqs = [s.replace('T', 'U') for s in seqs]  # ensure RNA alphabet
    y = df['y'].values.astype(np.float32)

    # RNA-FM per-position (N, 19, 640)
    seq_emb_19 = ts.encode_rnafm(seqs, seq_level=True)
    n = len(seqs)
    seq_emb = np.zeros((n, MAX_LEN, 640), dtype=np.float32)
    seq_emb[:, :19] = seq_emb_19
    pat_oh = np.zeros((n, MAX_LEN, CHEM_VOCAB_SIZE), dtype=np.float32)
    return dict(seq_emb=seq_emb, pat_oh=pat_oh, y=y)


def split_sirna(n, seed, val_frac=0.1, test_frac=0.1):
    """Random split with offset seed (so siRNA split differs from ASO split)."""
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    return perm[n_test + n_val:], perm[n_test:n_test + n_val], perm[:n_test]


# ====================== Model ======================

class CrossDomainModel(pl.LightningModule):
    """Shared CNN encoder + siRNA head + ASO head (with categorical embeddings)."""

    def __init__(self, n_cells, n_targets, n_transf,
                 cnn_channels=(256, 128), kernel_size=3,
                 cat_emb_dim=16, head_dims=(256, 128),
                 dropout=0.2, lr=LR,
                 lambda_sirna=LAMBDA_SIRNA, lambda_aso=LAMBDA_ASO):
        super().__init__()
        self.save_hyperparameters()
        in_ch = 640 + CHEM_VOCAB_SIZE  # 646
        layers = []
        c_in = in_ch
        for c_out in cnn_channels:
            layers += [tnn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       tnn.ReLU(), tnn.Dropout(dropout)]
            c_in = c_out
        layers += [tnn.AdaptiveAvgPool1d(1), tnn.Flatten()]
        self.shared_cnn = tnn.Sequential(*layers)
        seq_out_dim = c_in  # 128

        self.cell_emb = tnn.Embedding(n_cells, cat_emb_dim, padding_idx=0)
        self.target_emb = tnn.Embedding(n_targets, cat_emb_dim, padding_idx=0)
        self.transf_emb = tnn.Embedding(n_transf, cat_emb_dim // 2, padding_idx=0)
        with torch.no_grad():
            self.cell_emb.weight[0].zero_()
            self.target_emb.weight[0].zero_()
            self.transf_emb.weight[0].zero_()

        def _build_head(in_dim):
            ls = []
            d = in_dim
            for hd in head_dims:
                ls += [tnn.Linear(d, hd), tnn.ReLU(), tnn.Dropout(dropout)]
                d = hd
            ls.append(tnn.Linear(d, 1))
            return tnn.Sequential(*ls)

        self.head_siRNA = _build_head(seq_out_dim)
        aso_head_in = seq_out_dim + 2 * cat_emb_dim + cat_emb_dim // 2
        self.head_ASO = _build_head(aso_head_in)

        self.mse_none = tnn.MSELoss(reduction='none')

    def encode_seq(self, seq_emb, pat_oh):
        x = torch.cat([seq_emb, pat_oh], dim=-1).transpose(1, 2)
        return self.shared_cnn(x)

    def forward(self, seq_emb, pat_oh, cell_ids, target_ids, transf_ids, task_ids):
        h = self.encode_seq(seq_emb, pat_oh)  # (B, 128)
        is_aso = (task_ids == 1)

        pred_sirna = self.head_siRNA(h).squeeze(-1)
        h_cell = self.cell_emb(cell_ids)
        h_target = self.target_emb(target_ids)
        h_transf = self.transf_emb(transf_ids)
        h_aso = torch.cat([h, h_cell, h_target, h_transf], dim=-1)
        pred_aso = self.head_ASO(h_aso).squeeze(-1)

        return torch.where(is_aso, pred_aso, pred_sirna)

    def _step(self, batch, stage):
        seq_emb, pat_oh, cell, target, transf, y, task_ids = batch
        pred = self.forward(seq_emb, pat_oh, cell, target, transf, task_ids)
        per_loss = self.mse_none(pred, y)  # (B,)
        is_aso = (task_ids == 1)
        if (~is_aso).any():
            loss_sirna = per_loss[~is_aso].mean()
        else:
            loss_sirna = torch.tensor(0.0, device=pred.device)
        if is_aso.any():
            loss_aso = per_loss[is_aso].mean()
        else:
            loss_aso = torch.tensor(0.0, device=pred.device)
        loss = (self.hparams.lambda_sirna * loss_sirna
                + self.hparams.lambda_aso * loss_aso)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        self.log(f'{stage}_loss_sirna', loss_sirna, on_epoch=True)
        self.log(f'{stage}_loss_aso', loss_aso, on_epoch=True)
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        seq_emb, pat_oh, cell, target, transf, _, task_ids = batch
        return self.forward(seq_emb, pat_oh, cell, target, transf, task_ids)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ====================== run ======================

def _make_ds(seq_emb, pat_oh, cell, target, transf, y, task, idx):
    return TensorDataset(
        torch.from_numpy(seq_emb[idx]),
        torch.from_numpy(pat_oh[idx]),
        torch.from_numpy(cell[idx]),
        torch.from_numpy(target[idx]),
        torch.from_numpy(transf[idx]),
        torch.from_numpy(y[idx]),
        torch.from_numpy(task[idx]),
    )


def run_one(aso_features, aso_seq_emb, sirna_data, split_type, seed):
    pl.seed_everything(seed, workers=True)

    aso_tr, aso_va, aso_te = ta.split_indices(aso_features, split_type, seed)
    if not (len(aso_tr) and len(aso_va) and len(aso_te)):
        return None
    cat = ta.encode_categoricals_train_only(aso_features, aso_tr)

    n_sirna = len(sirna_data['y'])
    s_tr, s_va, s_te = split_sirna(n_sirna, seed)

    # Build unified arrays (siRNA prefix + ASO suffix)
    sirna_cell = np.zeros(n_sirna, dtype=np.int64)
    sirna_target = np.zeros(n_sirna, dtype=np.int64)
    sirna_transf = np.zeros(n_sirna, dtype=np.int64)
    sirna_task = np.zeros(n_sirna, dtype=np.int64)  # 0 = siRNA

    aso_n = len(aso_features['y'])
    aso_task = np.ones(aso_n, dtype=np.int64)  # 1 = ASO

    all_seq_emb = np.concatenate([sirna_data['seq_emb'], aso_seq_emb], axis=0)
    all_pat_oh = np.concatenate([sirna_data['pat_oh'], aso_features['pat_oh']], axis=0)
    all_cell = np.concatenate([sirna_cell, cat['cell_ids']])
    all_target = np.concatenate([sirna_target, cat['target_ids']])
    all_transf = np.concatenate([sirna_transf, cat['transf_ids']])
    all_y = np.concatenate([sirna_data['y'], aso_features['y']]).astype(np.float32)
    all_task = np.concatenate([sirna_task, aso_task])

    sirna_off = 0
    aso_off = n_sirna
    train_idx = np.concatenate([s_tr + sirna_off, aso_tr + aso_off])
    val_idx = np.concatenate([s_va + sirna_off, aso_va + aso_off])
    sirna_test_idx = s_te + sirna_off
    aso_test_idx = aso_te + aso_off

    def _ds(idx):
        return _make_ds(all_seq_emb, all_pat_oh, all_cell, all_target, all_transf,
                        all_y, all_task, idx)

    # Balanced sampler (50:50 task ratio per batch) — siRNA 14× under-represented
    # without this, encoder over-fits ASO and head_siRNA mean-collapses.
    n_sirna_train = len(s_tr)
    n_aso_train = len(aso_tr)
    sampler_weights = np.empty(len(train_idx), dtype=np.float64)
    sampler_weights[:n_sirna_train] = 1.0 / n_sirna_train
    sampler_weights[n_sirna_train:] = 1.0 / n_aso_train
    sampler = WeightedRandomSampler(
        weights=sampler_weights,
        num_samples=2 * n_aso_train,  # 2× ASO size: each task ~ASO_size per epoch
        replacement=True,
    )
    tl = DataLoader(_ds(train_idx), batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    vl = DataLoader(_ds(val_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = CrossDomainModel(
        n_cells=cat['n_cells'], n_targets=cat['n_targets'], n_transf=cat['n_transf'],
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
        best = (CrossDomainModel.load_from_checkpoint(ck.best_model_path)
                if ck.best_model_path else model)

        sirna_dl = DataLoader(_ds(sirna_test_idx), batch_size=BATCH_SIZE, shuffle=False)
        sirna_pred = torch.cat(trainer.predict(best, sirna_dl)).float().cpu().numpy()
        aso_dl = DataLoader(_ds(aso_test_idx), batch_size=BATCH_SIZE, shuffle=False)
        aso_pred = torch.cat(trainer.predict(best, aso_dl)).float().cpu().numpy()

    sirna_y_true = all_y[sirna_test_idx]
    aso_y_true = all_y[aso_test_idx]

    def _metrics(y_t, y_p, prefix):
        r, _ = pearsonr(y_t, y_p)
        sp, _ = spearmanr(y_t, y_p)
        return {
            f'{prefix}_r': float(r),
            f'{prefix}_spearman': float(sp),
            f'{prefix}_mae': float(mean_absolute_error(y_t, y_p)),
            f'{prefix}_rmse': float(np.sqrt(mean_squared_error(y_t, y_p))),
            f'{prefix}_collapse': float(np.std(y_p) / max(np.std(y_t), 1e-6)),
        }

    out = dict(
        split=split_type, seed=seed,
        n_train=len(train_idx), n_val=len(val_idx),
        n_sirna_test=len(sirna_test_idx), n_aso_test=len(aso_test_idx),
        epochs_run=epochs_run, train_time=train_time,
    )
    out.update(_metrics(sirna_y_true, sirna_pred, 'sirna'))
    out.update(_metrics(aso_y_true, aso_pred, 'aso'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['random', 'unseen_isis', 'unseen_target_gene',
                                        'unseen_cell_line', 'all'],
                    default='all')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'splits={args.split}  seeds={SEEDS}')

    # ASO data
    df = ta.load_and_prepare()
    aso_features = ta.encode_features(df)
    aso_seq_emb = encode_rnafm_aso(df['Sequence'].tolist())
    print(f'ASO data: {len(df)} rows  seq_emb {aso_seq_emb.shape}')

    # siRNA data
    sirna_data = load_sirna()
    print(f'siRNA data: {len(sirna_data["y"])} rows  seq_emb {sirna_data["seq_emb"].shape}')

    splits = (['random', 'unseen_isis', 'unseen_target_gene', 'unseen_cell_line']
              if args.split == 'all' else [args.split])

    rows = []
    for split in splits:
        print(f'\n=== ASO split={split} ===')
        for seed in SEEDS:
            r = run_one(aso_features, aso_seq_emb, sirna_data, split, seed)
            if r is None:
                print(f'  seed={seed}  SKIP')
                continue
            rows.append(r)
            print(f"  seed={seed}  sirna_r={r['sirna_r']:+.4f}  "
                  f"aso_r={r['aso_r']:+.4f}  "
                  f"collapse(s/a)={r['sirna_collapse']:.2f}/{r['aso_collapse']:.2f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage7_crossdomain'
    out = REPO_ROOT / f'metrics_crossdomain_{args.split}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (mean ± std across 5 seeds) ===')
    g = df_out.groupby('split')[['sirna_r', 'aso_r']].agg(['mean', 'std']).round(4)
    print(g)


if __name__ == '__main__':
    main()
