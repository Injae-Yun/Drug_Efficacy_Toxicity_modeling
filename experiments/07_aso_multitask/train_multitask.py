"""
Stage 7 - Multi-task ASO efficacy + toxicity proxy.

Toxicity proxy: Inhibition(%) < 10 = "ineffective ASO design" binary label (13.5% positive).
  - Severe off-target / design failure 의 공통 indicator
  - 3.9% (Inhibition<0) 는 너무 imbalance, 13.5% (Inhibition<10) 가 학습 가능 minimum

Architecture:
  Shared encoder (Stage 6.5 best: RNA-FM + chem + cat embeds)
  -> head_efficacy (regression, MSE)
  -> head_toxicity (binary, BCE with pos_weight)
  Joint loss = MSE + λ * BCE

Modes:
  --mode single_eff  : efficacy 만 (= Stage 6.5 그대로)
  --mode single_tox  : toxicity 만 (transfer baseline)
  --mode multi       : 둘 다, joint loss

가설 (Stage 2 lessons 적용):
  H1: multi 가 single_eff 대비 efficacy 에서 no regression
  H2: 작은 task (tox 13.5%) 가 큰 task 의 도움 받음 (positive transfer to minority)
  H3: OOD generalization (unseen target) 에서 multi 가 single 대비 향상
"""

import argparse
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
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             roc_auc_score, average_precision_score)
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# reuse Stage 6 + 6.5 modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / '06_aso_efficacy'))
import train_aso as ta
from train_aso_rnafm import encode_rnafm_aso

REPO_ROOT = Path(__file__).resolve().parent
REPO_ROOT.mkdir(parents=True, exist_ok=True)

SEEDS = [1, 2, 3]
MAX_LEN = 20
BATCH_SIZE = 256
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10
LR = 1e-3
TOX_THRESHOLD = 10.0  # Inhibition(%) < 10 -> tox=1 (ineffective design)
LAMBDA_TOX = 1.0      # joint loss weight


# ------------------ model ------------------

class MultiTaskASOModel(pl.LightningModule):
    def __init__(self, n_cells, n_targets, n_transf, mode,
                 use_chem_pattern=True,
                 cnn_channels=(256, 128), kernel_size=3,
                 cat_emb_dim=16, head_dims=(256, 128),
                 dropout=0.2, lr=LR, lambda_tox=LAMBDA_TOX, pos_weight=1.0):
        super().__init__()
        assert mode in ('single_eff', 'single_tox', 'multi')
        self.save_hyperparameters()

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

        def _build_head(out_dim):
            layers = []
            d = head_in
            for hd in head_dims:
                layers += [tnn.Linear(d, hd), tnn.ReLU(), tnn.Dropout(dropout)]
                d = hd
            layers.append(tnn.Linear(d, out_dim))
            return tnn.Sequential(*layers)

        self.head_eff = _build_head(1)
        self.head_tox = _build_head(1)

        self.mse = tnn.MSELoss()
        self.bce = tnn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

    def _shared(self, seq_emb, pat_oh, cell_ids, target_ids, transf_ids):
        if self.hparams.use_chem_pattern:
            x = torch.cat([seq_emb, pat_oh], dim=-1)
        else:
            x = seq_emb
        x = x.transpose(1, 2)
        h_seq = self.seq_cnn(x)
        h_cell = self.cell_emb(cell_ids)
        h_target = self.target_emb(target_ids)
        h_transf = self.transf_emb(transf_ids)
        return torch.cat([h_seq, h_cell, h_target, h_transf], dim=-1)

    def forward(self, seq_emb, pat_oh, cell_ids, target_ids, transf_ids):
        h = self._shared(seq_emb, pat_oh, cell_ids, target_ids, transf_ids)
        return self.head_eff(h).squeeze(-1), self.head_tox(h).squeeze(-1)

    def _step(self, batch, stage):
        seq_emb, pat_oh, cell, target, transf, y_eff, y_tox = batch
        eff_pred, tox_logit = self(seq_emb, pat_oh, cell, target, transf)

        loss = 0.0
        if self.hparams.mode in ('single_eff', 'multi'):
            l_eff = self.mse(eff_pred, y_eff)
            self.log(f'{stage}_eff_loss', l_eff, on_epoch=True)
            loss = loss + l_eff
        if self.hparams.mode in ('single_tox', 'multi'):
            l_tox = self.bce(tox_logit, y_tox)
            self.log(f'{stage}_tox_loss', l_tox, on_epoch=True)
            loss = loss + self.hparams.lambda_tox * l_tox

        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, idx, dataloader_idx=0):
        seq_emb, pat_oh, cell, target, transf, _, _ = batch
        eff_pred, tox_logit = self(seq_emb, pat_oh, cell, target, transf)
        return torch.stack([eff_pred, tox_logit], dim=-1)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ------------------ data ------------------

def make_dataset(features, cat, seq_emb, idx):
    y_eff = features['y'][idx].astype(np.float32)
    y_tox = (features['y'][idx] < TOX_THRESHOLD).astype(np.float32)
    return TensorDataset(
        torch.from_numpy(seq_emb[idx]),
        torch.from_numpy(features['pat_oh'][idx]),
        torch.from_numpy(cat['cell_ids'][idx]),
        torch.from_numpy(cat['target_ids'][idx]),
        torch.from_numpy(cat['transf_ids'][idx]),
        torch.from_numpy(y_eff),
        torch.from_numpy(y_tox),
    )


# ------------------ run ------------------

def run_one(features, seq_emb, split_type, seed, mode):
    pl.seed_everything(seed, workers=True)
    tr_idx, va_idx, te_idx = ta.split_indices(features, split_type, seed)
    if len(tr_idx) == 0 or len(va_idx) == 0 or len(te_idx) == 0:
        return None
    cat = ta.encode_categoricals_train_only(features, tr_idx)

    # tox pos_weight from train distribution
    tr_y_tox = (features['y'][tr_idx] < TOX_THRESHOLD).astype(np.float32)
    n_pos = float(tr_y_tox.sum())
    n_neg = float(len(tr_y_tox) - n_pos)
    pos_weight = max(n_neg / max(n_pos, 1.0), 1.0)

    tl = DataLoader(make_dataset(features, cat, seq_emb, tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(make_dataset(features, cat, seq_emb, va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(make_dataset(features, cat, seq_emb, te_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MultiTaskASOModel(
        n_cells=cat['n_cells'], n_targets=cat['n_targets'],
        n_transf=cat['n_transf'], mode=mode, pos_weight=pos_weight,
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
        best = MultiTaskASOModel.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, ttl)
        preds = torch.cat(preds).float().cpu().numpy()  # (N, 2): [eff, tox_logit]
        y_eff_pred = preds[:, 0]
        y_tox_logit = preds[:, 1]
        y_tox_prob = 1.0 / (1.0 + np.exp(-y_tox_logit))

    y_eff_true = features['y'][te_idx]
    y_tox_true = (y_eff_true < TOX_THRESHOLD).astype(int)

    out = dict(
        split=split_type, seed=seed, mode=mode,
        n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
        epochs_run=epochs_run, train_time=train_time,
        pos_weight=pos_weight, n_pos_train=int(n_pos), n_pos_test=int(y_tox_true.sum()),
    )
    # Efficacy metrics
    if mode in ('single_eff', 'multi'):
        r, _ = pearsonr(y_eff_true, y_eff_pred)
        sp, _ = spearmanr(y_eff_true, y_eff_pred)
        out['eff_r'] = r
        out['eff_spearman'] = sp
        out['eff_mae'] = mean_absolute_error(y_eff_true, y_eff_pred)
        out['eff_rmse'] = float(np.sqrt(mean_squared_error(y_eff_true, y_eff_pred)))
        out['eff_collapse'] = float(np.std(y_eff_pred) / max(np.std(y_eff_true), 1e-6))
    # Toxicity metrics
    if mode in ('single_tox', 'multi') and y_tox_true.sum() > 0 and y_tox_true.sum() < len(y_tox_true):
        out['tox_auroc'] = roc_auc_score(y_tox_true, y_tox_prob)
        out['tox_auprc'] = average_precision_score(y_tox_true, y_tox_prob)
        out['tox_acc'] = float(((y_tox_prob >= 0.5) == y_tox_true.astype(bool)).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['random', 'unseen_isis', 'unseen_target_gene', 'unseen_cell_line', 'all3'],
                    default='all3', help='all3 = random + unseen_isis + unseen_target_gene')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'split={args.split}  seeds={SEEDS}  tox_threshold=Inhibition<{TOX_THRESHOLD}  lambda_tox={LAMBDA_TOX}')

    df = ta.load_and_prepare()
    features = ta.encode_features(df)
    seq_emb = encode_rnafm_aso(df['Sequence'].tolist())
    print(f'data: {len(df)} rows  seq_emb: {seq_emb.shape}  '
          f'positive rate (Inhib<{TOX_THRESHOLD}): {(df["Inhibition(%)"] < TOX_THRESHOLD).mean()*100:.1f}%')

    splits = (['random', 'unseen_isis', 'unseen_target_gene']
              if args.split == 'all3' else [args.split])
    modes = ['single_eff', 'single_tox', 'multi']

    rows = []
    for split in splits:
        for mode in modes:
            print(f'\n=== split={split}  mode={mode} ===')
            for seed in SEEDS:
                r = run_one(features, seq_emb, split, seed, mode)
                if r is None:
                    print(f'  seed={seed}  SKIP')
                    continue
                rows.append(r)
                eff_str = f"eff_r={r.get('eff_r', float('nan')):.4f} collapse={r.get('eff_collapse', float('nan')):.2f}" if 'eff_r' in r else ''
                tox_str = f"tox_AUROC={r.get('tox_auroc', float('nan')):.4f} AUPRC={r.get('tox_auprc', float('nan')):.4f}" if 'tox_auroc' in r else ''
                print(f"  seed={seed}  {eff_str}  {tox_str}  "
                      f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage7_multitask'
    out = REPO_ROOT / f'metrics_{args.split}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary ===')
    for split in df_out['split'].unique():
        sub = df_out[df_out.split == split]
        print(f'\n[{split}]')
        for mode in modes:
            m = sub[sub['mode'] == mode]
            if m.empty:
                continue
            line = f'  {mode:11s}'
            if 'eff_r' in m.columns and m['eff_r'].notna().any():
                er = m['eff_r'].dropna()
                line += f'  eff_r={er.mean():.4f}±{er.std():.4f}'
            if 'tox_auroc' in m.columns and m['tox_auroc'].notna().any():
                tr = m['tox_auroc'].dropna()
                tp = m['tox_auprc'].dropna()
                line += f'  tox_AUROC={tr.mean():.4f}±{tr.std():.4f}  AUPRC={tp.mean():.4f}'
            print(line)

    # Multi vs Single comparison (paired t-test where applicable)
    print('\n=== Multi vs Single (paired t per split) ===')
    from scipy.stats import ttest_rel
    for split in df_out['split'].unique():
        sub = df_out[df_out.split == split]
        # Efficacy: multi vs single_eff
        s = sub[sub['mode'] == 'single_eff'].sort_values('seed')['eff_r'].dropna().values
        m = sub[sub['mode'] == 'multi'].sort_values('seed')['eff_r'].dropna().values
        if len(s) == len(m) == len(SEEDS):
            _, p = ttest_rel(m, s)
            print(f'  [{split}] EFFICACY  multi - single_eff = {(m-s).mean():+.4f}  (p={p:.3f})')
        # Toxicity: multi vs single_tox
        s = sub[sub['mode'] == 'single_tox'].sort_values('seed')['tox_auroc'].dropna().values
        m = sub[sub['mode'] == 'multi'].sort_values('seed')['tox_auroc'].dropna().values
        if len(s) == len(m) == len(SEEDS):
            _, p = ttest_rel(m, s)
            print(f'  [{split}] TOXICITY  multi - single_tox = {(m-s).mean():+.4f}  (p={p:.3f})')


if __name__ == '__main__':
    main()
