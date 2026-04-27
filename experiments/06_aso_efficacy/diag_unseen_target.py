"""Diagnostic: investigate why use_chem=False on unseen_target_gene gets r ~0 / negative.

Tests:
  1. patience=25 (vs original 10) — was early stopping too aggressive?
  2. Inspect prediction distribution (variance, mean) — does model collapse to mean prediction?
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import tempfile
import time
import torch
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader

import train_aso as ta

PATIENCE_TEST = 25  # vs 원래 10


def run_diag(features, split_type, seed, use_chem, patience):
    pl.seed_everything(seed, workers=True)
    tr_idx, va_idx, te_idx = ta.split_indices(features, split_type, seed)
    tl = DataLoader(ta.make_dataset(features, tr_idx), batch_size=ta.BATCH_SIZE, shuffle=True, num_workers=0)
    vl = DataLoader(ta.make_dataset(features, va_idx), batch_size=ta.BATCH_SIZE, shuffle=False, num_workers=0)
    ttl = DataLoader(ta.make_dataset(features, te_idx), batch_size=ta.BATCH_SIZE, shuffle=False, num_workers=0)

    model = ta.ASOEfficacyModel(
        n_cells=features['n_cells'], n_targets=features['n_targets'],
        n_transf=features['n_transf'], use_chem_pattern=use_chem,
    )
    with tempfile.TemporaryDirectory() as ckpt_dir:
        es = EarlyStopping(monitor='val_loss', patience=patience, mode='min', min_delta=ta.EARLY_STOP_MIN_DELTA)
        ck = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min', save_top_k=1, filename='best')
        trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=ta.MAX_EPOCHS,
                             enable_progress_bar=False, enable_model_summary=False,
                             logger=False, deterministic=True, callbacks=[es, ck])
        trainer.fit(model, tl, vl)
        epochs_run = trainer.current_epoch
        best = ta.ASOEfficacyModel.load_from_checkpoint(ck.best_model_path) if ck.best_model_path else model
        preds = trainer.predict(best, ttl)
        y_pred = torch.cat(preds).float().cpu().numpy()
    y_true = features['y'][te_idx]
    r, _ = pearsonr(y_true, y_pred)
    return dict(seed=seed, use_chem=use_chem, patience=patience,
                pearson_r=r, mae=mean_absolute_error(y_true, y_pred),
                epochs_run=epochs_run, n_test=len(te_idx),
                pred_mean=float(y_pred.mean()), pred_std=float(y_pred.std()),
                true_mean=float(y_true.mean()), true_std=float(y_true.std()))


def main():
    df = ta.load_and_prepare()
    feats = ta.encode_features(df)
    rows = []
    for use_chem in [True, False]:
        for seed in [1, 2, 3]:
            for patience in [10, 25]:
                t0 = time.time()
                r = run_diag(feats, 'unseen_target_gene', seed, use_chem, patience)
                r['t'] = time.time() - t0
                rows.append(r)
                print(f"chem={use_chem!s:5s}  seed={seed}  patience={patience:2d}  "
                      f"r={r['pearson_r']:+.4f}  mae={r['mae']:.2f}  "
                      f"epochs={r['epochs_run']:3d}  "
                      f"pred[mean={r['pred_mean']:5.1f},std={r['pred_std']:5.1f}]  "
                      f"true[mean={r['true_mean']:5.1f},std={r['true_std']:5.1f}]  "
                      f"t={r['t']:.1f}s")
    pd.DataFrame(rows).to_csv(Path(__file__).parent / 'diag_unseen_target.csv', index=False)
    print('\nsaved -> diag_unseen_target.csv')


if __name__ == '__main__':
    main()
