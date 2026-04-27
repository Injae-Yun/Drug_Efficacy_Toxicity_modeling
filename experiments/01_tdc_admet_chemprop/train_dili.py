"""
Stage 1 — TDC DILI x ChemProp v2 D-MPNN (+ optional RDKit 2D normalized features).

5 seeds x scaffold split (TDC default) -> test AUROC.
Reference: TDC leaderboard ChemProp-RDKit ~0.886 ± 0.014.

USE_RDKIT_FEATURES 로 토글. True 면 200 descriptor concat (FFN input_dim=500).
"""

import os
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from descriptastorus.descriptors.DescriptorGenerator import MakeGenerator
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import (accuracy_score, average_precision_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore', category=UserWarning)

os.environ.setdefault('TDC_CACHE', 'D:/Code/Drug_effect_analysis/data/tdc_cache')
os.makedirs(os.environ['TDC_CACHE'], exist_ok=True)

from chemprop import data, featurizers, models, nn  # noqa: E402
from chemprop.nn.transforms import ScaleTransform  # noqa: E402
from tdc.benchmark_group import admet_group  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [1, 2, 3, 4, 5]
MAX_EPOCHS = 200
BATCH_SIZE = 64
DEPTH = 4
EARLY_STOP_PATIENCE = 25
EARLY_STOP_MIN_DELTA = 1e-4

# FFN capacity — ChemProp v1 CLI 기본값(ffn_num_layers=3, dropout=0.0)에 맞춤.
# RDKit 200차원 추가 시 n_layers=1은 용량 부족으로 seed variance 폭발 관찰됨.
FFN_N_LAYERS = 3
FFN_HIDDEN_DIM = 300
FFN_DROPOUT = 0.1

USE_RDKIT_FEATURES = True
RDKIT_FEAT_DIM = 200  # RDKit2DNormalized: 200 descriptors

# RDKit2DNormalized는 CDF로 이미 [0,1] 정규화됨.
# 추가 StandardScaler는 변수별 std 차이로 인해 분포를 왜곡시켜 학습 불안정 유발.
# ChemProp CLI도 rdkit_2d_normalized 에 대해서는 features_scaling=False 가 기본.
RDKIT_APPLY_STANDARD_SCALER = False


_RDKIT_GEN = None


def _get_rdkit_generator():
    global _RDKIT_GEN
    if _RDKIT_GEN is None:
        _RDKIT_GEN = MakeGenerator(('RDKit2DNormalized',))
    return _RDKIT_GEN


def compute_rdkit_features(smiles_list):
    """(N, 200) float32. 실패/NaN/inf 는 0으로 대체."""
    gen = _get_rdkit_generator()
    feats = np.zeros((len(smiles_list), RDKIT_FEAT_DIM), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        out = gen.process(smi)
        if out is None or not out[0]:
            continue
        v = np.asarray(out[1:], dtype=np.float32)
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        feats[i] = v
    return feats


def make_dataset(smiles_list, targets, x_d=None):
    pts = []
    for i, (smi, y) in enumerate(zip(smiles_list, targets)):
        kwargs = {}
        if x_d is not None:
            kwargs['x_d'] = x_d[i]
        pts.append(
            data.MoleculeDatapoint.from_smi(smi, np.array([float(y)]), **kwargs)
        )
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    return data.MoleculeDataset(pts, featurizer)


def make_model(x_d_transform=None):
    mp = nn.BondMessagePassing(depth=DEPTH)
    agg = nn.MeanAggregation()
    ffn_input_dim = mp.output_dim
    if USE_RDKIT_FEATURES:
        ffn_input_dim += RDKIT_FEAT_DIM # 300 + 200
    ffn = nn.BinaryClassificationFFN(
        input_dim=ffn_input_dim,
        hidden_dim=FFN_HIDDEN_DIM,
        n_layers=FFN_N_LAYERS,
        dropout=FFN_DROPOUT,
    )
    metric_list = [nn.metrics.BinaryAUROC()]
    return models.MPNN(mp, agg, ffn, batch_norm=True, metrics=metric_list,
                       X_d_transform=x_d_transform)


def predict(trainer, model, loader):
    preds = trainer.predict(model, loader)
    return torch.cat(preds).cpu().numpy().reshape(-1)


def run_one_seed(seed, bench, g):
    pl.seed_everything(seed, workers=True)

    train_df, valid_df = g.get_train_valid_split(
        seed=seed, benchmark='DILI', split_type='default'
    )
    test_df = bench['test']

    train_smi = train_df['Drug'].tolist()
    valid_smi = valid_df['Drug'].tolist()
    test_smi = test_df['Drug'].tolist()

    if USE_RDKIT_FEATURES:
        x_d_train = compute_rdkit_features(train_smi)
        x_d_valid = compute_rdkit_features(valid_smi)
        x_d_test = compute_rdkit_features(test_smi)
        if RDKIT_APPLY_STANDARD_SCALER:
            scaler = StandardScaler().fit(x_d_train)
            x_d_transform = ScaleTransform.from_standard_scaler(scaler)
        else:
            x_d_transform = None
    else:
        x_d_train = x_d_valid = x_d_test = None
        x_d_transform = None

    train_ds = make_dataset(train_smi, train_df['Y'].tolist(), x_d=x_d_train)
    valid_ds = make_dataset(valid_smi, valid_df['Y'].tolist(), x_d=x_d_valid)
    test_ds = make_dataset(test_smi, test_df['Y'].tolist(), x_d=x_d_test)

    train_loader = data.build_dataloader(train_ds, batch_size=BATCH_SIZE, num_workers=0)
    valid_loader = data.build_dataloader(valid_ds, batch_size=BATCH_SIZE, num_workers=0, shuffle=False)
    test_loader = data.build_dataloader(test_ds, batch_size=BATCH_SIZE, num_workers=0, shuffle=False)

    model = make_model(x_d_transform=x_d_transform)

    with tempfile.TemporaryDirectory() as ckpt_dir:
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOP_PATIENCE,
            mode='min',
            min_delta=EARLY_STOP_MIN_DELTA,
        )
        checkpoint = ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor='val_loss',
            mode='min',
            save_top_k=1,
            filename='best',
        )

        trainer = pl.Trainer(
            accelerator='gpu',
            devices=1,
            max_epochs=MAX_EPOCHS,
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            deterministic=True,
            callbacks=[early_stop, checkpoint],
        )

        t0 = time.time()
        trainer.fit(model, train_loader, valid_loader)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch

        best_path = checkpoint.best_model_path
        if best_path:
            best_model = models.MPNN.load_from_checkpoint(best_path)
        else:
            best_model = model

        y_pred = predict(trainer, best_model, test_loader)

    y_true = test_df['Y'].values.astype(int)
    auroc = roc_auc_score(y_true, y_pred)
    auprc = average_precision_score(y_true, y_pred)
    acc = accuracy_score(y_true, (y_pred >= 0.5).astype(int))

    return dict(seed=seed, auroc=auroc, auprc=auprc, acc=acc,
                train_time=train_time, epochs_run=epochs_run,
                n_train=len(train_df), n_valid=len(valid_df), n_test=len(test_df))


def main():
    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'USE_RDKIT_FEATURES={USE_RDKIT_FEATURES}  DEPTH={DEPTH}  '
          f'FFN={FFN_N_LAYERS}x{FFN_HIDDEN_DIM} drop={FFN_DROPOUT}  '
          f'MAX_EPOCHS={MAX_EPOCHS} (early stop patience={EARLY_STOP_PATIENCE})')

    g = admet_group(path=os.environ['TDC_CACHE'])
    bench = g.get('DILI')
    print(f'DILI benchmark - train_val={bench["train_val"].shape[0]} '
          f'test={bench["test"].shape[0]}')

    rows = []
    for seed in SEEDS:
        print(f'\n=== seed {seed} ===')
        r = run_one_seed(seed, bench, g)
        rows.append(r)
        print(f"  seed={r['seed']}  AUROC={r['auroc']:.4f}  "
              f"AUPRC={r['auprc']:.4f}  Acc={r['acc']:.4f}  "
              f"epochs={r['epochs_run']}  time={r['train_time']:.1f}s")

    df = pd.DataFrame(rows)
    tag = 'stage1_dili_chemprop' + ('_rdkit' if USE_RDKIT_FEATURES else '')
    df['stage'] = tag
    df['split'] = 'scaffold_default'
    df['use_rdkit'] = USE_RDKIT_FEATURES
    out_name = 'metrics_rdkit.csv' if USE_RDKIT_FEATURES else 'metrics.csv'
    out = RESULTS_DIR / out_name
    df.to_csv(out, index=False)

    print('\n=== Summary (5 seeds) ===')
    for m in ['auroc', 'auprc', 'acc']:
        mean, std = df[m].mean(), df[m].std()
        print(f'  {m}: {mean:.4f} +/- {std:.4f}')
    print(f'saved -> {out}')


if __name__ == '__main__':
    main()
