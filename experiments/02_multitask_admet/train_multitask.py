"""
Stage 2 - Multi-task ADMET (DILI + hERG + AMES) vs single-task baselines.

--mode single : 3 task × 5 seed single-task 학습 (Stage 1 설정 동일)
--mode multi  : pooled training union × 5 seed multi-task 학습
--mode both   : 둘 다 (권장)

평가는 각 task 의 TDC 기본 scaffold test 에서 AUROC.
목표 가설: 작은 task(DILI, hERG)가 multi-task 에서 +0.01~0.03 AUROC 향상 (positive transfer).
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
from descriptastorus.descriptors.DescriptorGenerator import MakeGenerator
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore', category=UserWarning)

os.environ.setdefault('TDC_CACHE', 'D:/Code/Drug_effect_analysis/data/tdc_cache')
os.makedirs(os.environ['TDC_CACHE'], exist_ok=True)

from chemprop import data, featurizers, models, nn  # noqa: E402
from tdc.benchmark_group import admet_group  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TASKS = ['DILI', 'hERG', 'AMES']
SEEDS = [1, 2, 3, 4, 5]

MAX_EPOCHS = 200
BATCH_SIZE = 64
DEPTH = 4
EARLY_STOP_PATIENCE = 25
EARLY_STOP_MIN_DELTA = 1e-4
FFN_N_LAYERS = 3
FFN_HIDDEN_DIM = 300
FFN_DROPOUT = 0.1

USE_RDKIT_FEATURES = True
RDKIT_FEAT_DIM = 200


_RDKIT_GEN = None


def _get_rdkit_generator():
    global _RDKIT_GEN
    if _RDKIT_GEN is None:
        _RDKIT_GEN = MakeGenerator(('RDKit2DNormalized',))
    return _RDKIT_GEN


def compute_rdkit_features(smiles_list):
    gen = _get_rdkit_generator()
    feats = np.zeros((len(smiles_list), RDKIT_FEAT_DIM), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        out = gen.process(smi)
        if out is None or not out[0]:
            continue
        v = np.asarray(out[1:], dtype=np.float32)
        feats[i] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    return feats


def make_dataset(smiles_list, y_array, x_d=None):
    pts = []
    for i, smi in enumerate(smiles_list):
        kwargs = {}
        if x_d is not None:
            kwargs['x_d'] = x_d[i]
        pts.append(data.MoleculeDatapoint.from_smi(smi, y_array[i].astype(np.float32), **kwargs))
    featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer()
    return data.MoleculeDataset(pts, featurizer)


def make_model(n_tasks, use_rdkit):
    mp = nn.BondMessagePassing(depth=DEPTH)
    agg = nn.MeanAggregation()
    ffn_input_dim = mp.output_dim + (RDKIT_FEAT_DIM if use_rdkit else 0)
    ffn = nn.BinaryClassificationFFN(
        n_tasks=n_tasks,
        input_dim=ffn_input_dim,
        hidden_dim=FFN_HIDDEN_DIM,
        n_layers=FFN_N_LAYERS,
        dropout=FFN_DROPOUT,
    )
    return models.MPNN(mp, agg, ffn, batch_norm=True,
                       metrics=[nn.metrics.BinaryAUROC()])


def predict(trainer, model, loader):
    preds = trainer.predict(model, loader)
    return torch.cat(preds).cpu().numpy()


def build_trainer(ckpt_dir):
    early_stop = EarlyStopping(
        monitor='val_loss', patience=EARLY_STOP_PATIENCE,
        mode='min', min_delta=EARLY_STOP_MIN_DELTA,
    )
    checkpoint = ModelCheckpoint(
        dirpath=ckpt_dir, monitor='val_loss', mode='min',
        save_top_k=1, filename='best',
    )
    trainer = pl.Trainer(
        accelerator='gpu', devices=1,
        max_epochs=MAX_EPOCHS,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        deterministic=True,
        callbacks=[early_stop, checkpoint],
    )
    return trainer, checkpoint


def train_and_test(train_smi, train_y, valid_smi, valid_y, test_sets, n_tasks, seed):
    """
    test_sets: dict task_name -> (smi_list, y_1d_int).  n_tasks=len(test_sets) 또는 1(single).
    returns: dict task_name -> auroc
    """
    pl.seed_everything(seed, workers=True)

    if USE_RDKIT_FEATURES:
        x_d_train = compute_rdkit_features(train_smi)
        x_d_valid = compute_rdkit_features(valid_smi)
    else:
        x_d_train = x_d_valid = None

    train_ds = make_dataset(train_smi, train_y, x_d=x_d_train)
    valid_ds = make_dataset(valid_smi, valid_y, x_d=x_d_valid)

    train_loader = data.build_dataloader(train_ds, batch_size=BATCH_SIZE, num_workers=0)
    valid_loader = data.build_dataloader(valid_ds, batch_size=BATCH_SIZE, num_workers=0, shuffle=False)

    model = make_model(n_tasks=n_tasks, use_rdkit=USE_RDKIT_FEATURES)

    with tempfile.TemporaryDirectory() as ckpt_dir:
        trainer, checkpoint = build_trainer(ckpt_dir)
        t0 = time.time()
        trainer.fit(model, train_loader, valid_loader)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch

        best_model = (models.MPNN.load_from_checkpoint(checkpoint.best_model_path)
                      if checkpoint.best_model_path else model)

        results = {}
        for task_idx, (task_name, (test_smi, y_true)) in enumerate(test_sets.items()):
            x_d_test = compute_rdkit_features(test_smi) if USE_RDKIT_FEATURES else None
            test_y_nan = np.full((len(test_smi), n_tasks), np.nan, dtype=np.float32)
            # fill dummy 0 on this task column for dataset creation; y_true only used for metric
            test_y_nan[:, task_idx if n_tasks > 1 else 0] = 0.0
            test_ds = make_dataset(test_smi, test_y_nan, x_d=x_d_test)
            test_loader = data.build_dataloader(test_ds, batch_size=BATCH_SIZE, num_workers=0, shuffle=False)
            preds = predict(trainer, best_model, test_loader)  # (N, n_tasks)
            y_pred = preds[:, task_idx if n_tasks > 1 else 0]
            results[task_name] = dict(
                auroc=roc_auc_score(y_true, y_pred),
                train_time=train_time,
                epochs_run=epochs_run,
                n_train=len(train_smi),
                n_valid=len(valid_smi),
                n_test=len(test_smi),
            )
    return results


def run_single(g, seed):
    """3 task × single-task baseline. returns list of metric rows."""
    rows = []
    for task in TASKS:
        print(f'  [single] seed={seed} task={task}')
        bench = g.get(task)
        train_df, valid_df = g.get_train_valid_split(seed=seed, benchmark=task, split_type='default')
        test_df = bench['test']

        train_smi = train_df['Drug'].tolist()
        valid_smi = valid_df['Drug'].tolist()
        train_y = train_df['Y'].values.reshape(-1, 1).astype(np.float32)
        valid_y = valid_df['Y'].values.reshape(-1, 1).astype(np.float32)
        test_smi = test_df['Drug'].tolist()
        test_y = test_df['Y'].values.astype(int)
        test_sets = {task: (test_smi, test_y)}

        res = train_and_test(train_smi, train_y, valid_smi, valid_y,
                             test_sets, n_tasks=1, seed=seed)
        r = res[task]
        rows.append(dict(mode='single', task=task, seed=seed, **r))
        print(f"    -> AUROC={r['auroc']:.4f}  epochs={r['epochs_run']}  t={r['train_time']:.1f}s")
    return rows


def build_pooled(g, seed):
    """task-specific splits 를 pool. 동일 SMILES는 통합 (하위 task column 에 값)."""
    n_tasks = len(TASKS)
    # key: smi, val: {'fold': set, 'y': array(n_tasks) with NaN}
    merged = {}

    def _add(smi_list, y_list, task_idx, fold):
        for smi, y in zip(smi_list, y_list):
            if smi not in merged:
                merged[smi] = {'fold': set(), 'y': np.full(n_tasks, np.nan, dtype=np.float32)}
            merged[smi]['fold'].add(fold)
            merged[smi]['y'][task_idx] = float(y)

    for ti, task in enumerate(TASKS):
        train_df, valid_df = g.get_train_valid_split(seed=seed, benchmark=task, split_type='default')
        _add(train_df['Drug'].tolist(), train_df['Y'].tolist(), ti, 'train')
        _add(valid_df['Drug'].tolist(), valid_df['Y'].tolist(), ti, 'valid')

    # train 우선: 한 분자가 train + valid 에 모두 걸리면 train 으로 배정 (leakage 방지 목적은 아니고 학습 극대화)
    train_smi, train_y = [], []
    valid_smi, valid_y = [], []
    for smi, d in merged.items():
        if 'train' in d['fold']:
            train_smi.append(smi); train_y.append(d['y'])
        else:
            valid_smi.append(smi); valid_y.append(d['y'])
    return train_smi, np.stack(train_y), valid_smi, np.stack(valid_y)


def run_multi(g, seed):
    print(f'  [multi]  seed={seed}  tasks={TASKS}')
    train_smi, train_y, valid_smi, valid_y = build_pooled(g, seed)
    label_per_task = (~np.isnan(train_y)).sum(axis=0)
    print(f'    pooled train={len(train_smi)}  valid={len(valid_smi)}  '
          f'labels/task={dict(zip(TASKS, label_per_task.tolist()))}')

    test_sets = {}
    for task in TASKS:
        bench = g.get(task)
        test_sets[task] = (bench['test']['Drug'].tolist(), bench['test']['Y'].values.astype(int))

    res = train_and_test(train_smi, train_y, valid_smi, valid_y,
                         test_sets, n_tasks=len(TASKS), seed=seed)

    rows = []
    for task in TASKS:
        r = res[task]
        rows.append(dict(mode='multi', task=task, seed=seed, **r))
        print(f"    -> {task:6s} AUROC={r['auroc']:.4f}")
    # epochs/time 은 multi 전체 학습 공유, task별 row 에 동일 값 기록됨
    return rows


def summarize(df):
    print('\n=== Summary: AUROC mean ± std per (mode, task) ===')
    g = df.groupby(['mode', 'task'])['auroc']
    summary = g.agg(['mean', 'std']).reset_index()
    summary.columns = ['mode', 'task', 'auroc_mean', 'auroc_std']
    print(summary.to_string(index=False))
    # 비교표
    if set(summary['mode']) == {'single', 'multi'}:
        print('\n=== single vs multi ===')
        pvt = summary.pivot(index='task', columns='mode', values='auroc_mean')
        pvt['delta'] = pvt['multi'] - pvt['single']
        print(pvt.round(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['single', 'multi', 'both'], default='both')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'mode={args.mode}  tasks={TASKS}  seeds={SEEDS}  '
          f'FFN={FFN_N_LAYERS}x{FFN_HIDDEN_DIM} drop={FFN_DROPOUT}  '
          f'RDKit={USE_RDKIT_FEATURES}  patience={EARLY_STOP_PATIENCE}')

    g = admet_group(path=os.environ['TDC_CACHE'])

    rows = []
    for seed in SEEDS:
        print(f'\n--- seed {seed} ---')
        if args.mode in ('single', 'both'):
            rows.extend(run_single(g, seed))
        if args.mode in ('multi', 'both'):
            rows.extend(run_multi(g, seed))

    df = pd.DataFrame(rows)
    df['stage'] = 'stage2_multitask_admet'
    out = RESULTS_DIR / f'metrics_{args.mode}.csv'
    df.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    summarize(df)


if __name__ == '__main__':
    main()
