"""
Stage 4 - GDSC2 drug response prediction (IC50 regression).

- Drug feature: MolFormer frozen pooler (768-d), 137 drug 1회 캐싱
- Cell feature: 17,737-dim transcriptome -> StandardScaler -> PCA(128) (train fit)
- Model: concat(drug_emb, cell_pca) -> FFN(512, 256, dropout 0.1) -> scalar IC50

--split: random  / unseen_drug / unseen_cell / all
Metric: Pearson r, MAE, RMSE on held-out test set.

가설:
  H1 random split: Pearson r >= 0.80, RMSE < 1.5
  H2 unseen_drug:  Pearson r 가 random 대비 -0.15 이상 하락 (generalization 어려움 시각화)
  H3 unseen_cell:  Pearson r 가 random 대비 -0.10 수준 (오믹스 embedding 이 덜 일반화 어려움)
"""

import argparse
import os
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as tnn
from lightning import pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Stub tiledbsoma/cellxgene chain (Windows-unfriendly; not needed for DrugRes)
for _m in ['tiledbsoma', 'cellxgene_census']:
    sys.modules.setdefault(_m, types.ModuleType(_m))
_stub = types.ModuleType('tdc.resource.cellxgene_census')
_stub.CensusResource = type('CensusResource', (), {})
sys.modules.setdefault('tdc.resource.cellxgene_census', _stub)

os.environ.setdefault('TDC_CACHE', 'D:/Code/Drug_effect_analysis/data/tdc_cache')
os.makedirs(os.environ['TDC_CACHE'], exist_ok=True)

from tdc.multi_pred.drugres import DrugRes  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MOLFORMER_NAME = 'ibm/MoLFormer-XL-both-10pct'
DRUG_DIM = 768
PCA_DIM = 128
SEEDS = [1, 2, 3]
BATCH_SIZE = 1024
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10
EARLY_STOP_MIN_DELTA = 1e-3
LR = 1e-3
HEAD_DIMS = (DRUG_DIM + PCA_DIM, 512, 256, 1)
HEAD_DROPOUT = 0.1


# ---------------------- Drug encoder (MolFormer frozen) ----------------------

def embed_drugs(unique_smiles, device='cuda', batch_size=64, max_len=256):
    cache_file = CACHE_DIR / f'drugs_{len(unique_smiles)}.npz'
    if cache_file.exists():
        d = np.load(cache_file, allow_pickle=True)
        return dict(zip(d['smiles'], d['emb']))
    tok = AutoTokenizer.from_pretrained(MOLFORMER_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(MOLFORMER_NAME, trust_remote_code=True,
                                      deterministic_eval=True).to(device).eval()
    emb = []
    smi_list = list(unique_smiles)
    with torch.no_grad():
        for i in range(0, len(smi_list), batch_size):
            batch = smi_list[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True,
                      max_length=max_len, return_tensors='pt').to(device)
            out = model(**enc)
            emb.append(out.pooler_output.cpu().numpy().astype(np.float32))
    emb = np.concatenate(emb, axis=0)
    np.savez(cache_file, smiles=np.array(smi_list), emb=emb)
    del model, tok
    torch.cuda.empty_cache()
    return dict(zip(smi_list, emb))


# ---------------------- Data loader ----------------------

def load_gdsc():
    data = DrugRes(name='GDSC2')
    df = data.get_data()
    print(f'GDSC2 pairs={len(df)}  drugs={df["Drug_ID"].nunique()}  cells={df["Cell Line_ID"].nunique()}')
    return df


def build_split(df, split_type, seed, val_frac=0.1, test_frac=0.1):
    """Return (train_idx, val_idx, test_idx) numpy int arrays."""
    rng = np.random.default_rng(seed)
    n = len(df)

    if split_type == 'random':
        perm = rng.permutation(n)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        test_idx = perm[:n_test]
        val_idx = perm[n_test:n_test + n_val]
        train_idx = perm[n_test + n_val:]

    elif split_type == 'unseen_drug':
        drugs = df['Drug_ID'].unique()
        rng.shuffle(drugs)
        n_test = max(1, int(len(drugs) * test_frac))
        n_val = max(1, int(len(drugs) * val_frac))
        test_d = set(drugs[:n_test])
        val_d = set(drugs[n_test:n_test + n_val])
        train_d = set(drugs[n_test + n_val:])
        test_idx = df.index[df['Drug_ID'].isin(test_d)].values
        val_idx = df.index[df['Drug_ID'].isin(val_d)].values
        train_idx = df.index[df['Drug_ID'].isin(train_d)].values

    elif split_type == 'unseen_cell':
        cells = df['Cell Line_ID'].unique()
        rng.shuffle(cells)
        n_test = max(1, int(len(cells) * test_frac))
        n_val = max(1, int(len(cells) * val_frac))
        test_c = set(cells[:n_test])
        val_c = set(cells[n_test:n_test + n_val])
        train_c = set(cells[n_test + n_val:])
        test_idx = df.index[df['Cell Line_ID'].isin(test_c)].values
        val_idx = df.index[df['Cell Line_ID'].isin(val_c)].values
        train_idx = df.index[df['Cell Line_ID'].isin(train_c)].values

    else:
        raise ValueError(split_type)

    return train_idx, val_idx, test_idx


# ---------------------- Feature assembly ----------------------

def assemble_features(df, drug_emb_map, indices, cell_scaler=None, pca=None):
    """Return (X_drug, X_cell_pca, y). cell_scaler/pca: None means fit (train), else transform."""
    sub = df.loc[indices]
    X_drug = np.stack([drug_emb_map[smi] for smi in sub['Drug']]).astype(np.float32)

    # Each row's Cell Line column is a 17737-d array. But many rows share same cell line -> dedupe by Cell Line_ID.
    cell_ids = sub['Cell Line_ID'].values
    unique_cells = sub.drop_duplicates('Cell Line_ID')[['Cell Line_ID', 'Cell Line']]
    unique_mat = np.stack(unique_cells['Cell Line'].values).astype(np.float32)

    if cell_scaler is None:
        cell_scaler = StandardScaler().fit(unique_mat)
    unique_scaled = cell_scaler.transform(unique_mat)

    if pca is None:
        pca = PCA(n_components=PCA_DIM, random_state=0).fit(unique_scaled)
    unique_pca = pca.transform(unique_scaled).astype(np.float32)

    cell_to_pca = {cid: unique_pca[i] for i, cid in enumerate(unique_cells['Cell Line_ID'].values)}
    X_cell = np.stack([cell_to_pca[cid] for cid in cell_ids]).astype(np.float32)

    y = sub['Y'].values.astype(np.float32)
    return X_drug, X_cell, y, cell_scaler, pca


# ---------------------- Model ----------------------

class ResponseRegressor(pl.LightningModule):
    def __init__(self, dims=HEAD_DIMS, dropout=HEAD_DROPOUT, lr=LR):
        super().__init__()
        self.save_hyperparameters()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(tnn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(tnn.ReLU())
                layers.append(tnn.Dropout(dropout))
        self.net = tnn.Sequential(*layers)
        self.loss_fn = tnn.MSELoss()

    def forward(self, x_drug, x_cell):
        x = torch.cat([x_drug, x_cell], dim=-1)
        return self.net(x).squeeze(-1)

    def _step(self, batch, stage):
        x_d, x_c, y = batch
        pred = self(x_d, x_c)
        loss = self.loss_fn(pred, y)
        self.log(f'{stage}_loss', loss, on_epoch=True, prog_bar=(stage == 'val'))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_d, x_c, _ = batch
        return self(x_d, x_c)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


# ---------------------- Run one ----------------------

def run_one(df, drug_emb, split_type, seed):
    pl.seed_everything(seed, workers=True)
    train_idx, val_idx, test_idx = build_split(df, split_type, seed)

    X_d_tr, X_c_tr, y_tr, scaler, pca = assemble_features(df, drug_emb, train_idx)
    X_d_va, X_c_va, y_va, _, _ = assemble_features(df, drug_emb, val_idx, scaler, pca)
    X_d_te, X_c_te, y_te, _, _ = assemble_features(df, drug_emb, test_idx, scaler, pca)

    def to_ds(Xd, Xc, y):
        return TensorDataset(torch.from_numpy(Xd), torch.from_numpy(Xc), torch.from_numpy(y))

    train_loader = DataLoader(to_ds(X_d_tr, X_c_tr, y_tr), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(to_ds(X_d_va, X_c_va, y_va), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0)
    test_loader = DataLoader(to_ds(X_d_te, X_c_te, y_te), batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=0)

    model = ResponseRegressor()
    with tempfile.TemporaryDirectory() as ckpt_dir:
        early_stop = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE,
                                   mode='min', min_delta=EARLY_STOP_MIN_DELTA)
        checkpoint = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min',
                                     save_top_k=1, filename='best')
        trainer = pl.Trainer(
            accelerator='gpu', devices=1, max_epochs=MAX_EPOCHS,
            enable_progress_bar=False, enable_model_summary=False, logger=False,
            deterministic=True, callbacks=[early_stop, checkpoint],
        )
        t0 = time.time()
        trainer.fit(model, train_loader, val_loader)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = ResponseRegressor.load_from_checkpoint(checkpoint.best_model_path) if checkpoint.best_model_path else model
        preds = trainer.predict(best, test_loader)
        y_pred = torch.cat(preds).float().cpu().numpy()

    r, _ = pearsonr(y_te, y_pred)
    mae = mean_absolute_error(y_te, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
    return dict(
        split=split_type, seed=seed,
        pearson_r=r, mae=mae, rmse=rmse,
        n_train=len(train_idx), n_val=len(val_idx), n_test=len(test_idx),
        epochs_run=epochs_run, train_time=train_time,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['random', 'unseen_drug', 'unseen_cell', 'all'], default='all')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'split={args.split}  seeds={SEEDS}')

    df = load_gdsc()

    print('\nEncoding drugs via MolFormer (once, cached)...')
    unique_drugs = df.drop_duplicates('Drug_ID')[['Drug_ID', 'Drug']]
    drug_emb = embed_drugs(unique_drugs['Drug'].tolist())
    print(f'  {len(drug_emb)} drugs embedded -> {DRUG_DIM}d')

    splits = ['random', 'unseen_drug', 'unseen_cell'] if args.split == 'all' else [args.split]

    rows = []
    for split in splits:
        print(f'\n=== split: {split} ===')
        for seed in SEEDS:
            r = run_one(df, drug_emb, split, seed)
            rows.append(r)
            print(f"  seed={seed}  n_train={r['n_train']}  n_test={r['n_test']}  "
                  f"Pearson r={r['pearson_r']:.4f}  RMSE={r['rmse']:.3f}  "
                  f"MAE={r['mae']:.3f}  epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out['stage'] = 'stage4_gdsc_response'
    out = REPO_ROOT / f'metrics_{args.split}.csv'
    df_out.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    print('\n=== Summary (mean ± std per split) ===')
    g = df_out.groupby('split')[['pearson_r', 'rmse', 'mae']].agg(['mean', 'std']).round(4)
    print(g)


if __name__ == '__main__':
    main()
