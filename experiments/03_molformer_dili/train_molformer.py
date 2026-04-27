"""
Stage 3 - MolFormer (IBM, 44M params SMILES transformer) on TDC DILI.

--mode frozen   : pooler output 한 번 캐싱 -> 3-layer MLP head 5 seed 학습 (빠름)
--mode finetune : backbone + head end-to-end 5 seed fine-tune (느림)

비교 기준: Stage 1 ChemProp+RDKit = 0.880 ± 0.024.
가설:
  H1 frozen probe >= 0.87 (ChemProp 수준 도달, 추론 1회만으로)
  H2 finetune >= frozen + 0.01 (backbone adaptation 이득)
  H3 VRAM < 8 GB (RTX 5060 Ti 16GB 여유)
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
from sklearn.metrics import (accuracy_score, average_precision_score,
                             roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

os.environ.setdefault('TDC_CACHE', 'D:/Code/Drug_effect_analysis/data/tdc_cache')
os.makedirs(os.environ['TDC_CACHE'], exist_ok=True)

from tdc.benchmark_group import admet_group  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MOLFORMER_NAME = 'ibm/MoLFormer-XL-both-10pct'
EMBED_DIM = 768
SEEDS = [1, 2, 3, 4, 5]

MAX_EPOCHS = 200
BATCH_SIZE = 64
EARLY_STOP_PATIENCE_FROZEN = 25
EARLY_STOP_PATIENCE_FINETUNE = 10  # fine-tune 은 빠르게 수렴/overfit
EARLY_STOP_MIN_DELTA = 1e-4

HEAD_HIDDEN = 300
HEAD_N_LAYERS = 3
HEAD_DROPOUT = 0.1

# fine-tune
FT_LR_BACKBONE = 1e-5
FT_LR_HEAD = 1e-3
FT_MAX_EPOCHS = 30
FT_BATCH_SIZE = 32
FT_MAX_LEN = 256


# ---------------------- tokenizer / model loader (once) ----------------------

_TOKENIZER = None
_BACKBONE = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(MOLFORMER_NAME, trust_remote_code=True)
    return _TOKENIZER


def get_backbone(device='cuda'):
    global _BACKBONE
    if _BACKBONE is None:
        _BACKBONE = AutoModel.from_pretrained(
            MOLFORMER_NAME, trust_remote_code=True, deterministic_eval=True
        ).to(device).eval()
    return _BACKBONE


# ---------------------- frozen embedding cache ----------------------

def _cache_key(smiles_list):
    m = hashlib.md5()
    for s in smiles_list:
        m.update(s.encode())
        m.update(b'\n')
    return m.hexdigest()[:16]


def embed_smiles(smiles_list, batch_size=64, max_len=256, device='cuda'):
    """Return (N, 768) numpy float32 embeddings via MolFormer pooler."""
    key = _cache_key(smiles_list)
    cache_file = CACHE_DIR / f'embed_{key}.npy'
    if cache_file.exists():
        return np.load(cache_file)

    tok = get_tokenizer()
    bb = get_backbone(device)

    feats = []
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True,
                      max_length=max_len, return_tensors='pt').to(device)
            out = bb(**enc)
            feats.append(out.pooler_output.cpu().numpy().astype(np.float32))
    arr = np.concatenate(feats, axis=0)
    np.save(cache_file, arr)
    return arr


# ---------------------- frozen mode: MLP head on cached embeddings ----------------------

class EmbeddingDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLPHead(pl.LightningModule):
    def __init__(self, input_dim=EMBED_DIM, hidden_dim=HEAD_HIDDEN,
                 n_layers=HEAD_N_LAYERS, dropout=HEAD_DROPOUT, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        layers = []
        dims = [input_dim] + [hidden_dim] * n_layers + [1]
        for i in range(len(dims) - 1):
            layers.append(tnn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(tnn.ReLU())
                layers.append(tnn.Dropout(dropout))
        self.net = tnn.Sequential(*layers)
        self.loss_fn = tnn.BCEWithLogitsLoss()

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log('train_loss', loss, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        loss = self.loss_fn(self(x), y)
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        return torch.sigmoid(self(x))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def run_frozen_seed(seed, bench, g, emb_train, emb_valid, emb_test):
    pl.seed_everything(seed, workers=True)
    y_train = g.get_train_valid_split(seed=seed, benchmark='DILI', split_type='default')[0]['Y'].values
    y_valid = g.get_train_valid_split(seed=seed, benchmark='DILI', split_type='default')[1]['Y'].values
    y_test = bench['test']['Y'].values.astype(int)

    train_ds = EmbeddingDataset(emb_train, y_train)
    valid_ds = EmbeddingDataset(emb_valid, y_valid)
    test_ds = EmbeddingDataset(emb_test, y_test.astype(np.float32))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MLPHead()
    with tempfile.TemporaryDirectory() as ckpt_dir:
        early_stop = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE_FROZEN,
                                   mode='min', min_delta=EARLY_STOP_MIN_DELTA)
        checkpoint = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min',
                                     save_top_k=1, filename='best')
        trainer = pl.Trainer(
            accelerator='gpu', devices=1, max_epochs=MAX_EPOCHS,
            enable_progress_bar=False, enable_model_summary=False, logger=False,
            deterministic=True, callbacks=[early_stop, checkpoint],
        )
        t0 = time.time()
        trainer.fit(model, train_loader, valid_loader)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = MLPHead.load_from_checkpoint(checkpoint.best_model_path) if checkpoint.best_model_path else model
        preds = trainer.predict(best, test_loader)
        y_pred = torch.cat(preds).cpu().numpy().reshape(-1)

    return dict(
        mode='frozen', seed=seed,
        auroc=roc_auc_score(y_test, y_pred),
        auprc=average_precision_score(y_test, y_pred),
        acc=accuracy_score(y_test, (y_pred >= 0.5).astype(int)),
        epochs_run=epochs_run, train_time=train_time,
    )


# ---------------------- fine-tune mode: whole model end-to-end ----------------------

class SmilesDataset(Dataset):
    def __init__(self, smiles_list, y):
        self.smi = list(smiles_list)
        self.y = np.asarray(y, dtype=np.float32)

    def __len__(self):
        return len(self.smi)

    def __getitem__(self, idx):
        return self.smi[idx], self.y[idx]


def make_collate(tokenizer, max_len=FT_MAX_LEN):
    def _collate(batch):
        smis = [b[0] for b in batch]
        ys = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        enc = tokenizer(smis, padding=True, truncation=True,
                        max_length=max_len, return_tensors='pt')
        return enc['input_ids'], enc['attention_mask'], ys
    return _collate


class MolFormerClassifier(pl.LightningModule):
    def __init__(self, model_name=MOLFORMER_NAME,
                 hidden_dim=HEAD_HIDDEN, n_layers=HEAD_N_LAYERS, dropout=HEAD_DROPOUT,
                 lr_backbone=FT_LR_BACKBONE, lr_head=FT_LR_HEAD):
        super().__init__()
        self.save_hyperparameters(ignore=[])
        self.backbone = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, deterministic_eval=True
        )
        layers = []
        dims = [EMBED_DIM] + [hidden_dim] * n_layers + [1]
        for i in range(len(dims) - 1):
            layers.append(tnn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(tnn.ReLU())
                layers.append(tnn.Dropout(dropout))
        self.head = tnn.Sequential(*layers)
        self.loss_fn = tnn.BCEWithLogitsLoss()

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(out.pooler_output).squeeze(-1)

    def training_step(self, batch, batch_idx):
        ids, mask, y = batch
        loss = self.loss_fn(self(ids, mask), y)
        self.log('train_loss', loss, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        ids, mask, y = batch
        loss = self.loss_fn(self(ids, mask), y)
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        ids, mask, _ = batch
        return torch.sigmoid(self(ids, mask)).float()  # bf16 -> fp32 for numpy

    def configure_optimizers(self):
        return torch.optim.Adam([
            {'params': self.backbone.parameters(), 'lr': self.hparams.lr_backbone},
            {'params': self.head.parameters(), 'lr': self.hparams.lr_head},
        ])


def run_finetune_seed(seed, bench, g):
    pl.seed_everything(seed, workers=True)
    train_df, valid_df = g.get_train_valid_split(seed=seed, benchmark='DILI', split_type='default')
    test_df = bench['test']

    tok = get_tokenizer()
    collate = make_collate(tok)

    train_loader = DataLoader(SmilesDataset(train_df['Drug'], train_df['Y']),
                              batch_size=FT_BATCH_SIZE, shuffle=True, num_workers=0,
                              collate_fn=collate)
    valid_loader = DataLoader(SmilesDataset(valid_df['Drug'], valid_df['Y']),
                              batch_size=FT_BATCH_SIZE, shuffle=False, num_workers=0,
                              collate_fn=collate)
    test_loader = DataLoader(SmilesDataset(test_df['Drug'], test_df['Y']),
                             batch_size=FT_BATCH_SIZE, shuffle=False, num_workers=0,
                             collate_fn=collate)

    model = MolFormerClassifier()
    with tempfile.TemporaryDirectory() as ckpt_dir:
        early_stop = EarlyStopping(monitor='val_loss', patience=EARLY_STOP_PATIENCE_FINETUNE,
                                   mode='min', min_delta=EARLY_STOP_MIN_DELTA)
        checkpoint = ModelCheckpoint(dirpath=ckpt_dir, monitor='val_loss', mode='min',
                                     save_top_k=1, filename='best')
        trainer = pl.Trainer(
            accelerator='gpu', devices=1, max_epochs=FT_MAX_EPOCHS,
            enable_progress_bar=False, enable_model_summary=False, logger=False,
            deterministic=True, callbacks=[early_stop, checkpoint],
            precision='bf16-mixed',  # fp16은 attention softmax에서 NaN 유발
        )
        t0 = time.time()
        trainer.fit(model, train_loader, valid_loader)
        train_time = time.time() - t0
        epochs_run = trainer.current_epoch
        best = MolFormerClassifier.load_from_checkpoint(checkpoint.best_model_path) if checkpoint.best_model_path else model
        preds = trainer.predict(best, test_loader)
        y_pred = torch.cat(preds).cpu().numpy().reshape(-1)

    y_test = test_df['Y'].values.astype(int)
    return dict(
        mode='finetune', seed=seed,
        auroc=roc_auc_score(y_test, y_pred),
        auprc=average_precision_score(y_test, y_pred),
        acc=accuracy_score(y_test, (y_pred >= 0.5).astype(int)),
        epochs_run=epochs_run, train_time=train_time,
    )


# ---------------------- main ----------------------

def summarize(df):
    print('\n=== Summary (5 seeds) ===')
    g = df.groupby('mode')[['auroc', 'auprc', 'acc']].agg(['mean', 'std']).round(4)
    print(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['frozen', 'finetune', 'both'], default='frozen')
    args = ap.parse_args()

    print(f'torch {torch.__version__} | cuda {torch.cuda.is_available()} | '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}')
    print(f'mode={args.mode}  seeds={SEEDS}  model={MOLFORMER_NAME}')

    g = admet_group(path=os.environ['TDC_CACHE'])
    bench = g.get('DILI')

    rows = []

    if args.mode in ('frozen', 'both'):
        # test split is fixed; valid/train is seed-dependent so we embed union of all seeds' train/val + test
        all_train_val_smi = set(bench['train_val']['Drug'])
        test_smi = bench['test']['Drug'].tolist()
        train_val_smi = list(all_train_val_smi)

        print(f'\n[frozen] embedding {len(train_val_smi)} train_val + {len(test_smi)} test SMILES via MolFormer...')
        t0 = time.time()
        emb_tv_map = {s: e for s, e in zip(train_val_smi, embed_smiles(train_val_smi))}
        emb_test = embed_smiles(test_smi)
        print(f'  embed time: {time.time() - t0:.1f}s (cached afterward)')

        for seed in SEEDS:
            train_df, valid_df = g.get_train_valid_split(seed=seed, benchmark='DILI', split_type='default')
            emb_train = np.stack([emb_tv_map[s] for s in train_df['Drug']])
            emb_valid = np.stack([emb_tv_map[s] for s in valid_df['Drug']])
            r = run_frozen_seed(seed, bench, g, emb_train, emb_valid, emb_test)
            rows.append(r)
            print(f"  [frozen] seed={seed}  AUROC={r['auroc']:.4f}  "
                  f"AUPRC={r['auprc']:.4f}  Acc={r['acc']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    if args.mode in ('finetune', 'both'):
        for seed in SEEDS:
            r = run_finetune_seed(seed, bench, g)
            rows.append(r)
            print(f"  [finetune] seed={seed}  AUROC={r['auroc']:.4f}  "
                  f"AUPRC={r['auprc']:.4f}  Acc={r['acc']:.4f}  "
                  f"epochs={r['epochs_run']}  t={r['train_time']:.1f}s")

    df = pd.DataFrame(rows)
    df['stage'] = 'stage3_molformer_dili'
    out = REPO_ROOT / f'metrics_{args.mode}.csv'
    df.to_csv(out, index=False)
    print(f'\nsaved -> {out}')

    summarize(df)


if __name__ == '__main__':
    main()
