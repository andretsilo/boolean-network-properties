"""
Train models and evaluate them with cross-validation.

`fit_one` trains one model with early stopping on its own validation graphs. `run_cv` trains one
model per fold on the stored splits (see `data.make_splits`) and returns out-of-fold, holdout and
test predictions with their AUROC scores. Predictions are probabilities of psi.
"""
import copy
import random
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from bnp import data, models


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and GPU) random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    """The requested device, falling back to CPU when the GPU is asked for but unavailable."""
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def predict(model: nn.Module, graphs: list[Data], device: torch.device,
            batch_size: int = 256) -> np.ndarray:
    """Probabilities of psi `[n_graphs]`, in the order of `graphs`."""
    model.eval()
    with torch.no_grad():
        logits = [model(batch.to(device)).cpu() for batch in DataLoader(graphs, batch_size)]
    return torch.sigmoid(torch.cat(logits)).numpy()


def start_from(model: nn.Module, state: dict) -> None:
    """Copy pretrained weights into `model`, except its classifier head (`readout`)."""
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("readout")},
                          strict=False)


def fit_one(model: nn.Module, train: list[Data], val: list[Data], config: dict,
            device: torch.device, seed: int) -> pd.DataFrame:
    """
    Train one model, stopping early on validation AUROC; the best epoch's weights are restored.

    ### Inputs:
    - `model`: untrained model (moved to `device` in place)
    - `train`: graphs to learn from (with `y`)
    - `val`: graphs used only to choose the stopping epoch
    - `config`: `batch_size`, `lr`, `weight_decay`, `max_epochs`, `patience`
    - `device`: training device
    - `seed`: seed of the batch shuffling

    ### Outputs:
    - `history`: one row per epoch: `epoch`, `train_loss`, `val_auroc`
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                  weight_decay=config["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_labels = np.array([graph.y.item() for graph in val])
    history, best_auc, best_epoch, best_state = [], -np.inf, 0, None
    for epoch in range(config["max_epochs"]):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
        val_auc = roc_auc_score(val_labels, predict(model, val, device))
        history.append({"epoch": epoch, "train_loss": total_loss / len(train),
                        "val_auroc": val_auc})
        if val_auc > best_auc:
            best_auc, best_epoch, best_state = val_auc, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(best_state)
    return pd.DataFrame(history)


def run_cv(train: list[Data], test: list[Data], splits: pd.DataFrame, config: dict,
           device: torch.device, init_state: dict | None = None) -> dict:
    """
    Cross-validate one config: one model per fold, scored on the fold it never saw.

    Each fold model trains on the other folds minus an inner validation part (a share
    `val_fraction` of them, used only for early stopping). With `use_holdout`, graphs of both
    holdouts (test-like and edge-shift) are never trained on and every fold model predicts them;
    otherwise folds are rebuilt over all graphs (final-submission mode). With
    `validation: family`, folds are the family folds instead: holdouts are ignored and each graph
    is scored by a model that saw no graph of its family (early stopping included). Test and
    holdout predictions are averaged over fold models.

    ### Inputs:
    - `train`, `test`: graphs from `data.load_dataset`
    - `splits`: table from `data.make_splits` (`id`, `label`, `group`, `fold`, `holdout`,
      `shift_holdout`, `family`, `family_fold`)
    - `config`: run config with `seed`, `use_holdout`, `model` and `train` entries, and optional
      `validation` ("random", the default, or "family")
    - `device`: training device
    - `init_state`: pretrained weights every fold model starts from (see `start_from`)

    ### Outputs:
    dict with:
    - `metrics`: `fold_auroc` (list), `mean_auroc`, `std_auroc`, `oof_auroc`, `holdout_auroc`
      (test-like) and `shift_auroc` (edge-shift), both None without holdout, and `validation`
    - `oof`: DataFrame `id`, `fold`, `prediction` for every scored train graph
    - `holdout`: DataFrame `id`, `holdout`, `shift_holdout`, `prediction` for every graph of
      either holdout (empty without holdout)
    - `test`: DataFrame `id`, `prediction` for every test graph
    - `history`: per-epoch training history of all folds (`fold` column added)
    - `models`: weights of each fold model (CPU state dicts), for explanations

    ### Notes:
    GPU training is not bit-for-bit reproducible; a warning is raised when using it.
    """
    seed, train_config = config["seed"], config["train"]
    labels, groups = splits.label.to_numpy(), splits.group.to_numpy()
    validation = config.get("validation", "random")
    if validation == "family":
        # whole families are scored by models that never saw them
        holdout = np.zeros(len(splits), dtype=bool)
        folds, groups = splits.family_fold.to_numpy(), splits.family.to_numpy()
    elif config["use_holdout"]:
        holdout = (splits.holdout | splits.shift_holdout).to_numpy()
        folds = splits.fold.to_numpy()
    else:
        # final-submission mode: also learn from the most test-like graphs
        holdout = np.zeros(len(splits), dtype=bool)
        folds = data.assign_folds(labels, groups, splits.fold.max() + 1, seed)
    if device.type == "cuda":
        warnings.warn("GPU training is not bit-for-bit reproducible (expect ~1e-3 AUROC noise).")

    n_folds = folds.max() + 1
    holdout_graphs = [train[i] for i in np.flatnonzero(holdout)]
    oof = np.full(len(train), np.nan)
    holdout_pred, test_pred = np.zeros(len(holdout_graphs)), np.zeros(len(test))
    fold_auroc, histories, states = [], [], []
    for fold in range(n_folds):
        train_idx = np.flatnonzero((folds != fold) & ~holdout)
        score_idx = np.flatnonzero(folds == fold)
        # inner split of the training folds, only used to pick the stopping epoch
        inner = data.assign_folds(labels[train_idx], groups[train_idx],
                                  round(1 / train_config["val_fraction"]), seed + fold)
        seed_everything(seed + fold)
        model = models.build_model(config["model"])
        if init_state is not None:
            start_from(model, init_state)
        history = fit_one(model, [train[i] for i in train_idx[inner != 0]],
                          [train[i] for i in train_idx[inner == 0]], train_config, device,
                          seed + fold)
        histories.append(history.assign(fold=fold))

        oof[score_idx] = predict(model, [train[i] for i in score_idx], device)
        fold_auroc.append(float(roc_auc_score(labels[score_idx], oof[score_idx])))
        if holdout_graphs:
            holdout_pred += predict(model, holdout_graphs, device) / n_folds
        test_pred += predict(model, test, device) / n_folds
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
        print(f"fold {fold}: AUROC {fold_auroc[-1]:.4f}, "
              f"best epoch {int(history.val_auroc.idxmax())} of {len(history)}")

    scored, ids = ~holdout, splits.id.to_numpy()
    held = pd.DataFrame({"id": ids[holdout], "holdout": splits.holdout.to_numpy()[holdout],
                         "shift_holdout": splits.shift_holdout.to_numpy()[holdout],
                         "prediction": holdout_pred})

    def held_auroc(flag: str) -> float | None:
        part = held[held[flag]]
        return float(roc_auc_score(labels[part.id], part.prediction)) if len(part) else None

    metrics = {
        "fold_auroc": fold_auroc,
        "mean_auroc": float(np.mean(fold_auroc)),
        "std_auroc": float(np.std(fold_auroc)),
        "oof_auroc": float(roc_auc_score(labels[scored], oof[scored])),
        "holdout_auroc": held_auroc("holdout"),
        "shift_auroc": held_auroc("shift_holdout"),
        "validation": validation,
    }
    return {
        "metrics": metrics,
        "oof": pd.DataFrame({"id": ids[scored], "fold": folds[scored], "prediction": oof[scored]}),
        "holdout": held,
        "test": pd.DataFrame({"id": np.arange(len(test)), "prediction": test_pred}),
        "history": pd.concat(histories, ignore_index=True),
        "models": states,
    }
