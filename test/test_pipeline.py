"""Integration test: prepare splits -> train a config -> make a submission, via the scripts."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from bnp import features, fileio

REPO = Path(__file__).resolve().parents[1]


def run_script(name: str, *args: str | Path) -> None:
    """Run a script as the user would, with `src` importable."""
    subprocess.run([sys.executable, REPO / "scripts" / name, *map(str, args)], check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})


def test_pipeline(data_dir: Path, tmp_path: Path) -> None:
    """The three scripts chain together and produce a valid, traceable submission."""
    splits_dir, runs_dir, subs_dir = tmp_path / "splits", tmp_path / "runs", tmp_path / "subs"
    config = {"name": "tiny", "seed": 0, "device": "cpu", "use_holdout": True,
              "model": {"name": "baseline_edge_gnn", "hidden_dim": 8},
              "train": {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 2,
                        "patience": 2, "val_fraction": 0.25}}
    config_path = fileio.write(config, tmp_path / "tiny.yaml")

    run_script("prepare_splits.py", "--data-dir", data_dir, "--out", splits_dir, "--folds", 2,
               "--holdout-fraction", 0.2, "--family-distance", 5)
    run_script("train.py", "--config", config_path, "--data-dir", data_dir,
               "--splits", splits_dir / "splits.csv", "--out", runs_dir)
    run_script("make_submission.py", "--run", runs_dir / "tiny", "--out", subs_dir)

    run_files = {p.name for p in (runs_dir / "tiny").iterdir()}
    assert run_files == {"config.yaml", "manifest.json", "metrics.json", "oof.csv",
                         "holdout.csv", "test.csv", "history.csv", "models.pt"}
    assert fileio.read(runs_dir / "tiny" / "manifest.json")["commit"]
    result = fileio.read(subs_dir / "tiny" / "submission.csv")
    sample = fileio.read(data_dir / "sample_submission.csv")
    assert list(result.columns) == list(sample.columns)
    pd.testing.assert_series_equal(result.id, sample.id)
    assert result.Label.between(0, 1).all()
    assert (subs_dir / "tiny" / "config.yaml").exists()


def test_blend(tmp_path: Path) -> None:
    """Blending two submissions writes a valid file covering every test id, in order."""
    for name, labels in (("a", [0.1, 0.9, 0.5, 0.2]), ("b", [0.2, 0.8, 0.1, 0.3])):
        fileio.write(pd.DataFrame({"id": range(4), "Label": labels}),
                     tmp_path / "subs" / name / "submission.csv")
    fileio.write(pd.DataFrame({"id": range(4), "test_likeness": [0.1, 0.2, 0.9, 0.8]}),
                 tmp_path / "likeness.csv")
    run_script("blend.py", "--inputs", "a", "b", "--name", "ab", "--per-domain",
               "--subs", tmp_path / "subs", "--likeness", tmp_path / "likeness.csv")
    result = fileio.read(tmp_path / "subs" / "ab" / "submission.csv")
    assert list(result.columns) == ["id", "Label"] and result.id.tolist() == [0, 1, 2, 3]
    assert result.Label.between(0, 1).all() and result.Label[1] == result.Label.max()


def test_pretrain_then_finetune(data_dir: Path, tmp_path: Path) -> None:
    """Pretraining writes weights that a training run can start from."""
    model = {"name": "boolean_gnn", "hidden_dim": 8, "steps": 2, "mask_slot": True}
    pre_config = {"name": "pre", "seed": 0, "device": "cpu", "model": model,
                  "pretrain": {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "epochs": 2,
                               "mask_rate": 0.2, "val_fraction": 0.2}}
    run_script("pretrain.py", "--config", fileio.write(pre_config, tmp_path / "pre.yaml"),
               "--data-dir", data_dir, "--out", tmp_path / "pretrained")
    assert {p.name for p in (tmp_path / "pretrained" / "pre").iterdir()} == {
        "weights.pt", "config.yaml", "history.csv"}

    config = {"name": "tuned", "seed": 0, "device": "cpu", "use_holdout": False,
              "init": str(tmp_path / "pretrained" / "pre" / "weights.pt"), "model": model,
              "train": {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 2,
                        "patience": 2, "val_fraction": 0.25}}
    run_script("prepare_splits.py", "--data-dir", data_dir, "--out", tmp_path / "splits",
               "--folds", 2, "--holdout-fraction", 0.2, "--family-distance", 5)
    run_script("train.py", "--config", fileio.write(config, tmp_path / "tuned.yaml"),
               "--data-dir", data_dir, "--splits", tmp_path / "splits" / "splits.csv",
               "--out", tmp_path / "runs")
    assert fileio.read(tmp_path / "runs" / "tuned" / "test.csv").prediction.between(0, 1).all()


def test_rule_model_run(data_dir: Path, tmp_path: Path) -> None:
    """A `rule_counts` config trains through train.py and gives a valid submission."""
    config = {"name": "rules", "seed": 0, "device": "cpu", "validation": "family",
              "model": {"name": "rule_counts", "c": 0.1}}
    run_script("prepare_splits.py", "--data-dir", data_dir, "--out", tmp_path / "splits",
               "--folds", 2, "--holdout-fraction", 0.2, "--family-distance", 5)
    run_script("train.py", "--config", fileio.write(config, tmp_path / "rules.yaml"),
               "--data-dir", data_dir, "--splits", tmp_path / "splits" / "splits.csv",
               "--out", tmp_path / "runs")
    run_script("make_submission.py", "--run", tmp_path / "runs" / "rules",
               "--out", tmp_path / "subs")
    assert {p.name for p in (tmp_path / "runs" / "rules").iterdir()} == {
        "config.yaml", "manifest.json", "metrics.json", "oof.csv", "test.csv"}
    result = fileio.read(tmp_path / "subs" / "rules" / "submission.csv")
    assert result.Label.between(0, 1).all()
    assert len(result) == len(fileio.read(data_dir / "sample_submission.csv"))


def test_node_features_run(data_dir: Path, tmp_path: Path) -> None:
    """A Boolean GNN with per-gene features trains through the script; features are cached."""
    config = {"name": "feat", "seed": 0, "device": "cpu", "use_holdout": False,
              "model": {"name": "boolean_gnn", "hidden_dim": 8, "steps": 2,
                        "node_features": len(features.NODE_FEATURES)},
              "train": {"batch_size": 16, "lr": 0.01, "weight_decay": 0.0, "max_epochs": 1,
                        "patience": 1, "val_fraction": 0.25}}
    config_path = fileio.write(config, tmp_path / "feat.yaml")
    run_script("prepare_splits.py", "--data-dir", data_dir, "--out", tmp_path / "splits",
               "--folds", 2, "--holdout-fraction", 0.2, "--family-distance", 5)
    run_script("train.py", "--config", config_path, "--data-dir", data_dir,
               "--splits", tmp_path / "splits" / "splits.csv", "--out", tmp_path / "runs",
               "--features", tmp_path / "node_features.pt")
    cached = fileio.read(tmp_path / "node_features.pt")
    assert cached.shape[1:] == (53, len(features.NODE_FEATURES))
    assert fileio.read(tmp_path / "runs" / "feat" / "test.csv").prediction.between(0, 1).all()
