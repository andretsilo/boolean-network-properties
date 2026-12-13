"""
Pretrain a model on masked edge types over all train and test graphs (labels never used).

Writes `<out>/<config name>/`: `weights.pt` (model state dict), `config.yaml` and `history.csv`.
A training config starts from these weights with `init: <out>/<name>/weights.pt` and the same
`model` entry.

Usage: python scripts/pretrain.py --config configs/pretrain_boolean.yaml
"""
import argparse
from pathlib import Path

from bnp import data, fileio, models, pretraining, training


def main(argv: list[str] | None = None) -> None:
    """Pretrain the config's model and save its weights and history."""
    parser = argparse.ArgumentParser(description="Self-supervised pretraining.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/pretrained"))
    args = parser.parse_args(argv)

    config = fileio.read(args.config)
    device = training.resolve_device(config["device"])
    print(f"pretrain {config['name']} on {device}")
    train, test = data.load_dataset(args.data_dir)
    training.seed_everything(config["seed"])
    model = models.build_model(config["model"])
    history = pretraining.pretrain(model, train + test, config["pretrain"], device,
                                   config["seed"])

    out_dir = args.out / config["name"]
    fileio.write(model.cpu().state_dict(), out_dir / "weights.pt")
    fileio.write(config, out_dir / "config.yaml")
    fileio.write(history, out_dir / "history.csv")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
