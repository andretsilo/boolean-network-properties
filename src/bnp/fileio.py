"""
Read and write project files. This is the only module that touches the file system.

The file type is chosen by extension: `.pt` (torch objects, e.g. lists of PyG graphs), `.csv`
(pandas DataFrame, no index), `.yaml` (plain dicts, key order kept) and `.json`.
"""
import json
from pathlib import Path

import pandas as pd
import torch
import yaml


def read(path: str | Path) -> object:
    """
    Read a file, choosing the format from its extension.

    ### Inputs:
    - `path`: file to read (`.pt`, `.csv`, `.yaml`/`.yml` or `.json`)

    ### Outputs:
    - the loaded object: torch object, DataFrame, or dict/list
    """
    path = Path(path)
    if path.suffix == ".pt":
        # weights_only=False: competition files hold PyG Data objects, not plain tensors
        return torch.load(path, weights_only=False)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"Unsupported file type: {path.suffix}")


def write(obj: object, path: str | Path) -> Path:
    """
    Write an object to a file, choosing the format from the extension. Parent folders are created.

    ### Inputs:
    - `obj`: torch object for `.pt`, DataFrame for `.csv`, dict/list for `.yaml` and `.json`
    - `path`: destination file

    ### Outputs:
    - `path` as a `Path`
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pt":
        torch.save(obj, path)
    elif path.suffix == ".csv":
        obj.to_csv(path, index=False)
    elif path.suffix in (".yaml", ".yml"):
        path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")
    elif path.suffix == ".json":
        path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return path
