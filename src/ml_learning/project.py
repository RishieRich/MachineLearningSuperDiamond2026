"""Project paths and dataset loading."""

from pathlib import Path

import pandas as pd


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest parent containing the project configuration."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Could not find pyproject.toml in this path or its parents")


def load_dataset(filename: str, root: Path | None = None) -> pd.DataFrame:
    """Load a CSV from the project's data directory."""
    project_root = root or find_project_root()
    path = project_root / "data" / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python scripts/generate_datasets.py"
        )
    return pd.read_csv(path)
