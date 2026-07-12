"""Execute every curriculum notebook in place, stopping on the first failure."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    notebooks = sorted((ROOT / "notebooks").glob("*/*.ipynb"))
    if not notebooks:
        raise SystemExit("No notebooks found. Run: python scripts/build_notebooks.py")

    for notebook in notebooks:
        print(f"Executing {notebook.relative_to(ROOT)}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=180",
                str(notebook),
            ],
            cwd=ROOT,
            check=True,
        )

    print(f"Executed {len(notebooks)} notebooks successfully.")


if __name__ == "__main__":
    main()
