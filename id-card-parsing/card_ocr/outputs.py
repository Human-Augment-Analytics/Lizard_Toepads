"""Validate destinations before replacing a run or a JSON/CSV prediction pair."""

import json
from pathlib import Path


def check_run_directory(output: Path, marker: str, *, inputs, replace: bool = True) -> None:
    """Only replace a managed run, never the scans or files used to build it."""
    root = output.resolve()
    if output.is_symlink() or root == root.parent or output.name in ("", ".."):
        raise ValueError(f"Output must be a run directory: {output}")
    if any(Path(source).resolve().is_relative_to(root) for source in inputs if source is not None):
        raise ValueError(f"Output would replace an input: {output}")
    if not output.exists():
        return
    if not replace:
        raise FileExistsError(f"Output already exists: {output}; use --replace to rebuild")
    manifest = output / marker
    if manifest.is_file() and not manifest.is_symlink():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(previous, dict):
            if marker == "manifest.json":
                if (previous.get("version") == 2 and isinstance(previous.get("recipe"), str)
                        and isinstance(previous.get("images"), list)
                        and isinstance(previous.get("samples"), list)):
                    return
            elif (previous.get("version") == 1 and isinstance(previous.get("scans"), list)
                  and isinstance(previous.get("fields"), list)):
                return
    raise FileExistsError(f"Output is not a previous {marker} run: {output}")


def check_prediction_files(path: Path, *, replace: bool, inputs=()) -> None:
    """Keep both files distinct and preserve any input manifest and rules."""
    if path.suffix.lower() == ".csv":
        raise ValueError("Choose a JSON output filename. The CSV is written alongside it.")
    sources = {Path(source).resolve() for source in inputs if source is not None}
    for target in (path, path.with_suffix(".csv")):
        if target.resolve() in sources:
            raise ValueError(f"Output would replace an input: {target}")
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Prediction output must be a regular file: {target}")
        if target.exists() and not replace:
            raise FileExistsError(f"Predictions already exist: {target}; use --replace to rerun")
