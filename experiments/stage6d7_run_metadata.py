from __future__ import annotations

import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def prepare_clean_output(output_dir: str | Path, managed_names: Iterable[str]) -> Path:
    """Create an output directory and remove only this runner's stale files."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name in managed_names:
        path = output / name
        if path.is_file() or path.is_symlink():
            path.unlink()
    return output


def build_run_metadata(
    *,
    root: str | Path,
    template_file: str | Path,
    calibration_layer_ids: Sequence[str | int],
    code_path_version: str,
    clean_output: bool = True,
) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    return {
        "run_id": f"{started.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}",
        "run_started_at": started.isoformat(),
        "git_commit_hash": _git_commit_hash(Path(root)),
        "git_worktree_dirty": _git_worktree_dirty(Path(root)),
        "template_file": str(template_file),
        "calibration_layer_ids": [str(layer_id) for layer_id in calibration_layer_ids],
        "clean_output": bool(clean_output),
        "code_path_version": code_path_version,
        "run_complete": False,
    }


def finalize_run_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(metadata)
    result["run_completed_at"] = datetime.now(timezone.utc).isoformat()
    result["run_complete"] = True
    return result


def write_run_metadata(path: str | Path, metadata: Mapping[str, Any]) -> None:
    Path(path).write_text(json.dumps(dict(metadata), indent=2), encoding="utf-8")


def _git_commit_hash(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"


def _git_worktree_dirty(root: Path) -> bool | None:
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return None
