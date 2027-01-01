"""Run provenance metadata collection for reproducible v2 benchmark artifacts."""

from datetime import datetime, timezone
import platform
import subprocess
from typing import Any


def get_git_state() -> tuple[str | None, bool | None]:
    """Return ``(commit_sha, is_dirty)`` from git, or ``(None, None)`` if unavailable."""
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if sha_proc.returncode != 0:
            return (None, None)
        sha = sha_proc.stdout.strip() or None

        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return (sha, dirty)
    except (OSError, subprocess.SubprocessError):
        return (None, None)


def collect_provenance(
    *,
    model: str,
    model_version: str | None = None,
    seed: int | None = None,
    policy: str | None = None,
    config: dict[str, Any] | None = None,
    schema_version: str = "v2",
) -> dict[str, Any]:
    """Build a JSON-serializable provenance block for every benchmark run."""
    commit, dirty = get_git_state()
    return {
        "schema_version": schema_version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": platform.python_version(),
        "model": model,
        "model_version": model_version,
        "seed": seed,
        "policy": policy,
        "config": dict(config) if config is not None else {},
    }
