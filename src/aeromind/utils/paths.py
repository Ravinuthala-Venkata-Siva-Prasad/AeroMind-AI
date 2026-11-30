from pathlib import Path
from aeromind.core.config import settings


def project_path(*parts: str) -> Path:
    """Build a path relative to the AeroMind project root."""
    return settings.PROJECT_ROOT.joinpath(*parts)


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
