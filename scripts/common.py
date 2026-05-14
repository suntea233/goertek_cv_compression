from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def ensure_dir(path: str | Path) -> Path:
    path = resolve_path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_images(path: str | Path) -> list[Path]:
    path = resolve_path(path)
    if not path.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in exts)


def dir_size_mb(path: str | Path) -> float:
    path = resolve_path(path)
    if not path.exists():
        return 0.0
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def copy_to_models(src: str | Path, models_dir: str | Path = "models") -> Path:
    src = resolve_path(src)
    dst_dir = ensure_dir(models_dir)
    dst = dst_dir / src.name
    if not src.exists():
        raise FileNotFoundError(src)
    if src.resolve() == dst.resolve():
        return dst
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)
    return dst


def first_existing(paths: Iterable[str | Path]) -> Path | None:
    for path in paths:
        candidate = resolve_path(path)
        if candidate.exists():
            return candidate
    return None
