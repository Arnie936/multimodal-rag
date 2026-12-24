
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STORAGE_ROOT = PROJECT_ROOT / "storage"


def upload_file(
    file_bytes: bytes,
    storage_path: str,
    mime_type: str,
) -> str:
    # Prevent paths from escaping the storage directory.
    root = STORAGE_ROOT.resolve()
    destination = (root / storage_path).resolve()

    if not destination.is_relative_to(root):
        raise ValueError("Invalid storage path")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(file_bytes)

    return storage_path


def download_file(storage_path: str) -> bytes:
    root = STORAGE_ROOT.resolve()
    source = (root / storage_path).resolve()

    if not source.is_relative_to(root):
        raise ValueError("Invalid storage path")

    return source.read_bytes()


def delete_file(storage_path: str):
    root = STORAGE_ROOT.resolve()
    target = (root / storage_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError("Invalid storage path")

    if target.exists():
        target.unlink()


def file_exists(storage_path: str) -> bool:
    root = STORAGE_ROOT.resolve()
    target = (root / storage_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError("Invalid storage path")

    return target.is_file()
