"""Azure Blob Storage for raw clinical docs + graph snapshots. No-op locally (files already on disk)."""
from __future__ import annotations

from pathlib import Path

from src.config import settings


def _client():
    from azure.storage.blob import BlobServiceClient
    svc = BlobServiceClient.from_connection_string(settings.blob_connection_string)
    cc = svc.get_container_client(settings.blob_container)
    if not cc.exists():
        cc.create_container()
    return cc


def enabled() -> bool:
    return bool(settings.blob_connection_string)


def upload_file(path: Path, blob_name: str | None = None) -> bool:
    if not enabled():
        return False
    _client().upload_blob(blob_name or path.name, path.read_bytes(), overwrite=True)
    return True


def download_all(dest: str) -> list[Path]:
    """Pull raw documents from Blob into dest (ingestion source in azure mode)."""
    if not enabled():
        return []
    root = Path(dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cc, out = _client(), []
    for b in cc.list_blobs():
        if b.name.startswith("snapshots/"):
            continue
        target = (root / b.name).resolve()
        if not target.is_relative_to(root):      # reject '../x' and absolute blob names
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(cc.download_blob(b.name).readall())
        out.append(target)
    return out
