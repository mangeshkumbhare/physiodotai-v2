"""Authenticated knowledge-index upload for the Render persistent disk."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

import faiss
from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.rag.hybrid_search import invalidate_bm25_cache
from app.vectorstore.faiss_store import invalidate_store_cache
from config.settings import settings

router = APIRouter()

MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_UNPACKED_BYTES = 200 * 1024 * 1024
REQUIRED_FILES = {"index.faiss", "docstore.json", "manifest.json"}
SUPPORTED_EMBEDDING_MODELS = {
    "ollama:nomic-embed-text",
}


def _check_upload_token(request: Request) -> None:
    expected = os.environ.get("KB_INDEX_UPLOAD_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=404, detail="Knowledge-index upload is disabled.")
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid upload authorization.")


def _validate_index(directory: Path) -> dict:
    try:
        index = faiss.read_index(str(directory / "index.faiss"))
        with (directory / "docstore.json").open(encoding="utf-8") as stream:
            documents = json.load(stream)
        with (directory / "manifest.json").open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail="The uploaded index files are invalid.") from exc

    if index.d != 768 or index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise HTTPException(status_code=422, detail="Index must be 768-dimensional cosine/IP FAISS.")
    if not isinstance(documents, dict) or len(documents) != index.ntotal:
        raise HTTPException(status_code=422, detail="Index and document-store counts do not match.")
    if set(documents) != {str(i) for i in range(index.ntotal)}:
        raise HTTPException(status_code=422, detail="Document-store IDs do not match FAISS IDs.")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("text"), str)
        or not isinstance(item.get("metadata"), dict)
        for item in documents.values()
    ):
        raise HTTPException(status_code=422, detail="Document-store entries have an invalid shape.")

    models = {
        str(item.get("embedding_model", "")).lower()
        for item in manifest.values()
        if isinstance(item, dict)
    } if isinstance(manifest, dict) else set()
    if not models or not models.issubset(SUPPORTED_EMBEDDING_MODELS):
        raise HTTPException(
            status_code=422,
            detail="Index embedding provenance is missing or incompatible with V2.",
        )
    return {"chunks": index.ntotal, "embedding_models": sorted(models)}


def _extract_archive(archive_path: Path, staging: Path) -> dict:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != len(set(names)) or set(names) != REQUIRED_FILES:
                raise HTTPException(
                    status_code=422,
                    detail="Archive must contain only index.faiss, docstore.json, and manifest.json.",
                )
            if sum(entry.file_size for entry in entries) > MAX_UNPACKED_BYTES:
                raise HTTPException(status_code=413, detail="Unpacked index exceeds the size limit.")
            total_written = 0
            for entry in entries:
                mode = entry.external_attr >> 16
                if (
                    entry.is_dir()
                    or Path(entry.filename).name != entry.filename
                    or stat.S_ISLNK(mode)
                    or entry.file_size > MAX_UNPACKED_BYTES
                ):
                    raise HTTPException(status_code=422, detail="Archive contains an unsafe entry.")
                with archive.open(entry) as source, (staging / entry.filename).open("wb") as target:
                    entry_written = 0
                    while chunk := source.read(1024 * 1024):
                        entry_written += len(chunk)
                        total_written += len(chunk)
                        if (
                            entry_written > entry.file_size
                            or total_written > MAX_UNPACKED_BYTES
                        ):
                            raise HTTPException(
                                status_code=413,
                                detail="Unpacked index exceeds the size limit.",
                            )
                        target.write(chunk)
                    if entry_written != entry.file_size:
                        raise HTTPException(
                            status_code=422,
                            detail="Archive entry size does not match its metadata.",
                        )
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid ZIP archive.") from exc
    return _validate_index(staging)


@router.post("/index", summary="Install the private knowledge index")
async def upload_index(request: Request, file: UploadFile = File(...)) -> dict:
    _check_upload_token(request)
    if file.filename is None or Path(file.filename).suffix.lower() != ".zip":
        raise HTTPException(status_code=415, detail="Upload a ZIP archive.")

    data_dir = settings.faiss_index_path.parent.parent
    data_dir.mkdir(parents=True, exist_ok=True)
    fd, archive_name = tempfile.mkstemp(prefix=".index-upload-", suffix=".zip", dir=data_dir)
    archive_path = Path(archive_name)
    staging_root: Path | None = None
    try:
        total = 0
        with os.fdopen(fd, "wb") as destination:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded archive exceeds the size limit.")
                destination.write(chunk)

        staging_root = Path(tempfile.mkdtemp(prefix=".index-staging-", dir=data_dir))
        staging_index = staging_root / "faiss_index"
        staging_index.mkdir()
        details = _extract_archive(archive_path, staging_index)

        target = settings.faiss_index_path.parent
        backup = data_dir / f".faiss-index-backup-{secrets.token_hex(6)}"
        if target.exists():
            os.replace(target, backup)
        try:
            os.replace(staging_index, target)
        except OSError:
            if backup.exists():
                os.replace(backup, target)
            raise
        if backup.exists():
            shutil.rmtree(backup)

        invalidate_store_cache()
        invalidate_bm25_cache()
        return {"installed": True, **details}
    finally:
        archive_path.unlink(missing_ok=True)
        if staging_root is not None:
            shutil.rmtree(staging_root, ignore_errors=True)
