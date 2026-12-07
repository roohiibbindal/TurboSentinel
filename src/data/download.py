"""Reproducible download of the NASA C-MAPSS turbofan dataset.

Source: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation", PHM 2008. NASA Prognostics Center of
Excellence data repository (public domain). Files are fetched from a GitHub mirror
of the original archive and verified against SHA-256 checksums, so a corrupted or
altered mirror is rejected rather than silently used.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
from pathlib import Path

from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.repro import file_sha256

log = get_logger("data.download")

CHECKSUMS: dict[str, str] = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


class DownloadError(RuntimeError):
    """Raised when no mirror yields a file with the expected checksum."""


def _fetch(url: str, dest: Path, timeout: int = 60) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp, tempfile.NamedTemporaryFile(
        delete=False, dir=dest.parent
    ) as tmp:
        shutil.copyfileobj(resp, tmp)
    Path(tmp.name).replace(dest)


def download_cmapss(raw_dir: Path, mirrors: list[str], force: bool = False) -> list[Path]:
    """Download every C-MAPSS file into ``raw_dir`` and verify its checksum.

    Files already present with a valid checksum are skipped (idempotent).
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, expected in CHECKSUMS.items():
        dest = raw_dir / name
        if dest.exists() and not force and file_sha256(dest) == expected:
            log.info("cached", extra={"file": name})
            written.append(dest)
            continue
        last_err: Exception | None = None
        for mirror in mirrors:
            url = f"{mirror.rstrip('/')}/{name}"
            try:
                _fetch(url, dest)
                actual = file_sha256(dest)
                if actual != expected:
                    raise DownloadError(f"checksum mismatch for {name}: {actual}")
                log.info("downloaded", extra={"file": name, "bytes": dest.stat().st_size})
                written.append(dest)
                break
            except Exception as exc:  # noqa: BLE001 - try the next mirror
                last_err = exc
                dest.unlink(missing_ok=True)
                log.warning("mirror failed", extra={"url": url, "error": str(exc)})
        else:
            raise DownloadError(
                f"Could not download {name}. Place the C-MAPSS files manually in {raw_dir}."
            ) from last_err
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NASA C-MAPSS data")
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()
    cfg = load_config()
    files = download_cmapss(cfg.path(cfg.data.raw_dir), cfg.data.mirrors, force=args.force)
    log.info("done", extra={"n_files": len(files)})


if __name__ == "__main__":
    main()
