"""Minimal resumable FTP client for the Smart Engines dataset server (ftp://smartengines.com).

* ``download``: resumes partial files (FTP ``REST``) and verifies an optional MD5.
* ``stream_tar_members``: streams a remote tar and extracts only the wanted members, so a
  10 GB archive never has to be stored; the archive MD5 is verified on the fly.
"""

import ftplib
import hashlib
import logging
import tarfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from mrz.utils.logging import get_logger
from mrz.utils.progress import byte_bar

logger = get_logger(__name__)

SMARTENGINES_HOST = "smartengines.com"
_CHUNK = 1 << 20
_PROGRESS_MIN_BYTES = 50_000_000  # files below this size get no progress bar of their own


class ChecksumMismatchError(RuntimeError):
    """A downloaded file does not match its published MD5."""


class _HashingReader:
    """File-like wrapper hashing everything read through it (for streamed archives)."""

    def __init__(self, raw: BinaryIO, on_read: Callable[[int], object] | None = None) -> None:
        self._raw = raw
        self._on_read = on_read
        self.md5 = hashlib.md5()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        data = self._raw.read(size)
        self.md5.update(data)
        self.bytes_read += len(data)
        if self._on_read is not None:
            self._on_read(len(data))
        return data


def md5_of(path: Path) -> str:
    """MD5 hex digest of a local file."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FtpClient:
    """Anonymous FTP client with automatic reconnects and bounded retries."""

    def __init__(self, host: str = SMARTENGINES_HOST, timeout: float = 120.0, retries: int = 5):
        self.host = host
        self.timeout = timeout
        self.retries = retries
        self._ftp: ftplib.FTP | None = None

    def _connection(self) -> ftplib.FTP:
        if self._ftp is None:
            ftp = ftplib.FTP(self.host, timeout=self.timeout)
            ftp.login()
            ftp.voidcmd("TYPE I")
            self._ftp = ftp
        return self._ftp

    def close(self) -> None:
        """Close the control connection (ignores errors on an already broken connection)."""
        if self._ftp is not None:
            try:
                self._ftp.quit()
            except (ftplib.Error, OSError, EOFError):
                self._ftp.close()
            self._ftp = None

    def _retry(self, action: Callable[[ftplib.FTP], object], what: str) -> object:
        for attempt in range(1, self.retries + 1):
            try:
                return action(self._connection())
            except (ftplib.Error, OSError, EOFError) as exc:
                self.close()
                if attempt == self.retries:
                    raise
                wait = min(60, 2**attempt)
                logger.warning("%s failed (%s); retry %d in %ds", what, exc, attempt, wait)
                time.sleep(wait)
        raise AssertionError("unreachable")

    def list_names(self, remote_dir: str) -> list[str]:
        """Entry names of a remote directory (no paths)."""
        names = self._retry(lambda f: f.nlst(remote_dir), f"list {remote_dir}")
        assert isinstance(names, list)
        return sorted(n.rstrip("\r").rsplit("/", 1)[-1] for n in names)

    def size(self, remote_path: str) -> int:
        """Size of a remote file in bytes."""
        value = self._retry(lambda f: f.size(remote_path), f"size {remote_path}")
        assert isinstance(value, int)
        return value

    def download(
        self,
        remote_path: str,
        local_path: Path,
        md5: str | None = None,
        show_progress: bool | None = None,
    ) -> Path:
        """Download (or resume) a file; skip it if already complete. Verifies ``md5`` if given.

        A byte progress bar is shown when ``show_progress`` is true, or by default for files
        larger than 50 MB.

        Raises:
            ChecksumMismatchError: if the finished file's MD5 differs from ``md5``.
        """
        local_path.parent.mkdir(parents=True, exist_ok=True)
        total = self.size(remote_path)
        partial = local_path.with_suffix(local_path.suffix + ".part")
        if local_path.is_file() and local_path.stat().st_size == total:
            logger.debug("already downloaded: %s", local_path)
        else:
            if show_progress is None:
                show_progress = total > _PROGRESS_MIN_BYTES
            name = remote_path.rsplit("/", 1)[-1]
            with byte_bar(name, total=total, leave=False, enabled=show_progress) as progress:
                while not partial.is_file() or partial.stat().st_size < total:
                    offset = partial.stat().st_size if partial.is_file() else 0
                    progress.n = offset
                    progress.refresh()

                    def _fetch(ftp: ftplib.FTP, offset: int = offset) -> None:
                        with partial.open("ab") as fh:

                            def _write(chunk: bytes) -> None:
                                fh.write(chunk)
                                progress.update(len(chunk))

                            ftp.retrbinary(
                                f"RETR {remote_path}", _write, _CHUNK, rest=offset or None
                            )

                    self._retry(_fetch, f"download {remote_path} @ {offset}")
            partial.replace(local_path)
            level = logging.INFO if total > 50_000_000 else logging.DEBUG
            logger.log(level, "downloaded %s (%.1f MB)", remote_path, total / 1e6)
        if md5 is not None and md5_of(local_path) != md5:
            local_path.unlink()
            raise ChecksumMismatchError(f"MD5 mismatch for {remote_path}; local copy deleted")
        return local_path

    def read_bytes(self, remote_path: str) -> bytes:
        """Download a small file into memory."""
        chunks: list[bytes] = []

        def _fetch(ftp: ftplib.FTP) -> None:
            chunks.clear()
            ftp.retrbinary(f"RETR {remote_path}", chunks.append, _CHUNK)

        self._retry(_fetch, f"read {remote_path}")
        return b"".join(chunks)

    @contextmanager
    def open_stream(
        self, remote_path: str, on_read: Callable[[int], object] | None = None
    ) -> Iterator[_HashingReader]:
        """Sequential read stream of a remote file (no retries: restart on failure).

        ``on_read(n_bytes)`` is called after every read (used for progress bars).
        """
        ftp = self._connection()
        conn = ftp.transfercmd(f"RETR {remote_path}")
        raw = conn.makefile("rb")
        try:
            yield _HashingReader(raw, on_read)
        finally:
            raw.close()
            conn.close()
            self.close()  # the control connection is in an undefined state after an abort

    def stream_tar_members(
        self,
        remote_path: str,
        destination: Path,
        want: Callable[[str], bool],
        md5: str | None = None,
    ) -> int:
        """Stream a remote tar, extracting members for which ``want(name)`` is true.

        Existing files of the same size are not rewritten. Returns the number of extracted
        files. The archive MD5 is only verified when the whole stream was consumed.

        Raises:
            ChecksumMismatchError: if ``md5`` is given and the streamed archive differs.
        """
        extracted = 0
        total = self.size(remote_path)
        with (
            byte_bar(remote_path.rsplit("/", 1)[-1], total=total) as progress,
            self.open_stream(remote_path, progress.update) as stream,
        ):
            with tarfile.open(fileobj=stream, mode="r|") as archive:  # type: ignore[call-overload]
                for member in archive:
                    if not member.isfile() or not want(member.name):
                        continue
                    target = _safe_join(destination, member.name)
                    if target.is_file() and target.stat().st_size == member.size:
                        continue
                    source = archive.extractfile(member)
                    if source is None:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as fh:
                        while chunk := source.read(_CHUNK):
                            fh.write(chunk)
                    extracted += 1
                    progress.set_postfix(files=extracted, refresh=False)
                # Drain trailing padding so the MD5 covers the complete archive.
                while stream.read(_CHUNK):
                    pass
            digest = stream.md5.hexdigest()
        if md5 is not None and digest != md5:
            raise ChecksumMismatchError(f"MD5 mismatch for streamed {remote_path}")
        logger.info("%s: %d files extracted (md5 %s)", remote_path, extracted, digest)
        return extracted


def _safe_join(root: Path, member_name: str) -> Path:
    """Join an archive member path under ``root``, refusing path traversal.

    Raises:
        ValueError: if the member would land outside ``root``.
    """
    target = (root / member_name).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"unsafe archive member path: {member_name}")
    return target


def parse_md5_list(text: str) -> dict[str, str]:
    """Parse an ``md5sum``-style listing into ``{file name: md5}``."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            result[parts[1].lstrip("*").rsplit("/", 1)[-1]] = parts[0].lower()
    return result
