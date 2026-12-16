"""Inspect a remote ZIP archive through HTTP range requests, without downloading it.

Only the end-of-central-directory record and the central directory are fetched,
which is enough to learn the member count, compressed and extracted sizes and
file types of a multi-GB archive. Range support also means single members could
be fetched on their own. Prints aggregate numbers only.

Usage: python scripts/inspect_remote_zip.py URL [URL ...]
"""

from __future__ import annotations

import collections
import io
import json
import sys
import zipfile
from pathlib import PurePosixPath

import requests


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (enough for zipfile's central-directory reads)."""

    def __init__(self, url: str, session: requests.Session) -> None:
        head = session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        self.url, self.session = head.url, session          # follow the CDN redirect once
        self.size, self.pos, self.fetched = int(head.headers["Content-Length"]), 0, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        r = self.session.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=300)
        if r.status_code != 206:
            raise OSError(f"server ignored the Range request (HTTP {r.status_code}); cannot inspect remotely")
        self.pos += len(r.content)
        self.fetched += len(r.content)
        return r.content


def inspect(url: str, session: requests.Session) -> dict:
    rf = RangeFile(url, session)
    with zipfile.ZipFile(rf) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
    ext = collections.Counter(PurePosixPath(i.filename).suffix.lower() for i in infos)
    top = collections.Counter(PurePosixPath(i.filename).parts[0] for i in infos)
    method = collections.Counter({0: "stored", 8: "deflated"}.get(i.compress_type, str(i.compress_type)) for i in infos)
    return {"archive_bytes": rf.size, "bytes_fetched_to_inspect": rf.fetched, "n_files": len(infos),
            "compressed_bytes": sum(i.compress_size for i in infos), "extracted_bytes": sum(i.file_size for i in infos),
            "extensions": dict(ext.most_common(8)), "top_level_dirs": dict(top.most_common(5)),
            "compression": dict(method)}


def main(argv: list[str] | None = None) -> int:
    urls = (argv if argv is not None else sys.argv[1:]) or []
    if not urls:
        print(__doc__)
        return 2
    with requests.Session() as s:
        for url in urls:
            print(json.dumps({"url": url, **inspect(url, s)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
