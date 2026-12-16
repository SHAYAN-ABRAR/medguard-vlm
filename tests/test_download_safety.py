"""Download and archive safety, fully offline (fake HTTP session, temp files)."""

from __future__ import annotations

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from src.datasets import download as dl
from src.datasets.download import (
    AccessBlocked, DownloadError, RemoteFile, _is_archive_junk, download_file, safe_extract, safe_join, verify_file,
)

PAYLOAD = b"synthetic payload " * 64
SHA = hashlib.sha256(PAYLOAD).hexdigest()


# ---------------------------------------------------------------------------
# fake HTTP
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status: int, body: bytes = b""):
        self.status_code = status
        self._body = body
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size: int = 1024):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Serves PAYLOAD (or `body`), honouring Range requests like a real server."""

    def __init__(self, body: bytes = PAYLOAD, status: int | None = None, honour_range: bool = True):
        self.body, self.status, self.honour_range = body, status, honour_range
        self.requests: list[dict] = []

    def get(self, url, stream=True, timeout=None, headers=None, allow_redirects=True):
        headers = headers or {}
        self.requests.append(headers)
        if self.status is not None:
            return FakeResponse(self.status)
        rng = headers.get("Range")
        if rng and self.honour_range:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResponse(206, self.body[start:])
        return FakeResponse(200, self.body)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)


def _rf(name="data/file.bin", **kw) -> RemoteFile:
    kw.setdefault("size", len(PAYLOAD))
    kw.setdefault("sha256", SHA)
    return RemoteFile(relative_path=name, url="https://example.invalid/" + name, **kw)


# ---------------------------------------------------------------------------
# safe_join
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["../evil.txt", "a/../../evil.txt", "/etc/passwd", "C:/Windows/x",
                                 "..\\evil.txt", "c:evil.txt"])
def test_safe_join_refuses_traversal_and_absolute_paths(tmp_path, bad):
    with pytest.raises(DownloadError):
        safe_join(tmp_path / "root", bad)


def test_safe_join_accepts_nested_relative_paths(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    assert safe_join(root, "a/b/c.txt") == (root / "a" / "b" / "c.txt").resolve()
    assert safe_join(root, "a\\b.txt") == (root / "a" / "b.txt").resolve()


def test_safe_join_is_component_wise_not_string_prefix(tmp_path):
    """A symlink to a sibling whose name extends the root's must not pass a prefix test."""
    root = tmp_path / "data"
    sibling = tmp_path / "data2"
    root.mkdir()
    sibling.mkdir()
    link = root / "link"
    try:
        link.symlink_to(sibling, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:  # Windows without symlink privilege: a directory junction resolves the same way
            import _winapi
            _winapi.CreateJunction(str(sibling), str(link))
        except (ImportError, OSError):
            pytest.skip("neither symlinks nor junctions can be created here")
    with pytest.raises(DownloadError):
        safe_join(root, "link/evil.txt")


# ---------------------------------------------------------------------------
# verify_file / download_file
# ---------------------------------------------------------------------------
def test_verify_file_checks_size_then_checksum(tmp_path):
    p = tmp_path / "f.bin"
    assert verify_file(p, _rf()) == (False, "missing")
    p.write_bytes(PAYLOAD[:-1])
    assert verify_file(p, _rf())[0] is False
    p.write_bytes(PAYLOAD)
    assert verify_file(p, _rf()) == (True, "sha256 ok")
    p.write_bytes(PAYLOAD[::-1])                       # same size, wrong content
    assert verify_file(p, _rf()) == (False, "sha256 mismatch")
    assert verify_file(p, _rf(sha256=None, md5=hashlib.md5(PAYLOAD).hexdigest())) == (False, "md5 mismatch")
    assert verify_file(p, _rf(sha256=None))[1].startswith("size-only")


def test_download_fresh_file_is_verified_and_atomic(tmp_path):
    out = download_file(_rf(), tmp_path, FakeSession())
    assert out == "downloaded (sha256 ok)"
    assert (tmp_path / "data" / "file.bin").read_bytes() == PAYLOAD
    assert not list(tmp_path.rglob("*.part"))


def test_download_skips_already_verified_file(tmp_path):
    dest = tmp_path / "data" / "file.bin"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(PAYLOAD)
    session = FakeSession()
    assert download_file(_rf(), tmp_path, session).startswith("verified_existing")
    assert session.requests == []


def test_download_resumes_from_partial_file(tmp_path):
    part = tmp_path / "data" / "file.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:100])
    session = FakeSession()
    assert download_file(_rf(), tmp_path, session) == "downloaded (sha256 ok)"
    assert session.requests[0] == {"Range": "bytes=100-"}
    assert (tmp_path / "data" / "file.bin").read_bytes() == PAYLOAD


def test_download_restarts_when_server_ignores_range(tmp_path):
    part = tmp_path / "data" / "file.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:100])
    assert download_file(_rf(), tmp_path, FakeSession(honour_range=False)) == "downloaded (sha256 ok)"
    assert (tmp_path / "data" / "file.bin").read_bytes() == PAYLOAD


def test_download_checksum_mismatch_fails_and_leaves_nothing(tmp_path):
    with pytest.raises(DownloadError, match="sha256 mismatch"):
        download_file(_rf(), tmp_path, FakeSession(body=PAYLOAD[::-1]), retries=2)
    assert not (tmp_path / "data" / "file.bin").exists()
    assert not list(tmp_path.rglob("*.part"))


@pytest.mark.parametrize("status", [401, 403])
def test_download_access_denied_raises_immediately(tmp_path, status):
    session = FakeSession(status=status)
    with pytest.raises(AccessBlocked):
        download_file(_rf(), tmp_path, session, retries=4)
    assert len(session.requests) == 1


def test_download_refuses_traversal_from_remote_listing(tmp_path):
    with pytest.raises(DownloadError):
        download_file(_rf(name="../outside.bin"), tmp_path / "root", FakeSession())
    assert not (tmp_path / "outside.bin").exists()


# ---------------------------------------------------------------------------
# archives
# ---------------------------------------------------------------------------
def _zip(path: Path, entries: dict[str, bytes], symlink: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, "/etc/passwd")
    return path


def _tar(path: Path, entries: dict[str, bytes], symlink: str | None = None) -> Path:
    with tarfile.open(path, "w") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
    return path


@pytest.mark.parametrize("make", [_zip, _tar])
def test_extract_keeps_content_and_skips_os_junk(tmp_path, make):
    arc = make(tmp_path / "a.arc", {"imgs/x/source.jpg": b"img", "__MACOSX/imgs/._source.jpg": b"junk",
                                    "imgs/.DS_Store": b"junk", "train.json": b"[]"})
    n = safe_extract(arc, tmp_path / "out")
    assert n == 2
    assert (tmp_path / "out" / "imgs" / "x" / "source.jpg").read_bytes() == b"img"
    assert not (tmp_path / "out" / "__MACOSX").exists()
    assert not (tmp_path / "out" / "imgs" / ".DS_Store").exists()


@pytest.mark.parametrize("make", [_zip, _tar])
@pytest.mark.parametrize("bad", ["../evil.txt", "__MACOSX/../../evil.txt"])
def test_extract_refuses_traversal_even_in_junk_entries(tmp_path, make, bad):
    arc = make(tmp_path / "a.arc", {"ok.txt": b"ok", bad: b"evil"})
    with pytest.raises(DownloadError):
        safe_extract(arc, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


@pytest.mark.parametrize("make", [_zip, _tar])
def test_extract_refuses_symlinks(tmp_path, make):
    arc = make(tmp_path / "a.arc", {"ok.txt": b"ok"}, symlink="link")
    with pytest.raises(DownloadError):
        safe_extract(arc, tmp_path / "out")


@pytest.mark.parametrize("make", [_zip, _tar])
def test_extract_refuses_oversized_expansion(tmp_path, make):
    arc = make(tmp_path / "a.arc", {"big.bin": b"0" * 4096})
    with pytest.raises(DownloadError):
        safe_extract(arc, tmp_path / "out", max_total_bytes=1024)


def test_extract_refuses_unknown_format(tmp_path):
    p = tmp_path / "x.rar"
    p.write_bytes(b"not an archive")
    with pytest.raises(DownloadError):
        safe_extract(p, tmp_path / "out")


@pytest.mark.parametrize("name,junk", [("__MACOSX/imgs/._a.jpg", True), ("imgs/xmlab1/source.jpg", False),
                                       ("imgs/.DS_Store", True), ("./__MACOSX/x", True), ("a/__MACOSX/b", True),
                                       ("imgs\\b.jpg", False), ("Thumbs.db", True), ("MACOSX_notes.txt", False)])
def test_archive_junk_classification(name, junk):
    assert _is_archive_junk(name) is junk


def test_check_disk_requires_headroom(tmp_path):
    free, required, ok = dl.check_disk(tmp_path / "not" / "yet" / "created", 10**6, has_archives=True)
    assert required > 10**6 and free > 0 and ok == (free >= required)
