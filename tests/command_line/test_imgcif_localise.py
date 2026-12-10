"""Tests for dials.imgcif_localise.

"remote" resources are served by an HTTP server on 127.0.0.1.
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import io
import json
import tarfile
import threading
import types
import urllib.parse
import zipfile
from pathlib import Path

import pytest

import libtbx.phil

from dials.command_line import imgcif_localise as mod

# Payloads are opaque binary data. They contain every byte value, CRLF, NUL and
# Ctrl-Z (0x1A, the text-mode end-of-file marker on Windows), and the first is
# larger than the 1 MiB download chunk, so text-mode I/O, newline translation
# and chunk-boundary bugs all show up as changed bytes.
BINARY_SMALL = bytes(range(256)) + b"\r\n\x00\x1a\r\n"
BINARY_LARGE = bytes(range(256)) * 4100 + b"\r\n\x00\x1a\r\n"  # just over 1 MiB
MEMBERS = {"scan/img_0001.cbf": BINARY_LARGE, "scan/img_0002.cbf": BINARY_SMALL}


# --------------------------------------------------------------------------
# A local HTTP server that records requests
# --------------------------------------------------------------------------
class RecordingHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # keep test output quiet
        pass

    def do_GET(self):
        self.server.hits.append(self.path)
        super().do_GET()


class FlakyHandler(RecordingHandler):
    """Fails the first `failures` requests with 503, then behaves normally."""

    failures = 2

    def do_GET(self):
        if len(self.server.hits) < self.failures:
            self.server.hits.append(self.path)
            self.send_error(503)
        else:
            super().do_GET()


@pytest.fixture
def make_server(tmp_path):
    """Factory: start a server over tmp_path/www, return an object with .root,
    .url(name) and .hits. All servers are shut down at the end of the test."""
    started = []

    def _make(handler_cls=RecordingHandler):
        root = tmp_path / "www"
        root.mkdir(exist_ok=True)
        handler = functools.partial(handler_cls, directory=str(root))
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 8002), handler)
        httpd.hits = []
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        started.append((httpd, thread))
        port = httpd.server_address[1]
        return types.SimpleNamespace(
            root=root,
            hits=httpd.hits,
            url=lambda name: f"http://127.0.0.1:{port}/{name}",
        )

    yield _make
    for httpd, thread in started:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.fixture
def server(make_server):
    return make_server()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def make_params(**overrides):
    """phil_scope extracted with overrides given as dotted names."""
    source = "\n".join(f"{k}={v}" for k, v in overrides.items())
    return mod.phil_scope.fetch(source=libtbx.phil.parse(source)).extract()


def write_tar(path: Path, mode: str, members=MEMBERS):
    with tarfile.open(path, mode) as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def write_zip(path: Path, members=MEMBERS):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


ARCHIVE_WRITERS = {
    "frames.tar": lambda p: write_tar(p, "w"),
    "frames.tar.gz": lambda p: write_tar(p, "w:gz"),
    "frames.tar.bz2": lambda p: write_tar(p, "w:bz2"),
    "frames.tar.xz": lambda p: write_tar(p, "w:xz"),
    "frames.zip": write_zip,
}

HEADER = """data_sweep
loop_
_array_data_external_data.id
_array_data_external_data.format
_array_data_external_data.uri
_array_data_external_data.archive_format
_array_data_external_data.archive_path
_array_data_external_data.path
_array_data_external_data.frame
"""


def write_cif(path: Path, rows: list[str]) -> Path:
    path.write_text(HEADER + "\n".join(rows) + "\n")
    return path


def read_rows(cif_path: Path) -> list[dict]:
    """Rows of the external-data category of a (rewritten) imgCIF."""
    from iotbx import cif

    block = next(iter(cif.reader(file_path=str(cif_path)).model().values()))
    loop = block.get_loop("_array_data_external_data")
    keys = list(loop.keys())
    return [
        {k.split(".", 1)[1]: str(loop[k][i]) for k in keys}
        for i in range(loop.n_rows())
    ]


def target(cif_path: Path, uri: str) -> Path:
    """File a rewritten relative URI refers to."""
    from urllib.parse import unquote

    return (cif_path.parent / unquote(uri)).resolve()


# --------------------------------------------------------------------------
# Archives and downloads
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(ARCHIVE_WRITERS))
def test_remote_archive_is_downloaded_and_expanded(name, server, tmp_path):
    ARCHIVE_WRITERS[name](server.root / name)
    fmt = "ZIP" if name.endswith("zip") else "TAR"
    cif_in = write_cif(
        tmp_path / "sweep.cif",
        [
            f"{i} CBF {server.url(name)} {fmt} {member} . 1"
            for i, member in enumerate(MEMBERS, start=1)
        ],
    )
    out = mod.localise(cif_in, make_params())

    rows = read_rows(out)
    assert len(rows) == 2
    for row, (member, data) in zip(rows, MEMBERS.items()):
        assert row["archive_format"] == "." and row["archive_path"] == "."
        assert not row["uri"].startswith(("http", "file:", "/"))
        assert target(out, row["uri"]).read_bytes() == data
    # One download serves both rows
    assert server.hits == [f"/{name}"]
    # The input is untouched
    assert "http://" in cif_in.read_text()


def test_plain_file_download_and_manifest(server, tmp_path):
    payload = b"\x89HDF\r\n\x1a\n" + BINARY_LARGE
    (server.root / "data.h5").write_bytes(payload)
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 HDF5 {server.url('data.h5')} . . /entry/data 1"]
    )
    out = mod.localise(cif_in, make_params())

    row = read_rows(out)[0]
    assert target(out, row["uri"]).read_bytes() == payload
    assert row["path"] == "/entry/data"  # untouched by the rewrite

    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    entry = manifest["entries"][0]
    assert entry["original_uri"] == server.url("data.h5")
    assert entry["downloaded_md5"] == hashlib.md5(payload).hexdigest()


def test_same_basename_from_different_urls(make_server, tmp_path):
    srv = make_server()
    (srv.root / "a").mkdir()
    (srv.root / "b").mkdir()
    (srv.root / "a" / "f.tif").write_bytes(b"AAA")
    (srv.root / "b" / "f.tif").write_bytes(b"BBB")
    cif_in = write_cif(
        tmp_path / "sweep.cif",
        [
            f"1 TIFF {srv.url('a/f.tif')} . . . 1",
            f"2 TIFF {srv.url('b/f.tif')} . . . 1",
        ],
    )
    out = mod.localise(cif_in, make_params())
    first, second = (target(out, r["uri"]) for r in read_rows(out))
    assert first != second
    assert (first.read_bytes(), second.read_bytes()) == (b"AAA", b"BBB")


def test_single_file_archive_without_archive_path(server, tmp_path):
    write_tar(server.root / "one.tar.gz", "w:gz", {"only.cbf": b"solo"})
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 CBF {server.url('one.tar.gz')} TAR . . 1"]
    )
    out = mod.localise(cif_in, make_params())
    assert target(out, read_rows(out)[0]["uri"]).read_bytes() == b"solo"


def test_ambiguous_archive_without_archive_path_is_an_error(server, tmp_path):
    write_tar(server.root / "two.tar", "w")
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 CBF {server.url('two.tar')} TAR . . 1"]
    )
    with pytest.raises(ValueError, match="cannot choose"):
        mod.localise(cif_in, make_params())


def test_missing_archive_member(server, tmp_path):
    write_tar(server.root / "frames.tar", "w")
    cif_in = write_cif(
        tmp_path / "sweep.cif",
        [f"1 CBF {server.url('frames.tar')} TAR scan/nope.cbf . 1"],
    )
    with pytest.raises(FileNotFoundError, match="nope.cbf"):
        mod.localise(cif_in, make_params())


# --------------------------------------------------------------------------
# Local references (no server needed)
# --------------------------------------------------------------------------
def test_local_references_are_normalised(tmp_path):
    data_dir = tmp_path / "my data"
    data_dir.mkdir()
    (data_dir / "f.tif").write_bytes(b"tiff")
    (tmp_path / "g.tif").write_bytes(b"tiff2")
    cif_in = write_cif(
        tmp_path / "sweep.cif",
        [
            "1 TIFF 'my%20data/f.tif' . . . 1",  # relative, percent-encoded
            f"2 TIFF {(tmp_path / 'g.tif').as_uri()} . . . 1",  # file: URI
        ],
    )
    out = mod.localise(cif_in, make_params())
    contents = [target(out, r["uri"]).read_bytes() for r in read_rows(out)]
    assert contents == [b"tiff", b"tiff2"]


def test_missing_local_file(tmp_path):
    cif_in = write_cif(tmp_path / "sweep.cif", ["1 TIFF missing.tif . . . 1"])
    with pytest.raises(FileNotFoundError):
        mod.localise(cif_in, make_params())


def test_percent_encoded_non_ascii_names(server, tmp_path):
    name = "\u00e9\u65e5\u672c.tif"  # e-acute, then two CJK characters
    (server.root / name).write_bytes(BINARY_SMALL)
    quoted = urllib.parse.quote(name)
    cif_in = write_cif(tmp_path / "sweep.cif", [f"1 TIFF {server.url(quoted)} . . . 1"])
    out = mod.localise(cif_in, make_params())
    row = read_rows(out)[0]
    assert row["uri"].isascii()  # the rewritten imgCIF stays ASCII
    found = target(out, row["uri"])
    assert found.name == name  # stored under its real, decoded name
    assert found.read_bytes() == BINARY_SMALL


def test_non_ascii_in_the_cif_gives_a_clear_error(tmp_path):
    cif_in = tmp_path / "sweep.cif"
    cif_in.write_bytes((HEADER + "1 TIFF 'caf\u00e9.tif' . . . 1\n").encode("utf-8"))
    with pytest.raises(ValueError, match="ASCII"):
        mod.localise(cif_in, make_params())


@pytest.mark.parametrize("kind", ["tar", "zip"])
def test_extraction_keeps_non_ascii_member_names(kind, tmp_path):
    name = "scan/bild_\u00e9_\u65e5\u672c.cbf"
    archive = tmp_path / f"u.{kind}"
    if kind == "tar":
        write_tar(archive, "w", {name: BINARY_SMALL})
    else:
        write_zip(archive, {name: BINARY_SMALL})
    mod.safe_extract(archive, tmp_path / "dest")
    assert (tmp_path / "dest" / name).read_bytes() == BINARY_SMALL


def test_absolute_uri_style(tmp_path):
    (tmp_path / "f.tif").write_bytes(b"tiff")
    cif_in = write_cif(tmp_path / "sweep.cif", ["1 TIFF f.tif . . . 1"])
    out = mod.localise(cif_in, make_params(**{"output.uri_style": "absolute"}))
    assert read_rows(out)[0]["uri"].startswith("file:///")


# --------------------------------------------------------------------------
# Behaviour: dry run, caching, retries, failures
# --------------------------------------------------------------------------
def test_dry_run_neither_fetches_nor_writes(server, tmp_path):
    (server.root / "f.tif").write_bytes(b"tiff")
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 TIFF {server.url('f.tif')} . . . 1"]
    )
    assert mod.localise(cif_in, make_params(dry_run=True)) is None
    assert server.hits == []
    assert not (tmp_path / "sweep_local").exists()


def test_rerun_uses_cache_unless_refetch(server, tmp_path):
    (server.root / "f.tif").write_bytes(b"tiff")
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 TIFF {server.url('f.tif')} . . . 1"]
    )
    mod.localise(cif_in, make_params())
    assert len(server.hits) == 1

    with pytest.raises(FileExistsError):  # output exists
        mod.localise(cif_in, make_params())

    mod.localise(cif_in, make_params(overwrite=True))
    assert len(server.hits) == 1  # served from the local cache

    mod.localise(cif_in, make_params(overwrite=True, refetch=True))
    assert len(server.hits) == 2


def test_transient_server_errors_are_retried(make_server, tmp_path, monkeypatch):
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    srv = make_server(FlakyHandler)
    (srv.root / "f.tif").write_bytes(b"tiff")
    cif_in = write_cif(tmp_path / "sweep.cif", [f"1 TIFF {srv.url('f.tif')} . . . 1"])
    out = mod.localise(cif_in, make_params(**{"download.retries": 3}))
    assert target(out, read_rows(out)[0]["uri"]).read_bytes() == b"tiff"
    assert len(srv.hits) == 3  # two 503s, then success


def test_client_errors_are_not_retried(server, tmp_path):
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 TIFF {server.url('nope.tif')} . . . 1"]
    )
    with pytest.raises(RuntimeError, match="404"):
        mod.localise(cif_in, make_params(**{"download.retries": 3}))
    assert len(server.hits) == 1
    assert not (tmp_path / "sweep_local" / "sweep_local.cif").exists()


def test_checksum_mismatch_leaves_nothing_behind(server, tmp_path, monkeypatch):
    (server.root / "f.tif").write_bytes(b"tiff")
    monkeypatch.setattr(mod, "expected_md5", lambda url, timeout: "0" * 32)
    cif_in = write_cif(
        tmp_path / "sweep.cif", [f"1 TIFF {server.url('f.tif')} . . . 1"]
    )
    with pytest.raises(RuntimeError, match="MD5"):
        mod.localise(cif_in, make_params(**{"download.retries": 0}))
    downloads = tmp_path / "sweep_local" / "downloads"
    assert not downloads.exists() or not any(downloads.iterdir())


# --------------------------------------------------------------------------
# Safety and input validation
# --------------------------------------------------------------------------
def test_tar_path_traversal_is_rejected(tmp_path):
    evil = tmp_path / "evil.tar"
    write_tar(evil, "w", {"../escape.txt": b"x"})
    with pytest.raises((ValueError, tarfile.TarError)):
        mod.safe_extract(evil, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


def test_zip_path_traversal_is_rejected(tmp_path):
    evil = tmp_path / "evil.zip"
    write_zip(evil, {"../escape.txt": b"x"})
    with pytest.raises(ValueError):
        mod.safe_extract(evil, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


def test_not_an_archive(tmp_path):
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not an archive")
    with pytest.raises(ValueError, match="not a recognised"):
        mod.safe_extract(junk, tmp_path / "dest")


def test_cif_without_external_data(tmp_path):
    cif_in = tmp_path / "plain.cif"
    cif_in.write_text("data_x\n_diffrn.id test\n")
    with pytest.raises(ValueError, match="nothing to localise"):
        mod.localise(cif_in, make_params())


# --------------------------------------------------------------------------
# End to end through the command-line entry point
# --------------------------------------------------------------------------
def test_run_entry_point(server, tmp_path, monkeypatch):
    write_tar(server.root / "frames.tar.gz", "w:gz")
    cif_in = write_cif(
        tmp_path / "sweep.cif",
        [
            f"{i} CBF {server.url('frames.tar.gz')} TAR {member} . 1"
            for i, member in enumerate(MEMBERS, start=1)
        ],
    )
    monkeypatch.chdir(tmp_path)
    mod.run([str(cif_in), "output.directory=localised"])
    out = tmp_path / "localised" / "sweep_local.cif"
    assert out.is_file()
    assert (tmp_path / "localised" / "sweep_local.manifest.json").is_file()
