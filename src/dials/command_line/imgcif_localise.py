# LIBTBX_SET_DISPATCHER_NAME dials.imgcif_localise
"""
Localise the external data referenced by an imgCIF file.

An imgCIF file may describe a sweep whose image frames live elsewhere, as
``array_data_external_data`` entries pointing at remote resources (for
example a Zenodo record) or at archives. dxtbx Formats expect local, plain
files, so this command

  1. downloads every remote resource (with retries and checksum checks),
  2. expands archives (tar, tar.gz, zip) into a local directory, and
  3. writes a new imgCIF whose ``array_data_external_data`` entries point
     directly at the local files.

The input imgCIF is never modified.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import libtbx.phil
from iotbx import cif
from scitbx.array_family import flex

import dials.util.log
from dials.util import show_mail_handle_errors
from dials.util.options import ArgumentParser
from dials.util.version import dials_version

logger = logging.getLogger("dials.command_line.imgcif_localise")

help_message = """
Download and expand the external data referenced by an imgCIF file, and write
a copy of the imgCIF that refers to the local files.

The input imgCIF is left untouched. By default everything is written to a
directory next to the input, named <stem>_local:

  <stem>_local/
    <stem>_local.cif            rewritten imgCIF
    <stem>_local.manifest.json  provenance: original URIs, checksums, times
    downloads/                  files fetched from remote URIs
    extracted/                  expanded archives

If every entry in the imgCIF is already an existing, non-empty local file (and
none refers to an archive) there is nothing to do: the command says so and
writes nothing.

Running the command again is safe and cheap. Files that are already present
are reused rather than downloaded again (if one fails its published checksum a
warning is given, but it is still used; set refetch=True to download it again),
and the rewritten imgCIF is always regenerated.

With output.uri_style=relative (the default) the rewritten URIs are relative
references (percent-encoded) resolved against the directory of the imgCIF, so
the whole directory can be moved. With output.uri_style=absolute they are
absolute file: URIs.

Examples::

  dials.imgcif_localise sweep.cif

  dials.imgcif_localise sweep.cif output.directory=/data/sweep_local

  dials.imgcif_localise sweep.cif dry_run=True
"""

phil_scope = libtbx.phil.parse(
    """
    output {
      directory = None
        .type = path
        .help = "Directory for downloaded and extracted data and the rewritten"
                "imgCIF. Default: <cif stem>_local next to the input imgCIF."
      cif = None
        .type = str
        .help = "File name of the rewritten imgCIF inside output.directory."
                "Default: <cif stem>_local.cif"
      uri_style = *relative absolute
        .type = choice
        .help = "Form of the rewritten URIs: relative references, or absolute"
                "file: URIs."
      manifest = True
        .type = bool
        .help = "Write a JSON manifest recording original URIs and checksums."
      log = dials.imgcif_localise.log
        .type = path
    }
    download {
      timeout = 60
        .type = float(value_min=1)
        .help = "Network timeout in seconds."
      retries = 3
        .type = int(value_min=0)
        .help = "Retries per file after the first attempt."
      verify_checksums = True
        .type = bool
        .help = "Verify downloads against checksums published by the host,"
                "where available (currently Zenodo)."
    }
    refetch = False
      .type = bool
      .help = "Download and extract again even if local copies already exist."
              "Without this, existing files are reused, with a warning if one"
              "fails a published checksum."
    dry_run = False
      .type = bool
      .help = "Report what would be done without downloading or writing."
    """
)

EXT = "_array_data_external_data"
_NULLS = {"?", "."}
_REMOTE_SCHEMES = {"http", "https", "ftp"}
_SENTINEL = ".imgcif_localise_complete"


# --------------------------------------------------------------------------
# Reading and rewriting the array_data_external_data category
# --------------------------------------------------------------------------
def _clean(value: str | None) -> str | None:
    """CIF null markers ('?' and '.') and empty strings become None."""
    if value is None:
        return None
    value = value.strip()
    return None if value in _NULLS or value == "" else value


class ExternalDataTable:
    """Uniform row/column access to array_data_external_data in a data block,
    whether it is written as a loop or as a single row of key-value pairs."""

    def __init__(self, block, loop, keys):
        self._block = block
        self._loop = loop
        self._keys = keys
        self.n_rows = loop.n_rows() if loop is not None else 1

    @classmethod
    def find(cls, block) -> ExternalDataTable | None:
        loop = block.get_loop(EXT)
        if loop is not None:
            return cls(block, loop, list(loop.keys()))
        keys = [k for k in block.keys() if k.startswith(EXT + ".")]
        return cls(block, None, keys) if keys else None

    def has(self, tag: str) -> bool:
        return f"{EXT}.{tag}" in self._keys

    def get(self, tag: str, row: int) -> str | None:
        key = f"{EXT}.{tag}"
        if key not in self._keys:
            return None
        if self._loop is not None:
            return _clean(self._loop[key][row])
        return _clean(self._block[key])

    def set(self, tag: str, row: int, value: str) -> None:
        key = f"{EXT}.{tag}"
        if key not in self._keys:
            raise KeyError(key)
        if self._loop is not None:
            column = list(self._loop[key])
            column[row] = value
            self._loop[key] = flex.std_string(column)
        else:
            self._block[key] = value


# --------------------------------------------------------------------------
# URIs and paths
# --------------------------------------------------------------------------
def is_remote(uri: str) -> bool:
    return urllib.parse.urlparse(uri).scheme.lower() in _REMOTE_SCHEMES


def local_path_from_uri(uri: str, base: Path) -> Path:
    """Path for a file: URI or a (possibly relative) path reference."""
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"Cannot use file: URI with a remote host: {uri}")
        return Path(urllib.request.url2pathname(parsed.path))
    if len(parsed.scheme) == 1:  # Windows drive letter, e.g. C:\data\x.cbf
        return Path(uri)
    if parsed.scheme:
        raise ValueError(f"Unsupported URI scheme {parsed.scheme!r}: {uri}")
    path = Path(urllib.parse.unquote(parsed.path))
    return path if path.is_absolute() else base / path


def format_uri(target: Path, out_dir: Path, style: str) -> str:
    target = target.resolve()
    if style == "absolute":
        return target.as_uri()
    try:
        rel = os.path.relpath(target, out_dir)
    except ValueError:  # e.g. different drives on Windows
        return target.as_uri()
    return urllib.parse.quote(Path(rel).as_posix())


def local_files_ready(model, base_dir: Path) -> bool:
    """True if every external data entry is an existing, non-empty local file
    and none refers to an archive, so that the imgCIF needs no localising."""
    found = False
    for block in model.values():
        table = ExternalDataTable.find(block)
        if table is None:
            continue
        if not table.has("uri"):
            return False
        for row in range(table.n_rows):
            found = True
            uri = table.get("uri", row)
            if uri is None or is_remote(uri):
                return False
            if table.get("archive_format", row) or table.get("archive_path", row):
                return False
            try:
                path = local_path_from_uri(uri, base_dir)
            except ValueError:
                return False
            if not path.is_file():
                return False
            if path.stat().st_size == 0:
                logger.warning(
                    "%s exists but is empty, so the imgCIF is not treated as "
                    "already localised",
                    path,
                )
                return False
    return found


# --------------------------------------------------------------------------
# Downloading
# --------------------------------------------------------------------------
class ChecksumError(RuntimeError):
    pass


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_ZENODO_PATH = re.compile(r"^/records?/(?P<rec>\d+)/files/(?P<name>.+)$")


def expected_md5(url: str, timeout: float) -> str | None:
    """MD5 published by the host for this URL, if we know how to ask.

    Currently Zenodo only. Failure to obtain a checksum is not fatal.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc not in ("zenodo.org", "sandbox.zenodo.org"):
        return None
    match = _ZENODO_PATH.match(urllib.parse.unquote(parsed.path))
    if not match:
        return None
    api = f"https://{parsed.netloc}/api/records/{match['rec']}"
    try:
        with urllib.request.urlopen(api, timeout=timeout) as response:
            record = json.load(response)
    except (OSError, ValueError) as exc:
        logger.warning("Could not fetch checksums from %s: %s", api, exc)
        return None
    for entry in record.get("files") or record.get("entries") or []:
        if entry.get("key", entry.get("filename")) == match["name"]:
            checksum = entry.get("checksum", "")
            return checksum.split(":", 1)[-1] or None
    return None


def fetch(
    url: str,
    dest: Path,
    *,
    timeout: float,
    retries: int,
    md5: str | None,
    refetch: bool,
) -> tuple[str, bool | None]:
    """Download url to dest atomically.

    Returns (md5 of the stored file, checksum status), where the status is True
    if it matched the published checksum, False if it did not, and None if no
    checksum was available. A file that already exists is used as it is, even
    if it fails its checksum, unless refetch is set.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not refetch:
        actual = md5_of(dest)
        if md5 is not None and actual != md5:
            logger.warning(
                "%s already exists but does not match the published MD5 "
                "(%s, expected %s); using it anyway. Set refetch=True to "
                "download it again.",
                dest,
                actual,
                md5,
            )
            return actual, False
        logger.info("%s already exists; not downloading it again", dest)
        return actual, (True if md5 is not None else None)

    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            logger.info("Downloading %s", url)
            request = urllib.request.Request(
                url, headers={"User-Agent": "dials.imgcif_localise"}
            )
            h = hashlib.md5()
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with open(part, "wb") as out:
                    for chunk in iter(lambda: response.read(1 << 20), b""):
                        out.write(chunk)
                        h.update(chunk)
            actual = h.hexdigest()
            if md5 is not None and actual != md5:
                raise ChecksumError(f"MD5 mismatch for {url}: {actual} != {md5}")
            os.replace(part, dest)
            return actual, (True if md5 is not None else None)
        except (OSError, ChecksumError) as exc:  # URLError is an OSError
            last_error = exc
            fatal = (
                isinstance(exc, urllib.error.HTTPError)
                and 400 <= exc.code < 500
                and exc.code != 429
            )
            if fatal or attempt == retries:
                break
            delay = 2**attempt
            logger.warning("Download failed (%s); retrying in %ds", exc, delay)
            time.sleep(delay)
    part.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {url}: {last_error}")


# --------------------------------------------------------------------------
# Archives
# --------------------------------------------------------------------------
def _inside(root: Path, target: Path) -> bool:
    root, target = root.resolve(), target.resolve()
    return target == root or root in target.parents


def safe_extract(archive: Path, dest: Path) -> None:
    """Expand a tar (optionally compressed) or zip archive into dest, refusing
    members that would be written outside dest."""
    dest.mkdir(parents=True, exist_ok=True)
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(dest, filter="data")
                return
            for member in tf.getmembers():
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Refusing archive member {member.name!r}")
                if not _inside(dest, dest / member.name):
                    raise ValueError(f"Unsafe archive member {member.name!r}")
            tf.extractall(dest)
    elif zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if not _inside(dest, dest / info.filename):
                    raise ValueError(f"Unsafe archive member {info.filename!r}")
            zf.extractall(dest)
    else:
        raise ValueError(f"{archive} is not a recognised tar or zip archive")


# --------------------------------------------------------------------------
# The localisation itself
# --------------------------------------------------------------------------
@dataclasses.dataclass
class ManifestEntry:
    block: str
    row: int
    original_uri: str
    local_file: str
    downloaded_md5: str | None = None
    md5_status: str | None = None  # "verified", "mismatch" or "unchecked"
    archive_member: str | None = None


class Localiser:
    def __init__(self, params, cif_path: Path, out_dir: Path):
        self.params = params
        self.cif_dir = cif_path.parent
        self.out_dir = out_dir
        self.downloads = out_dir / "downloads"
        self.extracted = out_dir / "extracted"
        self._used_names: dict[str, str] = {}
        self._resolved: dict[str, tuple[Path | None, str | None, bool | None]] = {}
        self._extract_dirs: dict[Path, Path] = {}

    def resolve(self, uri: str) -> tuple[Path | None, str | None, bool | None]:
        """Local file for uri, downloading if necessary. Returns (path, md5,
        checksum status; see fetch). Under dry_run a remote resource resolves
        to (None, None, None)."""
        if uri in self._resolved:
            return self._resolved[uri]
        if is_remote(uri):
            name = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path)).name
            name = name or "download"
            if self._used_names.get(name, uri) != uri:  # same basename, other URL
                name = f"{hashlib.sha1(uri.encode()).hexdigest()[:8]}_{name}"
            self._used_names[name] = uri
            path = self.downloads / name
            if self.params.dry_run:
                if path.exists() and not self.params.refetch:
                    logger.info(
                        "%s is already downloaded as %s; it would be used as "
                        "it is (checksum not checked in a dry run)",
                        uri,
                        path,
                    )
                    result = (path, None, None)
                else:
                    logger.info("Would download %s -> downloads/%s", uri, name)
                    result = (None, None, None)
            else:
                want = None
                if self.params.download.verify_checksums:
                    want = expected_md5(uri, self.params.download.timeout)
                md5, status = fetch(
                    uri,
                    path,
                    timeout=self.params.download.timeout,
                    retries=self.params.download.retries,
                    md5=want,
                    refetch=self.params.refetch,
                )
                result = (path, md5, status)
        else:
            path = local_path_from_uri(uri, self.cif_dir)
            if not path.is_file():
                raise FileNotFoundError(f"{uri} -> {path} does not exist")
            result = (path, None, None)
        self._resolved[uri] = result
        return result

    def extract(self, archive: Path) -> Path:
        if archive in self._extract_dirs:
            return self._extract_dirs[archive]
        dest = self.extracted / archive.name
        if (dest / _SENTINEL).exists() and not self.params.refetch:
            logger.info("Using existing extraction %s", dest)
        else:
            logger.info("Extracting %s -> %s", archive, dest)
            safe_extract(archive, dest)
            (dest / _SENTINEL).touch()
        self._extract_dirs[archive] = dest
        return dest

    @staticmethod
    def member(extract_dir: Path, archive_path: str | None) -> Path:
        if archive_path is None:
            files = [
                p for p in extract_dir.rglob("*") if p.is_file() and p.name != _SENTINEL
            ]
            if len(files) != 1:
                raise ValueError(
                    f"No archive_path given and {extract_dir} contains "
                    f"{len(files)} files; cannot choose one"
                )
            return files[0]
        target = extract_dir / PurePosixPath(archive_path)
        if not _inside(extract_dir, target):
            raise ValueError(f"archive_path escapes the archive: {archive_path}")
        if not target.is_file():
            raise FileNotFoundError(f"{archive_path} not found in {extract_dir}")
        return target


def localise(cif_path: str | os.PathLike, params) -> Path | None:
    """Localise one imgCIF. Returns the path of the imgCIF to use: the rewritten
    one, or the input itself if it needed no changes. None for a dry run."""
    cif_path = Path(cif_path).resolve()
    out_dir = Path(
        params.output.directory or cif_path.with_name(cif_path.stem + "_local")
    ).resolve()
    out_cif = out_dir / (params.output.cif or f"{cif_path.stem}_local.cif")

    # imgCIF input is limited to plain ASCII (CIF 1.1). Check this ourselves so
    # the behaviour does not depend on how a given cctbx parser treats UTF-8.
    if not cif_path.read_bytes().isascii():
        raise ValueError(
            f"{cif_path} contains non-ASCII characters. imgCIF input must be "
            "plain ASCII (CIF 1.1): percent-encode non-ASCII characters in URIs."
        )
    try:
        model = cif.reader(file_path=str(cif_path)).model()
    except (UnicodeDecodeError, cif.CifParserError) as exc:
        raise ValueError(f"Cannot parse {cif_path}: {exc}") from exc

    if local_files_ready(model, cif_path.parent):
        logger.info(
            "Every external data entry in %s is an existing, non-empty local "
            "file; nothing to do.",
            cif_path,
        )
        return cif_path

    if out_cif.resolve() == cif_path:
        raise ValueError(
            f"The rewritten imgCIF would replace the input file {cif_path}; "
            "choose a different output.directory or output.cif"
        )
    if out_cif.exists() and not params.dry_run:
        logger.info(
            "%s already exists and will be rewritten (the input imgCIF is not "
            "modified)",
            out_cif,
        )
    localiser = Localiser(params, cif_path, out_dir)
    manifest: list[ManifestEntry] = []
    mismatched: set[str] = set()
    n_rows = 0

    for block_name, block in model.items():
        table = ExternalDataTable.find(block)
        if table is None:
            continue
        if not table.has("uri"):
            raise ValueError(f"Block {block_name}: no {EXT}.uri item")
        for row in range(table.n_rows):
            n_rows += 1
            uri = table.get("uri", row)
            if uri is None:
                raise ValueError(f"Block {block_name} row {row}: no URI")
            archive_format = table.get("archive_format", row)
            archive_path = table.get("archive_path", row)

            local, md5, status = localiser.resolve(uri)
            if local is None:  # dry run, remote resource not yet downloaded
                continue
            if params.dry_run:
                # Report, but do not extract or rewrite anything.
                if archive_format is not None or archive_path is not None:
                    dest = localiser.extracted / local.name
                    if (dest / _SENTINEL).exists() and not params.refetch:
                        logger.info("Would use existing extraction %s", dest)
                    else:
                        logger.info("Would extract %s -> %s", local, dest)
                continue
            member = None
            if archive_format is not None or archive_path is not None:
                extract_dir = localiser.extract(local)
                local = Localiser.member(extract_dir, archive_path)
                member = archive_path

            table.set("uri", row, format_uri(local, out_dir, params.output.uri_style))
            # The rewritten file points straight at the frame: archives are gone.
            for tag in ("archive_format", "archive_path"):
                if table.has(tag):
                    table.set(tag, row, ".")
            if status is False:
                mismatched.add(uri)
            md5_status = {True: "verified", False: "mismatch", None: "unchecked"}[
                status
            ]
            manifest.append(
                ManifestEntry(block_name, row, uri, str(local), md5, md5_status, member)
            )

    if n_rows == 0:
        raise ValueError(f"{cif_path} has no {EXT} category; nothing to localise")
    logger.info("%d external data entries found", n_rows)
    if mismatched:
        logger.warning(
            "%d existing file(s) did not match their published checksum but were "
            "used anyway; see the warnings above. Use refetch=True to download "
            "them again.",
            len(mismatched),
        )
    if params.dry_run:
        logger.info("Dry run: nothing written")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_cif, "w") as f:
        model.show(out=f)
    logger.info("Wrote %s", out_cif)

    if params.output.manifest:
        manifest_path = out_cif.with_suffix(".manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(
                {
                    "tool": "dials.imgcif_localise",
                    "version": dials_version(),
                    "created": datetime.now(timezone.utc).isoformat(),
                    "source_cif": str(cif_path),
                    "entries": [dataclasses.asdict(e) for e in manifest],
                },
                f,
                indent=2,
            )
        logger.info("Wrote %s", manifest_path)
    return out_cif


@show_mail_handle_errors()
def run(args: list[str] | None = None, phil=phil_scope) -> None:
    usage = "dials.imgcif_localise [options] image.cif"
    parser = ArgumentParser(
        usage=usage,
        phil=phil,
        epilog=help_message,
        read_experiments=False,
        read_reflections=False,
    )
    params, options, unhandled = parser.parse_args(
        args=args, show_diff_phil=False, return_unhandled=True
    )
    dials.util.log.config(verbosity=options.verbose, logfile=params.output.log)
    logger.info(dials_version())
    diff_phil = parser.diff_phil.as_str()
    if diff_phil:
        logger.info("The following parameters have been modified:\n%s", diff_phil)

    if len(unhandled) != 1:
        parser.print_help()
        sys.exit("Exactly one imgCIF file must be given")
    localise(unhandled[0], params)


if __name__ == "__main__":
    run()
