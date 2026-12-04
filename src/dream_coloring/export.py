"""Deterministic private archive of a block directory, with a checksum list inside and beside it."""
from __future__ import annotations

import gzip
import hashlib
import io
from pathlib import Path
import tarfile


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def export(directory, archive):
    directory, archive = Path(directory), Path(archive)
    if archive.exists():
        raise ValueError(f"{archive} already exists")
    if archive.resolve().is_relative_to(directory.resolve()):
        raise ValueError("the archive must be written outside the block directory")
    files = sorted(path for path in directory.rglob("*") if path.is_file() and not path.name.endswith(".tmp"))
    prefix = directory.name
    sums = "".join(f"{_sha256(path.read_bytes())}  {prefix}/{path.relative_to(directory).as_posix()}\n"
                   for path in files).encode("utf-8")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
            tar.addfile(info, io.BytesIO(data))
        add(f"{prefix}/SHA256SUMS", sums)
        for path in files:
            add(f"{prefix}/{path.relative_to(directory).as_posix()}", path.read_bytes())
    archive.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            compressed.write(buffer.getvalue())
    archive.with_name(archive.name + ".sha256").write_text(f"{_sha256(archive.read_bytes())}  {archive.name}\n")
    return {"archive": str(archive), "sha256": _sha256(archive.read_bytes()), "files": len(files),
            "sha256sums_sha256": _sha256(sums)}


def verify_export(archive):
    archive = Path(archive)
    problems, members = [], {}
    with tarfile.open(archive, mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile() or member.name.startswith("/") or ".." in Path(member.name).parts:
                problems.append(f"unexpected member {member.name}")
                continue
            members[member.name] = tar.extractfile(member).read()
    listed = [name for name in members if name.endswith("/SHA256SUMS") and name.count("/") == 1]
    if len(listed) != 1:
        return {"archive": str(archive), "intact": False, "problems": problems + ["no single SHA256SUMS"]}
    expected = {}
    for line in members[listed[0]].decode("utf-8").splitlines():
        value, name = line.split("  ", 1)
        expected[name] = value
    for name, data in members.items():
        if name == listed[0]:
            continue
        if expected.get(name) != _sha256(data):
            problems.append(f"checksum differs or missing for {name}")
    problems += [f"missing member {name}" for name in expected if name not in members]
    side = archive.with_name(archive.name + ".sha256")
    archive_sha = _sha256(archive.read_bytes())
    if side.exists() and side.read_text().split()[0] != archive_sha:
        problems.append("the archive differs from its .sha256 file")
    return {"archive": str(archive), "sha256": archive_sha, "files": len(expected), "intact": not problems,
            "problems": problems}
